"""Guardarraíles sobre ficheros de infraestructura: dependencias, Docker y documentación.

Son comprobaciones baratas de cosas que se rompen en silencio: un lock que
vuelve a arrastrar torch, una versión de torch distinta entre el Dockerfile y
el lock, o un target del Makefile que el README no documenta.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

_PIN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*(\[[A-Za-z0-9,._-]+\])?==[A-Za-z0-9.+!-]+$")


def _requirement_lines(path: Path) -> list[str]:
    lines = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line and not line.startswith("-"):
            lines.append(line)
    return lines


class TestRequirements:
    def test_lock_is_fully_pinned(self):
        for line in _requirement_lines(REPO_ROOT / "requirements.lock"):
            assert _PIN.match(line), f"no es un pin exacto: {line}"

    def test_lock_does_not_carry_torch_or_its_cuda_libraries(self):
        """torch se instala aparte con el wheel de la plataforma; fijar aquí las
        librerías CUDA del wheel genérico de PyPI chocaría con el de cu129.

        Los nombres cambian con la generación de CUDA del wheel: nvidia-*-cu12 y
        triton hasta torch 2.8; cuda-toolkit, cuda-bindings y nvidia-* sin
        sufijo o con -cu13 desde 2.9. Se comprueba por prefijo para que un torch
        nuevo con nombres nuevos no vuelva a colarlos sin que nadie lo vea.
        """
        names = [line.split("==")[0].lower() for line in _requirement_lines(REPO_ROOT / "requirements.lock")]
        assert "torch" not in names
        assert "triton" not in names
        assert not [n for n in names if n.startswith(("nvidia-", "cuda-"))]

    def test_lock_pins_the_verified_major_versions(self):
        pins = dict(line.split("==") for line in _requirement_lines(REPO_ROOT / "requirements.lock"))
        assert pins["transformers"].startswith("5.")
        assert pins["datasets"].startswith("5.")
        assert pins["trl"].startswith("0.")
        assert pins["huggingface-hub"].startswith("1.")

    @pytest.mark.parametrize("name", ["requirements.txt", "requirements-dev.txt"])
    def test_every_requirement_has_an_upper_bound(self, name):
        for line in _requirement_lines(REPO_ROOT / name):
            assert "<" in line, f"sin cota superior: {line}"

    def test_typer_is_gone(self):
        text = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8")
        assert "typer" not in text
        assert "pytest" not in text  # sólo en requirements-dev.txt

    def test_torch_version_is_consistent_everywhere(self):
        (torch_pin,) = _requirement_lines(REPO_ROOT / "requirements-torch.txt")
        version = torch_pin.split("==")[1]
        dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
        assert f"ARG TORCH_VERSION={version}" in dockerfile
        compose = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
        assert compose["x-common"]["build"]["args"]["TORCH_VERSION"] == version


class TestDocker:
    def test_dockerfile_runs_as_non_root_and_without_pip_no_cache_dir(self):
        dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
        assert "USER app" in dockerfile
        assert "PIP_NO_CACHE_DIR=" not in dockerfile
        assert "--mount=type=cache,target=/root/.cache/pip" in dockerfile
        assert "TRANSFORMERS_CACHE=" not in dockerfile

    def test_dockerfile_installs_the_python_headers_triton_compiles_against(self):
        """Triton (lo trae el wheel de torch) compila en caliente un módulo C
        con gcc la primera vez que lanza un kernel, y ese módulo incluye
        Python.h. Sin python3-dev el primer `trainer.train()` moría con
        "fatal error: Python.h: No such file or directory" ya con el modelo
        cargado, y no al construir la imagen.
        """
        dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
        (apt_line,) = [line for line in dockerfile.splitlines() if "python3-venv" in line]
        assert "python3-dev" in apt_line.split()

    def test_compose_env_file_is_optional_and_api_has_healthcheck(self):
        compose = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
        assert compose["x-common"]["env_file"] == [{"path": ".env", "required": False}]
        api = compose["services"]["api"]
        assert api["restart"] == "unless-stopped"
        assert "/health" in " ".join(api["healthcheck"]["test"])
        # Ningún volumen con nombre pisa el bind mount del proyecto.
        for mount in compose["x-common"]["volumes"]:
            source, target = mount.split(":")[:2]
            if source != ".":
                assert not target.startswith("/workspace"), mount
        assert "tools" in compose["services"]
        assert "gpus" not in compose["services"]["tools"]

    def test_every_service_points_the_caches_at_the_app_users_home(self):
        """`environment` gana a `env_file`, y de eso depende una actualización.

        Un .env escrito con la plantilla anterior sigue trayendo
        HF_HOME=/root/.cache/huggingface y sus dos compañeras; la imagen corre
        ahora como el usuario `app` y los volúmenes de caché se montan bajo
        /home/app, así que el contenedor se descargaba los modelos en un
        directorio en el que no puede escribir y moría de permisos sin nada que
        apuntase a la causa. Nombradas aquí, las de un .env viejo no mandan.

        Un servicio que declara su propio `environment` sustituye al heredado
        en vez de sumarse a él, así que hay que comprobarlos todos.
        """
        compose = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
        home = "/home/app/.cache/huggingface"
        mounted = {mount.split(":")[1] for mount in compose["x-common"]["volumes"] if not mount.startswith(".:")}

        for name, service in compose["services"].items():
            env = service.get("environment", {})
            assert env.get("HF_HOME") == home, name
            assert env.get("HF_DATASETS_CACHE", "").startswith(home), name
            assert env.get("TRANSFORMERS_CACHE", "").startswith(home), name
            assert env.get("TORCH_HOME") == "/home/app/.cache/torch", name
            # Y cada raíz de caché es un volumen, no una capa de la imagen.
            assert {env["HF_HOME"], env["TORCH_HOME"]} <= mounted, name

    def test_env_example_documents_the_api_variables_and_keeps_secrets_empty(self):
        text = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
        assert "TRANSFORMERS_CACHE" not in text
        for name in (
            "GENERATION_QUEUE_TIMEOUT_S",
            "MAX_TOTAL_CHARS",
            "TRUST_REMOTE_CODE",
            "MIXED_PRECISION",
            "ATTN_IMPLEMENTATION",
            "WANDB_API_KEY",
        ):
            assert re.search(rf"^{name}=", text, re.MULTILINE), name
        assert re.search(r"^HF_TOKEN=$", text, re.MULTILINE)
        assert re.search(r"^WANDB_API_KEY=$", text, re.MULTILINE)


class TestDocumentation:
    def test_every_make_target_is_documented_in_the_readme(self):
        makefile = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")
        phony = re.search(r"^\.PHONY:\s*(.+)$", makefile, re.MULTILINE)
        assert phony
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        for target in phony.group(1).split():
            assert re.search(rf"make {re.escape(target)}\b", readme), f"make {target} no aparece en README.md"

    @pytest.mark.parametrize("doc", ["README.md", "docs/PROFILES.md"])
    def test_every_profile_is_in_the_profiles_tables(self, doc):
        """Un YAML nuevo en configs/ sin fila en las tablas de perfiles es un perfil sin documentar."""
        text = (REPO_ROOT / doc).read_text(encoding="utf-8")
        for path in sorted((REPO_ROOT / "configs").glob("*.yaml")):
            assert re.search(rf"^\| `{re.escape(path.name)}` \|", text, re.MULTILINE), f"{path.name} no está en {doc}"

    def test_dvc_and_the_old_conftest_are_gone(self):
        assert not (REPO_ROOT / "dvc.yaml").exists()
        assert not (REPO_ROOT / "conftest.py").exists()

    def test_model_card_templates_exist_and_use_placeholders(self):
        for name in ("model_card_template.md", "model_card_merged_template.md"):
            text = (REPO_ROOT / name).read_text(encoding="utf-8")
            assert "{{base_model_id}}" in text
