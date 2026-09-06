from __future__ import annotations

import argparse
import os
from pathlib import Path

from rich.console import Console

from src.config import getenv_bool, load_config
from src.hub import ADAPTER_UPLOAD_IGNORE_PATTERNS, publish_folder

console = Console()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Sube el adaptador entrenado a Hugging Face Hub.")
    parser.add_argument("--config", default="configs/qwen15b_8gb.yaml")
    parser.add_argument("--folder", default=None, help="Carpeta a subir. Por defecto training.final_adapter_dir.")
    parser.add_argument("--repo-id", default=None, help="Repo HF, por ejemplo usuario/modelo.")
    parser.add_argument("--private", default=None, choices=["true", "false"])
    parser.add_argument("--commit-message", default=None, help="Por defecto hub.commit_message del YAML.")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    hub_cfg = cfg.get("hub", {})
    train_cfg = cfg.get("training", {})

    token = os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError("Falta HF_TOKEN. Añádelo a .env o exporta HF_TOKEN.")

    folder = Path(args.folder or train_cfg.get("final_adapter_dir", "outputs/final_adapter"))
    if not folder.is_dir():
        raise FileNotFoundError(f"No existe la carpeta a subir: {folder}")

    repo_id = args.repo_id or os.getenv(hub_cfg.get("repo_id_env", "HF_HUB_REPO_ID"))
    if not repo_id:
        raise RuntimeError("Falta repo id. Configura HF_HUB_REPO_ID o usa --repo-id usuario/modelo.")

    if args.private is None:
        private = getenv_bool(hub_cfg.get("private_env", "HF_HUB_PRIVATE"), default=True)
    else:
        private = args.private == "true"

    console.print(f"Creando/verificando repo: {repo_id} private={private}")
    console.print(f"Subiendo carpeta: {folder} (se excluyen: {', '.join(ADAPTER_UPLOAD_IGNORE_PATTERNS)})")
    result = publish_folder(
        folder,
        repo_id,
        token=token,
        private=private,
        # `or`, no `get(..., default)`: el esquema resuelve la configuración y
        # deja `commit_message: None` cuando el YAML no lo trae, así que la
        # clave existe y el valor por defecto de `get` nunca se usaría.
        commit_message=args.commit_message or hub_cfg.get("commit_message") or "Upload QLoRA adapter",
    )
    console.print(f"[bold green]Subido:[/bold green] {result}")


if __name__ == "__main__":
    main()
