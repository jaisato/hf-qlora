"""Model cards generadas a partir de las plantillas del repositorio.

`model_card_template.md` (adaptador) y `model_card_merged_template.md` (modelo
fusionado) viven en la raíz para que se puedan editar sin tocar código. Los
marcadores tienen la forma `{{nombre}}`; un marcador sin valor es un error,
porque publicar una card con huecos es peor que no publicarla.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
ADAPTER_TEMPLATE_PATH = REPO_ROOT / "model_card_template.md"
MERGED_TEMPLATE_PATH = REPO_ROOT / "model_card_merged_template.md"

_PLACEHOLDER = re.compile(r"\{\{\s*([A-Za-z0-9_]+)\s*\}\}")


def render_model_card(template: str, values: Mapping[str, Any]) -> str:
    """Sustituye los marcadores `{{nombre}}` de `template` por `values`."""

    def replace(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in values:
            raise KeyError(f"La plantilla de model card usa {{{{{key}}}}} y no hay valor para él.")
        return str(values[key])

    return _PLACEHOLDER.sub(replace, template)


def _describe_target_modules(value: Any) -> str:
    if value is None:
        return "por defecto del modelo"
    if isinstance(value, str):
        return value
    return ", ".join(str(v) for v in value) or "por defecto del modelo"


def adapter_card_values(cfg: dict[str, Any], metrics: Mapping[str, Any] | None = None) -> dict[str, Any]:
    model_cfg = cfg["model"]
    lora_cfg = cfg.get("lora", {})
    train_cfg = cfg.get("training", {})
    ds_cfg = cfg.get("dataset", {})
    return {
        "base_model_id": model_cfg["base_model_id"],
        "use_4bit": model_cfg.get("use_4bit", True),
        "lora_r": lora_cfg.get("r"),
        "lora_alpha": lora_cfg.get("alpha"),
        "lora_dropout": lora_cfg.get("dropout"),
        "target_modules": _describe_target_modules(lora_cfg.get("target_modules")),
        "max_length": train_cfg.get("max_length"),
        "optim": train_cfg.get("optim"),
        "learning_rate": train_cfg.get("learning_rate"),
        "num_train_epochs": train_cfg.get("num_train_epochs"),
        "dataset": ds_cfg.get("hf_dataset") or ds_cfg.get("train_file") or "no especificado",
        "metrics_json": json.dumps(dict(metrics or {}), ensure_ascii=False, indent=2),
    }


def write_adapter_card(
    final_dir: str | Path,
    cfg: dict[str, Any],
    metrics: Mapping[str, Any] | None = None,
    template_path: str | Path | None = None,
) -> Path:
    """Escribe `README.md` en la carpeta del adaptador y devuelve su ruta."""
    template_file = Path(template_path) if template_path else ADAPTER_TEMPLATE_PATH
    content = render_model_card(template_file.read_text(encoding="utf-8"), adapter_card_values(cfg, metrics))
    destination = Path(final_dir) / "README.md"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(content, encoding="utf-8")
    return destination


def check_adapter_card_renders(cfg: dict[str, Any], template_path: str | Path | None = None) -> None:
    """Comprueba que la plantilla de la card existe, se lee y se puede rellenar.

    Sin escribir nada: es la misma llamada que hace `write_adapter_card()`, con
    los valores de verdad, sólo que se tira el resultado. Se hace al arrancar
    porque la de verdad ocurre *después* de entrenar, evaluar y guardar el
    adaptador: una `hub.model_card_template` que no existe, que no se puede
    leer o que usa un marcador sin valor no se descubría hasta ahí, y la
    excepción se llevaba por delante la publicación automática al Hub tras
    horas de trabajo.

    El juego de marcadores es el mismo con métricas y sin ellas -`metrics_json`
    está siempre-, así que lo que pase aquí es lo que pasará luego.

    Raises:
        OSError: la plantilla no existe o no se puede leer.
        KeyError: usa un marcador para el que no hay valor.
    """
    template_file = Path(template_path) if template_path else ADAPTER_TEMPLATE_PATH
    render_model_card(template_file.read_text(encoding="utf-8"), adapter_card_values(cfg))


def write_merged_card(
    output_dir: str | Path,
    *,
    base_model_id: str,
    adapter: str,
    dtype: str,
    template_path: str | Path | None = None,
) -> Path:
    """Escribe la card del modelo fusionado (base + adaptador) y devuelve su ruta."""
    template_file = Path(template_path) if template_path else MERGED_TEMPLATE_PATH
    values = {"base_model_id": base_model_id, "adapter": adapter, "dtype": dtype}
    content = render_model_card(template_file.read_text(encoding="utf-8"), values)
    destination = Path(output_dir) / "README.md"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(content, encoding="utf-8")
    return destination
