from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

from src.config_schema import TrainConfig, validate_config


def read_config_file(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Lee el YAML tal cual, sin validar. Uso interno de la carga."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"No existe el archivo de configuración: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError("La configuración YAML debe ser un objeto/diccionario.")
    return data


def load_train_config(path: str | os.PathLike[str]) -> TrainConfig:
    """Carga y **valida** el YAML contra el esquema (`src/config_schema.py`).

    Raises:
        FileNotFoundError: si el fichero no existe.
        ConfigError: si alguna clave sobra, falta o está fuera de rango; el
            mensaje nombra la sección y la clave.
    """
    return validate_config(read_config_file(path), source=str(path))


def load_config(path: str | os.PathLike[str]) -> dict[str, Any]:
    """La configuración validada y **resuelta**, como diccionario plano.

    Sigue siendo la puerta de entrada de todos los scripts, y sigue devolviendo
    un `dict` para no reescribir cada `cfg["training"]["max_length"]` del
    proyecto. Lo que cambia es que ahora el diccionario ha pasado por el
    esquema: los valores tienen el tipo declarado, los que faltaban traen su
    valor por defecto (así `--print-config` enseña lo que de verdad se va a
    usar) y una clave desconocida es un error inmediato en vez de un valor por
    defecto silencioso.
    """
    return load_train_config(path).to_dict()


def getenv_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def as_report_to(value: Any) -> str | list[str]:
    """Normaliza `training.report_to` al formato que acepta `TrainingArguments`.

    Devuelve `"none"` o una lista de integraciones. Acepta una cadena
    (`"wandb"`, `"wandb,tensorboard"`), una lista o nada.
    """
    if value is None:
        return "none"
    if isinstance(value, list):
        items = [str(v).strip() for v in value if str(v).strip()]
        return items or "none"
    text = str(value).strip().lower()
    if text in {"", "none", "false", "no", "off"}:
        return "none"
    return [v.strip() for v in str(value).split(",") if v.strip()]


def wants_wandb(report_to: str | list[str]) -> bool:
    """Si la configuración de `report_to` incluye Weights & Biases.

    Antes se comparaba `str(report_to).lower() == "wandb"`, que con la forma de
    lista (`["wandb", "tensorboard"]`) daba False y dejaba W&B sin el modo
    offline por defecto: el primer entrenamiento intentaba subir métricas a la
    nube y se quedaba pidiendo credenciales.
    """
    if isinstance(report_to, str):
        return report_to.lower() in {"wandb", "all"}
    lowered = {item.lower() for item in report_to}
    return bool(lowered & {"wandb", "all"})
