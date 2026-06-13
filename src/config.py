from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

import yaml


def load_config(path: str | os.PathLike[str]) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"No existe el archivo de configuración: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError("La configuración YAML debe ser un objeto/diccionario.")
    return data


def get_nested(data: Mapping[str, Any], path: str, default: Any = None) -> Any:
    current: Any = data
    for part in path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return default
        current = current[part]
    return current


def getenv_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def as_report_to(value: Any) -> str | list[str]:
    if value is None:
        return "none"
    if isinstance(value, list):
        return value
    text = str(value).strip().lower()
    if text in {"", "none", "false", "no", "off"}:
        return "none"
    return [v.strip() for v in str(value).split(",") if v.strip()]
