"""Enseña la configuración **resuelta**: `python -m src.print_config --config ...`.

Un YAML no dice lo que va a pasar: la mitad de los valores son los que el
esquema pone por defecto cuando la clave no está, y `final_adapter_dir` o
`run_name` se derivan de otros. Este comando imprime el resultado de validar y
resolver el fichero, que es lo que de verdad va a leer el entrenamiento, y
falla con el mismo mensaje que fallaría `src.train` -pero en milisegundos y sin
descargar nada-.

No importa torch ni la pila de ML: sirve para revisar una configuración en
cualquier máquina.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

import yaml

from src.config import load_train_config
from src.config_schema import ConfigError


def _section(resolved: dict[str, Any], name: str | None) -> dict[str, Any]:
    if not name:
        return resolved
    if name not in resolved:
        raise KeyError(name)
    value = resolved[name]
    return value if isinstance(value, dict) else {name: value}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Imprime la configuración YAML ya validada y resuelta.")
    parser.add_argument("--config", default="configs/qwen15b_8gb.yaml", help="Ruta YAML de configuración.")
    parser.add_argument("--json", action="store_true", help="Imprime JSON en vez de YAML.")
    parser.add_argument("--section", default=None, help="Imprime sólo una sección (model, dataset, training, ...).")
    args = parser.parse_args(argv)

    try:
        config = load_train_config(args.config)
    except (ConfigError, FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    try:
        data = _section(config.to_dict(), args.section)
    except KeyError:
        available = ", ".join(config.to_dict())
        print(f"No existe la sección {args.section!r}. Secciones: {available}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=False))
    else:
        print(yaml.safe_dump(data, allow_unicode=True, sort_keys=False).rstrip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
