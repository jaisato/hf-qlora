"""Validadores de argparse compartidos por las CLI del kit.

Números que la línea de órdenes acepta y el programa no. Argparse los rechaza
aquí, con su mensaje de uso y código 2, en vez de dejarlos llegar a una
rebanada de Python -donde un negativo significa *desde el final* y no falla- o
a la GPU, que es lo caro.
"""

from __future__ import annotations

import argparse


def not_negative_int(value: str) -> int:
    """Un entero que no puede ser negativo (`--limit`, `--samples`).

    Sin esto `--limit -2` era una rebanada desde el final: `pending[:-2]`
    genera *todo menos las dos últimas*, que no es lo que pide nadie que
    escribe un número negativo.
    """
    number = int(value)

    if number < 0:
        raise argparse.ArgumentTypeError(f"no puede ser negativo: {value}")

    return number


def positive_int(value: str) -> int:
    """Un entero mayor que cero (`--max-new-tokens`, `--max-samples`).

    `--max-new-tokens` se resolvía con `args.max_new_tokens or config...`, y
    `0 or x` es `x`: pedir cero tokens nuevos daba en silencio el presupuesto
    de la configuración y respuestas enteras. Un negativo sí llegaba a
    `generate`, que aborta el lote -después de cargar el modelo- en vez de
    contestar fila a fila. Ninguno de los dos es lo que quería quien lo
    escribió, y los dos se ven aquí.
    """
    number = int(value)

    if number <= 0:
        raise argparse.ArgumentTypeError(f"tiene que ser mayor que cero: {value}")

    return number
