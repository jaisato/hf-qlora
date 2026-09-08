"""Detección de errores de falta de memoria, compartida por el entrenamiento y la API.

Qué excepción sale de torch cuando la GPU se queda sin memoria depende de la
versión: `torch.cuda.OutOfMemoryError` existe desde la 1.13 y `torch.OutOfMemoryError`
(su alias público) desde la 2.5. Se resuelven por nombre para no atarse a una.
"""

from __future__ import annotations

import torch


def oom_exception_types() -> tuple[type[BaseException], ...]:
    """Excepciones que significan "sin memoria" en el entorno actual.

    Incluye `MemoryError` (RAM del proceso): cargar un historial enorme o un
    modelo en CPU falla ahí, no en CUDA.
    """
    found: list[type[BaseException]] = []
    candidates = (
        getattr(torch, "OutOfMemoryError", None),
        getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None),
        MemoryError,
    )
    for candidate in candidates:
        if isinstance(candidate, type) and issubclass(candidate, BaseException) and candidate not in found:
            found.append(candidate)
    return tuple(found)


def is_out_of_memory(exc: BaseException) -> bool:
    """Si la excepción es una falta de memoria, por tipo o -en torch antiguo- por mensaje."""
    if isinstance(exc, oom_exception_types()):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def free_cuda_cache() -> None:
    """Devuelve al driver la memoria reservada que ya no usa ningún tensor.

    Tras un OOM el asignador de torch se queda con bloques fragmentados
    reservados; sin esto la petición siguiente, aunque sea más pequeña, puede
    volver a fallar.
    """
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
