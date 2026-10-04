"""Fixtures compartidas por la suite ligera (sin torch ni pila de ML)."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tests.fakes import MLStubs, wait_until_loaded

# Las variables de entorno de `src.train.main()`: escribe las cuatro primeras
# con `os.environ.setdefault` y lee las tres últimas, que en la máquina de quien
# ejecuta la suite (o en el contenedor, que carga .env) pueden traer valor.
TRAINING_ENV = (
    "WANDB_MODE",
    "WANDB_PROJECT",
    "TOKENIZERS_PARALLELISM",
    "PYTORCH_CUDA_ALLOC_CONF",
    "HF_TOKEN",
    "HF_HUB_REPO_ID",
    "HF_HUB_PRIVATE",
)


@pytest.fixture
def clean_training_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sin esas variables durante el test, y como estaban al acabar.

    `delenv` sola no registra nada si la variable no existía, y lo que `main()`
    escribe después se quedaría para el resto de la suite; `setenv` antes
    guarda el estado original, que `monkeypatch` restaura al terminar.
    """
    for name in TRAINING_ENV:
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


@pytest.fixture
def stub_factory(monkeypatch: pytest.MonkeyPatch) -> Callable[..., MLStubs]:
    """Instala dobles de la pila de ML con las opciones dadas (`cuda=`, `bf16=`)."""

    def make(**options: Any) -> MLStubs:
        return MLStubs(**options).install(monkeypatch)

    return make


@pytest.fixture
def ml_stubs(stub_factory: Callable[..., MLStubs]) -> MLStubs:
    """Dobles sin GPU: el entorno que ve CI."""
    return stub_factory()


@pytest.fixture
def app_module(ml_stubs: MLStubs) -> Any:
    """`api.app` importado de nuevo contra los dobles de este test."""
    return importlib.import_module("api.app")


@pytest.fixture
def client(app_module: Any) -> Iterator[TestClient]:
    """Cliente con el lifespan arrancado y el modelo (de mentira) ya cargado."""
    with TestClient(app_module.app) as test_client:
        wait_until_loaded(test_client)
        yield test_client
