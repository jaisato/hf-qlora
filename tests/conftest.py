"""Fixtures compartidas por la suite ligera (sin torch ni pila de ML)."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tests.fakes import MLStubs, wait_until_loaded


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
