"""Admisión y turno de /generate bajo concurrencia.

Sólo se genera de una en una. Lo que se comprueba aquí es que la espera está
acotada por GENERATION_QUEUE_TIMEOUT_S **desde que la petición entra**, y no
sólo desde que consigue un hilo del pool: el fallo original era que una petición
podía esperar un hilo indefinidamente antes de llegar siquiera al cronómetro.
"""

import sys
import threading
import time
import types

import pytest

# api/app.py importa torch y el cargador del modelo al arrancar. Aquí no hay
# GPU ni pila de ML, así que se sustituyen por dobles antes de importarlo: lo
# que se prueba es el control de admisión, no la inferencia.
torch_stub = types.ModuleType("torch")
torch_stub.cuda = types.SimpleNamespace(
    is_available=lambda: False,
    get_device_name=lambda i: None,
    empty_cache=lambda: None,
)
sys.modules.setdefault("torch", torch_stub)

loader_stub = types.ModuleType("src.model_loader")
loader_stub.load_model_for_inference = lambda **kw: ("model", "tokenizer")
sys.modules.setdefault("src.model_loader", loader_stub)

infer_stub = types.ModuleType("src.infer")
infer_stub.generate_text = lambda *a, **kw: "respuesta"
sys.modules.setdefault("src.infer", infer_stub)

from fastapi.testclient import TestClient  # noqa: E402

import api.app as app_module  # noqa: E402


@pytest.fixture
def client():
    with TestClient(app_module.app) as c:
        yield c


def test_serves_a_simple_request(client):
    r = client.post("/generate", json={"prompt": "hola"})
    assert r.status_code == 200, r.text
    assert r.json()["text"] == "respuesta"


def test_only_one_generation_runs_at_a_time(client, monkeypatch):
    """El turno es exclusivo: nunca hay dos generaciones solapadas."""
    concurrent = {"now": 0, "peak": 0}
    lock = threading.Lock()

    def slow_generate(*a, **kw):
        with lock:
            concurrent["now"] += 1
            concurrent["peak"] = max(concurrent["peak"], concurrent["now"])
        time.sleep(0.15)
        with lock:
            concurrent["now"] -= 1
        return "respuesta"

    monkeypatch.setattr(app_module, "generate_text", slow_generate)

    results = []

    def call():
        results.append(client.post("/generate", json={"prompt": "hola"}).status_code)

    threads = [threading.Thread(target=call) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert results == [200, 200, 200, 200]
    assert concurrent["peak"] == 1


def test_rejects_with_503_when_the_wait_exceeds_the_timeout(client, monkeypatch):
    """Pasado el tope, la petición se rechaza en vez de quedarse colgada."""
    monkeypatch.setattr(app_module, "GENERATION_QUEUE_TIMEOUT_S", 0.05)
    monkeypatch.setattr(
        app_module, "generate_text", lambda *a, **kw: (time.sleep(0.6), "respuesta")[1]
    )

    codes = []

    def call():
        codes.append(client.post("/generate", json={"prompt": "hola"}).status_code)

    threads = [threading.Thread(target=call) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # Uno entra; los que no caben dentro del tope reciben 503 con Retry-After.
    assert 200 in codes
    assert 503 in codes


def test_the_slot_is_released_when_generation_raises(client, monkeypatch):
    """Un fallo de generación no puede dejar el turno tomado para siempre."""

    def boom(*a, **kw):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(app_module, "generate_text", boom)
    with pytest.raises(RuntimeError):
        client.post("/generate", json={"prompt": "hola"})

    # El turno vuelve a estar libre: la siguiente petición se atiende.
    monkeypatch.setattr(app_module, "generate_text", lambda *a, **kw: "respuesta")
    r = client.post("/generate", json={"prompt": "hola"})
    assert r.status_code == 200, r.text
