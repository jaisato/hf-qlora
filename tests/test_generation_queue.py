"""Admisión y turno de /generate bajo concurrencia.

Sólo se genera de una en una. Lo que se comprueba aquí es que la espera está
acotada por GENERATION_QUEUE_TIMEOUT_S **desde que la petición entra**, y no
sólo desde que consigue un hilo del pool: el fallo original era que una petición
podía esperar un hilo indefinidamente antes de llegar siquiera al cronómetro.

La pila de ML se sustituye por dobles (fixtures `ml_stubs`/`app_module`/`client`
de conftest.py, instalados con monkeypatch y retirados al acabar cada test): lo
que se prueba es el control de admisión, no la inferencia.
"""

import threading
import time

import pytest


@pytest.fixture
def quick_generate(app_module, monkeypatch):
    """La inferencia no importa aquí: se sustituye por una respuesta fija."""
    monkeypatch.setattr(app_module, "generate_text", lambda *a, **kw: "respuesta")


def test_serves_a_simple_request(client, quick_generate):
    r = client.post("/generate", json={"prompt": "hola"})
    assert r.status_code == 200, r.text
    assert r.json()["text"] == "respuesta"


def test_only_one_generation_runs_at_a_time(client, app_module, monkeypatch):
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


def test_rejects_with_503_when_the_wait_exceeds_the_timeout(client, app_module, monkeypatch):
    """Pasado el tope, la petición se rechaza en vez de quedarse colgada."""
    monkeypatch.setattr(app_module, "GENERATION_QUEUE_TIMEOUT_S", 0.05)
    monkeypatch.setattr(app_module, "generate_text", lambda *a, **kw: (time.sleep(0.6), "respuesta")[1])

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


def test_a_zero_timeout_serves_an_idle_server_and_refuses_a_busy_one(client, app_module, monkeypatch):
    """0 es "sin cola", no "rechaza siempre".

    `wait_for(acquire(), timeout=0)` cancela la corrutina antes de que llegue a
    correr aunque el turno esté libre, así que con el valor que la propia
    validación documenta como válido todas las peticiones respondían 503 con
    el modelo ocioso.
    """
    monkeypatch.setattr(app_module, "GENERATION_QUEUE_TIMEOUT_S", 0.0)
    monkeypatch.setattr(app_module, "generate_text", lambda *a, **kw: "respuesta")

    # Servidor ocioso: se atiende, y varias veces seguidas.
    assert client.post("/generate", json={"prompt": "hola"}).status_code == 200
    assert client.post("/generate", json={"prompt": "hola"}).status_code == 200

    # Ocupado: se rechaza al instante, sin esperar.
    monkeypatch.setattr(app_module, "generate_text", lambda *a, **kw: (time.sleep(0.4), "respuesta")[1])
    codes = []

    def call():
        codes.append(client.post("/generate", json={"prompt": "hola"}).status_code)

    threads = [threading.Thread(target=call) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert 200 in codes
    assert 503 in codes


def test_the_slot_is_released_when_generation_raises(client, app_module, monkeypatch):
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
