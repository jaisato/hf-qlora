"""Comportamiento HTTP de la API con la pila de ML sustituida por dobles.

Cubre lo que no es control de admisión (eso está en test_generation_queue.py):
el arranque con carga en segundo plano, la validación de la conversación, el
recorte del historial y la traducción de los fallos a códigos HTTP.
"""

from __future__ import annotations

import importlib
import threading

import pytest
from fastapi.testclient import TestClient

from tests.fakes import FakeModel, wait_for_health, wait_until_loaded


def _recording_generate(store: list) -> object:
    def generate(model, tokenizer, **kwargs):
        store.append(kwargs)
        return "respuesta"

    return generate


class TestStartup:
    def test_health_is_503_while_loading_and_200_afterwards(self, ml_stubs, monkeypatch):
        """El servidor acepta conexiones antes de tener el modelo.

        Antes el modelo se cargaba dentro del lifespan, antes de abrir el
        puerto, así que el "503 cargando" no podía ocurrir nunca: la sonda veía
        la conexión rechazada. Ahora la carga va en segundo plano.
        """
        app_module = importlib.import_module("api.app")
        gate = threading.Event()

        def slow_loader(**kwargs):
            assert gate.wait(timeout=10)
            return ml_stubs.model, ml_stubs.tokenizer

        monkeypatch.setattr(app_module, "load_model_for_inference", slow_loader)

        with TestClient(app_module.app) as client:
            health = client.get("/health")
            assert health.status_code == 503
            assert health.json()["loading"] is True
            assert health.json()["loaded"] is False
            assert health.headers["Retry-After"]

            busy = client.post("/generate", json={"prompt": "hola"})
            assert busy.status_code == 503
            assert busy.headers["Retry-After"]
            assert "cargando" in busy.json()["detail"]

            gate.set()
            wait_until_loaded(client)

            ready = client.get("/health")
            assert ready.status_code == 200
            assert ready.json()["ok"] is True
            assert ready.json()["loading"] is False
            assert "Retry-After" not in ready.headers

    def test_a_failed_load_is_reported_not_hidden(self, ml_stubs, monkeypatch):
        app_module = importlib.import_module("api.app")

        def broken_loader(**kwargs):
            raise RuntimeError("no hay pesos")

        monkeypatch.setattr(app_module, "load_model_for_inference", broken_loader)

        with TestClient(app_module.app) as client:
            body = wait_for_health(client, lambda b: not b["loading"])
            assert body["loaded"] is False
            assert "RuntimeError: no hay pesos" in body["error"]
            assert client.get("/health").status_code == 503

            r = client.post("/generate", json={"prompt": "hola"})
            assert r.status_code == 503
            assert "/health" in r.json()["detail"]

    def test_the_loader_receives_the_settings_from_the_environment(self, ml_stubs, monkeypatch):
        monkeypatch.setenv("BASE_MODEL_ID", "org/modelo")
        monkeypatch.setenv("ADAPTER_DIR_OR_REPO", "none")
        monkeypatch.setenv("API_USE_4BIT", "false")
        monkeypatch.setenv("TRUST_REMOTE_CODE", "true")
        monkeypatch.setenv("MIXED_PRECISION", "fp16")
        monkeypatch.setenv("ATTN_IMPLEMENTATION", "eager")
        app_module = importlib.import_module("api.app")
        seen = {}

        def loader(**kwargs):
            seen.update(kwargs)
            return ml_stubs.model, ml_stubs.tokenizer

        monkeypatch.setattr(app_module, "load_model_for_inference", loader)

        with TestClient(app_module.app) as client:
            body = wait_until_loaded(client)

        assert seen == {
            "base_model_id": "org/modelo",
            "adapter_dir_or_repo": "none",
            "use_4bit": False,
            "trust_remote_code": True,
            "mixed_precision": "fp16",
            "attn_implementation": "eager",
        }
        assert body["base_model_id"] == "org/modelo"
        assert body["adapter"] == "none"

    def test_health_reports_the_gpu_when_there_is_one(self, stub_factory):
        stub_factory(cuda=True)
        app_module = importlib.import_module("api.app")
        with TestClient(app_module.app) as client:
            body = wait_until_loaded(client)
        assert body["cuda"] is True
        assert body["gpu"] == "Fake GPU"

    def test_shutdown_clears_the_state(self, app_module):
        with TestClient(app_module.app) as client:
            wait_until_loaded(client)
            assert app_module.state["model"] is not None
        assert app_module.state == {}

    @pytest.mark.parametrize(
        ("value", "expected"),
        [("1", True), ("true", True), ("YES", True), (" on ", True), ("0", False), ("false", False), ("no", False)],
    )
    def test_env_bool_parses_the_usual_spellings(self, app_module, monkeypatch, value, expected):
        monkeypatch.setenv("SOME_FLAG", value)
        assert app_module._env_bool("SOME_FLAG", default=not expected) is expected

    def test_env_bool_falls_back_to_the_default_when_unset_or_empty(self, app_module, monkeypatch):
        monkeypatch.delenv("SOME_FLAG", raising=False)
        assert app_module._env_bool("SOME_FLAG", default=True) is True
        monkeypatch.setenv("SOME_FLAG", "")
        assert app_module._env_bool("SOME_FLAG", default=False) is False


class TestConversationValidation:
    @pytest.fixture
    def seen(self, app_module, monkeypatch):
        store: list = []
        monkeypatch.setattr(app_module, "generate_text", _recording_generate(store))
        return store

    def test_requires_a_user_message(self, client, seen):
        assert client.post("/generate", json={}).status_code == 400
        r = client.post("/generate", json={"messages": [{"role": "system", "content": "sólo sistema"}]})
        assert r.status_code == 400
        assert seen == []

    @pytest.mark.parametrize(
        "messages",
        [
            # Empieza por el asistente: una respuesta sin su pregunta.
            [{"role": "assistant", "content": "hola"}, {"role": "user", "content": "¿qué?"}],
            # Dos turnos de usuario seguidos.
            [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}],
            # Termina en el asistente: no hay turno al que responder.
            [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}],
        ],
        ids=["assistant-first", "user-user", "ends-with-assistant"],
    )
    def test_non_alternating_roles_are_a_422_not_a_500(self, client, seen, messages):
        """Las plantillas estrictas (Llama 2, Mistral) lanzan con estos; antes eso era un 500."""
        r = client.post("/generate", json={"messages": messages})
        assert r.status_code == 422, r.text
        assert "user" in r.json()["detail"]
        assert seen == []

    def test_a_system_message_in_the_middle_is_refused_for_what_it_is(self, client, seen):
        """La conversación se valida tal y como llega, antes de apartar el system.

        Apartándolo primero, un system en medio desaparecía antes de que nadie
        lo mirase: la petición se aceptaba -o se rechazaba por otra cosa, los
        dos `user` que quedaban seguidos- y se reinterpretaba en silencio como
        una conversación que el cliente no había enviado.
        """
        r = client.post(
            "/generate",
            json={
                "messages": [
                    {"role": "user", "content": "a"},
                    {"role": "system", "content": "s"},
                    {"role": "user", "content": "b"},
                ]
            },
        )

        assert r.status_code == 422, r.text
        assert "system" in r.json()["detail"]
        assert "2" in r.json()["detail"], "y dice cuál de los mensajes es"
        assert seen == []

    def test_a_leading_system_message_is_still_the_system_prompt(self, client, seen):
        r = client.post(
            "/generate",
            json={
                "messages": [
                    {"role": "system", "content": "Sé breve"},
                    {"role": "user", "content": "hola"},
                ]
            },
        )

        assert r.status_code == 200, r.text
        assert seen and seen[-1]["system_prompt"] == "Sé breve"

    def test_a_prompt_after_a_history_ending_in_user_is_also_two_user_turns(self, client, seen):
        r = client.post(
            "/generate",
            json={"messages": [{"role": "user", "content": "primera"}], "prompt": "segunda"},
        )
        assert r.status_code == 422
        assert seen == []

    def test_the_whole_conversation_reaches_the_model_with_the_prompt_last(self, client, seen):
        r = client.post(
            "/generate",
            json={
                "messages": [
                    {"role": "user", "content": "¿Capital de Francia?"},
                    {"role": "assistant", "content": "París."},
                ],
                "prompt": "¿Y su población?",
            },
        )
        assert r.status_code == 200, r.text
        assert [m["content"] for m in seen[0]["history"]] == ["¿Capital de Francia?", "París.", "¿Y su población?"]
        assert r.json()["trimmed_messages"] == 0

    def test_two_system_messages_are_refused_rather_than_one_of_them_dropped(self, client, seen):
        """El contrato es "como mucho un system, y al principio".

        Quedarse con el último y tirar el primero en silencio contestaba a una
        conversación que el cliente no había enviado -y que se le parecía lo
        bastante como para que nadie se diera cuenta-.
        """
        r = client.post(
            "/generate",
            json={
                "messages": [
                    {"role": "system", "content": "primero"},
                    {"role": "system", "content": "segundo"},
                    {"role": "user", "content": "hola"},
                ]
            },
        )

        assert r.status_code == 422, r.text
        assert "system" in r.json()["detail"]
        assert seen == []

    def test_the_system_message_does_not_stay_in_the_history(self, client, seen):
        r = client.post(
            "/generate",
            json={
                "messages": [
                    {"role": "system", "content": "Sé breve"},
                    {"role": "user", "content": "hola"},
                ]
            },
        )

        assert r.status_code == 200, r.text
        assert all(m["role"] != "system" for m in seen[0]["history"])

    def test_sampling_parameters_are_forwarded(self, client, seen):
        r = client.post(
            "/generate",
            json={"prompt": "hola", "max_new_tokens": 12, "temperature": 0.0, "top_p": 0.0, "repetition_penalty": 1.2},
        )
        assert r.status_code == 200, r.text
        assert seen[0]["max_new_tokens"] == 12
        assert seen[0]["temperature"] == 0.0
        assert seen[0]["top_p"] == 0.0
        assert seen[0]["repetition_penalty"] == 1.2

    def test_the_response_echoes_the_configured_model(self, client, seen):
        r = client.post("/generate", json={"prompt": "hola"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["text"] == "respuesta"
        assert body["base_model_id"]
        assert body["adapter"]


class TestHistoryTrimming:
    def test_long_histories_are_trimmed_like_the_cli(self, ml_stubs, monkeypatch):
        """Los turnos más antiguos se descartan hasta que la conversación cabe.

        FakeTokenizer cuenta un token por carácter. Con una ventana de 60 y 10
        tokens reservados para la respuesta, un historial de 40+40+10 pierde el
        primer turno; la respuesta huérfana que queda delante también se va.
        """
        ml_stubs.model = FakeModel(max_position_embeddings=60)
        app_module = importlib.import_module("api.app")
        seen: list = []
        monkeypatch.setattr(app_module, "generate_text", _recording_generate(seen))

        with TestClient(app_module.app) as client:
            wait_until_loaded(client)
            r = client.post(
                "/generate",
                json={
                    "messages": [
                        {"role": "user", "content": "a" * 40},
                        {"role": "assistant", "content": "b" * 40},
                        {"role": "user", "content": "c" * 10},
                    ],
                    "max_new_tokens": 10,
                },
            )

        assert r.status_code == 200, r.text
        assert r.json()["trimmed_messages"] == 2
        assert [m["content"] for m in seen[0]["history"]] == ["c" * 10]

    def test_a_conversation_that_fits_is_sent_untouched(self, ml_stubs, monkeypatch):
        ml_stubs.model = FakeModel(max_position_embeddings=1000)
        app_module = importlib.import_module("api.app")
        seen: list = []
        monkeypatch.setattr(app_module, "generate_text", _recording_generate(seen))
        history = [
            {"role": "user", "content": "a" * 40},
            {"role": "assistant", "content": "b" * 40},
            {"role": "user", "content": "c" * 10},
        ]

        with TestClient(app_module.app) as client:
            wait_until_loaded(client)
            r = client.post("/generate", json={"messages": history, "max_new_tokens": 10})

        assert r.status_code == 200, r.text
        assert r.json()["trimmed_messages"] == 0
        assert seen[0]["history"] == history


class TestGenerationFailures:
    def test_cuda_oom_becomes_a_503_and_frees_the_cache(self, stub_factory, monkeypatch):
        stubs = stub_factory(cuda=True)
        app_module = importlib.import_module("api.app")

        def boom(*a, **kw):
            raise stubs.torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")

        monkeypatch.setattr(app_module, "generate_text", boom)

        with TestClient(app_module.app) as client:
            wait_until_loaded(client)
            r = client.post("/generate", json={"prompt": "hola"})
            assert r.status_code == 503, r.text
            assert r.headers["Retry-After"]
            # Mensaje propio, no el de torch.
            assert "GiB" not in r.json()["detail"]
            assert stubs.calls["empty_cache"]

            # El turno queda libre: la siguiente petición se atiende.
            monkeypatch.setattr(app_module, "generate_text", lambda *a, **kw: "ok")
            assert client.post("/generate", json={"prompt": "hola"}).status_code == 200

    def test_a_generation_still_holding_the_model_is_a_503(self, client, app_module, monkeypatch):
        """El turno se suelta en un `finally`; el modelo lo suelta el hilo.

        Cuando el `join` con plazo se cumple sin que la generación anterior
        haya terminado, la siguiente encuentra el modelo tomado. Es una
        ocupación transitoria del servidor, así que 503 con Retry-After, y
        nunca una segunda generación en paralelo sobre el mismo modelo.
        """
        from src.infer import GenerationBusy

        def busy(*a, **kw):
            raise GenerationBusy("Otra generación sigue ocupando el modelo tras 60s")

        monkeypatch.setattr(app_module, "generate_text", busy)
        r = client.post("/generate", json={"prompt": "hola"})

        assert r.status_code == 503, r.text
        assert r.headers["Retry-After"]
        assert "ocupado" in r.json()["detail"]

        # Y el turno queda libre, como en cualquier otro fallo.
        monkeypatch.setattr(app_module, "generate_text", lambda *a, **kw: "ok")
        assert client.post("/generate", json={"prompt": "hola"}).status_code == 200

    def test_host_memory_errors_are_a_503_too(self, client, app_module, monkeypatch):
        def boom(*a, **kw):
            raise MemoryError()

        monkeypatch.setattr(app_module, "generate_text", boom)
        r = client.post("/generate", json={"prompt": "hola"})
        assert r.status_code == 503
        assert r.headers["Retry-After"]

    def test_a_conversation_over_the_token_budget_is_a_422_with_the_numbers(self, client, app_module, monkeypatch):
        from src.chat import ContextBudgetExceeded

        def too_big(*a, **kw):
            raise ContextBudgetExceeded(prompt_tokens=5000, max_new_tokens=256, limit=4096)

        monkeypatch.setattr(app_module, "generate_text", too_big)
        r = client.post("/generate", json={"prompt": "hola"})
        assert r.status_code == 422
        assert "5000" in r.json()["detail"] and "4096" in r.json()["detail"]
