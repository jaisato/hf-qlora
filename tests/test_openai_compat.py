"""Endpoint compatible con OpenAI: `POST /v1/chat/completions`."""

from __future__ import annotations

import importlib
import json
import threading

import pytest
from fastapi.testclient import TestClient

from tests.fakes import FakeModel, wait_until_loaded

MESSAGES = [{"role": "user", "content": "Hola"}]


def chunks(text: str) -> list[dict]:
    """Los eventos `chat.completion.chunk` de un cuerpo SSE."""
    return [
        json.loads(line[len("data: ") :])
        for line in text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]


class TestRequestSchema:
    def test_max_completion_tokens_wins_over_max_tokens(self):
        from api.schemas import ChatCompletionRequest

        body = ChatCompletionRequest(messages=MESSAGES, max_tokens=10, max_completion_tokens=20)

        assert body.to_generate_request().max_new_tokens == 20

    def test_defaults_to_the_same_budget_as_generate(self):
        from api.schemas import ChatCompletionRequest

        assert ChatCompletionRequest(messages=MESSAGES).to_generate_request().max_new_tokens == 256

    def test_unknown_openai_fields_are_ignored(self):
        from api.schemas import ChatCompletionRequest

        body = ChatCompletionRequest.model_validate(
            {"messages": MESSAGES, "stop": ["\n"], "seed": 7, "presence_penalty": 1.5, "tools": []}
        )

        assert body.to_generate_request().max_new_tokens == 256

    def test_more_than_one_choice_is_rejected(self):
        from pydantic import ValidationError

        from api.schemas import ChatCompletionRequest

        with pytest.raises(ValidationError):
            ChatCompletionRequest(messages=MESSAGES, n=2)

    def test_the_total_size_limit_is_the_same_as_generate(self):
        from pydantic import ValidationError

        from api.schemas import MAX_TOTAL_CHARS, ChatCompletionRequest

        # Cada mensaje cabe por separado; lo que se pasa es la suma, que es lo
        # que se tokeniza y se copia al dispositivo.
        half = "x" * (MAX_TOTAL_CHARS // 2 + 1)
        with pytest.raises(ValidationError, match="caracteres"):
            ChatCompletionRequest(
                messages=[
                    {"role": "user", "content": half},
                    {"role": "assistant", "content": half},
                    {"role": "user", "content": "y"},
                ]
            )

    def test_top_p_zero_needs_greedy_decoding(self):
        from pydantic import ValidationError

        from api.schemas import ChatCompletionRequest

        with pytest.raises(ValidationError, match="top_p"):
            ChatCompletionRequest(messages=MESSAGES, top_p=0.0, temperature=0.7)
        assert ChatCompletionRequest(messages=MESSAGES, top_p=0.0, temperature=0.0).top_p == 0.0


class TestNonStreaming:
    def test_answers_in_the_openai_shape(self, client):
        response = client.post("/v1/chat/completions", json={"model": "mi-modelo", "messages": MESSAGES})

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["object"] == "chat.completion"
        assert body["id"].startswith("chatcmpl-")
        assert body["model"] == "mi-modelo"
        assert body["created"] > 0
        choice = body["choices"][0]
        assert choice["index"] == 0
        assert choice["message"]["role"] == "assistant"
        assert choice["message"]["content"]
        assert choice["finish_reason"] == "stop"
        usage = body["usage"]
        assert usage["prompt_tokens"] > 0
        assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]

    def test_usage_counts_the_tokens_generated_not_the_text_retokenized(self, client):
        """`completion_tokens` sale de `generate`, no de volver a tokenizar.

        Decodificar con `skip_special_tokens=True` y recontar el texto mide
        otra cosa: el EOS ya no está y muchos tokenizadores añaden un BOS al
        codificar. Una respuesta terminada por el modelo podía así llegar a
        `max_new_tokens` al recontarla y cerrarse con `finish_reason:
        "length"`. El doble genera tres tokens cuyo texto son cinco
        caracteres, y el tokenizador falso da un id por carácter.
        """
        body = client.post("/v1/chat/completions", json={"messages": MESSAGES}).json()

        assert body["choices"][0]["message"]["content"] == "7 8 9"
        assert body["usage"]["completion_tokens"] == 3
        assert body["choices"][0]["finish_reason"] == "stop"

    def test_without_model_it_reports_the_one_being_served(self, client, app_module):
        body = client.post("/v1/chat/completions", json={"messages": MESSAGES}).json()

        assert body["model"] == app_module.state["base_model_id"]

    def test_the_whole_conversation_reaches_the_model(self, client, app_module):
        conversation = [
            {"role": "system", "content": "Eres útil"},
            {"role": "user", "content": "Uno"},
            {"role": "assistant", "content": "Dos"},
            {"role": "user", "content": "Tres"},
        ]

        assert client.post("/v1/chat/completions", json={"messages": conversation}).status_code == 200

        rendered = app_module.state["tokenizer"].template_calls[-1]
        assert [m["role"] for m in rendered] == ["system", "user", "assistant", "user"]

    def test_finish_reason_is_length_when_max_tokens_runs_out(self, client):
        """El doble genera 3 tokens; con max_tokens=3 se acaba el presupuesto."""
        body = client.post("/v1/chat/completions", json={"messages": MESSAGES, "max_tokens": 3}).json()

        assert body["choices"][0]["finish_reason"] == "length"

    def test_bad_roles_are_an_openai_error(self, client):
        response = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "assistant", "content": "Hola"}, {"role": "user", "content": "Eh"}]},
        )

        assert response.status_code == 422
        error = response.json()["error"]
        assert error["type"] == "invalid_request_error"
        assert error["code"] == 422
        assert "alternar" in error["message"]

    @pytest.mark.parametrize(
        ("body", "field"),
        [
            ({"messages": MESSAGES, "n": 2}, "n"),
            ({"messages": []}, "messages"),
            ({"messages": MESSAGES, "max_tokens": 0}, "max_tokens"),
            ({"messages": MESSAGES, "temperature": 99}, "temperature"),
        ],
    )
    def test_what_the_schema_rejects_uses_the_openai_envelope_too(self, client, body, field):
        """Un cuerpo que no pasa pydantic no llega al endpoint.

        FastAPI respondía entonces con su `{"detail": [...]}` - justo la forma
        que _openai_error existe para no devolver, y en el caso más frecuente
        de todos: un cliente de OpenAI se queda sin mensaje y enseña un error
        genérico.
        """
        response = client.post("/v1/chat/completions", json=body)

        assert response.status_code == 422
        assert "detail" not in response.json()
        error = response.json()["error"]
        assert error["type"] == "invalid_request_error"
        assert error["code"] == 422
        assert field in error["message"]

    def test_other_routes_keep_the_fastapi_error_shape(self, client):
        """Fuera de /v1 nadie espera el sobre de OpenAI."""
        response = client.post("/generate", json={"prompt": "hola", "max_new_tokens": 0})

        assert response.status_code == 422
        assert "detail" in response.json()

    def test_only_a_system_message_is_an_openai_error(self, client):
        response = client.post("/v1/chat/completions", json={"messages": [{"role": "system", "content": "Hola"}]})

        assert response.status_code == 400
        assert response.json()["error"]["message"]

    def test_503_while_loading_in_the_openai_shape(self, ml_stubs, monkeypatch):
        app_module = importlib.import_module("api.app")
        gate = threading.Event()

        def slow_loader(**kwargs):
            assert gate.wait(timeout=10)
            return ml_stubs.model, ml_stubs.tokenizer

        monkeypatch.setattr(app_module, "load_model_for_inference", slow_loader)

        with TestClient(app_module.app) as client:
            response = client.post("/v1/chat/completions", json={"messages": MESSAGES})
            assert response.status_code == 503
            assert response.json()["error"]["type"] == "server_error"
            assert response.headers["Retry-After"]
            gate.set()
            wait_until_loaded(client)

    def test_a_conversation_that_does_not_fit_is_a_422(self, stub_factory):
        stubs = stub_factory()
        stubs.model = FakeModel(max_position_embeddings=8)
        app_module = importlib.import_module("api.app")

        with TestClient(app_module.app) as client:
            wait_until_loaded(client)
            response = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hola" * 20}], "max_tokens": 64},
            )

        assert response.status_code == 422
        assert "tokens" in response.json()["error"]["message"]

    def test_an_oom_is_a_503_and_frees_the_cache(self, stub_factory, monkeypatch):
        stubs = stub_factory(cuda=True)
        app_module = importlib.import_module("api.app")

        def boom(*args, **kwargs):
            raise stubs.torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")

        monkeypatch.setattr(app_module, "generate_from_prepared", boom)

        with TestClient(app_module.app) as client:
            wait_until_loaded(client)
            response = client.post("/v1/chat/completions", json={"messages": MESSAGES})

            assert response.status_code == 503
            assert "GiB" not in response.json()["error"]["message"]
            assert response.headers["Retry-After"]
            assert stubs.calls["empty_cache"]

            # El turno queda libre.
            assert client.post("/generate", json={"prompt": "hola"}).status_code == 200

    def test_the_generation_slot_is_released(self, client):
        assert client.post("/v1/chat/completions", json={"messages": MESSAGES}).status_code == 200
        assert client.post("/v1/chat/completions", json={"messages": MESSAGES}).status_code == 200


class TestStreaming:
    def test_chunks_follow_the_openai_shape(self, client):
        response = client.post("/v1/chat/completions", json={"messages": MESSAGES, "stream": True})

        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")

        events = chunks(response.text)
        assert all(event["object"] == "chat.completion.chunk" for event in events)
        assert len({event["id"] for event in events}) == 1
        # El primero anuncia el papel, los del medio traen contenido y el último cierra.
        assert events[0]["choices"][0]["delta"] == {"role": "assistant"}
        assert [event["choices"][0]["delta"]["content"] for event in events[1:-1]] == ["7 ", "8 ", "9 "]
        assert events[-1]["choices"][0]["finish_reason"] == "stop"
        assert response.text.rstrip().endswith("data: [DONE]")

    def test_finish_reason_length_when_the_budget_runs_out(self, client):
        response = client.post("/v1/chat/completions", json={"messages": MESSAGES, "stream": True, "max_tokens": 3})

        assert chunks(response.text)[-1]["choices"][0]["finish_reason"] == "length"

    def test_finish_reason_is_stop_when_the_model_closes_on_its_last_token(self, stub_factory):
        """El EOS manda sobre la cuenta.

        Una respuesta que termina con el fin de secuencia justo en el último
        token del presupuesto los ha gastado todos y aun así la cerró el
        modelo. Anunciada como "length" -que es lo que decía la cuenta a
        secas-, un cliente que continúa al ver "length" pedía la continuación
        de una respuesta que ya estaba entera.
        """
        stubs = stub_factory()
        # El último token es el EOS del tokenizador doble (0), y son exactamente
        # los tres que se piden.
        stubs.model = FakeModel(new_tokens=[7, 8, 0])
        app_module = importlib.import_module("api.app")

        with TestClient(app_module.app) as client:
            wait_until_loaded(client)
            streamed = client.post(
                "/v1/chat/completions",
                json={"messages": MESSAGES, "stream": True, "max_tokens": 3},
            )
            whole = client.post("/v1/chat/completions", json={"messages": MESSAGES, "max_tokens": 3})

        assert chunks(streamed.text)[-1]["choices"][0]["finish_reason"] == "stop"
        body = whole.json()
        assert body["choices"][0]["finish_reason"] == "stop"
        assert body["usage"]["completion_tokens"] == 3, "los tres tokens se generaron"

    def test_finish_reason_counts_tokens_and_not_the_streamers_chunks(self, stub_factory):
        """Un trozo del streamer puede llevar varios tokens.

        Contando trozos, una respuesta que había agotado `max_tokens` se
        cerraba con "stop" -que le dice al cliente que el modelo terminó por su
        cuenta- y quien continúa al ver "length" dejaba de continuar.
        """
        stubs = stub_factory()
        stubs.model = FakeModel(new_tokens=[1, 2, 3, 4], chunk_every=2)
        app_module = importlib.import_module("api.app")

        with TestClient(app_module.app) as client:
            wait_until_loaded(client)
            response = client.post(
                "/v1/chat/completions",
                json={"messages": MESSAGES, "stream": True, "max_tokens": 4},
            )

        events = chunks(response.text)
        content = [e["choices"][0]["delta"]["content"] for e in events[1:-1]]
        assert len(content) == 2, "dos trozos para cuatro tokens"
        assert events[-1]["choices"][0]["finish_reason"] == "length"

    def test_a_conversation_that_does_not_fit_is_a_422_before_streaming(self, stub_factory):
        stubs = stub_factory()
        stubs.model = FakeModel(max_position_embeddings=8)
        app_module = importlib.import_module("api.app")

        with TestClient(app_module.app) as client:
            wait_until_loaded(client)
            response = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hola" * 20}], "max_tokens": 64, "stream": True},
            )

        assert response.status_code == 422
        assert response.json()["error"]["code"] == 422

    def test_an_oom_mid_stream_is_an_error_event(self, stub_factory, monkeypatch):
        stubs = stub_factory(cuda=True)
        app_module = importlib.import_module("api.app")

        def boom(*args, **kwargs):
            raise stubs.torch.cuda.OutOfMemoryError("CUDA out of memory")
            yield  # pragma: no cover - lo convierte en generador

        monkeypatch.setattr(app_module, "stream_tokens", boom)

        with TestClient(app_module.app) as client:
            wait_until_loaded(client)
            response = client.post("/v1/chat/completions", json={"messages": MESSAGES, "stream": True})

            assert response.status_code == 200
            assert chunks(response.text)[-1]["error"]["code"] == 503
            assert stubs.calls["empty_cache"]
            assert client.post("/generate", json={"prompt": "hola"}).status_code == 200

    def test_the_slot_is_released_after_streaming(self, client):
        assert client.post("/v1/chat/completions", json={"messages": MESSAGES, "stream": True}).status_code == 200
        assert client.post("/generate", json={"prompt": "hola"}).status_code == 200

    def test_an_unexpected_error_before_streaming_does_not_leak_the_slot(self, client, app_module, monkeypatch):
        def boom(*args, **kwargs):
            raise RuntimeError("algo inesperado")

        monkeypatch.setattr(app_module, "_trim_and_prepare", boom)

        with pytest.raises(RuntimeError, match="algo inesperado"):
            client.post("/v1/chat/completions", json={"messages": MESSAGES, "stream": True})

        monkeypatch.undo()
        # Si el turno se hubiera quedado tomado, ésta agotaría la espera.
        assert client.post("/generate", json={"prompt": "hola"}).status_code == 200

    def test_a_client_gone_before_the_first_byte_does_not_keep_the_slot(self, client, app_module):
        """Lo mismo que en /generate/stream, por el camino de OpenAI: el turno
        se suelta aunque el cuerpo no llegue a iterarse nunca."""
        import asyncio

        from starlette.requests import ClientDisconnect

        from api.schemas import ChatCompletionRequest

        async def scenario() -> bool:
            app_module.generation_slot = asyncio.Semaphore(1)
            body = ChatCompletionRequest(messages=MESSAGES, stream=True)
            response = await app_module.chat_completions(body)
            assert app_module.generation_slot.locked(), "el endpoint toma el turno antes de contestar"

            async def send(message):
                raise OSError("connection reset by peer")

            async def receive():
                return {"type": "http.disconnect"}

            with pytest.raises(ClientDisconnect):
                await response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send)

            return app_module.generation_slot.locked()

        assert asyncio.run(scenario()) is False
