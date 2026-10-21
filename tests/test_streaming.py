"""Generación en streaming: `src.infer.stream_tokens` y `POST /generate/stream`."""

from __future__ import annotations

import importlib
import json
import threading

import pytest
from fastapi.testclient import TestClient

from tests.fakes import FakeModel, FakeTokenizer, wait_until_loaded


def sse_events(text: str) -> list[str]:
    """Los `data:` de un cuerpo SSE, en orden."""
    return [line[len("data: ") :] for line in text.splitlines() if line.startswith("data: ")]


def deltas(text: str) -> list[str]:
    return [json.loads(event)["delta"] for event in sse_events(text) if event != "[DONE]" and "delta" in event]


@pytest.fixture
def infer(ml_stubs):
    return importlib.import_module("src.infer")


class TestStreamTokens:
    def test_yields_the_text_as_it_is_generated(self, infer):
        model, tokenizer = FakeModel(new_tokens=[1, 2, 3]), FakeTokenizer()
        prepared = infer.prepare_prompt(model, tokenizer, prompt="hola", max_new_tokens=8)

        assert list(infer.stream_tokens(model, tokenizer, prepared)) == ["1 ", "2 ", "3 "]

    def test_passes_the_same_sampling_arguments_as_generate_text(self, infer):
        model, tokenizer = FakeModel(), FakeTokenizer()
        prepared = infer.prepare_prompt(model, tokenizer, prompt="hola", max_new_tokens=8)

        list(infer.stream_tokens(model, tokenizer, prepared, max_new_tokens=8, temperature=0.0))

        call = model.generate_calls[0]
        assert call["max_new_tokens"] == 8
        assert call["do_sample"] is False
        assert call["temperature"] is None and call["top_p"] is None
        assert call["streamer"] is not None

    def test_an_already_set_stop_event_produces_nothing(self, infer):
        model, tokenizer = FakeModel(), FakeTokenizer()
        prepared = infer.prepare_prompt(model, tokenizer, prompt="hola", max_new_tokens=8)
        stop = threading.Event()
        stop.set()

        assert list(infer.stream_tokens(model, tokenizer, prepared, stop=stop)) == []

    def test_it_counts_tokens_and_not_the_streamers_chunks(self, infer):
        """Los trozos del streamer no son tokens.

        Decodifica y entrega texto cuando tiene un fragmento imprimible, así
        que varios tokens pueden salir en un trozo y algunos no dan texto
        ninguno. `usage` viene de un criterio de parada, al que transformers
        llama una vez por token generado.
        """
        # Dos tokens por trozo: el doble junta lo que el streamer entrega.
        model = FakeModel(new_tokens=[1, 2, 3, 4], chunk_every=2)
        tokenizer = FakeTokenizer()
        prepared = infer.prepare_prompt(model, tokenizer, prompt="hola", max_new_tokens=8)
        usage = infer.StreamUsage()

        chunks = list(infer.stream_tokens(model, tokenizer, prepared, usage=usage))

        assert len(chunks) == 2, "el streamer entregó menos trozos que tokens"
        assert usage.completion_tokens == 4

    def test_abandoning_the_iterator_stops_the_generation(self, infer):
        """Es lo que ocurre cuando el cliente cierra la conexión a mitad."""
        model, tokenizer = FakeModel(new_tokens=list(range(50))), FakeTokenizer()
        prepared = infer.prepare_prompt(model, tokenizer, prompt="hola", max_new_tokens=64)
        stop = threading.Event()

        stream = infer.stream_tokens(model, tokenizer, prepared, stop=stop)
        assert next(stream) == "0 "
        stream.close()

        assert stop.is_set()

    def test_an_error_in_the_generation_thread_reaches_the_caller(self, infer, ml_stubs):
        model, tokenizer = FakeModel(), FakeTokenizer()
        prepared = infer.prepare_prompt(model, tokenizer, prompt="hola", max_new_tokens=8)

        def boom(**kwargs):
            raise ml_stubs.torch.cuda.OutOfMemoryError("CUDA out of memory")

        model.generate = boom

        with pytest.raises(ml_stubs.torch.cuda.OutOfMemoryError):
            list(infer.stream_tokens(model, tokenizer, prepared))

    def test_a_generation_still_running_holds_the_model_for_the_next_one(self, infer, monkeypatch):
        """El turno de la API se suelta en un `finally`; el modelo no.

        `stream_tokens` volvía de ese `finally` en cuanto el `join` con plazo
        se cumplía, aunque el hilo siguiera dentro de `model.generate`, y la
        petición siguiente tomaba el turno y entraba al mismo modelo en
        paralelo. El candado lo toma el propio hilo que genera, así que la
        siguiente espera a que salga de verdad.
        """
        monkeypatch.setattr(infer, "GENERATION_HANDOVER_TIMEOUT_S", 0.2)
        model, tokenizer = FakeModel(new_tokens=[1, 2]), FakeTokenizer()
        prepared = infer.prepare_prompt(model, tokenizer, prompt="hola", max_new_tokens=8)
        holding = threading.Event()
        release = threading.Event()
        streaming_generate = model.generate

        def slow_generate(**kwargs):
            holding.set()
            assert release.wait(timeout=10)
            return streaming_generate(**kwargs)

        model.generate = slow_generate
        stream = infer.stream_tokens(model, tokenizer, prepared)
        worker = threading.Thread(target=lambda: list(stream), daemon=True)
        worker.start()
        assert holding.wait(timeout=10), "la primera generación tiene el modelo"

        # La segunda no entra mientras la primera no lo suelte.
        try:
            with pytest.raises(infer.GenerationBusy):
                infer.generate_from_prepared(model, tokenizer, prepared, max_new_tokens=1)
        finally:
            release.set()
            worker.join(timeout=10)

    def test_the_model_is_free_again_once_the_generation_ends(self, infer):
        model, tokenizer = FakeModel(new_tokens=[1]), FakeTokenizer()
        prepared = infer.prepare_prompt(model, tokenizer, prompt="hola", max_new_tokens=8)

        list(infer.stream_tokens(model, tokenizer, prepared))

        assert infer.generate_from_prepared(model, tokenizer, prepared, max_new_tokens=1) == "1"

    def test_the_budget_is_checked_before_streaming_starts(self, infer):
        from src.chat import ContextBudgetExceeded

        model = FakeModel(max_position_embeddings=8)

        with pytest.raises(ContextBudgetExceeded):
            infer.prepare_prompt(model, FakeTokenizer(), prompt="hola", max_new_tokens=64)


class TestStreamEndpoint:
    def test_metadata_then_deltas_then_done(self, client):
        response = client.post("/generate/stream", json={"prompt": "hola", "max_new_tokens": 8})

        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.headers["x-accel-buffering"] == "no"

        events = sse_events(response.text)
        head = json.loads(events[0])
        assert head["base_model_id"]
        assert head["trimmed_messages"] == 0
        assert head["prompt_tokens"] > 0
        assert deltas(response.text) == ["7 ", "8 ", "9 "]
        assert events[-1] == "[DONE]"

    def test_the_conversation_reaches_the_model(self, client, app_module):
        conversation = [
            {"role": "system", "content": "Eres útil"},
            {"role": "user", "content": "Uno"},
            {"role": "assistant", "content": "Dos"},
            {"role": "user", "content": "Tres"},
        ]

        response = client.post("/generate/stream", json={"messages": conversation})

        assert response.status_code == 200
        rendered = app_module.state["tokenizer"].template_calls[-1]
        assert [m["role"] for m in rendered] == ["system", "user", "assistant", "user"]

    def test_a_conversation_that_does_not_fit_is_a_422_before_the_stream(self, stub_factory):
        stubs = stub_factory()
        stubs.model = FakeModel(max_position_embeddings=8)
        app_module = importlib.import_module("api.app")

        with TestClient(app_module.app) as client:
            wait_until_loaded(client)
            response = client.post("/generate/stream", json={"prompt": "hola" * 20, "max_new_tokens": 64})

        # 422 de verdad, no un evento de error dentro de un 200.
        assert response.status_code == 422
        assert "tokens" in response.json()["detail"]

    def test_bad_roles_are_a_422(self, client):
        response = client.post(
            "/generate/stream",
            json={"messages": [{"role": "assistant", "content": "Hola"}, {"role": "user", "content": "Eh"}]},
        )

        assert response.status_code == 422

    def test_without_a_user_message_it_is_a_400(self, client):
        response = client.post("/generate/stream", json={"messages": [{"role": "system", "content": "Eres útil"}]})

        assert response.status_code == 400

    def test_503_while_the_model_loads(self, ml_stubs, monkeypatch):
        app_module = importlib.import_module("api.app")
        gate = threading.Event()

        def slow_loader(**kwargs):
            assert gate.wait(timeout=10)
            return ml_stubs.model, ml_stubs.tokenizer

        monkeypatch.setattr(app_module, "load_model_for_inference", slow_loader)

        with TestClient(app_module.app) as client:
            response = client.post("/generate/stream", json={"prompt": "hola"})
            assert response.status_code == 503
            assert response.headers["Retry-After"]
            gate.set()
            wait_until_loaded(client)

    def test_the_generation_slot_is_free_again_afterwards(self, client):
        assert client.post("/generate/stream", json={"prompt": "hola"}).status_code == 200
        # Si el turno no se liberase, ésta esperaría hasta agotar el tiempo.
        assert client.post("/generate", json={"prompt": "hola"}).status_code == 200

    def test_a_busy_server_answers_503_without_opening_a_stream(self, client, app_module, monkeypatch):
        monkeypatch.setattr(app_module, "GENERATION_QUEUE_TIMEOUT_S", 0.01)
        assert app_module.generation_slot is not None
        app_module.generation_slot._value = 0  # ocupado

        try:
            response = client.post("/generate/stream", json={"prompt": "hola"})
        finally:
            app_module.generation_slot._value = 1

        assert response.status_code == 503
        assert response.headers["Retry-After"]

    def test_an_oom_mid_stream_is_an_error_event_and_frees_the_cache(self, stub_factory, monkeypatch):
        stubs = stub_factory(cuda=True)
        app_module = importlib.import_module("api.app")

        def boom(*args, **kwargs):
            raise stubs.torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
            yield  # pragma: no cover - lo convierte en generador

        monkeypatch.setattr(app_module, "stream_tokens", boom)

        with TestClient(app_module.app) as client:
            wait_until_loaded(client)
            response = client.post("/generate/stream", json={"prompt": "hola"})

            assert response.status_code == 200
            events = [json.loads(event) for event in sse_events(response.text) if event != "[DONE]"]
            error = events[-1]
            assert error["code"] == 503
            # El mensaje es nuestro, no el de torch.
            assert "GiB" not in error["error"]
            assert sse_events(response.text)[-1] == "[DONE]"
            assert stubs.calls["empty_cache"]

            # El turno queda libre pese al fallo.
            assert client.post("/generate", json={"prompt": "hola"}).status_code == 200

    def test_an_unexpected_error_before_streaming_does_not_leak_the_slot(self, client, app_module, monkeypatch):
        def boom(*args, **kwargs):
            raise RuntimeError("algo inesperado")

        monkeypatch.setattr(app_module, "_trim_and_prepare", boom)

        with pytest.raises(RuntimeError, match="algo inesperado"):
            client.post("/generate/stream", json={"prompt": "hola"})

        monkeypatch.undo()
        # Si el turno se hubiera quedado tomado, ésta agotaría la espera.
        assert client.post("/generate", json={"prompt": "hola"}).status_code == 200

    def test_the_request_limits_apply_the_same(self, client):
        response = client.post("/generate/stream", json={"prompt": "hola", "max_new_tokens": 99999})

        assert response.status_code == 422

    def test_a_client_gone_before_the_first_byte_does_not_keep_the_slot(self, client, app_module):
        """El turno se soltaba en el `finally` del generador del cuerpo, y en un
        generador en el que nunca se entra no se ejecuta ningún `finally`.

        Entre tomar el turno y mandar las cabeceras hay trabajo de verdad
        -recortar y tokenizar el historial-, y un cliente que se va en ese hueco
        hace que el envío de las cabeceras falle antes de que nadie itere el
        cuerpo. El turno es uno, y quedaba tomado para siempre: toda petición
        posterior a /generate, /generate/stream y /v1/chat/completions
        respondía 503 hasta reiniciar el proceso.
        """
        import asyncio

        from starlette.requests import ClientDisconnect

        from api.schemas import GenerateRequest

        async def scenario() -> bool:
            app_module.generation_slot = asyncio.Semaphore(1)
            response = await app_module.generate_stream(GenerateRequest(prompt="hola"))
            assert app_module.generation_slot.locked(), "el endpoint toma el turno antes de contestar"

            async def send(message):
                raise OSError("connection reset by peer")

            async def receive():
                return {"type": "http.disconnect"}

            with pytest.raises(ClientDisconnect):
                await response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send)

            return app_module.generation_slot.locked()

        assert asyncio.run(scenario()) is False

    def test_a_client_gone_mid_stream_stops_the_generation(self, client, app_module, monkeypatch):
        """Con ASGI 2.4 starlette no escucha la desconexión aparte: la nota cuando
        `send()` falla, y sale del bucle que consume el generador del cuerpo
        dejándolo suspendido en su último `yield`.

        El `finally` del generador -que para el hilo del modelo con `stop` y
        suelta el turno- no corría hasta que el recolector de basura llegara a
        él: el modelo seguía generando para nadie hasta `max_new_tokens`, y la
        petición siguiente tomaba el turno para quedarse esperando detrás de
        `_MODEL_IN_USE`. La respuesta cierra el generador antes de soltar el
        turno, y el `finally` corre en ese momento.
        """
        import asyncio

        from starlette.requests import ClientDisconnect

        from api.schemas import GenerateRequest

        captured: dict[str, threading.Event] = {}
        real_stream_tokens = app_module.stream_tokens

        def spying_stream_tokens(*args, stop, **kwargs):
            captured["stop"] = stop
            return real_stream_tokens(*args, stop=stop, **kwargs)

        monkeypatch.setattr(app_module, "stream_tokens", spying_stream_tokens)

        async def scenario() -> tuple[bool, bool]:
            app_module.generation_slot = asyncio.Semaphore(1)
            response = await app_module.generate_stream(GenerateRequest(prompt="hola", max_new_tokens=64))
            sent: list[dict[str, object]] = []

            async def send(message):
                sent.append(message)
                # Las cabeceras y el primer evento (los metadatos) llegan; el
                # primer trozo de texto ya no: el cliente se ha ido.
                if len(sent) > 2:
                    raise OSError("connection reset by peer")

            async def receive():
                return {"type": "http.disconnect"}

            with pytest.raises(ClientDisconnect):
                await response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send)

            # Mirado dentro del bucle: al terminar, `asyncio.run` cierra todos
            # los generadores asíncronos que sigan abiertos, y eso habría
            # puesto `stop` por su cuenta; en un servidor el bucle no termina.
            return app_module.generation_slot.locked(), captured["stop"].is_set()

        slot_taken, stopped = asyncio.run(scenario())
        assert slot_taken is False
        assert stopped, "el generador del cuerpo no se cerró: el modelo sigue generando para nadie"


class TestAsyncBridge:
    def test_closing_the_stream_closes_the_iterator_off_the_event_loop(self, app_module):
        """El cierre del generador espera al hilo del modelo: no en el bucle.

        `stream_tokens` hace `join` en su `finally`. Cuando el cliente se iba,
        ese cierre corría en el hilo del bucle de eventos al soltar la última
        referencia, y el servidor entero dejaba de responder mientras tanto.
        """
        import asyncio

        closed_in: list[threading.Thread] = []

        def tokens():
            try:
                yield "a"
                yield "b"
            finally:
                closed_in.append(threading.current_thread())

        async def consume_one_and_leave():
            chunks = app_module._aiter(tokens())
            assert await chunks.__anext__() == "a"
            await chunks.aclose()
            return threading.current_thread()

        loop_thread = asyncio.run(consume_one_and_leave())

        assert len(closed_in) == 1
        assert closed_in[0] is not loop_thread

    def test_an_iterator_without_close_is_fine(self, app_module):
        import asyncio

        async def consume():
            return [chunk async for chunk in app_module._aiter(iter(["x", "y"]))]

        assert asyncio.run(consume()) == ["x", "y"]


class TestStopWhileWaitingForTheModel:
    def test_a_client_that_left_while_waiting_does_not_start_a_generation(self, infer):
        """Se mira `stop` otra vez con el modelo ya tomado, antes de `generate`."""
        import time

        model, tokenizer = FakeModel(new_tokens=[1, 2]), FakeTokenizer()
        prepared = infer.prepare_prompt(model, tokenizer, prompt="hola", max_new_tokens=8)
        stop = threading.Event()
        produced: list[str] = []

        assert infer._MODEL_IN_USE.acquire(timeout=5)
        try:
            consumer = threading.Thread(
                target=lambda: produced.extend(infer.stream_tokens(model, tokenizer, prepared, stop=stop)),
                daemon=True,
            )
            consumer.start()
            deadline = time.monotonic() + 10
            while not any(t.name == "stream-generate" for t in threading.enumerate()):
                assert time.monotonic() < deadline, "el hilo de generación no arrancó"
                time.sleep(0.01)
            stop.set()
        finally:
            infer._MODEL_IN_USE.release()

        consumer.join(timeout=10)
        assert not consumer.is_alive()
        assert produced == []
        assert model.generate_calls == []
