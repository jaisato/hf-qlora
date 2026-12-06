from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import logging
import os
import threading
import time
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Iterator, Mapping
from contextlib import asynccontextmanager
from typing import Any, Literal

import anyio
import torch
from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.encoders import jsonable_encoder
from fastapi.exception_handlers import http_exception_handler
from fastapi.exceptions import RequestValidationError
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import JSONResponse, StreamingResponse
from starlette.types import Receive, Scope, Send

from api.schemas import (
    GENERATION_QUEUE_TIMEOUT_S,
    MAX_BODY_BYTES,
    ChatCompletionChoice,
    ChatCompletionMessage,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionUsage,
    GenerateRequest,
    GenerateResponse,
)
from src.chat import (
    ContextBudgetExceeded,
    InvalidConversation,
    Message,
    count_prompt_tokens,
    resolve_context_limit,
    trim_history_to_budget,
    validate_conversation_roles,
)
from src.infer import (
    GenerationBusy,
    PreparedPrompt,
    StreamUsage,
    generate_from_prepared,
    generate_text,
    prepare_prompt,
    stream_tokens,
)
from src.model_loader import load_model_for_inference
from src.oom import free_cuda_cache, oom_exception_types

log = logging.getLogger("api")

state: dict[str, Any] = {}

# Sólo se genera de una en una: la GPU no da para más.
#
# Antes esto era un `threading.Lock` tomado dentro del endpoint, que era
# síncrono. FastAPI ejecuta los endpoints síncronos en el pool de hilos de
# AnyIO (40 por defecto), así que una petición que llegaba con el pool lleno
# esperaba primero un hilo -sin límite de tiempo y sin que nadie lo midiera- y
# sólo después alcanzaba el `acquire(timeout=...)`. Con más de 40 peticiones a
# la vez la espera real superaba el tiempo configurado, de modo que el tope no
# acotaba lo que decía acotar.
#
# Con un semáforo asíncrono la espera ocurre en el bucle de eventos, sin ocupar
# un hilo, y el cronómetro corre desde que la petición entra. El trabajo
# bloqueante se manda a un hilo sólo cuando ya tiene turno, así que los que
# esperan no llenan el pool.
generation_slot: asyncio.Semaphore | None = None

# Excepciones de falta de memoria del torch instalado (ver src/oom.py).
OOM_ERRORS = oom_exception_types()

RETRY_AFTER_LOADING_S = "10"
RETRY_AFTER_BUSY_S = "5"


def _env_bool(name: str, default: bool = True) -> bool:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _settings_from_env() -> dict[str, Any]:
    return {
        "base_model_id": os.getenv("BASE_MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct"),
        "adapter": os.getenv("ADAPTER_DIR_OR_REPO", "outputs/qwen15b_qlora_asus/final_adapter"),
        "use_4bit": _env_bool("API_USE_4BIT", True),
        "trust_remote_code": _env_bool("TRUST_REMOTE_CODE", False),
        "mixed_precision": os.getenv("MIXED_PRECISION", "auto"),
        "attn_implementation": os.getenv("ATTN_IMPLEMENTATION", "sdpa"),
    }


def _load_model(settings: dict[str, Any]) -> tuple[Any, Any]:
    return load_model_for_inference(
        base_model_id=settings["base_model_id"],
        adapter_dir_or_repo=settings["adapter"],
        use_4bit=settings["use_4bit"],
        trust_remote_code=settings["trust_remote_code"],
        mixed_precision=settings["mixed_precision"],
        attn_implementation=settings["attn_implementation"],
    )


async def _load_in_background(settings: dict[str, Any]) -> None:
    """Carga el modelo en un hilo mientras el servidor ya atiende peticiones.

    Antes la carga ocurría dentro del `lifespan`, antes de aceptar conexiones:
    el 503 "cargando" de `/health` no podía darse nunca, porque durante la
    carga (que tarda minutos: hay que descargar y mover los pesos) el puerto ni
    siquiera estaba abierto y la sonda de readiness veía la conexión rechazada.
    Ahora el servidor arranca en seguida y responde 503 con `Retry-After` hasta
    que el modelo está listo; si la carga falla, `/health` dice por qué.
    """
    try:
        model, tokenizer = await asyncio.to_thread(_load_model, settings)
    except Exception as exc:
        log.exception("No se pudo cargar el modelo")
        state["load_error"] = f"{type(exc).__name__}: {exc}"
    else:
        state["model"] = model
        state["tokenizer"] = tokenizer
        log.info("Modelo cargado: %s (adaptador: %s)", settings["base_model_id"], settings["adapter"])
    finally:
        state["loading"] = False


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    global generation_slot
    # Se crea dentro del lifespan para que quede ligado al bucle que atiende
    # las peticiones.
    generation_slot = asyncio.Semaphore(1)

    settings = _settings_from_env()
    state.clear()
    state.update(base_model_id=settings["base_model_id"], adapter=settings["adapter"], loading=True)
    load_task = asyncio.create_task(_load_in_background(settings))
    try:
        yield
    finally:
        if not load_task.done():
            load_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await load_task
        state.clear()
        free_cuda_cache()


app = FastAPI(
    title="HF QLoRA Local API",
    version="0.2.0",
    lifespan=lifespan,
    # El cuerpo se lee antes de comprobar la clave: sin tope, cualquiera llena
    # la RAM antes de recibir el 401 (ver MAX_BODY_BYTES en api/schemas.py).
    max_body_size=MAX_BODY_BYTES,
)


def _configured_api_key() -> str | None:
    """La clave que exige la API, o None si se sirve sin autenticación.

    Se lee en cada petición, no al importar, para que un despliegue -o un
    test- la cambie sin recargar el módulo.
    """
    value = os.getenv("API_KEY", "").strip()
    return value or None


def _has_valid_api_key(request: Request) -> bool:
    """True si no hay `API_KEY` o si la petición trae `Authorization: Bearer <API_KEY>`."""
    expected = _configured_api_key()
    if expected is None:
        return True

    scheme, _, credentials = request.headers.get("authorization", "").partition(" ")
    # compare_digest: el tiempo de la comparación no dice cuántos caracteres
    # del principio coinciden. Starlette decodifica las cabeceras como latin-1:
    # una clave no ASCII que el cliente envía en UTF-8 (el SDK de OpenAI, curl)
    # llega como mojibake y solo recupera sus bytes al codificarla otra vez en
    # latin-1. Se compara con la clave en UTF-8 y, si cabe, en latin-1, sin
    # cortocircuito entre las dos. El strip va sobre los bytes (solo espacios
    # ASCII): el de la cadena se comía los 0xA0/0x85 finales de «à» o «Å».
    received = credentials.encode("latin-1", errors="replace").strip()
    candidates = [expected.encode("utf-8")]
    with contextlib.suppress(UnicodeEncodeError):
        candidates.append(expected.encode("latin-1"))
    matches = [hmac.compare_digest(received, candidate) for candidate in candidates]
    return scheme.lower() == "bearer" and any(matches)


def require_api_key(request: Request) -> None:
    """Exige `Authorization: Bearer <API_KEY>` cuando `API_KEY` está definida.

    Sin `API_KEY` la API sigue abierta, como siempre: el puerto se publica en
    127.0.0.1. Pero el README documenta `BIND_ADDRESS=0.0.0.0` para llegar
    desde otro equipo, y entonces cualquiera en la red podía ocupar la GPU con
    peticiones de 4096 tokens sin más credencial que conocer la IP. La
    cabecera es la que ya mandan los clientes de OpenAI con su `api_key`, así
    que activarla no exige cambiar ningún cliente salvo darle la clave.

    Va como dependencia de la ruta: FastAPI la resuelve antes de validar el
    cuerpo, así que sin clave la respuesta es 401 y no un 422 que describe el
    esquema a quien no debería verlo. `/health` queda fuera a propósito: lo
    consulta el healthcheck de compose, que no lleva credenciales.
    """
    if not _has_valid_api_key(request):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Falta la clave de la API o no es válida: envía Authorization: Bearer <API_KEY>.",
            headers={"WWW-Authenticate": "Bearer"},
        )


def _model_loaded() -> bool:
    return "model" in state and "tokenizer" in state


@app.get("/health")
def health(request: Request, response: Response) -> dict[str, Any]:
    loaded = _model_loaded()
    loading = bool(state.get("loading"))

    # El estado del modelo se refleja en el código de respuesta: una sonda de
    # readiness no debe dar por buena la instancia mientras carga los pesos, ni
    # si la carga ha fallado.
    if not loaded:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        if loading:
            response.headers["Retry-After"] = RETRY_AFTER_LOADING_S

    summary = {"ok": loaded, "loaded": loaded, "loading": loading}

    # Con `API_KEY`, /health sigue abierta para el healthcheck de compose (que
    # sólo mira el código), pero el detalle es para quien trae la clave: el
    # texto de la excepción de carga lleva rutas locales y nombres de repos, y
    # el modelo, el adaptador y la GPU dicen a cualquiera de la red qué se sirve.
    if not _has_valid_api_key(request):
        return summary

    return {
        **summary,
        "error": state.get("load_error"),
        "cuda": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "base_model_id": state.get("base_model_id"),
        "adapter": state.get("adapter"),
    }


def _split_system(messages: list[Message]) -> tuple[str | None, list[Message]]:
    """Separa el system prompt del resto de la conversación.

    Se llama con la conversación ya validada, así que como mucho hay un system
    y está al principio; el "el último gana" que había aquí sólo servía para
    tapar conversaciones que ahora se rechazan.
    """
    system_parts = [m["content"] for m in messages if m["role"] == "system"]
    history: list[Message] = [m for m in messages if m["role"] != "system"]

    return (system_parts[-1] if system_parts else None), history


def _trim_conversation(
    model: Any,
    tokenizer: Any,
    conversation: list[Message],
    system_prompt: str | None,
    max_new_tokens: int,
) -> tuple[list[Message], int]:
    """Recorta el historial como hace el CLI; devuelve `(conversación, descartados)`.

    El recorte quita los turnos más antiguos hasta que la conversación más
    `max_new_tokens` caben en la ventana del modelo; el último mensaje (el
    `user` al que hay que responder) no se descarta nunca, así que si ni él solo
    cabe, la comprobación posterior lanza `ContextBudgetExceeded` y la petición
    acaba en 422.
    """
    limit = resolve_context_limit(model, tokenizer)
    trimmed = trim_history_to_budget(
        conversation,
        lambda messages: count_prompt_tokens(tokenizer, messages, system_prompt),
        limit,
        max_new_tokens,
    )
    dropped = len(conversation) - len(trimmed)
    if dropped:
        log.info("Historial recortado: %d mensajes descartados para caber en %s tokens", dropped, limit)
    return trimmed, dropped


def _generate_within_budget(
    model: Any,
    tokenizer: Any,
    conversation: list[Message],
    system_prompt: str | None,
    req: GenerateRequest,
) -> tuple[str, int]:
    """Recorta el historial y genera. Devuelve `(texto, mensajes_descartados)`."""
    trimmed, dropped = _trim_conversation(model, tokenizer, conversation, system_prompt, req.max_new_tokens)

    text = generate_text(
        model,
        tokenizer,
        system_prompt=system_prompt,
        history=trimmed,
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
        top_p=req.top_p,
        repetition_penalty=req.repetition_penalty,
    )
    return text, dropped


def _require_model() -> None:
    """503 mientras el modelo no esté cargado, con el motivo concreto."""
    if generation_slot is not None and _model_loaded():
        return
    if state.get("loading"):
        detail = "El modelo se está cargando; inténtalo en unos segundos."
    elif state.get("load_error"):
        detail = "El modelo no se pudo cargar; consulta /health."
    else:
        detail = "Modelo no cargado."
    raise HTTPException(status_code=503, detail=detail, headers={"Retry-After": RETRY_AFTER_LOADING_S})


def _conversation_from(req: GenerateRequest) -> tuple[str | None, list[Message]]:
    """La conversación que se va a enviar al modelo, ya validada.

    Toda la conversación, no sólo el último turno, y el `prompt` -si viene-
    como turno final del usuario. Enviar los turnos anteriores en `messages`
    y la pregunta nueva en `prompt` es válido.
    """
    sent: list[Message] = [{"role": m.role, "content": m.content} for m in (req.messages or [])]
    if req.prompt:
        sent.append({"role": "user", "content": req.prompt})

    if not any(m["role"] == "user" for m in sent):
        raise HTTPException(status_code=400, detail="Envía prompt o messages con un mensaje user.")

    # Sobre la conversación **tal y como llegó**, antes de apartar el system.
    # Apartándolo primero, un system en medio de la conversación -que esto
    # rechaza expresamente- desaparecía antes de que nadie lo mirase: la
    # petición se aceptaba y se reinterpretaba en silencio como otra distinta.
    #
    # Y lo de siempre: los papeles alternan user/assistant y acaban en user.
    # Con una conversación mal formada `apply_chat_template` lanzaba dentro del
    # hilo de generación y la respuesta era un 500 genérico.
    try:
        validate_conversation_roles(sent)
    except InvalidConversation as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return _split_system(sent)


async def _take_generation_slot() -> None:
    """Espera turno de generación; 503 si se agota el tiempo.

    El cronómetro empieza aquí, cuando la petición entra, y la espera ocurre en
    el bucle de eventos sin ocupar un hilo del pool.
    """
    # `_require_model()` ya ha respondido 503 si el semáforo no existe.
    assert generation_slot is not None

    if GENERATION_QUEUE_TIMEOUT_S <= 0:
        # "Sin cola" es no esperar, no rechazar siempre. `wait_for(..., 0)`
        # cancela la corrutina antes de que llegue a correr aunque el turno
        # esté libre, así que con GENERATION_QUEUE_TIMEOUT_S=0 -documentado
        # como válido- todas las peticiones respondían 503 con el modelo
        # ocioso. Entre estas dos líneas no hay ningún punto de espera: si el
        # semáforo no está tomado, acquire() vuelve sin ceder el control, de
        # modo que nadie puede colarse en medio.
        if generation_slot.locked():
            raise HTTPException(
                status_code=503,
                detail="El modelo está ocupado; inténtalo de nuevo.",
                headers={"Retry-After": RETRY_AFTER_BUSY_S},
            )

        await generation_slot.acquire()

        return

    try:
        await asyncio.wait_for(generation_slot.acquire(), timeout=GENERATION_QUEUE_TIMEOUT_S)
    except TimeoutError:
        raise HTTPException(
            status_code=503,
            detail="El modelo está ocupado; inténtalo de nuevo.",
            headers={"Retry-After": RETRY_AFTER_BUSY_S},
        ) from None


def _release_generation_slot() -> None:
    if generation_slot is not None:
        generation_slot.release()


class GenerationLease:
    """El turno de generación de una respuesta en streaming, que se suelta una sola vez.

    Lo sueltan dos sitios -el generador del cuerpo, cuando termina o se
    abandona, y la propia respuesta, cuando acaba de enviarse pase lo que pase-
    y el semáforo no distingue una segunda `release()` de un turno de más: dos
    generaciones entrarían al modelo a la vez. Aquí la primera cuenta y la
    segunda no hace nada.
    """

    def __init__(self) -> None:
        self._held = True

    def release(self) -> None:
        if not self._held:
            return
        self._held = False
        _release_generation_slot()


class LeasedStreamingResponse(StreamingResponse):
    """Un `StreamingResponse` que suelta el turno aunque el cuerpo no llegue a iterarse.

    El turno se soltaba en el `finally` del generador del cuerpo, y en un
    generador en el que nunca se entra no se ejecuta ningún `finally`. Entre
    tomar el turno y mandar las cabeceras hay trabajo de verdad -recortar y
    tokenizar el historial-, y un cliente que se va en ese hueco hace que el
    envío de las cabeceras falle antes de que starlette pida el primer trozo
    del cuerpo: el turno, que es uno, quedaba tomado para siempre y toda
    petición posterior de generación respondía 503 hasta reiniciar el proceso.
    Soltarlo al terminar la respuesta, sea como sea que termine, cierra ese
    hueco; el generador lo sigue soltando antes cuando sí llega a correr.

    Y cierra el generador del cuerpo antes de soltar el turno. Con ASGI 2.4
    starlette no escucha la desconexión aparte: la nota cuando `send()` falla,
    y sale del bucle que consume el generador dejándolo suspendido en su
    último `yield`. El `finally` del generador -que para el hilo del modelo
    con `stop` y suelta el turno- no corría hasta que el recolector de basura
    llegara a él, así que el modelo seguía generando para nadie hasta
    `max_new_tokens`, y la petición siguiente tomaba el turno para quedarse
    esperando detrás de `_MODEL_IN_USE`. `aclose()` lanza GeneratorExit en ese
    `yield` y el `finally` corre en ese momento; sobre un generador ya
    terminado, o en el que nunca se entró, no hace nada.
    """

    def __init__(self, *args: Any, lease: GenerationLease, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.lease = lease

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            try:
                await self._close_body()
            finally:
                self.lease.release()

    async def _close_body(self) -> None:
        if isinstance(self.body_iterator, AsyncGenerator):
            await self.body_iterator.aclose()


@app.post("/generate", response_model=GenerateResponse, dependencies=[Depends(require_api_key)])
async def generate(req: GenerateRequest) -> GenerateResponse:
    _require_model()
    system_prompt, conversation = _conversation_from(req)
    await _take_generation_slot()

    try:
        # Ya tiene turno: ahora sí se ocupa un hilo, y sólo uno.
        text, dropped = await run_in_threadpool(
            _generate_within_budget,
            state["model"],
            state["tokenizer"],
            conversation,
            system_prompt,
            req,
        )
    except ContextBudgetExceeded as exc:
        # El tope de caracteres no puede garantizar esto: lo comprueba
        # `generate_text` con el tokenizador delante. Es culpa de la petición,
        # así que 422 y no 500, y el mensaje dice cuánto sobra.
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except GenerationBusy as exc:
        # La generación anterior sigue dentro del modelo. Transitorio y del
        # servidor, como cualquier otra ocupación: 503 con Retry-After, nunca
        # una segunda generación en paralelo sobre el mismo modelo.
        log.warning("%s", exc)
        raise HTTPException(
            status_code=503,
            detail="El modelo está ocupado; inténtalo de nuevo.",
            headers={"Retry-After": RETRY_AFTER_BUSY_S},
        ) from exc
    except OOM_ERRORS as exc:
        # Sin memoria en el dispositivo. Se libera la caché del asignador para
        # que la petición siguiente no herede la fragmentación, y se responde
        # 503 con Retry-After: es transitorio, no un fallo del servidor ni de
        # la petición en sí.
        free_cuda_cache()
        log.warning("Sin memoria al generar (%s); caché de CUDA liberada.", type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail=(
                "Sin memoria en el dispositivo para esta petición. "
                "Reduce max_new_tokens o el historial e inténtalo de nuevo."
            ),
            headers={"Retry-After": RETRY_AFTER_BUSY_S},
        ) from exc
    finally:
        # En un `try/finally`: si `generate_text` lanza, el turno debe liberarse
        # igualmente o el proceso queda inservible y todas las peticiones
        # siguientes agotan la espera.
        _release_generation_slot()

    return GenerateResponse(
        text=text,
        base_model_id=str(state.get("base_model_id")),
        adapter=str(state.get("adapter")) if state.get("adapter") else None,
        trimmed_messages=dropped,
    )


def sse_event(payload: dict[str, Any]) -> str:
    """Un evento SSE con el JSON en el campo `data`."""
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


SSE_DONE = "data: [DONE]\n\n"

# Sin buffer intermedio: nginx guarda la respuesta entera antes de reenviarla si
# no se le dice lo contrario, y entonces el streaming no se nota por ningún lado.
SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"}


def _trim_and_prepare(
    model: Any,
    tokenizer: Any,
    conversation: list[Message],
    system_prompt: str | None,
    req: GenerateRequest,
) -> tuple[PreparedPrompt, int]:
    """Recorta el historial y deja el prompt listo (o lanza `ContextBudgetExceeded`)."""
    trimmed, dropped = _trim_conversation(model, tokenizer, conversation, system_prompt, req.max_new_tokens)
    prepared = prepare_prompt(
        model,
        tokenizer,
        system_prompt=system_prompt,
        history=trimmed,
        max_new_tokens=req.max_new_tokens,
    )
    return prepared, dropped


async def _aiter(iterator: Iterator[str]) -> AsyncGenerator[str, None]:
    """Consume un iterador bloqueante desde el bucle de eventos, trozo a trozo.

    Cada `next()` va al pool de hilos: el hilo sólo se ocupa mientras hay un
    token esperando, y la cancelación (cliente que se va) llega en el `await`.
    """
    sentinel = object()

    def _next() -> Any:
        # StopIteration no puede cruzar la frontera del hilo, así que se traduce.
        try:
            return next(iterator)
        except StopIteration:
            return sentinel

    try:
        while True:
            chunk = await run_in_threadpool(_next)
            if chunk is sentinel:
                return
            yield chunk
    finally:
        # Cerrar el iterador también fuera del bucle de eventos. El `finally`
        # de `stream_tokens` espera con `join` a que el hilo del modelo salga
        # -un token si está generando, hasta GENERATION_JOIN_TIMEOUT_S si aún
        # esperaba a que otra generación soltase el modelo-, y cuando el
        # cliente se iba ese cierre lo hacía el recolector al soltar la última
        # referencia, en el hilo del bucle: mientras tanto el servidor entero,
        # /health incluido, dejaba de responder. Blindado porque se llega aquí
        # también por una cancelación, que si no se repetiría en este `await`.
        with anyio.CancelScope(shield=True):
            await run_in_threadpool(_close_quietly, iterator)


def _close_quietly(iterator: Iterator[str]) -> None:
    """`close()` del generador, si lo es y si no está corriendo en otro hilo.

    Si una cancelación llegó mientras un hilo del pool estaba dentro de
    `next()`, el generador está en marcha y `close()` lanza `ValueError`; lo
    cierra entonces ese hilo al soltar la última referencia, que tampoco es el
    del bucle.
    """
    close = getattr(iterator, "close", None)
    if close is None:
        return
    with contextlib.suppress(ValueError):
        close()


async def _stream_generation(
    prepared: PreparedPrompt,
    dropped: int,
    req: GenerateRequest,
    lease: GenerationLease,
) -> AsyncIterator[str]:
    """Cuerpo SSE: metadatos, un evento por trozo de texto y `[DONE]`."""
    stop = threading.Event()
    try:
        yield sse_event(
            {
                "base_model_id": str(state.get("base_model_id")),
                "adapter": str(state.get("adapter")) if state.get("adapter") else None,
                "trimmed_messages": dropped,
                "prompt_tokens": prepared.prompt_tokens,
            }
        )
        tokens = stream_tokens(
            state["model"],
            state["tokenizer"],
            prepared,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            repetition_penalty=req.repetition_penalty,
            stop=stop,
        )
        # `aclosing`: si el cliente se va, el iterador se cierra aquí mismo
        # -y fuera del bucle de eventos, ver `_aiter`- en vez de cuando el
        # recolector llegue a él.
        async with contextlib.aclosing(_aiter(tokens)) as chunks:
            async for delta in chunks:
                yield sse_event({"delta": delta})
        yield SSE_DONE
    except GenerationBusy as exc:
        log.warning("%s", exc)
        yield sse_event({"error": "El modelo está ocupado; inténtalo de nuevo.", "code": 503})
        yield SSE_DONE
    except OOM_ERRORS as exc:
        # A mitad de flujo ya no se puede cambiar el código de respuesta (los
        # 200 y las cabeceras salieron con el primer evento), así que el error
        # viaja como un evento más y el cliente decide.
        free_cuda_cache()
        log.warning("Sin memoria durante el streaming (%s); caché de CUDA liberada.", type(exc).__name__)
        yield sse_event({"error": "Sin memoria en el dispositivo para esta petición.", "code": 503})
        yield SSE_DONE
    finally:
        # Se llega aquí también cuando el cliente cierra la conexión: starlette
        # cancela la tarea que consume este generador. Marcar `stop` aborta la
        # generación en el token siguiente en vez de dejar la GPU trabajando
        # para nadie con el turno tomado.
        stop.set()
        lease.release()


@app.post("/generate/stream", dependencies=[Depends(require_api_key)])
async def generate_stream(req: GenerateRequest) -> StreamingResponse:
    """Igual que `/generate`, pero devolviendo el texto según se genera (SSE).

    Mismo turno de generación, mismos límites y mismo trato del OOM. Lo que
    cambia es cuándo se decide el código de respuesta: el recorte y la
    comprobación del contexto se hacen **antes** de abrir el flujo, para que un
    prompt que no cabe siga siendo un 422 de verdad y no un evento de error
    dentro de un 200.
    """
    _require_model()
    system_prompt, conversation = _conversation_from(req)
    await _take_generation_slot()
    lease = GenerationLease()

    try:
        prepared, dropped = await run_in_threadpool(
            _trim_and_prepare,
            state["model"],
            state["tokenizer"],
            conversation,
            system_prompt,
            req,
        )
    except ContextBudgetExceeded as exc:
        lease.release()
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except BaseException:
        lease.release()
        raise

    return LeasedStreamingResponse(
        _stream_generation(prepared, dropped, req, lease),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
        lease=lease,
    )


# --- Compatibilidad con la API de OpenAI -------------------------------------
#
# `POST /v1/chat/completions` deja que cualquier cliente hecho para OpenAI
# (el SDK oficial, LangChain, una extensión del editor) apunte aquí cambiando
# `base_url`. Por dentro es la misma ruta de generación que `/generate`: mismo
# turno, mismos límites, mismo recorte y mismo trato del OOM. Lo único propio
# es la forma de la petición y de la respuesta.


def _openai_error(status: int, message: str, headers: Mapping[str, str] | None = None) -> JSONResponse:
    """El cuerpo de error que esperan los clientes de OpenAI.

    FastAPI devuelve `{"detail": ...}`, que esos clientes no saben leer: se
    quedan sin mensaje y enseñan un error genérico.
    """
    kind = {
        400: "invalid_request_error",
        401: "invalid_request_error",
        413: "invalid_request_error",
        422: "invalid_request_error",
        503: "server_error",
    }.get(status, "api_error")
    return JSONResponse(
        status_code=status,
        content={"error": {"message": message, "type": kind, "code": status}},
        headers=dict(headers) if headers else None,
    )


# Las rutas cuyos errores viajan en el sobre de OpenAI. Prefijo, no igualdad:
# la ruta es una sola hoy, y añadir /v1/completions no debería requerir
# acordarse de esto.
OPENAI_PREFIX = "/v1/"


@app.exception_handler(StarletteHTTPException)
async def _http_error(request: Request, exc: StarletteHTTPException) -> Response:
    """El sobre de OpenAI para los errores HTTP que no pasan por el endpoint.

    El endpoint de /v1 traduce él mismo los suyos, pero un 401 de
    `require_api_key` se lanza antes de entrar en él y llegaba como
    `{"detail": ...}`, que un cliente de OpenAI no sabe leer. Fuera de /v1,
    el manejador de siempre.
    """
    if not request.url.path.startswith(OPENAI_PREFIX):
        return await http_exception_handler(request, exc)

    return _openai_error(exc.status_code, str(exc.detail), exc.headers)


@app.exception_handler(RequestValidationError)
async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    """El sobre de OpenAI también para lo que rechaza el esquema.

    Un cuerpo que no pasa la validación de pydantic -`n=2`, `messages` vacío,
    un `max_tokens` fuera de rango- ni siquiera llega al endpoint, así que la
    respuesta era el `{"detail": [...]}` de FastAPI: justo la forma que
    `_openai_error` existe para no devolver, y en el caso más frecuente de
    todos. Fuera de /v1 se conserva la forma de siempre.
    """
    if not request.url.path.startswith(OPENAI_PREFIX):
        return JSONResponse(status_code=422, content={"detail": jsonable_encoder(exc.errors())})

    return _openai_error(422, _describe_validation(exc))


def _describe_validation(exc: RequestValidationError) -> str:
    """Los errores de pydantic en una línea, campo por campo."""
    parts = []

    for error in exc.errors():
        # El primer elemento de loc es de dónde viene ("body"), no un campo.
        field = ".".join(str(piece) for piece in error.get("loc", ())[1:])
        message = str(error.get("msg", "invalid"))
        parts.append(f"{field}: {message}" if field else message)

    return "; ".join(parts) or "petición inválida"


def _completion_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex}"


def _finish_reason(usage: StreamUsage, max_new_tokens: int) -> Literal["stop", "length"]:
    """Quién cerró la respuesta: el modelo ("stop") o el presupuesto ("length").

    El EOS manda sobre la cuenta. Una respuesta que termina justo en el último
    token disponible los ha gastado todos y aun así la cerró el modelo;
    anunciada como "length", un cliente que continúa al ver "length" pedía la
    continuación de algo que ya estaba entero.
    """
    if usage.ended_at_eos:
        return "stop"

    return "length" if usage.completion_tokens >= max_new_tokens else "stop"


def _complete(
    model: Any,
    tokenizer: Any,
    conversation: list[Message],
    system_prompt: str | None,
    req: GenerateRequest,
) -> tuple[str, int, StreamUsage]:
    """Genera la respuesta entera; devuelve `(texto, tokens de prompt, cómo terminó)`."""
    prepared, _ = _trim_and_prepare(model, tokenizer, conversation, system_prompt, req)
    # El contador lo llena `generate`, como en el streaming. Volver a tokenizar
    # el texto decodificado contaba otra cosa.
    usage = StreamUsage()
    text = generate_from_prepared(
        model,
        tokenizer,
        prepared,
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
        top_p=req.top_p,
        repetition_penalty=req.repetition_penalty,
        usage=usage,
    )
    return text, prepared.prompt_tokens, usage


def _chunk(completion_id: str, created: int, model: str, delta: dict[str, Any], finish: str | None) -> str:
    return sse_event(
        {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
    )


async def _stream_chat_completion(
    prepared: PreparedPrompt,
    req: GenerateRequest,
    lease: GenerationLease,
    *,
    completion_id: str,
    created: int,
    model_name: str,
) -> AsyncIterator[str]:
    """Los `chat.completion.chunk` de OpenAI: papel, contenido y cierre."""
    stop = threading.Event()
    # Tokens, no trozos del streamer: un trozo puede llevar varios tokens y
    # algunos tokens no producen texto, así que contando trozos una respuesta
    # que había agotado max_new_tokens se cerraba con finish_reason "stop" en
    # vez de "length", y un cliente que continúa al ver "length" no continuaba.
    usage = StreamUsage()
    try:
        yield _chunk(completion_id, created, model_name, {"role": "assistant"}, None)
        tokens = stream_tokens(
            state["model"],
            state["tokenizer"],
            prepared,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            repetition_penalty=req.repetition_penalty,
            stop=stop,
            usage=usage,
        )
        async with contextlib.aclosing(_aiter(tokens)) as chunks:
            async for delta in chunks:
                yield _chunk(completion_id, created, model_name, {"content": delta}, None)
        yield _chunk(completion_id, created, model_name, {}, _finish_reason(usage, req.max_new_tokens))
        yield SSE_DONE
    except GenerationBusy as exc:
        log.warning("%s", exc)
        yield sse_event({"error": {"message": "El modelo está ocupado; inténtalo de nuevo.", "code": 503}})
        yield SSE_DONE
    except OOM_ERRORS as exc:
        free_cuda_cache()
        log.warning("Sin memoria durante el streaming (%s); caché de CUDA liberada.", type(exc).__name__)
        yield sse_event({"error": {"message": "Sin memoria en el dispositivo para esta petición.", "code": 503}})
        yield SSE_DONE
    finally:
        stop.set()
        lease.release()


@app.post("/v1/chat/completions", response_model=None, dependencies=[Depends(require_api_key)])
async def chat_completions(body: ChatCompletionRequest) -> Any:
    """Endpoint compatible con OpenAI, con y sin `stream`."""
    req = body.to_generate_request()
    created = int(time.time())
    completion_id = _completion_id()
    # Se devuelve el modelo que pidió el cliente, si lo pidió: hay clientes que
    # comprueban que coincida. Sin él, el que de verdad está sirviendo.
    model_name = body.model or str(state.get("base_model_id"))

    try:
        _require_model()
        system_prompt, conversation = _conversation_from(req)
        await _take_generation_slot()
    except HTTPException as exc:
        return _openai_error(exc.status_code, str(exc.detail), exc.headers)

    if body.stream:
        lease = GenerationLease()
        try:
            prepared, _ = await run_in_threadpool(
                _trim_and_prepare,
                state["model"],
                state["tokenizer"],
                conversation,
                system_prompt,
                req,
            )
        except ContextBudgetExceeded as exc:
            lease.release()
            return _openai_error(422, str(exc))
        except BaseException:
            lease.release()
            raise

        return LeasedStreamingResponse(
            _stream_chat_completion(
                prepared, req, lease, completion_id=completion_id, created=created, model_name=model_name
            ),
            media_type="text/event-stream",
            headers=SSE_HEADERS,
            lease=lease,
        )

    try:
        text, prompt_tokens, usage = await run_in_threadpool(
            _complete,
            state["model"],
            state["tokenizer"],
            conversation,
            system_prompt,
            req,
        )
    except ContextBudgetExceeded as exc:
        return _openai_error(422, str(exc))
    except GenerationBusy as exc:
        log.warning("%s", exc)
        return _openai_error(503, "El modelo está ocupado; inténtalo de nuevo.", {"Retry-After": RETRY_AFTER_BUSY_S})
    except OOM_ERRORS as exc:
        free_cuda_cache()
        log.warning("Sin memoria al generar (%s); caché de CUDA liberada.", type(exc).__name__)
        return _openai_error(
            503,
            "Sin memoria en el dispositivo para esta petición. Reduce max_tokens o el historial.",
            {"Retry-After": RETRY_AFTER_BUSY_S},
        )
    finally:
        _release_generation_slot()

    return ChatCompletionResponse(
        id=completion_id,
        created=created,
        model=model_name,
        choices=[
            ChatCompletionChoice(
                message=ChatCompletionMessage(content=text),
                finish_reason=_finish_reason(usage, req.max_new_tokens),
            )
        ],
        usage=ChatCompletionUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=prompt_tokens + usage.completion_tokens,
        ),
    )
