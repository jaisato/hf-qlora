from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import torch
from fastapi import FastAPI, HTTPException, Response, status
from starlette.concurrency import run_in_threadpool

from api.schemas import (
    GENERATION_QUEUE_TIMEOUT_S,
    ChatMessage,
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
from src.infer import generate_text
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
)


def _model_loaded() -> bool:
    return "model" in state and "tokenizer" in state


@app.get("/health")
def health(response: Response) -> dict[str, Any]:
    loaded = _model_loaded()
    loading = bool(state.get("loading"))

    # El estado del modelo se refleja en el código de respuesta: una sonda de
    # readiness no debe dar por buena la instancia mientras carga los pesos, ni
    # si la carga ha fallado.
    if not loaded:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        if loading:
            response.headers["Retry-After"] = RETRY_AFTER_LOADING_S

    return {
        "ok": loaded,
        "loaded": loaded,
        "loading": loading,
        "error": state.get("load_error"),
        "cuda": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "base_model_id": state.get("base_model_id"),
        "adapter": state.get("adapter"),
    }


def _split_system(messages: list[ChatMessage] | None) -> tuple[str | None, list[Message]]:
    """Separa el system prompt (el último gana) del resto de la conversación."""
    if not messages:
        return None, []
    system_parts = [m.content for m in messages if m.role == "system"]
    history: list[Message] = [{"role": m.role, "content": m.content} for m in messages if m.role != "system"]
    return (system_parts[-1] if system_parts else None), history


def _generate_within_budget(
    model: Any,
    tokenizer: Any,
    conversation: list[Message],
    system_prompt: str | None,
    req: GenerateRequest,
) -> tuple[str, int]:
    """Recorta el historial como hace el CLI y genera.

    Devuelve `(texto, mensajes_descartados)`. El recorte quita los turnos más
    antiguos hasta que la conversación más `max_new_tokens` caben en la ventana
    del modelo; el último mensaje (el `user` al que hay que responder) no se
    descarta nunca, así que si ni él solo cabe `generate_text` lanza
    `ContextBudgetExceeded` y la petición acaba en 422.
    """
    limit = resolve_context_limit(model, tokenizer)
    trimmed = trim_history_to_budget(
        conversation,
        lambda messages: count_prompt_tokens(tokenizer, messages, system_prompt),
        limit,
        req.max_new_tokens,
    )
    dropped = len(conversation) - len(trimmed)
    if dropped:
        log.info("Historial recortado: %d mensajes descartados para caber en %s tokens", dropped, limit)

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


@app.post("/generate", response_model=GenerateResponse)
async def generate(req: GenerateRequest) -> GenerateResponse:
    if generation_slot is None or not _model_loaded():
        if state.get("loading"):
            detail = "El modelo se está cargando; inténtalo en unos segundos."
        elif state.get("load_error"):
            detail = "El modelo no se pudo cargar; consulta /health."
        else:
            detail = "Modelo no cargado."
        raise HTTPException(status_code=503, detail=detail, headers={"Retry-After": RETRY_AFTER_LOADING_S})

    # Toda la conversación, no sólo el último turno, y el `prompt` -si viene-
    # como turno final del usuario. Enviar los turnos anteriores en `messages`
    # y la pregunta nueva en `prompt` es válido.
    system_prompt, conversation = _split_system(req.messages)
    if req.prompt:
        conversation.append({"role": "user", "content": req.prompt})

    if not any(m["role"] == "user" for m in conversation):
        raise HTTPException(status_code=400, detail="Envía prompt o messages con un mensaje user.")

    # Los papeles tienen que alternar user/assistant y acabar en user. Con una
    # conversación mal formada `apply_chat_template` lanzaba dentro del hilo de
    # generación y la respuesta era un 500 genérico.
    try:
        validate_conversation_roles(conversation)
    except InvalidConversation as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    # El cronómetro empieza aquí, cuando la petición entra, y la espera ocurre
    # en el bucle de eventos sin ocupar un hilo del pool.
    try:
        await asyncio.wait_for(generation_slot.acquire(), timeout=GENERATION_QUEUE_TIMEOUT_S)
    except (asyncio.TimeoutError, TimeoutError):
        raise HTTPException(
            status_code=503,
            detail="El modelo está ocupado; inténtalo de nuevo.",
            headers={"Retry-After": RETRY_AFTER_BUSY_S},
        ) from None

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
        generation_slot.release()

    return GenerateResponse(
        text=text,
        base_model_id=str(state.get("base_model_id")),
        adapter=str(state.get("adapter")) if state.get("adapter") else None,
        trimmed_messages=dropped,
    )
