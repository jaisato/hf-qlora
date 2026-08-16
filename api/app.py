from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException, Response, status
from starlette.concurrency import run_in_threadpool

from api.schemas import (
    GENERATION_QUEUE_TIMEOUT_S,
    GenerateRequest,
    GenerateResponse,
)
from src.chat import ContextBudgetExceeded
from src.infer import generate_text
from src.model_loader import load_model_for_inference

state: dict[str, object] = {}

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


def _env_bool(name: str, default: bool = True) -> bool:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global generation_slot
    # Se crea dentro del lifespan para que quede ligado al bucle que atiende
    # las peticiones.
    generation_slot = asyncio.Semaphore(1)

    base_model_id = os.getenv("BASE_MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")
    adapter = os.getenv("ADAPTER_DIR_OR_REPO", "outputs/qwen15b_qlora_asus/final_adapter")
    use_4bit = _env_bool("API_USE_4BIT", True)

    model, tokenizer = load_model_for_inference(
        base_model_id=base_model_id,
        adapter_dir_or_repo=adapter,
        use_4bit=use_4bit,
        trust_remote_code=_env_bool("TRUST_REMOTE_CODE", False),
        mixed_precision=os.getenv("MIXED_PRECISION", "auto"),
        attn_implementation=os.getenv("ATTN_IMPLEMENTATION", "sdpa"),
    )
    state["model"] = model
    state["tokenizer"] = tokenizer
    state["base_model_id"] = base_model_id
    state["adapter"] = adapter
    yield
    state.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


app = FastAPI(
    title="HF QLoRA Local API",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health(response: Response):
    loaded = "model" in state and "tokenizer" in state

    # `ok` era siempre True, incluso sin modelo cargado. Una sonda de readiness
    # daba por buena la instancia y el balanceador le mandaba tráfico que sólo
    # podía responder 503, así que el arranque (que tarda: hay que cargar los
    # pesos) parecía un fallo del servicio. Ahora el estado del modelo se
    # refleja en el código de respuesta.
    if not loaded:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return {
        "ok": loaded,
        "loaded": loaded,
        "cuda": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "base_model_id": state.get("base_model_id"),
        "adapter": state.get("adapter"),
    }


@app.post("/generate", response_model=GenerateResponse)
async def generate(req: GenerateRequest):
    if "model" not in state or "tokenizer" not in state or generation_slot is None:
        raise HTTPException(status_code=503, detail="Modelo no cargado.")

    system_prompt: str | None = None
    prompt = req.prompt
    history: list[dict] | None = None

    if req.messages:
        system_parts = [m.content for m in req.messages if m.role == "system"]
        system_prompt = system_parts[-1] if system_parts else None

        # Toda la conversación, no sólo el último turno. Antes se enviaba
        # `user_parts[-1]` y se descartaban los mensajes anteriores y las
        # respuestas del asistente, de modo que el endpoint anunciaba una
        # interfaz de chat pero se comportaba como si cada petición fuera la
        # primera: las preguntas de seguimiento ("¿y en el segundo caso?") no
        # tenían contexto al que referirse.
        history = [
            {"role": m.role, "content": m.content}
            for m in req.messages
            if m.role != "system"
        ]

        if not any(m["role"] == "user" for m in history):
            history = None

    if not history and not prompt:
        raise HTTPException(status_code=400, detail="Envía prompt o messages con un mensaje user.")

    # El cronómetro empieza aquí, cuando la petición entra, y la espera ocurre
    # en el bucle de eventos sin ocupar un hilo del pool.
    try:
        await asyncio.wait_for(
            generation_slot.acquire(), timeout=GENERATION_QUEUE_TIMEOUT_S
        )
    except (asyncio.TimeoutError, TimeoutError):
        raise HTTPException(
            status_code=503,
            detail="El modelo está ocupado; inténtalo de nuevo.",
            headers={"Retry-After": "5"},
        )

    try:
        # Ya tiene turno: ahora sí se ocupa un hilo, y sólo uno.
        text = await run_in_threadpool(
            generate_text,
            state["model"],
            state["tokenizer"],
            # Se pasan los dos. Con `prompt if not history else None` un cliente
            # que enviara los turnos anteriores en `messages` y la pregunta
            # nueva en `prompt` perdía la pregunta: el modelo respondía al
            # último turno del historial. `build_chat_messages` añade el prompt
            # después del historial, que es justo lo que se espera.
            prompt=prompt,
            system_prompt=system_prompt,
            history=history,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
            repetition_penalty=req.repetition_penalty,
        )
    except ContextBudgetExceeded as exc:
        # El tope de caracteres no puede garantizar esto: lo comprueba
        # `generate_text` con el tokenizador delante. Es culpa de la petición,
        # así que 422 y no 500, y el mensaje dice cuánto sobra.
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        # En un `try/finally`: si `generate_text` lanza (OOM de CUDA es el caso
        # habitual), el turno debe liberarse igualmente o el proceso queda
        # inservible y todas las peticiones siguientes agotan la espera.
        generation_slot.release()

    return GenerateResponse(
        text=text,
        base_model_id=str(state.get("base_model_id")),
        adapter=str(state.get("adapter")) if state.get("adapter") else None,
    )
