from __future__ import annotations

import os
import threading
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException, Response, status

from api.schemas import (
    GENERATION_QUEUE_TIMEOUT_S,
    GenerateRequest,
    GenerateResponse,
)
from src.chat import ContextBudgetExceeded
from src.infer import generate_text
from src.model_loader import load_model_for_inference

state: dict[str, object] = {}
generation_lock = threading.Lock()


def _env_bool(name: str, default: bool = True) -> bool:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


@asynccontextmanager
async def lifespan(app: FastAPI):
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
def generate(req: GenerateRequest):
    if "model" not in state or "tokenizer" not in state:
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

    # `with generation_lock` esperaba indefinidamente. FastAPI ejecuta los
    # endpoints síncronos en un pool de hilos, así que bajo carga se acumulaban
    # peticiones bloqueadas en el lock, cada una reteniendo un hilo y una
    # conexión, sin límite ni aviso: el cliente se quedaba colgado en lugar de
    # recibir una respuesta. Con un tiempo máximo de espera, la petición que no
    # entra a tiempo se rechaza y el cliente puede reintentar.
    acquired = generation_lock.acquire(timeout=GENERATION_QUEUE_TIMEOUT_S)
    if not acquired:
        raise HTTPException(
            status_code=503,
            detail="El modelo está ocupado; inténtalo de nuevo.",
            headers={"Retry-After": "5"},
        )

    try:
        text = generate_text(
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
        # habitual), el lock debe liberarse igualmente o el proceso queda
        # inservible y todas las peticiones siguientes agotan la espera.
        generation_lock.release()

    return GenerateResponse(
        text=text,
        base_model_id=str(state.get("base_model_id")),
        adapter=str(state.get("adapter")) if state.get("adapter") else None,
    )
