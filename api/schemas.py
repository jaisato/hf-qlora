"""Esquemas de petición y respuesta de la API.

Viven aparte de `api/app.py` a propósito: ese módulo importa `torch` y carga el
modelo al arrancar, así que probar estas validaciones -que son aritmética sobre
los campos de la petición- exigía toda la pila de ML y una GPU. Aquí no hay
dependencias pesadas, de modo que las reglas de tamaño se pueden verificar en
CI.
"""

from __future__ import annotations

import logging
import math
import os
from typing import Literal

from pydantic import BaseModel, Field, model_validator

log = logging.getLogger("api")


def env_float(name: str, default: float, *, minimum: float | None = None) -> float:
    """Lee un número de coma flotante del entorno; ante un valor inválido avisa y usa `default`.

    `float(os.getenv(...))` a pelo convertía un `GENERATION_QUEUE_TIMEOUT_S=60s`
    en un `ValueError` al importar el módulo, es decir, en un servidor que no
    arranca sin decir qué variable era.
    """
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or (minimum is not None and value < minimum):
        floor = f" >= {minimum}" if minimum is not None else ""
        log.warning("Ignorando %s=%r: se esperaba un número%s; se usa %s", name, raw, floor, default)
        return default
    return value


def env_int(name: str, default: int, *, minimum: int | None = None) -> int:
    """Lee un entero del entorno; ante un valor inválido avisa y usa `default`."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        log.warning("Ignorando %s=%r: se esperaba un entero; se usa %s", name, raw, default)
        return default
    if minimum is not None and value < minimum:
        log.warning("Ignorando %s=%r: se esperaba un entero >= %s; se usa %s", name, raw, minimum, default)
        return default
    return value


# Both request shapes feed the same tokenizer, so they share one ceiling.
MAX_TEXT_CHARS = 32_000

# Cuánto espera una petición a que el modelo quede libre antes de rendirse.
# Sólo se genera de una en una (la GPU no da para más), así que la cola es
# real; lo que no puede ser es ilimitada. 0 es válido: sin cola.
GENERATION_QUEUE_TIMEOUT_S = env_float("GENERATION_QUEUE_TIMEOUT_S", 60.0, minimum=0.0)

# Tope de mensajes por petición: el historial completo se tokeniza y se copia a
# la GPU, así que una conversación arbitrariamente larga es una vía sencilla
# para agotar la memoria del dispositivo.
MAX_MESSAGES = 50

# Tope del tamaño TOTAL de la conversación.
#
# Limitar sólo el número de mensajes no acota nada: 50 mensajes de 32.000
# caracteres son 1,6 millones de caracteres, y ahora el historial entero llega
# al tokenizador y de ahí a la GPU. Antes de admitir varios turnos, el máximo
# efectivo era un único mensaje -32.000 caracteres-, así que sin este límite el
# soporte de conversación multiplicaba por 50 el tamaño máximo de entrada.
#
# El tope se mantiene por tanto en el mismo valor que ya regía: añadir contexto
# de conversación no debe ampliar lo que un cliente puede hacer gastar al
# servidor. `max_new_tokens` está acotado aparte (<= 4096), de modo que el coste
# total por petición queda limitado por los dos extremos.
MAX_TOTAL_CHARS = env_int("MAX_TOTAL_CHARS", MAX_TEXT_CHARS, minimum=1)

# Tope del cuerpo HTTP en bytes, que se aplica antes de que nadie lo lea.
#
# Los dos topes de arriba acotan la petición ya validada, pero FastAPI lee el
# cuerpo entero en memoria y lo decodifica como JSON *antes* de resolver las
# dependencias de la ruta: antes que `require_api_key` y antes que pydantic.
# Sin este tope, cualquiera que llegase al puerto -con API_KEY o sin ella- podía
# mandar cientos de megas que el proceso guardaba y parseaba enteros para acabar
# respondiendo 401 o 422, y unas pocas peticiones así a la vez dejan sin RAM al
# proceso que tiene el modelo cargado. Pasado el tope la respuesta es 413.
#
# El valor por defecto deja pasar cualquier petición que el esquema admita: 12
# bytes por carácter es el peor caso del JSON (un carácter fuera del plano
# básico escapado como par sustituto, `😀`, que `len()` cuenta como
# uno), y el MiB de más cubre claves, sobres de los mensajes y los campos de
# OpenAI que se ignoran (`tools`, `response_format`...). Crece solo si se sube
# MAX_TOTAL_CHARS.
MAX_BODY_BYTES = env_int("MAX_BODY_BYTES", 12 * MAX_TOTAL_CHARS + 1024 * 1024, minimum=1)


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"] = "user"
    content: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)


class GenerateRequest(BaseModel):
    # The same ceiling as ChatMessage.content: `prompt` is the other documented
    # way in, and leaving it unbounded means an oversized request is tokenised
    # and copied to the device regardless of the limit on the chat form.
    prompt: str | None = Field(default=None, max_length=MAX_TEXT_CHARS, description="Prompt simple de usuario.")
    # Acotado: ahora que la conversación entera llega al modelo, el número de
    # mensajes multiplica el coste de tokenización de cada petición.
    messages: list[ChatMessage] | None = Field(
        default=None,
        max_length=MAX_MESSAGES,
        description="Mensajes tipo chat. Se envía la conversación completa al modelo.",
    )
    # Bounded on purpose: these land straight in model.generate(). An
    # unbounded max_new_tokens lets one request hold the generation lock - and
    # the GPU - for as long as it likes, and out-of-range sampling values make
    # transformers raise deep in the stack instead of returning a 422.
    max_new_tokens: int = Field(default=256, ge=1, le=4096)
    # ge, not gt: generate_text() treats a non-positive temperature as the
    # request for greedy decoding (do_sample=False), so 0 is a supported
    # value rather than an invalid one. Negatives stay rejected.
    temperature: float = Field(default=0.7, ge=0.0, le=5.0)
    # Validated conditionally below: 0 is only meaningful when sampling is off.
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.05, gt=0.0, le=5.0)

    @model_validator(mode="after")
    def _top_p_requires_sampling(self) -> GenerateRequest:
        # generate_text() drops top_p entirely when temperature is 0, so
        # top_p=0 is a valid part of a greedy request and used to be accepted.
        # With sampling on it is meaningless, and transformers would raise deep
        # in the stack, so it stays rejected there.
        if self.top_p == 0.0 and self.temperature > 0.0:
            raise ValueError("top_p must be greater than 0 unless temperature is 0 (greedy decoding)")

        return self

    @model_validator(mode="after")
    def _total_size_within_budget(self) -> GenerateRequest:
        """Acota el tamaño agregado de la petición, no sólo el de cada parte.

        `prompt` y cada `content` ya están limitados de forma individual, pero lo
        que se tokeniza y se copia al dispositivo es la suma. Se cuenta aquí, en
        la validación, para que una petición demasiado grande se rechace con un
        422 antes de tocar el modelo o de entrar en la cola de generación.
        """
        total = len(self.prompt or "")

        if self.messages:
            total += sum(len(m.content) for m in self.messages)

        if total > MAX_TOTAL_CHARS:
            raise ValueError(f"la conversación suma {total} caracteres y el máximo es {MAX_TOTAL_CHARS}")

        return self


class GenerateResponse(BaseModel):
    text: str
    base_model_id: str
    adapter: str | None
    # Mensajes del historial que hubo que descartar para que la conversación
    # cupiera en la ventana de contexto (los más antiguos primero, como en el
    # CLI). 0 si se envió tal cual llegó.
    trimmed_messages: int = 0


def _total_chars(messages: list[ChatMessage], prompt: str = "") -> int:
    return len(prompt) + sum(len(message.content) for message in messages)


class ChatCompletionRequest(BaseModel):
    """El subconjunto de `POST /v1/chat/completions` de OpenAI que se sirve.

    Se admiten `model`, `messages`, `max_tokens` / `max_completion_tokens`,
    `temperature`, `top_p` y `stream`. Los campos que OpenAI acepta y aquí no
    cambian nada (`stop`, `seed`, `logprobs`, `tools`, `presence_penalty`,
    `frequency_penalty`...) se **ignoran**: rechazarlos rompería a clientes que
    los mandan por defecto, y fingir que se aplican sería peor. `n` sí se
    rechaza por encima de 1, porque devolver una sola respuesta cuando se piden
    varias es un resultado distinto del pedido, no un matiz.
    """

    # `extra="ignore"` (el de por defecto en pydantic) es deliberado: ver arriba.
    model: str | None = None
    messages: list[ChatMessage] = Field(min_length=1, max_length=MAX_MESSAGES)
    # OpenAI renombró `max_tokens` a `max_completion_tokens`; se admiten los dos.
    max_tokens: int | None = Field(default=None, ge=1, le=4096)
    max_completion_tokens: int | None = Field(default=None, ge=1, le=4096)
    temperature: float = Field(default=0.7, ge=0.0, le=5.0)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    n: int = Field(default=1, ge=1, le=1, description="Sólo se admite una respuesta por petición.")
    stream: bool = False

    @model_validator(mode="after")
    def _within_budget(self) -> ChatCompletionRequest:
        total = _total_chars(self.messages)
        if total > MAX_TOTAL_CHARS:
            raise ValueError(f"la conversación suma {total} caracteres y el máximo es {MAX_TOTAL_CHARS}")
        if self.top_p == 0.0 and self.temperature > 0.0:
            raise ValueError("top_p must be greater than 0 unless temperature is 0 (greedy decoding)")
        return self

    def to_generate_request(self) -> GenerateRequest:
        """La misma petición en el formato propio, que es el que sirve la API."""
        return GenerateRequest(
            messages=self.messages,
            max_new_tokens=self.max_completion_tokens or self.max_tokens or 256,
            temperature=self.temperature,
            top_p=self.top_p,
        )


class ChatCompletionUsage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletionMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str


class ChatCompletionChoice(BaseModel):
    index: int = 0
    message: ChatCompletionMessage
    # "stop" cuando el modelo terminó solo; "length" cuando se agotó
    # max_tokens, que es lo que un cliente necesita para saber si continuar.
    finish_reason: Literal["stop", "length"] = "stop"


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: ChatCompletionUsage
