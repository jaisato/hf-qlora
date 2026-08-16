"""Esquemas de petición y respuesta de la API.

Viven aparte de `api/app.py` a propósito: ese módulo importa `torch` y carga el
modelo al arrancar, así que probar estas validaciones -que son aritmética sobre
los campos de la petición- exigía toda la pila de ML y una GPU. Aquí no hay
dependencias pesadas, de modo que las reglas de tamaño se pueden verificar en
CI.
"""

from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, Field, model_validator


# Both request shapes feed the same tokenizer, so they share one ceiling.
MAX_TEXT_CHARS = 32_000

# Cuánto espera una petición a que el modelo quede libre antes de rendirse.
# Sólo se genera de una en una (la GPU no da para más), así que la cola es
# real; lo que no puede ser es ilimitada.
GENERATION_QUEUE_TIMEOUT_S = float(os.getenv("GENERATION_QUEUE_TIMEOUT_S", "60"))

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
MAX_TOTAL_CHARS = int(os.getenv("MAX_TOTAL_CHARS", str(MAX_TEXT_CHARS)))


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
    def _top_p_requires_sampling(self) -> "GenerateRequest":
        # generate_text() drops top_p entirely when temperature is 0, so
        # top_p=0 is a valid part of a greedy request and used to be accepted.
        # With sampling on it is meaningless, and transformers would raise deep
        # in the stack, so it stays rejected there.
        if self.top_p == 0.0 and self.temperature > 0.0:
            raise ValueError("top_p must be greater than 0 unless temperature is 0 (greedy decoding)")

        return self

    @model_validator(mode="after")
    def _total_size_within_budget(self) -> "GenerateRequest":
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
            raise ValueError(
                f"la conversación suma {total} caracteres y el máximo es {MAX_TOTAL_CHARS}"
            )

        return self


class GenerateResponse(BaseModel):
    text: str
    base_model_id: str
    adapter: str | None
