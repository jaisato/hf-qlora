"""Límites de tamaño de las peticiones a /generate.

Estas reglas acotan lo que un cliente puede hacer tokenizar y copiar a la GPU,
así que conviene que estén cubiertas: son el tope de coste por petición.
"""

import pytest
from pydantic import ValidationError

from api.schemas import MAX_MESSAGES, MAX_TOTAL_CHARS, GenerateRequest


def test_rejects_a_conversation_over_the_total_budget():
    """Limitar sólo el número de mensajes no acota el tamaño de la petición.

    50 mensajes de 32.000 caracteres son 1,6 millones de caracteres. Antes de
    admitir varios turnos el máximo efectivo era un solo mensaje, así que sin
    este tope el soporte de conversación multiplicaba por 50 la entrada máxima.
    """
    huge = [{"role": "user", "content": "a" * 32_000} for _ in range(50)]

    with pytest.raises(ValidationError):
        GenerateRequest(messages=huge)


def test_accepts_a_conversation_exactly_at_the_budget():
    GenerateRequest(messages=[{"role": "user", "content": "a" * MAX_TOTAL_CHARS}])


def test_rejects_one_character_over_the_budget():
    with pytest.raises(ValidationError):
        GenerateRequest(
            messages=[
                {"role": "user", "content": "a" * (MAX_TOTAL_CHARS - 1)},
                {"role": "user", "content": "bb"},
            ]
        )


def test_prompt_and_messages_share_one_budget():
    """Las dos formas de entrada acaban en el mismo tokenizador."""
    with pytest.raises(ValidationError):
        GenerateRequest(
            prompt="a" * (MAX_TOTAL_CHARS // 2 + 1),
            messages=[{"role": "user", "content": "b" * (MAX_TOTAL_CHARS // 2 + 1)}],
        )


def test_accepts_an_ordinary_multi_turn_conversation():
    req = GenerateRequest(
        messages=[
            {"role": "system", "content": "Responde en español."},
            {"role": "user", "content": "¿Qué es QLoRA?"},
            {"role": "assistant", "content": "Fine-tuning con LoRA sobre un modelo en 4 bits."},
            {"role": "user", "content": "¿Y cuánta VRAM necesito?"},
        ]
    )
    assert len(req.messages) == 4


def test_message_count_is_still_capped():
    with pytest.raises(ValidationError):
        GenerateRequest(
            messages=[{"role": "user", "content": "x"} for _ in range(MAX_MESSAGES + 1)]
        )


def test_max_new_tokens_stays_bounded():
    """El otro extremo del coste: lo que se genera, no lo que entra."""
    with pytest.raises(ValidationError):
        GenerateRequest(prompt="hola", max_new_tokens=100_000)
