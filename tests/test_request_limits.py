"""Límites de tamaño de las peticiones a /generate.

Estas reglas acotan lo que un cliente puede hacer tokenizar y copiar a la GPU,
así que conviene que estén cubiertas: son el tope de coste por petición.
"""

import json

import pytest
from pydantic import ValidationError

from api.schemas import MAX_BODY_BYTES, MAX_MESSAGES, MAX_TOTAL_CHARS, GenerateRequest

JSON = {"Content-Type": "application/json"}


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
        GenerateRequest(messages=[{"role": "user", "content": "x"} for _ in range(MAX_MESSAGES + 1)])


def test_max_new_tokens_stays_bounded():
    """El otro extremo del coste: lo que se genera, no lo que entra."""
    with pytest.raises(ValidationError):
        GenerateRequest(prompt="hola", max_new_tokens=100_000)


class TestBodySizeLimit:
    """El tope de bytes del cuerpo HTTP (`MAX_BODY_BYTES`).

    FastAPI lee el cuerpo entero y lo decodifica como JSON antes de resolver
    las dependencias de la ruta, así que los topes del esquema -y la propia
    `API_KEY`- llegaban después de haber guardado en memoria lo que el cliente
    quisiera mandar. Este tope corta antes de leer.
    """

    @staticmethod
    def oversized() -> bytes:
        return b'{"prompt": "' + b"a" * MAX_BODY_BYTES + b'"}'

    def test_the_worst_case_body_the_schema_admits_is_served(self, client):
        """Cada carácter un par sustituto escapado (12 bytes): lo que `json.dumps` hace por defecto."""
        body = json.dumps({"prompt": "\U0001f600" * MAX_TOTAL_CHARS, "max_new_tokens": 4})

        assert len(body.encode("utf-8")) > 12 * MAX_TOTAL_CHARS
        assert client.post("/generate", content=body, headers=JSON).status_code == 200

    def test_an_oversized_body_is_a_413(self, client):
        response = client.post("/generate", content=self.oversized(), headers=JSON)

        assert response.status_code == 413

    @pytest.mark.parametrize("path", ["/generate", "/generate/stream", "/v1/chat/completions"])
    def test_the_limit_runs_before_the_api_key(self, client, monkeypatch, path):
        """Sin clave, el cuerpo enorme ni se lee: 413, no un 401 después de leerlo entero."""
        monkeypatch.setenv("API_KEY", "clave-de-prueba")

        response = client.post(path, content=self.oversized(), headers=JSON)

        assert response.status_code == 413

    @staticmethod
    def chunks():
        """Un cuerpo por trozos y sin `Content-Length`: no hay nada que mirar por adelantado."""
        yield b'{"messages": [{"role": "user", "content": "'
        sent = 0
        while sent <= MAX_BODY_BYTES:
            yield b"a" * 65536
            sent += 65536
        yield b'"}]}'

    def test_a_chunked_body_is_counted_as_it_arrives(self, client):
        response = client.post("/generate", content=self.chunks(), headers=JSON)

        assert response.status_code == 413

    def test_a_chunked_413_on_v1_comes_in_the_openai_envelope(self, client):
        """Con `Content-Length` responde Starlette en texto plano; por trozos, el manejador de /v1."""
        response = client.post("/v1/chat/completions", content=self.chunks(), headers=JSON)

        assert response.status_code == 413
        assert response.json()["error"] == {
            "message": "Content Too Large",
            "type": "invalid_request_error",
            "code": 413,
        }

    def test_extra_fields_within_the_limit_are_still_ignored(self, client):
        """Los clientes de OpenAI mandan campos que aquí no se usan; caben de sobra."""
        body = {
            "messages": [{"role": "user", "content": "hola"}],
            "max_tokens": 4,
            "tools": [{"type": "function", "function": {"name": "f", "description": "x" * 200_000}}],
        }

        assert client.post("/v1/chat/completions", json=body).status_code == 200
