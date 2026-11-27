"""Autenticación opcional de la API con `API_KEY`.

Sin la variable la API sigue abierta, como siempre: el puerto se publica en
127.0.0.1. Con ella, las rutas que generan exigen `Authorization: Bearer`, que
es la cabecera que ya mandan los clientes de OpenAI con su `api_key`.
"""

from __future__ import annotations

import pytest

KEY = "s3creta-de-prueba"
GENERATION_ROUTES = [
    ("/generate", {"prompt": "hola", "max_new_tokens": 4}),
    ("/generate/stream", {"prompt": "hola", "max_new_tokens": 4}),
    ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hola"}], "max_tokens": 4}),
]


@pytest.fixture
def with_key(monkeypatch):
    monkeypatch.setenv("API_KEY", KEY)


class TestWithoutApiKey:
    def test_health_shows_the_details(self, client, monkeypatch):
        monkeypatch.delenv("API_KEY", raising=False)

        assert "base_model_id" in client.get("/health").json()

    @pytest.mark.parametrize(("path", "body"), GENERATION_ROUTES, ids=lambda v: v if isinstance(v, str) else "")
    def test_the_api_stays_open(self, client, monkeypatch, path, body):
        monkeypatch.delenv("API_KEY", raising=False)

        assert client.post(path, json=body).status_code == 200

    def test_a_blank_key_is_no_key(self, client, monkeypatch):
        monkeypatch.setenv("API_KEY", "   ")

        assert client.post("/generate", json={"prompt": "hola"}).status_code == 200


@pytest.mark.usefixtures("with_key")
class TestWithApiKey:
    @pytest.mark.parametrize(("path", "body"), GENERATION_ROUTES, ids=lambda v: v if isinstance(v, str) else "")
    def test_the_right_bearer_token_is_served(self, client, path, body):
        response = client.post(path, json=body, headers={"Authorization": f"Bearer {KEY}"})

        assert response.status_code == 200

    @pytest.mark.parametrize(("path", "body"), GENERATION_ROUTES, ids=lambda v: v if isinstance(v, str) else "")
    @pytest.mark.parametrize(
        "headers",
        [{}, {"Authorization": "Bearer otra"}, {"Authorization": KEY}, {"Authorization": f"Basic {KEY}"}],
        ids=["missing", "wrong", "no-scheme", "basic"],
    )
    def test_anything_else_is_a_401(self, client, path, body, headers):
        response = client.post(path, json=body, headers=headers)

        assert response.status_code == 401
        assert response.headers["WWW-Authenticate"] == "Bearer"

    def test_a_non_ascii_key_sent_in_utf8_is_served(self, client, monkeypatch):
        """La clave correcta daba 401: Starlette decodifica la cabecera como latin-1 y se
        comparaba el mojibake recodificado en UTF-8 con la clave en UTF-8."""
        monkeypatch.setenv("API_KEY", "clave-ñ-2026")

        def status_with(raw: bytes) -> int:
            headers = {"Authorization": b"Bearer " + raw}
            return client.post("/generate", json={"prompt": "hola"}, headers=headers).status_code

        assert status_with("clave-ñ-2026".encode()) == 200
        assert status_with("clave-ñ-2026".encode("latin-1")) == 200
        assert status_with(b"clave-n-2026") == 401
        assert status_with("clave-ñ-2027".encode()) == 401

    @pytest.mark.parametrize("key", ["clave-està", "clave-Å"])
    def test_a_non_ascii_key_ending_in_a_latin1_space_byte_is_served(self, client, monkeypatch, key):
        """«à» y «Å» acaban en los bytes 0xA0 y 0x85 en UTF-8, que en latin-1 son NBSP y NEL:
        el `strip()` de la cadena se los comía y la clave correcta daba 401."""
        monkeypatch.setenv("API_KEY", key)
        headers = {"Authorization": b"Bearer " + key.encode()}

        assert client.post("/generate", json={"prompt": "hola"}, headers=headers).status_code == 200

    def test_the_scheme_is_case_insensitive(self, client):
        response = client.post("/generate", json={"prompt": "hola"}, headers={"Authorization": f"bearer {KEY}"})

        assert response.status_code == 200

    def test_the_401_comes_before_the_body_is_validated(self, client):
        """Sin clave no se describe el esquema: 401, no el 422 de pydantic."""
        response = client.post("/generate", json={"max_new_tokens": -1})

        assert response.status_code == 401

    def test_the_v1_401_uses_the_openai_envelope(self, client):
        response = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hola"}]})

        assert response.status_code == 401
        error = response.json()["error"]
        assert error["code"] == 401
        assert error["type"] == "invalid_request_error"
        assert "API_KEY" in error["message"]

    def test_outside_v1_the_401_keeps_the_fastapi_shape(self, client):
        response = client.post("/generate", json={"prompt": "hola"})

        assert "detail" in response.json()

    def test_health_stays_open_for_the_compose_healthcheck(self, client):
        assert client.get("/health").status_code == 200

    def test_health_without_the_key_hides_the_details(self, client):
        body = client.get("/health").json()

        assert body == {"ok": True, "loaded": True, "loading": False}

    def test_health_with_the_key_shows_the_details(self, client):
        body = client.get("/health", headers={"Authorization": f"Bearer {KEY}"}).json()

        assert body["ok"] is True
        assert {"error", "cuda", "gpu", "base_model_id", "adapter"} <= body.keys()

    def test_an_unknown_v1_route_also_gets_the_openai_envelope(self, client):
        response = client.post("/v1/completions", json={})

        assert response.status_code == 404
        assert response.json()["error"]["code"] == 404
