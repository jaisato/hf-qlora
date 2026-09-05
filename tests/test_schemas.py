"""Validación de los campos de /generate y lectura segura de la configuración por entorno."""

from __future__ import annotations

import logging

import pytest
from pydantic import ValidationError

from api.schemas import ChatMessage, GenerateRequest, GenerateResponse, env_float, env_int


class TestGenerateRequest:
    def test_defaults(self):
        req = GenerateRequest(prompt="hola")
        assert req.max_new_tokens == 256
        assert req.temperature == 0.7
        assert req.top_p == 0.9
        assert req.repetition_penalty == 1.05
        assert req.messages is None

    @pytest.mark.parametrize("temperature", [-0.1, 5.1])
    def test_temperature_is_bounded(self, temperature):
        with pytest.raises(ValidationError):
            GenerateRequest(prompt="hola", temperature=temperature)

    def test_temperature_zero_means_greedy_and_allows_top_p_zero(self):
        req = GenerateRequest(prompt="hola", temperature=0.0, top_p=0.0)
        assert req.temperature == 0.0

    def test_top_p_zero_is_rejected_when_sampling(self):
        with pytest.raises(ValidationError, match="top_p"):
            GenerateRequest(prompt="hola", temperature=0.7, top_p=0.0)

    @pytest.mark.parametrize("top_p", [-0.1, 1.1])
    def test_top_p_is_bounded(self, top_p):
        with pytest.raises(ValidationError):
            GenerateRequest(prompt="hola", top_p=top_p)

    @pytest.mark.parametrize("penalty", [0.0, -1.0, 5.5])
    def test_repetition_penalty_is_bounded(self, penalty):
        with pytest.raises(ValidationError):
            GenerateRequest(prompt="hola", repetition_penalty=penalty)

    @pytest.mark.parametrize("max_new_tokens", [0, -5, 4097])
    def test_max_new_tokens_is_bounded(self, max_new_tokens):
        with pytest.raises(ValidationError):
            GenerateRequest(prompt="hola", max_new_tokens=max_new_tokens)

    def test_prompt_alone_may_be_omitted_when_messages_are_given(self):
        req = GenerateRequest(messages=[{"role": "user", "content": "hola"}])
        assert req.prompt is None


class TestChatMessage:
    def test_default_role_is_user(self):
        assert ChatMessage(content="hola").role == "user"

    def test_unknown_roles_are_rejected(self):
        with pytest.raises(ValidationError):
            ChatMessage(role="tool", content="hola")

    def test_empty_content_is_rejected(self):
        with pytest.raises(ValidationError):
            ChatMessage(content="")


class TestGenerateResponse:
    def test_trimmed_messages_defaults_to_zero(self):
        body = GenerateResponse(text="x", base_model_id="m", adapter=None)
        assert body.trimmed_messages == 0


class TestEnvParsing:
    """`float(os.getenv(...))` sin guardas tumbaba el servidor al importar el módulo."""

    def test_unset_or_blank_gives_the_default(self, monkeypatch):
        monkeypatch.delenv("X_FLOAT", raising=False)
        assert env_float("X_FLOAT", 60.0) == 60.0
        monkeypatch.setenv("X_FLOAT", "   ")
        assert env_float("X_FLOAT", 60.0) == 60.0
        monkeypatch.delenv("X_INT", raising=False)
        assert env_int("X_INT", 32_000) == 32_000

    def test_valid_values_are_parsed(self, monkeypatch):
        monkeypatch.setenv("X_FLOAT", " 12.5 ")
        assert env_float("X_FLOAT", 60.0) == 12.5
        monkeypatch.setenv("X_INT", " 64000 ")
        assert env_int("X_INT", 32_000) == 64_000

    @pytest.mark.parametrize("raw", ["60s", "abc", "nan", "inf", "-1"])
    def test_garbage_floats_fall_back_to_the_default_with_a_warning(self, monkeypatch, caplog, raw):
        monkeypatch.setenv("X_FLOAT", raw)
        with caplog.at_level(logging.WARNING, logger="api"):
            assert env_float("X_FLOAT", 60.0, minimum=0.0) == 60.0
        assert "X_FLOAT" in caplog.text

    @pytest.mark.parametrize("raw", ["32k", "1.5", "0", "-3"])
    def test_garbage_ints_fall_back_to_the_default_with_a_warning(self, monkeypatch, caplog, raw):
        monkeypatch.setenv("X_INT", raw)
        with caplog.at_level(logging.WARNING, logger="api"):
            assert env_int("X_INT", 32_000, minimum=1) == 32_000
        assert "X_INT" in caplog.text

    def test_zero_is_a_valid_timeout(self, monkeypatch):
        monkeypatch.setenv("X_FLOAT", "0")
        assert env_float("X_FLOAT", 60.0, minimum=0.0) == 0.0
