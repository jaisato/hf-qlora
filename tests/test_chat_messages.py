import pytest

from src.chat import build_chat_messages


def test_single_turn_prompt():
    out = build_chat_messages(prompt="Hola", system_prompt="Sistema")
    assert [m["role"] for m in out] == ["system", "user"]
    assert out[-1]["content"] == "Hola"


def test_history_is_preserved():
    """El fallo original: sólo llegaba al modelo el último mensaje de usuario.

    Los turnos anteriores y las respuestas del asistente se descartaban, así que
    una pregunta de seguimiento no tenía contexto al que referirse.
    """
    history = [
        {"role": "user", "content": "¿Capital de Francia?"},
        {"role": "assistant", "content": "París."},
        {"role": "user", "content": "¿Y su población?"},
    ]
    out = build_chat_messages(system_prompt="Sistema", history=history)

    assert [m["role"] for m in out] == ["system", "user", "assistant", "user"]
    assert out[1]["content"] == "¿Capital de Francia?"
    assert out[2]["content"] == "París."
    assert out[3]["content"] == "¿Y su población?"


def test_explicit_system_prompt_wins_over_history_system():
    history = [
        {"role": "system", "content": "Sistema del historial"},
        {"role": "user", "content": "Hola"},
    ]
    out = build_chat_messages(system_prompt="Sistema explícito", history=history)

    systems = [m for m in out if m["role"] == "system"]
    assert len(systems) == 1
    assert systems[0]["content"] == "Sistema explícito"


def test_history_system_kept_when_no_explicit_system():
    history = [
        {"role": "system", "content": "Sistema del historial"},
        {"role": "user", "content": "Hola"},
    ]
    out = build_chat_messages(history=history)

    assert [m["role"] for m in out] == ["system", "user"]


def test_prompt_appended_after_history():
    history = [
        {"role": "user", "content": "Primero"},
        {"role": "assistant", "content": "Vale"},
    ]
    out = build_chat_messages(prompt="Segundo", history=history)

    assert [m["content"] for m in out] == ["Primero", "Vale", "Segundo"]


def test_requires_a_user_message():
    with pytest.raises(ValueError):
        build_chat_messages(system_prompt="Sólo sistema")

    with pytest.raises(ValueError):
        build_chat_messages()
