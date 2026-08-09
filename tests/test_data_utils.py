from src.data_utils import split_messages_to_prompt_completion, to_prompt_completion


def test_instruction_input_output_to_prompt_completion():
    row = {
        "instruction": "Resume",
        "input": "Texto",
        "output": "Resumen",
    }
    out = to_prompt_completion(row, system_prompt="Sistema")
    assert out["prompt"][0]["role"] == "system"
    assert out["prompt"][1]["role"] == "user"
    assert out["completion"][0]["role"] == "assistant"
    assert "Resumen" in out["completion"][0]["content"]


def test_split_messages_uses_last_assistant():
    messages = [
        {"role": "user", "content": "Hola"},
        {"role": "assistant", "content": "Hola"},
        {"role": "user", "content": "Adiós"},
        {"role": "assistant", "content": "Adiós"},
    ]
    out = split_messages_to_prompt_completion(messages)
    assert len(out["prompt"]) == 3
    assert out["completion"][0]["content"] == "Adiós"


def test_prompt_completion_string():
    out = to_prompt_completion({"prompt": "Pregunta", "completion": "Respuesta"})
    assert out["prompt"][0]["role"] == "user"
    assert out["completion"][0]["role"] == "assistant"


def test_completion_excludes_turns_after_the_last_assistant():
    """A conversation may end on a user turn; only the assistant reply is the target."""
    messages = [
        {"role": "user", "content": "Hola"},
        {"role": "assistant", "content": "Respuesta"},
        {"role": "user", "content": "Turno colgante"},
    ]
    out = split_messages_to_prompt_completion(messages)

    assert out["completion"] == [{"role": "assistant", "content": "Respuesta"}]
    assert all(m["role"] != "assistant" for m in out["prompt"])


def test_completion_is_a_single_assistant_turn():
    messages = [
        {"role": "user", "content": "Hola"},
        {"role": "assistant", "content": "Uno"},
        {"role": "user", "content": "Y?"},
        {"role": "assistant", "content": "Dos"},
    ]
    out = split_messages_to_prompt_completion(messages)

    assert len(out["completion"]) == 1
    assert out["completion"][0]["content"] == "Dos"
    assert len(out["prompt"]) == 3
