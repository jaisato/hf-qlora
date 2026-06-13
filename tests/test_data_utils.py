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
