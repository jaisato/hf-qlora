from __future__ import annotations

from typing import Any


def _clean(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _prepend_system(prompt: list[dict[str, str]], system_prompt: str | None) -> list[dict[str, str]]:
    if not system_prompt:
        return prompt
    if prompt and prompt[0].get("role") == "system":
        return prompt
    return [{"role": "system", "content": system_prompt}] + prompt


def _as_chat_message_list(value: Any, role: str) -> list[dict[str, str]]:
    if isinstance(value, list):
        return value
    return [{"role": role, "content": _clean(value)}]


def split_messages_to_prompt_completion(
    messages: list[dict[str, Any]],
    system_prompt: str | None = None,
) -> dict[str, Any]:
    if not messages:
        raise ValueError("El campo messages está vacío.")
    last_assistant_idx = None
    for idx, msg in enumerate(messages):
        if msg.get("role") == "assistant":
            last_assistant_idx = idx
    if last_assistant_idx is None:
        raise ValueError("El campo messages debe contener al menos un mensaje assistant.")

    # The completion is the last assistant turn and nothing else. Slicing to
    # the end instead swept up any trailing turns - a conversation ending on a
    # user message would train the model to emit that user turn as part of its
    # own answer.
    prompt = messages[:last_assistant_idx]
    completion = [messages[last_assistant_idx]]
    prompt = _prepend_system(prompt, system_prompt)
    return {"prompt": prompt, "completion": completion}


def to_prompt_completion(example: dict[str, Any], system_prompt: str | None = None) -> dict[str, Any]:
    """Normaliza ejemplos a formato conversacional prompt/completion compatible con TRL SFTTrainer.

    Soporta:
    - instruction/input/output
    - prompt/completion
    - messages
    """

    if "messages" in example and example["messages"] is not None:
        return split_messages_to_prompt_completion(example["messages"], system_prompt=system_prompt)

    if "prompt" in example and "completion" in example:
        prompt = _as_chat_message_list(example["prompt"], role="user")
        completion = _as_chat_message_list(example["completion"], role="assistant")
        prompt = _prepend_system(prompt, system_prompt)
        return {"prompt": prompt, "completion": completion}

    instruction = _clean(
        example.get("instruction")
        or example.get("question")
        or example.get("input_text")
        or example.get("prompt_text")
    )
    input_text = _clean(example.get("input") or example.get("context") or example.get("source"))
    output = _clean(
        example.get("output")
        or example.get("response")
        or example.get("answer")
        or example.get("completion")
        or example.get("target")
    )

    if not instruction:
        raise ValueError(
            "No pude encontrar una instrucción. Usa columnas instruction/input/output, prompt/completion o messages."
        )
    if not output:
        raise ValueError(
            "No pude encontrar la respuesta objetivo. Usa output, response, answer, completion o target."
        )

    if input_text:
        user_content = f"{instruction}\n\nEntrada/contexto:\n{input_text}"
    else:
        user_content = instruction

    prompt = [{"role": "user", "content": user_content}]
    prompt = _prepend_system(prompt, system_prompt)
    completion = [{"role": "assistant", "content": output}]
    return {"prompt": prompt, "completion": completion}


def prepare_dataset_for_sft(dataset: Any, system_prompt: str | None = None, num_proc: int | None = 1) -> Any:
    columns = list(getattr(dataset, "column_names", []) or [])

    def _map(example: dict[str, Any]) -> dict[str, Any]:
        return to_prompt_completion(example, system_prompt=system_prompt)

    return dataset.map(
        _map,
        remove_columns=columns,
        num_proc=num_proc,
        desc="Normalizando dataset a prompt/completion",
    )
