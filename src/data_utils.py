from __future__ import annotations

from typing import Any

from .chat import validate_completion_roles, validate_conversation_roles

Message = dict[str, Any]


class DatasetRowError(ValueError):
    """Una fila del dataset que no se puede convertir a prompt/completion.

    Hereda de `ValueError`, que es lo que lanzaba esta conversión desde el
    principio y lo que espera `datasets.map`. Las subclases existen para que
    `src/validate_dataset.py` pueda contar cada problema por separado sin
    inspeccionar el texto del mensaje.
    """


class EmptyField(DatasetRowError):
    """Un campo obligatorio existe pero está vacío."""


class NoUserTurn(DatasetRowError):
    """El prompt no tiene ningún turno `user`: no hay pregunta que aprender a responder."""


class NoAssistantTurn(DatasetRowError):
    """La conversación no tiene ningún turno `assistant`: no hay respuesta que aprender."""


class UnknownFormat(DatasetRowError):
    """Ninguna de las combinaciones de columnas conocidas encaja con la fila."""


def _clean(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _present(example: dict[str, Any], key: str) -> bool:
    """Si la columna existe **y tiene valor**.

    `datasets` alinea el esquema de todo el fichero: en un JSONL que mezcle
    filas `instruction/output` con filas `prompt/completion`, las primeras
    llegan con `prompt=None` y `completion=None`. Comprobar sólo `key in
    example` daba True y esas filas se convertían en un prompt vacío y una
    respuesta vacía sin que nadie avisara.
    """
    return example.get(key) is not None


def _prepend_system(prompt: list[Message], system_prompt: str | None) -> list[Message]:
    if not system_prompt:
        return prompt
    if prompt and prompt[0].get("role") == "system":
        return prompt
    return [{"role": "system", "content": system_prompt}, *prompt]


def _require_content(messages: list[Message], field: str) -> list[Message]:
    """Ningún turno de la lista puede venir sin texto.

    La rama de texto plano rechaza el campo vacío; la de lista devolvía los
    mensajes tal cual, así que un `{"role": "user", "content": ""}` -o sin
    `content`, que es lo mismo tras aplicar la plantilla- entraba entero. El
    prompt queda con un turno que no pregunta nada, o la respuesta objetivo con
    uno que no dice nada, y en los dos casos la fila entrena contra el vacío
    sin que la loss lo señale: es una fila menos, no un error.
    """
    for idx, message in enumerate(messages, start=1):
        if not _clean(message.get("content")):
            raise EmptyField(f"El mensaje {idx} de {field} no tiene contenido.")

    return messages


def _as_chat_message_list(value: Any, role: str, field: str) -> list[Message]:
    if isinstance(value, list):
        return _require_content(value, field)
    text = _clean(value)
    if not text:
        raise EmptyField(f"El campo {field} está vacío.")
    return [{"role": role, "content": text}]


def _require_user_turn(prompt: list[Message]) -> None:
    """El prompt tiene que contener al menos un turno `user`.

    Una conversación que empieza por `assistant` producía un prompt vacío (o
    sólo con el system prompt): el modelo aprendía a contestar a nada. Es un
    error del dato, no algo que normalizar.
    """
    if not any(message.get("role") == "user" for message in prompt):
        raise NoUserTurn(
            "La conversación no tiene ningún turno user antes de la respuesta del assistant: "
            "no hay pregunta a la que aprender a responder."
        )


def split_messages_to_prompt_completion(
    messages: list[Message],
    system_prompt: str | None = None,
) -> dict[str, Any]:
    if not messages:
        raise EmptyField("El campo messages está vacío.")
    _require_content(messages, "messages")
    last_assistant_idx = None
    for idx, msg in enumerate(messages):
        if msg.get("role") == "assistant":
            last_assistant_idx = idx
    if last_assistant_idx is None:
        raise NoAssistantTurn("El campo messages debe contener al menos un mensaje assistant.")

    # The completion is the last assistant turn and nothing else. Slicing to
    # the end instead swept up any trailing turns - a conversation ending on a
    # user message would train the model to emit that user turn as part of its
    # own answer.
    prompt = messages[:last_assistant_idx]
    completion = [messages[last_assistant_idx]]
    _require_user_turn(prompt)

    # The whole conversation, before the tail is dropped. What comes after the
    # last assistant turn never reached a check: the prompt stops before that
    # turn and the completion is that turn alone, so anything past it was
    # thrown away in silence. A conversation ending `assistant, user, user` or
    # `assistant, system` is a broken export, and it passed as a well-formed
    # row with a shorter conversation - the operator got no line number, and
    # `validate_dataset` reported a clean file.
    #
    # A single unanswered `user` at the end is not that: it is a question with
    # no answer to learn from, which is the ordinary shape of a chat log cut at
    # the moment it was saved, and dropping it is the right thing to do. Which
    # is exactly what "alternates, and may end on either role" says.
    validate_conversation_roles(messages, must_end_with_user=False)

    prompt = _prepend_system(prompt, system_prompt)
    return {"prompt": prompt, "completion": completion}


def to_prompt_completion(example: dict[str, Any], system_prompt: str | None = None) -> dict[str, Any]:
    """Normaliza ejemplos a formato conversacional prompt/completion compatible con TRL SFTTrainer.

    Soporta:
    - instruction/input/output
    - prompt/completion
    - messages

    La respuesta objetivo sale de aquí siendo un único turno `assistant`,
    siempre. Dos de las tres ramas lo construyen así, pero la de
    `prompt`/`completion` acepta una lista de mensajes y la devolvía tal cual:
    una fila cuya `completion` traía un turno `user` -o `system`, o dos turnos
    assistant- pasaba entera. `validate_dataset` lo comprobaba, y pasarlo es
    opcional: `prepare_dataset_for_sft()` y `evaluate.load_examples()` llaman
    aquí directamente, así que entrenar o evaluar sin ese paso enseñaba al
    modelo a escribir el turno del usuario como parte de su respuesta, o medía
    la loss contra un objetivo que no lo es. La regla vive en la conversión, no
    en quien la llama.

    El prompt se comprueba con la misma regla que exige `/generate`:
    `[system?] user (assistant user)*`. Sólo se miraba que hubiera *algún*
    turno `user`, de modo que una fila con dos `user` seguidos, con un `system`
    en mitad de la conversación o acabada en `assistant` llegaba al
    entrenamiento: pegada a la completion produce una conversación que las
    plantillas estrictas (Llama 2, Mistral) rechazan -y el entrenamiento falla
    al aplicarlas- y que las permisivas (Qwen) convierten en un prompt sin
    sentido contra el que se mide la loss. Es la misma forma por los dos lados,
    y ahora la comprueba el mismo código.

    Raises:
        DatasetRowError: la fila no encaja en ningún formato conocido.
        InvalidConversation: el prompt no alterna user/assistant, o la
            respuesta objetivo no es un turno assistant.
    """
    converted = _convert(example, system_prompt=system_prompt)
    validate_conversation_roles(converted["prompt"])
    validate_completion_roles(converted["completion"])

    return converted


def _convert(example: dict[str, Any], system_prompt: str | None = None) -> dict[str, Any]:
    if _present(example, "messages"):
        return split_messages_to_prompt_completion(example["messages"], system_prompt=system_prompt)

    if _present(example, "prompt") and _present(example, "completion"):
        prompt = _as_chat_message_list(example["prompt"], role="user", field="prompt")
        completion = _as_chat_message_list(example["completion"], role="assistant", field="completion")
        _require_user_turn(prompt)
        prompt = _prepend_system(prompt, system_prompt)
        return {"prompt": prompt, "completion": completion}

    instruction = _clean(
        example.get("instruction") or example.get("question") or example.get("input_text") or example.get("prompt_text")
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
        raise UnknownFormat(
            "No pude encontrar una instrucción. Usa columnas instruction/input/output, prompt/completion o messages."
        )
    if not output:
        raise UnknownFormat(
            "No pude encontrar la respuesta objetivo. Usa output, response, answer, completion o target."
        )

    user_content = f"{instruction}\n\nEntrada/contexto:\n{input_text}" if input_text else instruction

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
