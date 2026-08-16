"""Construcción de la conversación que se envía a la plantilla de chat.

Vive aparte de `src/infer.py` a propósito: ese módulo importa `torch` al
cargarse, así que cualquier prueba de esta lógica -que es pura manipulación de
diccionarios- exigía tener instalada toda la pila de ML (torch, transformers,
CUDA). Aquí no hay dependencias, de modo que el comportamiento se puede
verificar en cualquier entorno.
"""

from __future__ import annotations


class ContextBudgetExceeded(ValueError):
    """La conversación no cabe en la ventana de contexto del modelo.

    El límite de caracteres de la API es una aproximación: un carácter no es un
    token, y el ratio depende del idioma y del alfabeto -texto CJK o con muchos
    símbolos produce muchos más tokens por carácter que el inglés-. Además la
    plantilla de chat añade sus propios tokens de control por mensaje. La
    comprobación real sólo se puede hacer con el tokenizador delante, y es esta.
    """

    def __init__(self, prompt_tokens: int, max_new_tokens: int, limit: int) -> None:
        self.prompt_tokens = prompt_tokens
        self.max_new_tokens = max_new_tokens
        self.limit = limit
        super().__init__(
            f"la conversación ocupa {prompt_tokens} tokens y se piden hasta "
            f"{max_new_tokens} de respuesta, que suman {prompt_tokens + max_new_tokens}; "
            f"el modelo admite {limit}"
        )


def resolve_context_limit(model, tokenizer) -> int | None:
    """Ventana de contexto utilizable, o None si no se puede determinar.

    `tokenizer.model_max_length` es poco fiable por sí solo: cuando no está
    configurado, muchos tokenizadores traen un centinela enorme (del orden de
    1e30) que como límite no significa nada. Se toma el menor de los valores que
    resulten plausibles.
    """
    plausible = []

    config = getattr(model, "config", None)
    for candidate in (
        getattr(config, "max_position_embeddings", None),
        getattr(tokenizer, "model_max_length", None),
    ):
        if isinstance(candidate, int) and 0 < candidate < 10_000_000:
            plausible.append(candidate)

    return min(plausible) if plausible else None


def trim_history_to_budget(
    history: list[dict],
    prompt_tokens_for,
    limit: int | None,
    max_new_tokens: int,
) -> list[dict]:
    """Descarta los turnos más antiguos hasta que la conversación quepa.

    Limitar el historial por número de mensajes no acota nada: veinte turnos
    largos desbordan la ventana igual que cien cortos. Se mide con el
    tokenizador, dejando sitio para la respuesta.

    `prompt_tokens_for` recibe una lista de mensajes y devuelve cuántos tokens
    ocupa; se inyecta para poder probar esto sin cargar un modelo.
    """
    if limit is None:
        return history

    trimmed = list(history)

    while trimmed and prompt_tokens_for(trimmed) + max_new_tokens > limit:
        # Se conserva siempre el último mensaje: si ni siquiera ese cabe, el
        # recorte no puede arreglarlo y quien llame decidirá qué hacer.
        if len(trimmed) == 1:
            break
        trimmed.pop(0)

    return trimmed


def build_chat_messages(
    prompt: str | None = None,
    system_prompt: str | None = None,
    history: list[dict] | None = None,
) -> list[dict]:
    """Construye la lista de mensajes para `apply_chat_template`.

    `history` permite pasar una conversación completa (con turnos anteriores del
    usuario y del asistente). Sin ella sólo se puede expresar un intercambio de
    un turno, que era la única forma disponible antes: la API aceptaba un array
    `messages` pero acababa enviando únicamente el último mensaje de usuario, así
    que el modelo nunca veía el contexto previo y respondía a cada turno como si
    fuera el primero.

    Args:
        prompt: mensaje de usuario que se añade al final, si lo hay.
        system_prompt: system prompt explícito. Tiene prioridad sobre el que
            venga en `history`.
        history: conversación previa, en formato `{"role": ..., "content": ...}`.

    Returns:
        La lista de mensajes en orden.

    Raises:
        ValueError: si no hay ningún mensaje de usuario.
    """
    messages: list[dict] = []

    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    if history:
        # El system prompt explícito manda: si `history` trae otro, se descarta
        # para no acabar con dos mensajes de sistema contradictorios.
        messages.extend(m for m in history if m.get("role") != "system" or not system_prompt)

    if prompt:
        messages.append({"role": "user", "content": prompt})

    if not any(m.get("role") == "user" for m in messages):
        raise ValueError("Se necesita al menos un mensaje de usuario.")

    return messages
