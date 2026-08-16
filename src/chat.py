"""Construcción de la conversación que se envía a la plantilla de chat.

Vive aparte de `src/infer.py` a propósito: ese módulo importa `torch` al
cargarse, así que cualquier prueba de esta lógica -que es pura manipulación de
diccionarios- exigía tener instalada toda la pila de ML (torch, transformers,
CUDA). Aquí no hay dependencias, de modo que el comportamiento se puede
verificar en cualquier entorno.
"""

from __future__ import annotations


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
