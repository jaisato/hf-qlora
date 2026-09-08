"""Construcción de la conversación que se envía a la plantilla de chat.

Vive aparte de `src/infer.py` a propósito: ese módulo importa `torch` al
cargarse, así que cualquier prueba de esta lógica -que es pura manipulación de
diccionarios- exigía tener instalada toda la pila de ML (torch, transformers,
CUDA). Aquí no hay dependencias, de modo que el comportamiento se puede
verificar en cualquier entorno.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

Message = dict[str, Any]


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


class InvalidConversation(ValueError):
    """La conversación no tiene la forma que exigen las plantillas de chat.

    Las plantillas de varios modelos (Llama 2, Mistral) lanzan si los papeles
    no alternan `user`/`assistant` empezando por `user`; las que lo toleran
    (Qwen) producen un prompt sin sentido. En la API eso era un 500 desde
    dentro de `apply_chat_template`; es culpa de la petición, así que se
    detecta antes y se responde 422.
    """


def validate_conversation_roles(messages: list[Message], *, must_end_with_user: bool = True) -> None:
    """Exige la forma `[system?] user (assistant user)* ` que espera `/generate`.

    - Como mucho un mensaje `system`, y sólo al principio.
    - Los demás alternan `user`/`assistant` empezando por `user`.
    - El último es de `user`: el modelo genera la respuesta a ese turno. Una
      conversación acabada en `assistant` pediría al modelo que se contestara a
      sí mismo, que nunca es lo que quiere quien llama.

    `must_end_with_user=False` deja fuera esa última regla y comprueba sólo la
    alternancia. Es lo que necesita una conversación *completa* del dataset, que
    termina precisamente en el turno `assistant` que se aprende a generar: la
    forma es la misma por dentro, y quien la comprueba tiene que ser el mismo
    código, o las dos reglas acaban divergiendo.

    Raises:
        InvalidConversation: con un mensaje que dice qué posición falla.
    """
    turns = list(messages)
    offset = 0
    if turns and turns[0].get("role") == "system":
        turns = turns[1:]
        offset = 1

    if not turns:
        raise InvalidConversation("Se necesita al menos un mensaje de usuario.")

    for idx, message in enumerate(turns):
        role = message.get("role")
        position = idx + offset + 1
        if role == "system":
            raise InvalidConversation(
                f"el mensaje {position} es system: sólo se admite un mensaje system, y al principio de la conversación"
            )
        expected = "user" if idx % 2 == 0 else "assistant"
        if role != expected:
            raise InvalidConversation(
                f"los papeles deben alternar user/assistant empezando por user; "
                f"el mensaje {position} es {role!r} y se esperaba {expected!r}"
            )

    if must_end_with_user and turns[-1].get("role") != "user":
        raise InvalidConversation(
            "la conversación debe terminar con un mensaje user: el modelo genera la respuesta a ese turno"
        )


def validate_completion_roles(messages: list[Message]) -> None:
    """Exige que la respuesta objetivo sea del asistente, y sólo del asistente.

    La forma del prompt se comprobaba y la de la completion no, así que una
    fila cuya respuesta traía un turno `user` -o un `system`- pasaba entera: el
    entrenamiento le enseña al modelo a escribir el turno del usuario como
    parte de su propia respuesta, que es exactamente lo que nadie quiere.

    Raises:
        InvalidConversation: con un mensaje que dice qué posición falla.
    """
    turns = list(messages)
    if not turns:
        raise InvalidConversation("La respuesta objetivo no tiene ningún mensaje.")

    for idx, message in enumerate(turns, start=1):
        role = message.get("role")
        if role != "assistant":
            raise InvalidConversation(
                f"la respuesta objetivo sólo admite mensajes assistant; el mensaje {idx} es {role!r}"
            )

    # Y uno solo. Dos assistant seguidos pasaban el bucle de arriba -el papel
    # es el permitido en los dos- pero pegados al prompt rompen la alternancia
    # que exigen las plantillas estrictas (Mistral entre ellas): el
    # entrenamiento falla al aplicarla, o con una plantilla permisiva entrena
    # contra un objetivo mal formado. Una respuesta es un turno.
    if len(turns) > 1:
        raise InvalidConversation(f"la respuesta objetivo es un solo turno assistant; llegaron {len(turns)}")


def resolve_context_limit(model: Any, tokenizer: Any) -> int | None:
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


def encode_rendered(tokenizer: Any, text: Any, **kwargs: Any) -> Any:
    """Tokeniza texto que ya salió de `apply_chat_template`.

    `add_special_tokens=False` no es un detalle: la plantilla de las familias
    Llama, Mistral y Qwen escribe el BOS -y el resto de tokens de control- en el
    propio texto, así que tokenizarlo con los ajustes por defecto lo añade una
    segunda vez. El modelo recibe un prefijo duplicado, que degrada lo que
    genera, y el recuento de tokens deja de cuadrar con el que hace la propia
    plantilla.

    Es exactamente lo que hace `apply_chat_template(tokenize=True)` por dentro,
    de modo que renderizar y tokenizar en dos pasos -que es lo que hace falta
    aquí, porque el texto se mide antes de copiarlo al dispositivo- da el mismo
    resultado que hacerlo de una vez.
    """
    return tokenizer(text, add_special_tokens=False, **kwargs)


def count_prompt_tokens(tokenizer: Any, history: list[Message], system_prompt: str | None = None) -> int:
    """Tokens que ocupa el historial ya renderizado con la plantilla de chat.

    Es la medida que usan tanto el CLI como la API para recortar: cuenta los
    tokens de control que añade la plantilla, que un recuento sobre el texto
    plano no ve.
    """
    text = tokenizer.apply_chat_template(
        build_chat_messages(system_prompt=system_prompt, history=history),
        tokenize=False,
        add_generation_prompt=True,
    )
    return len(encode_rendered(tokenizer, text)["input_ids"])


def advance_conversation(
    history: list[Message],
    prompt: str,
    trim: Callable[[list[Message]], list[Message]],
    generate: Callable[[list[Message]], str],
) -> tuple[list[Message], str | None]:
    """Aplica un turno de conversación y devuelve `(historial_nuevo, respuesta)`.

    Vive aquí, separada del bucle interactivo y sin dependencias, porque el orden
    de las operaciones es justo donde han aparecido los fallos y así se puede
    probar sin modelo:

    - El recorte va **antes** de generar. Si se recorta después, el turno
      siguiente se envía con lo que quedó del anterior más la pregunta nueva, y
      basta con que eso se pase del límite para que la generación falle.
    - Si el mensaje nuevo no cabe ni él solo, se vuelve al historial **anterior
      al turno**. El recorte ya habrá descartado los mensajes previos intentando
      hacerle sitio, así que quedarse con el resultado del recorte borraría la
      conversación entera por un único mensaje demasiado grande.

    `trim` y `generate` se inyectan: el primero necesita el tokenizador y el
    segundo el modelo, y ninguno de los dos hace falta para comprobar el orden.

    Returns:
        `(historial, respuesta)`, o `(historial_previo, None)` si el mensaje no
        cabía y se ha descartado.
    """
    previous = list(history)

    candidate = trim([*history, {"role": "user", "content": prompt}])

    try:
        answer = generate(candidate)
    except ContextBudgetExceeded:
        return previous, None

    return [*candidate, {"role": "assistant", "content": answer}], answer


def trim_history_to_budget(
    history: list[Message],
    prompt_tokens_for: Callable[[list[Message]], int],
    limit: int | None,
    max_new_tokens: int,
) -> list[Message]:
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
        # Se conserva el último mensaje: si ni siquiera ese cabe, el recorte no
        # puede arreglarlo y quien llame decidirá qué hacer.
        #
        # Pero sólo si es de `user`. Conservar una respuesta suelta del
        # asistente no sirve para nada -es la contestación a una pregunta que ya
        # no está- y vuelve a dejar la lista encabezada por un turno huérfano
        # justo en la siguiente medición, que es lo que este bucle evita. Un
        # historial [user, assistant] con un presupuesto que obligue a quitar
        # los dos llegaba así al callback como [assistant].
        if len(trimmed) == 1 and trimmed[0].get("role") == "user":
            break

        trimmed.pop(0)
        _drop_orphan_replies(trimmed)

    return trimmed


def _drop_orphan_replies(trimmed: list[Message]) -> None:
    """Descarta los turnos de cabecera que no sean de `user`, in situ.

    Quitar mensajes de uno en uno por delante puede dejar la conversación
    empezando por un turno del asistente: una respuesta cuya pregunta ya no
    está. Las plantillas de chat de varios modelos (Llama 2, Mistral) exigen que
    los papeles alternen empezando por `user` y lanzan al aplicarlas; las que lo
    toleran -Qwen, el modelo por defecto de este repo- se lo tragan y le dan al
    modelo una respuesta colgada como primer contexto, que es la versión
    silenciosa del mismo problema.

    Va **dentro** del bucle, justo después de cada descarte, y no al final: la
    condición del bucle vuelve a llamar a `prompt_tokens_for`, que en el CLI es
    `count_prompt_tokens()` y aplica la plantilla de chat. Realineando sólo al
    salir, la lista se medía en ese estado intermedio -encabezada por el
    asistente huérfano- y una plantilla estricta lanzaba ahí mismo, con lo que
    el arreglo no servía de nada precisamente cuando hacía falta recortar.

    Sólo actúa después de un descarte, así que un historial que cabía entero se
    devuelve tal y como llegó: no es esta función quien decide que un historial
    que nadie ha tocado está mal formado. Y sólo elimina mensajes, de modo que
    no puede volver a pasarse del presupuesto.

    Vacía la lista si hace falta: quedarse con la última respuesta suelta para
    no devolver nada es justamente el estado que rompe la plantilla. Si no queda
    ni un turno de `user`, no hay conversación que enviar y el bucle termina con
    la lista vacía.
    """
    while trimmed and trimmed[0].get("role") != "user":
        trimmed.pop(0)


def build_chat_messages(
    prompt: str | None = None,
    system_prompt: str | None = None,
    history: list[Message] | None = None,
) -> list[Message]:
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
    messages: list[Message] = []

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
