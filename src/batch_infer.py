"""Inferencia por lotes sobre un JSONL: `python -m src.batch_infer --input ... --output ...`.

Generar mil respuestas con `src.infer` es mil cargas del modelo, o un bucle a
mano que se pierde si el proceso se cae. Esto carga el modelo una vez, agrupa
las peticiones en lotes -que es donde la GPU rinde- y va escribiendo cada
respuesta en cuanto la tiene, de modo que volver a lanzarlo continúa donde se
quedó en vez de empezar de cero.

Detalle que importa: el relleno de los lotes va **a la izquierda**. En un
decoder-only el modelo continúa a partir del último token de la secuencia; con
relleno a la derecha ese último token es de relleno para todas las filas menos
la más larga, y esas respuestas salen basura. `load_model_for_inference` ya
devuelve el tokenizador con `padding_side="left"`, y aquí se vuelve a fijar
porque de ello depende también el corte del prompt en la salida.

Y una consecuencia de ese relleno: la penalización por repetición se aplica con
`RepetitionPenaltyOverRealTokens`, que sólo mira los tokens reales de cada fila.
La de transformers castiga todo lo que haya en `input_ids`, y el relleno de un
tokenizador sin token propio es el EOS, así que penalizaba justamente el token
con el que la fila más corta del lote tenía que terminar.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from src.chat import (
    InvalidConversation,
    Message,
    count_prompt_tokens,
    encode_rendered,
    resolve_context_limit,
    validate_conversation_roles,
)
from src.cli_args import not_negative_int, positive_int
from src.config import load_train_config
from src.config_schema import ConfigError
from src.data_utils import UnknownFormat
from src.infer import sampling_kwargs
from src.model_loader import load_model_for_inference
from src.oom import free_cuda_cache, oom_exception_types

OOM_ERRORS = oom_exception_types()

# Marca en una línea de error de la salida: la fila no se pudo leer y no se
# leerá mejor la próxima vez. Distingue eso de un fallo de ejecución -un OOM,
# un prompt que no cabe con este presupuesto- que sí merece reintentarse.
PERMANENT = "permanent"

# Huella de la línea de entrada que produjo un error permanente. Sin ella la
# marca era para siempre: quien corrigiese la fila conservando su id -la forma
# normal de arreglar un error notificado- veía cómo la reanudación siguiente la
# daba por hecha y saltaba la petición ya válida.
SOURCE = "source"


@dataclass
class Row:
    """Una petición del fichero de entrada, ya normalizada a conversación."""

    id: str
    prompt: str
    system_prompt: str | None
    history: list[Message]


def _clean(value: Any) -> str:
    return "" if value is None else str(value).strip()


def identifier_of(value: Any, line: int) -> str:
    """El id que la fila declaró, o su número de línea si no trae ninguno.

    Uno solo, para la petición y para el fallo: es lo que permite casar cada
    línea de salida con la de entrada que la produjo.
    """
    if isinstance(value, dict) and value.get("id") is not None:
        return str(value["id"])

    return str(line)


def row_to_request(row: dict[str, Any], line: int, system_prompt: str | None = None) -> Row:
    """Normaliza una fila de entrada a `(id, conversación)`.

    Admite las mismas formas que el dataset de entrenamiento salvo la respuesta,
    que aquí es justo lo que falta: `messages`, `prompt` (texto o lista de
    mensajes) o `instruction`(+`input`).

    `system_prompt` es el de la configuración (`dataset.system_prompt`), y se
    aplica a la fila que no traiga uno suyo. El entrenamiento lo antepone y la
    CLI de inferencia también; aquí no llegaba, así que un lote entero se
    generaba con una plantilla distinta de aquella con la que el modelo aprendió
    -sin instrucción de sistema donde el entrenamiento la puso-, que es
    exactamente lo que cambia lo que sale. Una fila con su propio turno `system`
    manda sobre él: lo dice la fila, que es más concreta que la configuración.

    Raises:
        UnknownFormat: si la fila no trae ninguna de ellas.
        InvalidConversation: si `messages` (o un `prompt` en forma de lista) no
            alterna papeles.
    """
    identifier = identifier_of(row, line)

    messages = row.get("messages")
    if messages is not None:
        return _conversation_request(identifier, messages, "messages", system_prompt)

    # `prompt` también puede ser una lista de mensajes: es la forma
    # conversacional de prompt/completion que admite el entrenamiento
    # (docs/DATASET_FORMAT.md), y la del fichero de evaluación que se quiere
    # responder por lotes. Leído como texto, `str()` lo convertía en su repr
    # -"[{'role': 'user', 'content': ...}]"- y esa cadena entera se enviaba
    # como la pregunta del usuario: el modelo contestaba a un volcado de
    # Python y la salida tenía el mismo aspecto que cualquier otra.
    prompt = row.get("prompt")
    if isinstance(prompt, list):
        return _conversation_request(identifier, prompt, "prompt", system_prompt)

    text = _text_field(row, "prompt") or _text_field(row, "instruction") or _text_field(row, "question")
    if not text:
        raise UnknownFormat("La fila no tiene prompt, instruction, question ni messages.")
    context = _text_field(row, "input") or _text_field(row, "context")
    if context:
        text = f"{text}\n\nEntrada/contexto:\n{context}"
    return Row(identifier, text, system_prompt, [{"role": "user", "content": text}])


def _text_field(row: dict[str, Any], key: str) -> str:
    """El texto de una columna, o "" si no está.

    Un objeto o una lista donde se espera texto no es una pregunta: `str()` daba
    su repr, que se generaba como si lo fuera.
    """
    value = row.get(key)
    if isinstance(value, (dict, list)):
        raise UnknownFormat(f"{key} tiene que ser texto, no {type(value).__name__}.")
    return _clean(value)


def _conversation_request(identifier: str, messages: Any, field: str, system_prompt: str | None) -> Row:
    """Una petición a partir de una lista de mensajes (`messages` o `prompt`)."""
    if not isinstance(messages, list) or not messages:
        raise UnknownFormat(f"{field} tiene que ser una lista de mensajes no vacía.")
    if not all(isinstance(message, dict) for message in messages):
        # `["hola"]` es una lista de mensajes plausible a la vista y un
        # AttributeError en cuanto se le pide `.get`. Sin esto, una sola
        # fila así reventaba la lectura entera antes de generar nada, en
        # vez de quedarse en la lista de fallos como cualquier otra.
        raise UnknownFormat(f"cada elemento de {field} tiene que ser un objeto con role y content.")

    sent: list[Message] = []
    for message in messages:
        role = message.get("role")
        content = message.get("content")

        if not isinstance(role, str) or not role.strip():
            raise UnknownFormat("cada mensaje tiene que traer un role.")

        # `str(None)` es la cadena "None", y `.get("content", "")` convierte
        # un content ausente en "". Un mensaje sin texto se generaba
        # entonces a partir de la palabra "None" o de nada en absoluto, y la
        # respuesta salía con el mismo aspecto que cualquier otra: ni la
        # fila decía lo que se generó ni el fichero de salida decía que algo
        # hubiera ido mal.
        if not isinstance(content, str) or not content.strip():
            raise UnknownFormat("cada mensaje tiene que traer un content de texto no vacío.")

        sent.append({"role": role, "content": content})
    # Sobre la secuencia tal cual llegó, como en la API: validarla después
    # de quitar los system deja pasar una fila con varios, o con uno en
    # medio, que se reinterpreta en silencio quedándose con el último.
    validate_conversation_roles(sent)

    system = [message["content"] for message in sent if message["role"] == "system"]
    history: list[Message] = [message for message in sent if message["role"] != "system"]
    return Row(identifier, str(history[-1]["content"]), system[0] if system else system_prompt, history)


def digest(raw: str) -> str:
    """Huella de una línea de entrada, sin su salto final.

    Corta: no es una defensa contra nadie, sólo tiene que cambiar cuando la
    fila cambia. La compara `already_done` para decidir si un error permanente
    sigue hablando de la fila que hay ahora en el fichero.
    """
    return hashlib.sha256(raw.strip().encode("utf-8")).hexdigest()[:16]


def read_requests(
    path: Path,
    system_prompt: str | None = None,
) -> tuple[list[Row], list[dict[str, Any]], dict[str, str]]:
    """Lee el JSONL de entrada.

    Devuelve `(peticiones, filas con problemas, huella por id)`. La tercera es
    lo que permite reintentar una fila corregida: el id por sí solo no dice si
    la línea que hay hoy es la misma que falló.

    Un id repetido no es la segunda de dos peticiones: `done_ids` no puede
    distinguirlas, así que completada una la reanudación saltaría las dos. Se
    rechaza **el grupo entero**, la fila que lo cogió primero incluida. Sólo la
    última se rechazaba, y entonces la salida traía bajo un mismo id la
    respuesta de la primera y el error de la segunda: quien lea el fichero
    quedándose con el último registro de cada id -que es como se lee- ve el
    error en lugar de la respuesta que sí se generó.

    Esos rechazos no van marcados como permanentes, al contrario que el resto:
    un id duplicado es justo el fallo que se arregla editando la entrada sin
    tocar los ids, y marcado permanente la reanudación siguiente daría por
    hecha la petición ya corregida. Cuesta una línea de error repetida por
    ejecución mientras el duplicado siga ahí.
    """
    accepted: dict[str, Row] = {}
    failures: list[dict[str, Any]] = []
    sources: dict[str, str] = {}
    # El rechazo que le tocaría a cada fila aceptada si su id resultara no ser
    # único, y los ids que efectivamente se han repetido.
    disputable: dict[str, dict[str, Any]] = {}
    duplicated: set[str] = set()

    with path.open("r", encoding="utf-8") as handle:
        for line, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            value: Any = None
            try:
                value = json.loads(raw)
                if not isinstance(value, dict):
                    raise UnknownFormat(f"la línea es {type(value).__name__}, no un objeto")

                # Un id identifica una petición, y sólo una. Puede repetirse sin
                # querer -dos filas con el mismo `id`, o un `id` explícito que
                # coincide con el número de línea que otra fila usa por no traer
                # ninguno- y entonces `done_ids` no distingue cuál está hecha.
                #
                # Antes del cuerpo, y ése es el orden que importa: validando
                # primero, una fila mal formada que repetía el id de otra buena
                # reventaba antes de llegar aquí, así que el grupo nunca se
                # marcaba como duplicado. La buena se quedaba aceptada y la mala
                # escribía su error bajo el mismo id, de modo que la salida traía
                # los dos registros y quien la lea quedándose con el último de
                # cada id -que es como se lee- veía el error en lugar de la
                # respuesta generada.
                identifier = identifier_of(value, line)

                if identifier in sources:
                    duplicated.add(identifier)
                    raise UnknownFormat(
                        f"el id {identifier!r} lo usan varias filas; los ids tienen que ser únicos "
                        "(una fila sin `id` usa su número de línea)"
                    )

                # El id queda cogido aquí, antes de saber si la fila es una
                # petición: una fila ilegible sigue reclamándolo, y otra que lo
                # use después es igual de indistinguible para `done_ids`.
                sources[identifier] = digest(raw)

                request = row_to_request(value, line, system_prompt)

                accepted[request.id] = request
                disputable[request.id] = _rejection(
                    request.id,
                    f"UnknownFormat: el id {request.id!r} lo usan varias filas; los ids tienen que ser "
                    "únicos (una fila sin `id` usa su número de línea)",
                    digest(raw),
                    permanent=False,
                )
            except (json.JSONDecodeError, UnknownFormat, InvalidConversation) as exc:
                # Con el id que la fila declaró, igual que una respuesta buena.
                # Antes iba siempre el número de línea, de modo que un fallo era
                # la única salida que no se podía casar con la petición que lo
                # produjo -y, al reanudar sobre una entrada reordenada, la marca
                # de "ya visto" saltaba la fila equivocada.
                #
                # Permanente: la fila no es una petición, y ninguna otra
                # ejecución la va a leer mejor. Sin la marca, --resume la
                # excluye de los ids hechos, la vuelve a escribir y el fichero
                # de salida crece una línea idéntica por reanudación. La
                # excepción es el id duplicado, que sí se arregla editando la
                # entrada.
                identifier = identifier_of(value, line)
                source = digest(raw)

                # La huella de `sources` es la de la fila que se quedó con el
                # id: una rechazada por duplicarlo no se lo quita. Sobrescrita,
                # el error de la segunda fila casaba con la huella de la primera
                # y `--resume` daba por hecha una petición que nunca se generó.
                sources.setdefault(identifier, source)
                failures.append(
                    _rejection(
                        identifier,
                        f"{type(exc).__name__}: {exc}",
                        source,
                        permanent=identifier not in duplicated,
                    )
                )

    # El grupo entero, no sólo las repeticiones: la primera fila tampoco es una
    # petición identificable si otra usa su id.
    for identifier in duplicated:
        accepted.pop(identifier, None)
        rejected = disputable.get(identifier)
        if rejected is not None:
            failures.append(rejected)

    return list(accepted.values()), failures, sources


def _rejection(identifier: str, error: str, source: str, *, permanent: bool) -> dict[str, Any]:
    """Una línea de la salida que dice por qué una fila de la entrada no se usó."""
    return {"id": identifier, "error": error, PERMANENT: permanent, SOURCE: source}


def already_done(path: Path, sources: Mapping[str, str] | None = None) -> set[str]:
    """Los ids que ya tienen respuesta en el fichero de salida.

    Una línea corrupta -el proceso murió a mitad de escribirla- se ignora: su
    petición se vuelve a lanzar, que es lo que se quiere.

    Una línea de error tampoco cuenta. Se escriben en el mismo fichero (un
    prompt que no cabe, un OOM), y darlas por hechas hacía que `--resume`
    saltase justo las filas que hay que repetir: un OOM pasajero se volvía
    definitivo y el reintento no reintentaba nada. Al repetirlas el fichero
    acaba con las dos líneas del mismo id, la del error y la buena; quien lo
    lea se queda con la última de cada id.

    La excepción son los errores marcados como permanentes: una línea de
    entrada que no es una petición no lo será tampoco en la reanudación
    siguiente, así que repetirla no reintenta nada y sólo hace crecer el
    fichero con la misma línea una vez por ejecución.

    Permanente para *esa* línea, no para el id. Con `sources` -la huella de
    cada fila de la entrada de ahora- un error permanente sólo cuenta como
    hecho si la fila que lo produjo sigue siendo la misma; corregida
    conservando su id, que es como se arregla un error notificado, la petición
    se vuelve a lanzar. Un registro antiguo sin huella no se puede comparar, y
    ante la duda se reintenta: como mucho cuesta una línea repetida en la
    salida -de la que se queda la última, como en el resto de los casos- y
    evita saltarse en silencio una fila ya válida.
    """
    if not path.is_file():
        return set()
    done: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            if not raw.strip():
                continue
            try:
                value = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(value, dict) or value.get("id") is None:
                continue
            identifier = str(value["id"])
            answered = value.get("error") is None
            settled = value.get(PERMANENT) is True and _still_the_same_row(value, identifier, sources)
            if answered or settled:
                done.add(identifier)
    return done


def _still_the_same_row(record: dict[str, Any], identifier: str, sources: Mapping[str, str] | None) -> bool:
    """Si el error permanente guardado habla de la fila que hay ahora."""
    if sources is None or identifier not in sources:
        # Nada con qué comparar, o la fila ya no está en la entrada: en ninguno
        # de los dos casos hay una petición que reintentar.
        return True
    return record.get(SOURCE) == sources[identifier]


def batches(items: list[Row], size: int) -> Iterator[list[Row]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


class RepetitionPenaltyOverRealTokens:
    """La penalización por repetición, aplicada sólo a los tokens que hay.

    La de transformers castiga todo id que aparezca en `input_ids`, y el relleno
    está ahí dentro. Un tokenizador sin token de relleno propio -Llama 2,
    Mistral y casi cualquiera sin uno reservado- usa el de fin de secuencia, así
    que rellenar por la izquierda le pone al modelo un EOS delante por cada
    posición que le falta a esa fila para llegar a la más larga del lote... y
    entonces la penalización baja la probabilidad de EOS *en proporción a lo
    corta que sea la petición*. La respuesta más corta del lote es la que menos
    puede terminar: sigue hasta agotar `max_new_tokens` y sale cortada, y la
    misma petición generada sola termina donde debía. Un lote deja así de ser
    una forma de ir más rápido y pasa a cambiar lo que se genera.

    Los procesadores de logits no reciben la máscara de atención, así que este
    se queda con la del prompt y sólo penaliza las posiciones que valen 1 -más
    todo lo generado después, que siempre es real-. Sin relleno hace exactamente
    lo mismo que el de transformers, y `scores` llega con la forma (lote,
    vocabulario) porque `generate_batch` genera por el camino normal.

    La alternativa era darle al tokenizador un token de relleno distinto del
    EOS, y no sirve de regla general: no todos tienen uno de sobra, y el que se
    invente hay que añadirlo al vocabulario y redimensionar los embeddings del
    modelo, que es mucho pedir por un lote. Esto no toca ni vocabulario ni pesos.

    No hereda de `transformers.LogitsProcessor` a propósito: `generate` sólo
    pide un invocable de dos argumentos, y así este módulo no importa
    transformers para tipar una clase.
    """

    def __init__(self, penalty: float, prompt_mask: Any) -> None:
        self.penalty = penalty
        self.prompt_mask = prompt_mask

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        mask = self._mask_for(input_ids, scores)

        # `amax` sobre los duplicados: un id que aparezca aunque sea una vez en
        # una posición real cuenta como visto. Un `scatter_` normal se queda con
        # cualquiera de los valores repetidos, y el de una posición de relleno
        # habría borrado el de la real.
        seen = torch.zeros_like(scores)
        seen.scatter_reduce_(1, input_ids, mask.to(scores.dtype), reduce="amax", include_self=True)

        # La misma cuenta que hace transformers: dividir si el logit es positivo
        # y multiplicar si es negativo, para que la penalización lo acerque a
        # cero por los dos lados.
        penalised = torch.where(scores < 0, scores * self.penalty, scores / self.penalty)

        return torch.where(seen > 0, penalised, scores)

    def _mask_for(self, input_ids: Any, scores: Any) -> Any:
        """La máscara del prompt, estirada hasta lo que ya lleva generado."""
        mask = self.prompt_mask.to(input_ids.device)

        if mask.shape[0] != input_ids.shape[0]:
            # Búsqueda por haces u otra expansión del lote: sin saber qué fila
            # es cuál, penalizar de más es lo que hacía transformers, y es
            # preferible a penalizar la fila equivocada.
            return torch.ones_like(input_ids, dtype=scores.dtype)

        generated = input_ids.shape[-1] - mask.shape[-1]

        if generated <= 0:
            return mask

        return torch.cat(
            [mask, torch.ones((input_ids.shape[0], generated), dtype=mask.dtype, device=input_ids.device)],
            dim=-1,
        )


def generate_batch(
    model: Any,
    tokenizer: Any,
    requests: list[Row],
    *,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
    repetition_penalty: float = 1.05,
) -> list[str]:
    """Genera las respuestas de un lote en una sola llamada a `generate`."""
    texts = [
        tokenizer.apply_chat_template(
            ([{"role": "system", "content": request.system_prompt}] if request.system_prompt else []) + request.history,
            tokenize=False,
            add_generation_prompt=True,
        )
        for request in requests
    ]
    encoded = encode_rendered(tokenizer, texts, return_tensors="pt", padding=True)
    # Con relleno a la izquierda todas las filas acaban en su último token real
    # y el prompt ocupa exactamente las mismas posiciones en todas, así que los
    # tokens nuevos empiezan en el mismo índice para el lote entero.
    prompt_width = int(encoded["input_ids"].shape[-1])

    device = next(model.parameters()).device
    inputs = {key: value.to(device) for key, value in encoded.items()}

    kwargs = sampling_kwargs(
        tokenizer,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
    )
    # La penalización se aplica aquí, sobre los tokens reales de cada fila, y no
    # a través de la configuración de generación: la de transformers cuenta
    # también el relleno, que con un tokenizador sin token propio es EOS, de
    # modo que la fila más corta del lote es a la que más le cuesta terminar.
    # 1.0 es como transformers dice "sin penalización", así que no monta la
    # suya.
    kwargs["repetition_penalty"] = 1.0
    kwargs["logits_processor"] = [RepetitionPenaltyOverRealTokens(repetition_penalty, inputs["attention_mask"])]

    with torch.inference_mode():
        outputs = model.generate(**inputs, **kwargs)

    return [str(tokenizer.decode(row[prompt_width:], skip_special_tokens=True)).strip() for row in outputs]


def _fits(tokenizer: Any, request: Row, limit: int | None, max_new_tokens: int) -> bool:
    if limit is None:
        return True
    return count_prompt_tokens(tokenizer, request.history, request.system_prompt) + max_new_tokens <= limit


def _report(message: str) -> None:
    """El progreso va a stderr: stdout queda libre para redirigir la salida."""
    print(message, file=sys.stderr, flush=True)


def run(
    model: Any,
    tokenizer: Any,
    requests: list[Row],
    output: Path,
    *,
    batch_size: int = 4,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
    repetition_penalty: float = 1.05,
    quiet: bool = False,
) -> tuple[int, int]:
    """Genera y va escribiendo en `output`; devuelve `(hechas, fallidas)`."""
    limit = resolve_context_limit(model, tokenizer)
    done = failed = 0
    total = len(requests)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as handle:

        def write(record: dict[str, Any]) -> None:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            # Escribir según se genera es lo que hace útil reanudar: si el
            # proceso muere, lo hecho está en disco.
            handle.flush()

        pending: list[Row] = []
        for request in requests:
            if _fits(tokenizer, request, limit, max_new_tokens):
                pending.append(request)
                continue
            failed += 1
            write({"id": request.id, "error": f"el prompt más {max_new_tokens} tokens no cabe en el contexto"})

        for number, batch in enumerate(batches(pending, batch_size), start=1):
            started = time.monotonic()
            try:
                answers = generate_batch(
                    model,
                    tokenizer,
                    batch,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                )
            except OOM_ERRORS as exc:
                # El lote entero se pierde, pero el trabajo sigue: se anota el
                # fallo por fila y se libera la caché para que el lote siguiente
                # no herede la fragmentación. Con --batch-size 1 se reintentan.
                free_cuda_cache()
                failed += len(batch)
                for request in batch:
                    write({"id": request.id, "error": f"{type(exc).__name__}: sin memoria en el dispositivo"})
                if not quiet:
                    _report(f"lote {number}: sin memoria, {len(batch)} filas marcadas como fallidas")
                continue

            for request, answer in zip(batch, answers, strict=True):
                write({"id": request.id, "prompt": request.prompt, "output": answer})
            done += len(batch)
            if not quiet:
                elapsed = time.monotonic() - started
                _report(f"[{done + failed}/{total}] lote de {len(batch)} en {elapsed:.1f}s")

    return done, failed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Genera respuestas para un JSONL de peticiones, por lotes.")
    parser.add_argument("--config", default="configs/qwen15b_8gb.yaml")
    parser.add_argument("--input", required=True, help="JSONL con prompt/instruction/messages por línea.")
    parser.add_argument("--output", required=True, help="JSONL de salida; si existe, se continúa.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=positive_int, default=None)
    parser.add_argument("--adapter-dir", default=None, help="Carpeta o repo del adaptador; 'none' para el base.")
    parser.add_argument(
        "--limit",
        type=not_negative_int,
        default=None,
        help="Procesa como mucho N peticiones pendientes; 0 no procesa ninguna.",
    )
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--quiet", action="store_true", help="Sin progreso en stderr.")
    args = parser.parse_args(argv)

    if args.batch_size < 1:
        print("--batch-size tiene que ser 1 o más.", file=sys.stderr)
        return 2

    try:
        config = load_train_config(args.config)
    except (ConfigError, FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    input_path = Path(args.input)
    if not input_path.is_file():
        print(f"No existe el fichero de entrada: {input_path}", file=sys.stderr)
        return 2
    output_path = Path(args.output)

    # La salida se abre en modo añadir y se relee para saber qué está hecho, así
    # que apuntarla al mismo fichero que la entrada lo destruye por los dos
    # extremos: `already_done()` lee las propias peticiones como si fueran
    # resultados -no llevan `error`, luego cuentan como terminadas- y salta
    # todas las que traen id, mientras las respuestas de las demás se van
    # añadiendo al final del fichero de origen.
    if _same_file(input_path, output_path):
        print(
            "--output no puede ser el mismo fichero que --input: se leería como resultados y se sobrescribiría.",
            file=sys.stderr,
        )
        return 2

    requests, failures, sources = read_requests(input_path, config.dataset.system_prompt)
    done_ids = already_done(output_path, sources)
    skipped = [request for request in requests if request.id in done_ids]
    pending = [request for request in requests if request.id not in done_ids]
    # `if args.limit` treated 0 as "no limit" and ran the whole file, and a
    # negative one sliced from the end - `pending[:-2]` is everything but the
    # last two. Either way a caller who meant "do nothing" or typed the number
    # wrong loaded the model and generated a batch that costs real GPU time.
    if args.limit is not None:
        pending = pending[: args.limit]

    if not args.quiet:
        _report(
            f"{len(requests)} peticiones leídas, {len(skipped)} ya en {output_path}, "
            f"{len(pending)} por generar, {len(failures)} ilegibles"
        )

    if not pending:
        _write_failures(output_path, failures, done_ids)
        return 1 if failures else 0

    adapter = args.adapter_dir or config.training.final_adapter_dir
    model, tokenizer = load_model_for_inference(
        base_model_id=config.model.base_model_id,
        adapter_dir_or_repo=adapter,
        use_4bit=not args.no_4bit and config.model.use_4bit,
        trust_remote_code=config.model.trust_remote_code,
        mixed_precision=config.model.mixed_precision,
        attn_implementation=config.model.attn_implementation,
    )
    # De esto depende que las respuestas del lote no salgan de tokens de relleno.
    tokenizer.padding_side = "left"

    generated, failed = run(
        model,
        tokenizer,
        pending,
        output_path,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens if args.max_new_tokens is not None else config.generation.max_new_tokens,
        temperature=config.generation.temperature,
        top_p=config.generation.top_p,
        repetition_penalty=config.generation.repetition_penalty,
        quiet=args.quiet,
    )
    _write_failures(output_path, failures, done_ids)

    if not args.quiet:
        _report(f"Listo: {generated} generadas, {failed + len(failures)} con error, en {output_path}")
    return 1 if failed or failures else 0


def _same_file(left: Path, right: Path) -> bool:
    """Si las dos rutas nombran el mismo fichero.

    `Path.samefile` es la respuesta buena -sigue enlaces y da igual cómo esté
    escrita la ruta- pero exige que las dos existan, y la salida normalmente no
    existe todavía. Cuando no está, la comparación cae en las rutas resueltas,
    que ya cubre `./data/../data/in.jsonl`.
    """
    try:
        return left.samefile(right)
    except OSError:
        return left.resolve() == right.resolve()


def _write_failures(output: Path, failures: list[dict[str, Any]], done_ids: set[str]) -> None:
    """Deja constancia de las filas ilegibles en la salida, sin repetirlas al reanudar."""
    pending = [failure for failure in failures if failure["id"] not in done_ids]
    if not pending:
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as handle:
        for failure in pending:
            handle.write(json.dumps(failure, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
