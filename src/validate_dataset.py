"""Revisa un dataset JSONL antes de entrenar: `python -m src.validate_dataset --config ...`.

Un dataset roto no da un error: da un modelo peor. La fila que no encaja con
ningún formato conocido detiene el entrenamiento a la mitad -después de
descargar el modelo y tokenizar todo-, y la que encaja mal (un prompt vacío,
una conversación sin turno `user`, ejemplos repetidos) no detiene nada y sólo
se nota en las respuestas. Este comando recorre el fichero con la misma función
que usa el entrenamiento (`to_prompt_completion`) y dice qué se va a entrenar
de verdad.

Dos cosas que este script imita a propósito de `datasets`:

- **El esquema se alinea a todo el fichero.** `datasets` da a cada fila todas
  las columnas que aparecen en cualquier fila, con `None` donde no las hay. En
  un JSONL que mezcle `instruction/output` con `prompt/completion` eso hacía
  que las primeras llegaran con `prompt=None`, y la comprobación `"prompt" in
  example` daba True: prompts vacíos, en silencio. Aquí se alinea igual, así
  que el problema se ve antes de entrenar.
- **La longitud se mide con el tokenizador**, no en caracteres, y se compara
  con `training.max_length`: lo que pase de ahí se trunca al entrenar, y una
  respuesta truncada enseña al modelo a cortarse a media frase. Si el
  tokenizador no se puede cargar (sin `transformers`, sin red, sin caché) el
  informe pasa a caracteres y lo dice.

No importa torch: lee el JSONL con la librería estándar.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.chat import (
    InvalidConversation,
    encode_rendered,
    validate_completion_roles,
    validate_conversation_roles,
)
from src.config import load_train_config
from src.config_schema import ConfigError
from src.data_utils import (
    DatasetRowError,
    EmptyField,
    NoAssistantTurn,
    NoUserTurn,
    UnknownFormat,
    to_prompt_completion,
)

# Cómo se llama cada problema en el informe y en el JSON.
KIND_JSON = "json_invalido"
KIND_NOT_AN_OBJECT = "fila_no_es_objeto"
KIND_EMPTY = "campo_vacio"
KIND_NO_USER = "sin_turno_user"
KIND_NO_ASSISTANT = "sin_turno_assistant"
KIND_UNKNOWN_FORMAT = "formato_desconocido"
KIND_ROLES = "roles_invalidos"
KIND_OTHER = "error"

_ERROR_KINDS: tuple[tuple[type[DatasetRowError], str], ...] = (
    (NoUserTurn, KIND_NO_USER),
    (NoAssistantTurn, KIND_NO_ASSISTANT),
    (EmptyField, KIND_EMPTY),
    (UnknownFormat, KIND_UNKNOWN_FORMAT),
)

PERCENTILES = (50, 90, 95, 99)

# Una conversación ya convertida, para compararla dentro de un fichero y entre ficheros:
# el (rol, contenido) de cada mensaje del prompt y de la respuesta.
RowKey = tuple[tuple[tuple[str, str], ...], tuple[tuple[str, str], ...]]


@dataclass
class RowProblem:
    line: int
    kind: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {"line": self.line, "kind": self.kind, "message": self.message}


@dataclass
class FileReport:
    path: str
    rows: int = 0
    formats: Counter[str] = field(default_factory=Counter)
    problems: list[RowProblem] = field(default_factory=list)
    problem_count: int = 0
    duplicates: list[dict[str, Any]] = field(default_factory=list)
    duplicate_rows: int = 0
    lengths: dict[str, Any] = field(default_factory=dict)
    # Filas de este fichero (el de evaluación) que también están en el de train.
    overlap_with: str | None = None
    overlap_lines: list[int] = field(default_factory=list)
    # Conversación convertida -> líneas: de aquí salen los duplicados del fichero y lo que
    # compara `mark_overlap` entre ficheros.
    row_keys: dict[RowKey, list[int]] = field(default_factory=dict, repr=False)

    @property
    def ok(self) -> bool:
        """Whether this file can be trained on.

        Which takes usable rows, not just the absence of problems. An empty
        file - or one holding nothing but blank lines - has no rows and no
        problems either, so it was reported as valid and the command exited 0
        saying the dataset could be trained; `load_dataset` then handed
        `SFTTrainer` zero examples, which is where the operator found out. This
        preflight exists to find that out here.
        """
        return self.rows > 0 and self.problem_count == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "rows": self.rows,
            "ok": self.ok,
            "formats": dict(self.formats),
            "problem_count": self.problem_count,
            "problems": [problem.to_dict() for problem in self.problems],
            "duplicate_rows": self.duplicate_rows,
            "duplicates": self.duplicates,
            "overlap_with_train": (
                {"train_file": self.overlap_with, "rows": len(self.overlap_lines), "lines": self.overlap_lines}
                if self.overlap_with is not None
                else None
            ),
            "lengths": self.lengths,
        }


@dataclass(frozen=True)
class SourceRow:
    """Una fila del fichero, con la línea física en la que estaba escrita."""

    line: int
    value: dict[str, Any] | None


def _classify(exc: Exception) -> str:
    for error_type, kind in _ERROR_KINDS:
        if isinstance(exc, error_type):
            return kind
    if isinstance(exc, InvalidConversation):
        return KIND_ROLES
    return KIND_OTHER


def detect_format(row: dict[str, Any]) -> str:
    """Qué formato de los soportados trae la fila, mirando las columnas con valor."""
    if row.get("messages") is not None:
        return "messages"
    if row.get("prompt") is not None and row.get("completion") is not None:
        return "prompt/completion"
    if any(row.get(key) is not None for key in ("instruction", "question", "input_text", "prompt_text")):
        return "instruction/output"
    return "desconocido"


def read_jsonl(path: Path) -> tuple[list[SourceRow], list[RowProblem]]:
    """Lee el JSONL devolviendo las filas y los problemas de formato del propio fichero.

    Una línea que no es JSON, o que es JSON pero no un objeto, se marca como
    problema y queda como `None`, para que siga contando como fila.

    Cada fila viaja con la línea física de la que salió en vez de con su
    posición en la lista. Las líneas en blanco no son filas y no se devuelven,
    así que deducir la línea de la posición desplazaba todo lo que hubiera
    después de la primera: los errores y los duplicados se señalaban contra
    líneas anteriores y quien mira el informe iba al dato equivocado.
    """
    rows: list[SourceRow] = []
    problems: list[RowProblem] = []
    with path.open("r", encoding="utf-8") as handle:
        for number, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            try:
                value = json.loads(raw)
            except json.JSONDecodeError as exc:
                rows.append(SourceRow(number, None))
                problems.append(RowProblem(number, KIND_JSON, f"no es JSON válido: {exc.msg}"))
                continue
            if not isinstance(value, dict):
                rows.append(SourceRow(number, None))
                problems.append(
                    RowProblem(number, KIND_NOT_AN_OBJECT, f"la línea es {type(value).__name__}, no un objeto")
                )
                continue
            rows.append(SourceRow(number, value))
    return rows, problems


def align_schema(rows: list[dict[str, Any] | None]) -> list[dict[str, Any] | None]:
    """Da a cada fila todas las columnas del fichero, con `None` donde no estén.

    Es lo que hace `datasets` al cargar el JSONL, y es la razón por la que un
    fichero con esquemas mezclados se comportaba de forma distinta al validarlo
    fila a fila y al entrenar.
    """
    columns: dict[str, None] = {}
    for row in rows:
        if row is not None:
            for key in row:
                columns.setdefault(key, None)
    return [None if row is None else {key: row.get(key) for key in columns} for row in rows]


def _texts(messages: list[dict[str, Any]]) -> list[str]:
    return [str(message.get("content") or "") for message in messages]


def _turns(messages: list[dict[str, Any]]) -> tuple[tuple[str, str], ...]:
    """El (rol, contenido) de cada mensaje, en orden.

    Unir sólo los contenidos con saltos de línea pierde los roles y dónde acaba cada
    mensaje: `user a, assistant b, user c` y un único turno `user` con el texto
    `a\\nb\\nc` quedan iguales, y son conversaciones que la plantilla de chat renderiza
    distinto.
    """
    return tuple((str(message.get("role")), text) for message, text in zip(messages, _texts(messages), strict=True))


def _percentile(values: list[int], percentile: float) -> int:
    """Percentil por interpolación lineal, como `numpy.percentile` (que no es dependencia)."""
    if not values:
        return 0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * percentile / 100
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    return round(ordered[low] + (ordered[high] - ordered[low]) * (position - low))


class _Counter:
    """Mide ejemplos en tokens si hay tokenizador, y en caracteres si no."""

    def __init__(self, tokenizer: Any = None) -> None:
        self.tokenizer = tokenizer
        self.unit = "tokens" if tokenizer is not None else "caracteres"

    def measure(self, prompt: list[dict[str, Any]], completion: list[dict[str, Any]]) -> int:
        if self.tokenizer is None:
            return sum(len(text) for text in _texts(prompt) + _texts(completion))
        text = self.tokenizer.apply_chat_template([*prompt, *completion], tokenize=False)
        return len(encode_rendered(self.tokenizer, text)["input_ids"])


def load_tokenizer_or_none(base_model_id: str | None, trust_remote_code: bool = False) -> tuple[Any, str | None]:
    """Carga el tokenizador del modelo base; devuelve `(None, motivo)` si no puede.

    Medir en tokens exige el tokenizador del modelo, que necesita
    `transformers` instalado y el modelo en caché o red. Ninguna de las tres
    cosas está garantizada donde se revisa un dataset, y el resto del informe
    (formatos, filas rotas, duplicados) no depende de ellas, así que no se
    aborta: se mide en caracteres y se dice.
    """
    if not base_model_id:
        return None, "no hay model.base_model_id en la configuración"
    try:
        from src.model_loader import load_tokenizer  # importa transformers

        return load_tokenizer(base_model_id, trust_remote_code=trust_remote_code), None
    except Exception as exc:  # ImportError, OSError, HFValidationError...
        return None, f"{type(exc).__name__}: {exc}"


def validate_file(
    path: Path,
    *,
    system_prompt: str | None = None,
    counter: _Counter | None = None,
    max_length: int | None = None,
    max_errors: int = 20,
) -> FileReport:
    """Recorre un JSONL y devuelve el informe de esa fichero."""
    report = FileReport(path=str(path))
    counter = counter or _Counter()

    rows, problems = read_jsonl(path)
    report.rows = len(rows)
    for problem in problems:
        report.problem_count += 1
        if len(report.problems) < max_errors:
            report.problems.append(problem)

    lengths: list[int] = []

    for source, row in zip(rows, align_schema([row.value for row in rows]), strict=True):
        line = source.line
        if row is None:
            continue
        report.formats[detect_format(row)] += 1
        try:
            converted = to_prompt_completion(row, system_prompt=system_prompt)
            prompt = converted["prompt"]
            completion = converted["completion"]
            validate_conversation_roles(prompt)
            validate_completion_roles(completion)
            _require_non_empty(prompt, completion)
        except (DatasetRowError, InvalidConversation, ValueError, TypeError, AttributeError) as exc:
            report.problem_count += 1
            if len(report.problems) < max_errors:
                report.problems.append(RowProblem(line, _classify(exc), str(exc)))
            continue

        lengths.append(counter.measure(prompt, completion))
        report.row_keys.setdefault((_turns(prompt), _turns(completion)), []).append(line)

    # La misma clave que la fuga train/eval. Unir los contenidos con saltos de línea
    # perdía los roles y dónde acaba cada turno, así que una fila de tres turnos y otra
    # con un único turno user de tres líneas, con la misma respuesta, salían como
    # duplicados sin serlo.
    report.duplicates = [
        {"lines": lines, "count": len(lines)} for lines in sorted(report.row_keys.values(), key=min) if len(lines) > 1
    ]
    report.duplicate_rows = sum(group["count"] - 1 for group in report.duplicates)
    report.lengths = _length_report(lengths, counter.unit, max_length)
    return report


def mark_overlap(train: FileReport, evaluation: FileReport) -> None:
    """Anota en `evaluation` las filas que también están en `train`.

    Una fila de evaluación que es, tal cual (mismo prompt y misma respuesta), una fila
    de entrenamiento mide memoria y no generalización: la `eval_loss` del entrenamiento
    y la perplejidad de `src.evaluate` bajan sin que el modelo haya aprendido nada que
    sirva fuera del train. Los duplicados *dentro* de cada fichero ya se contaban; entre
    los dos ficheros no se miraba, y es justo el caso de un eval sacado del mismo volcado
    que el train. Es un aviso, como los duplicados: no impide entrenar.
    """
    evaluation.overlap_with = train.path
    evaluation.overlap_lines = sorted(
        line for key, lines in evaluation.row_keys.items() if key in train.row_keys for line in lines
    )


def _require_non_empty(prompt: list[dict[str, Any]], completion: list[dict[str, Any]]) -> None:
    """Ningún mensaje puede quedar sin contenido después de convertir.

    `to_prompt_completion` ya rechaza un `prompt`/`completion` de texto vacío,
    pero una conversación en `messages` puede traer un turno con `content: ""`
    y pasar entera: el ejemplo entrena al modelo a responder a la nada.
    """
    for role, messages in (("prompt", prompt), ("completion", completion)):
        for position, text in enumerate(_texts(messages), start=1):
            if not text.strip():
                raise EmptyField(f"el mensaje {position} de {role} no tiene contenido")


def _length_report(lengths: list[int], unit: str, max_length: int | None) -> dict[str, Any]:
    if not lengths:
        return {"unit": unit, "counted": 0}
    report: dict[str, Any] = {
        "unit": unit,
        "counted": len(lengths),
        "min": min(lengths),
        "max": max(lengths),
        "mean": round(sum(lengths) / len(lengths), 1),
    }
    for percentile in PERCENTILES:
        report[f"p{percentile}"] = _percentile(lengths, percentile)
    # `training.max_length` está en tokens: compararlo con caracteres daría un
    # porcentaje inventado (el ratio carácter/token depende del idioma), así que
    # sin tokenizador no se compara.
    if max_length and unit == "tokens":
        over = [value for value in lengths if value > max_length]
        report["limit"] = max_length
        report["over_limit"] = len(over)
        report["over_limit_pct"] = round(100 * len(over) / len(lengths), 1)
    return report


def _files_to_check(args: argparse.Namespace, config: Any) -> list[Path]:
    explicit = [value for value in (args.train_file, args.eval_file) if value]
    if explicit or config is None:
        return [Path(value) for value in explicit]
    candidates = [config.dataset.train_file, config.dataset.eval_file]
    return [Path(value) for value in candidates if value]


def _print_report(report: FileReport, max_errors: int) -> None:
    print(f"\n{report.path}: {report.rows} filas")
    if report.formats:
        distribution = ", ".join(f"{name}: {count}" for name, count in report.formats.most_common())
        print(f"  formatos: {distribution}")

    lengths = report.lengths
    if lengths.get("counted"):
        percentiles = " ".join(f"p{p}={lengths[f'p{p}']}" for p in PERCENTILES)
        print(f"  longitud ({lengths['unit']}): min={lengths['min']} {percentiles} max={lengths['max']}")
        if lengths.get("over_limit"):
            print(
                f"  por encima de training.max_length={lengths['limit']}: "
                f"{lengths['over_limit']} ({lengths['over_limit_pct']} %) — se truncan al entrenar"
            )
        elif "limit" in lengths:
            print(f"  ninguna fila supera training.max_length={lengths['limit']}")

    if report.duplicate_rows:
        shown = ", ".join(str(group["lines"]) for group in report.duplicates[:5])
        print(f"  duplicados: {report.duplicate_rows} filas repetidas (líneas {shown}…)")

    if report.overlap_lines:
        shown = ", ".join(str(line) for line in report.overlap_lines[:10])
        more = "…" if len(report.overlap_lines) > 10 else ""
        print(
            f"  fuga train/eval: {len(report.overlap_lines)} filas también están en {report.overlap_with} "
            f"(líneas {shown}{more}); la evaluación las mide como si fueran nuevas"
        )

    if report.rows == 0:
        print("  ERRORES: el fichero no tiene ninguna fila: no hay nada que entrenar")
    elif report.problem_count:
        kinds = Counter(problem.kind for problem in report.problems)
        print(f"  ERRORES: {report.problem_count} ({', '.join(f'{k}: {v}' for k, v in kinds.most_common())})")
        for problem in report.problems:
            print(f"    línea {problem.line} [{problem.kind}] {problem.message}")
        if report.problem_count > len(report.problems):
            print(f"    ... y {report.problem_count - len(report.problems)} más (--max-errors {max_errors})")
    else:
        print("  sin errores")


def _iter_reports(paths: list[Path], **kwargs: Any) -> Iterator[FileReport]:
    for path in paths:
        yield validate_file(path, **kwargs)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Valida un dataset JSONL antes de entrenar.")
    parser.add_argument(
        "--config", default="configs/qwen15b_8gb.yaml", help="YAML del que salen los ficheros y límites."
    )
    parser.add_argument("--train-file", default=None, help="JSONL a revisar; ignora dataset.train_file.")
    parser.add_argument("--eval-file", default=None, help="Segundo JSONL a revisar.")
    parser.add_argument(
        "--tokenizer", default=None, help="Modelo del que cargar el tokenizador; 'none' para no usarlo."
    )
    parser.add_argument("--max-errors", type=int, default=20, help="Errores que se detallan por fichero (def. 20).")
    parser.add_argument("--json", action="store_true", help="Informe en JSON en vez de texto.")
    args = parser.parse_args(argv)

    config = None
    if Path(args.config).exists():
        try:
            config = load_train_config(args.config)
        except ConfigError as exc:
            print(str(exc), file=sys.stderr)
            return 2
    elif not args.train_file:
        print(f"No existe el archivo de configuración: {args.config}", file=sys.stderr)
        return 2

    paths = _files_to_check(args, config)
    if not paths:
        print("No hay nada que validar: usa --train-file o configura dataset.train_file.", file=sys.stderr)
        return 2
    missing = [path for path in paths if not path.is_file()]
    if missing:
        print(f"No existe el fichero de datos: {', '.join(str(path) for path in missing)}", file=sys.stderr)
        return 2

    system_prompt = config.dataset.system_prompt if config else None
    max_length = config.training.max_length if config else None

    tokenizer_name = args.tokenizer if args.tokenizer is not None else (config.model.base_model_id if config else None)
    tokenizer: Any = None
    reason: str | None = None
    if tokenizer_name and tokenizer_name.lower() == "none":
        reason = "desactivado con --tokenizer none"
    else:
        tokenizer, reason = load_tokenizer_or_none(
            tokenizer_name, trust_remote_code=bool(config.model.trust_remote_code) if config else False
        )
    counter = _Counter(tokenizer)

    reports = list(
        _iter_reports(
            paths,
            system_prompt=system_prompt,
            counter=counter,
            max_length=max_length,
            max_errors=args.max_errors,
        )
    )
    if len(reports) == 2:
        # `_files_to_check` devuelve [train, eval] cuando hay los dos.
        mark_overlap(reports[0], reports[1])
    ok = all(report.ok for report in reports)

    if args.json:
        print(
            json.dumps(
                {
                    "ok": ok,
                    "unit": counter.unit,
                    "tokenizer": tokenizer_name if tokenizer is not None else None,
                    "tokenizer_unavailable_reason": reason,
                    "files": [report.to_dict() for report in reports],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0 if ok else 1

    if tokenizer is None:
        print(f"Sin tokenizador ({reason}): las longitudes se miden en caracteres, no en tokens.")
    for report in reports:
        _print_report(report, args.max_errors)
    print("\nOK: el dataset se puede entrenar." if ok else "\nHay filas que el entrenamiento no podrá convertir.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
