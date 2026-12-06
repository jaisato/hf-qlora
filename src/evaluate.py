"""Evalúa un adaptador ya entrenado: `python -m src.evaluate --config ...`.

El entrenamiento deja `all_metrics.json` con la pérdida del último paso, que
depende del checkpoint y de cómo iba el scheduler. Esto es otra cosa: coger el
adaptador guardado -o uno del Hub-, pasarle un fichero de evaluación entero y
dar la pérdida y la perplejidad del modelo tal y como se va a usar, más unas
cuantas generaciones para leerlas con los ojos. Es lo que permite comparar dos
entrenamientos, o el adaptador contra el modelo base (`--adapter-dir none`).

La pérdida se mide **sólo sobre la respuesta**, igual que el entrenamiento
(`completion_only_loss=True`): los tokens del prompt se enmascaran con -100. Un
promedio que incluyera el prompt bajaría con prompts largos y previsibles sin
que el modelo hubiera aprendido nada.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from rich.console import Console
from rich.text import Text

from src.chat import ContextBudgetExceeded, Message, encode_rendered
from src.cli_args import not_negative_int, positive_int
from src.config import load_train_config
from src.config_schema import ConfigError
from src.data_utils import DatasetRowError, to_prompt_completion
from src.infer import generate_text
from src.model_loader import load_model_for_inference
from src.oom import free_cuda_cache, is_out_of_memory
from src.validate_dataset import align_schema, read_jsonl

console = Console()

# Valor que ignora la función de pérdida de transformers.
IGNORE_INDEX = -100


@dataclass
class Example:
    line: int
    prompt: list[Message]
    completion: list[Message]


@dataclass
class EvaluationResult:
    examples: int = 0
    completion_tokens: int = 0
    loss_sum: float = 0.0
    skipped_broken: int = 0
    skipped_too_long: int = 0
    samples: list[dict[str, str]] = field(default_factory=list)

    @property
    def loss(self) -> float:
        # Media ponderada por tokens: un ejemplo de 200 tokens pesa lo que pesa,
        # no lo mismo que uno de 5.
        return self.loss_sum / self.completion_tokens if self.completion_tokens else float("nan")

    @property
    def perplexity(self) -> float:
        return perplexity(self.loss)

    def to_dict(self) -> dict[str, Any]:
        return {
            "examples": self.examples,
            "completion_tokens": self.completion_tokens,
            "loss": _reportable(self.loss, 6),
            "perplexity": _reportable(self.perplexity, 4),
            "skipped_broken": self.skipped_broken,
            "skipped_too_long": self.skipped_too_long,
            "samples": self.samples,
        }


def _reportable(value: float, digits: int) -> float | None:
    """La métrica tal y como puede viajar en JSON, o `None` si no puede.

    `json.dumps` escribe `Infinity` y `NaN` para los no finitos, que son tokens
    que el JSON estándar no tiene: ni `metrics.json` ni la salida de `--json`
    se podían leer con un parser estricto justo cuando esos valores aparecen -
    un adaptador tan divergente que `exp(loss)` desborda, o una evaluación que
    no puntuó nada. `null` dice lo mismo y se puede leer; el `loss` finito que
    lo acompaña sigue contando lo divergente que era.
    """
    return round(value, digits) if math.isfinite(value) else None


def perplexity(loss: float) -> float:
    """`exp(loss)`, sin desbordar.

    Un adaptador roto puede dar pérdidas de tres cifras, y `math.exp(800)`
    lanza `OverflowError` en vez de devolver el infinito que representa.
    """
    if math.isnan(loss):
        return float("nan")
    try:
        return math.exp(loss)
    except OverflowError:
        return float("inf")


def common_prefix_length(first: list[int], second: list[int]) -> int:
    """Cuántos tokens iniciales comparten dos secuencias.

    Así se sabe dónde acaba el prompt dentro del ejemplo completo sin suponer
    que la plantilla de chat produce exactamente el mismo texto en los dos
    casos: se comparan los ids, no las cadenas.
    """
    length = 0
    for left, right in zip(first, second, strict=False):
        if left != right:
            break
        length += 1
    return length


def mask_prompt_labels(input_ids: list[int], prompt_length: int) -> list[int]:
    """Etiquetas del ejemplo con el prompt enmascarado."""
    return [IGNORE_INDEX] * prompt_length + list(input_ids[prompt_length:])


def load_examples(path: Path, system_prompt: str | None = None) -> tuple[list[Example], int]:
    """Convierte el JSONL a prompt/completion; devuelve `(ejemplos, filas descartadas)`."""
    rows, problems = read_jsonl(path)
    skipped = len(problems)
    examples: list[Example] = []
    # La línea que trae cada fila, no su posición: las líneas en blanco no son
    # filas, así que a partir de la primera las dos dejan de coincidir.
    for source, row in zip(rows, align_schema([row.value for row in rows]), strict=True):
        if row is None:
            continue
        try:
            converted = to_prompt_completion(row, system_prompt=system_prompt)
        except (DatasetRowError, ValueError, TypeError, AttributeError):
            skipped += 1
            continue
        examples.append(Example(source.line, converted["prompt"], converted["completion"]))
    return examples, skipped


def _render(tokenizer: Any, messages: list[Message], add_generation_prompt: bool) -> list[int]:
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)
    return list(encode_rendered(tokenizer, text)["input_ids"])


def encode_example(tokenizer: Any, example: Example) -> tuple[list[int], int]:
    """Tokeniza el ejemplo entero y dice dónde acaba el prompt.

    Devuelve `(tokens del ejemplo, longitud del prompt)`. La frontera se busca
    comparando ids, no cadenas: así no hace falta suponer que la plantilla
    renderiza el prompt como prefijo literal de la conversación completa.
    """
    prompt_ids = _render(tokenizer, example.prompt, add_generation_prompt=True)
    full_ids = _render(tokenizer, [*example.prompt, *example.completion], add_generation_prompt=False)
    return full_ids, common_prefix_length(prompt_ids, full_ids)


def forward_loss(model: Any, full_ids: list[int], prompt_length: int) -> float:
    """Pérdida del ejemplo con el prompt enmascarado, en un paso hacia delante."""
    input_ids = torch.tensor([full_ids])
    labels = torch.tensor([mask_prompt_labels(full_ids, prompt_length)])
    device = next(model.parameters()).device
    with torch.no_grad():
        output = model(input_ids=input_ids.to(device), labels=labels.to(device))
    return float(output.loss)


def example_loss(model: Any, tokenizer: Any, example: Example) -> tuple[float, int]:
    """Pérdida media del ejemplo y cuántos tokens de respuesta la sostienen.

    Devuelve `(0.0, 0)` si el ejemplo no aporta ningún token de respuesta (una
    respuesta vacía, o una plantilla que no deja hueco), para que el promedio no
    lo cuente.
    """
    full_ids, prompt_length = encode_example(tokenizer, example)
    completion_tokens = len(full_ids) - prompt_length
    if completion_tokens <= 0:
        return 0.0, 0
    return forward_loss(model, full_ids, prompt_length), completion_tokens


def evaluate(
    model: Any,
    tokenizer: Any,
    examples: list[Example],
    *,
    max_length: int | None = None,
    samples: int = 0,
    generation: dict[str, Any] | None = None,
) -> EvaluationResult:
    """Recorre los ejemplos midiendo la pérdida, y genera los primeros `samples`."""
    result = EvaluationResult()
    generation = generation or {}
    # Los ejemplos que la pasada de pérdida sí pudo usar. Muestrear de la lista
    # original volvía a coger los que acababa de descartar por largos, y
    # `_sample` sobre uno de ellos lanza ContextBudgetExceeded: la evaluación
    # entera se iba al traste sin llegar a escribir metrics.json.
    usable: list[Example] = []

    for example in examples:
        full_ids, prompt_length = encode_example(tokenizer, example)
        tokens = len(full_ids) - prompt_length
        if tokens <= 0:
            result.skipped_broken += 1
            continue
        if max_length and len(full_ids) > max_length:
            # Al entrenar, un ejemplo más largo que max_length se trunca -el
            # ejemplo **entero**, prompt incluido-. Aquí se descarta y se dice
            # cuántos: promediar ejemplos truncados y enteros en la misma cifra
            # la vuelve incomparable entre datasets. Se comprueba antes del paso
            # hacia delante, que es lo caro.
            result.skipped_too_long += 1
            continue
        result.examples += 1
        usable.append(example)
        result.completion_tokens += tokens
        result.loss_sum += forward_loss(model, full_ids, prompt_length) * tokens

    for example in usable[:samples]:
        # Caber para medir la pérdida (prompt + respuesta) no es caber para
        # generar (prompt + presupuesto de tokens nuevos), así que el fallo
        # sigue siendo posible; se anota en su muestra y las demás siguen.
        #
        # Y la falta de memoria igual. Generar reserva una caché KV que crece
        # con cada token nuevo, así que puede agotar la GPU aunque todos los
        # pasos hacia delante hayan cabido - y saliendo de aquí se llevaba por
        # delante la evaluación cuantitativa entera, ya calculada: `main()` no
        # llegaba a escribir metrics.json y la caché de CUDA se quedaba sin
        # liberar. Es el fallo de una muestra, como el presupuesto de contexto.
        try:
            result.samples.append(_sample(model, tokenizer, example, generation))
        except ContextBudgetExceeded as exc:
            result.samples.append(_failed_sample(example, str(exc)))
        except BaseException as exc:
            if not is_out_of_memory(exc):
                raise

            free_cuda_cache()
            result.samples.append(_failed_sample(example, f"{type(exc).__name__}: {exc}"))
    return result


def _failed_sample(example: Example, error: str) -> dict[str, str]:
    """La muestra que no se pudo generar, con lo que se sabe de ella."""
    return {
        "prompt": "\n".join(str(message.get("content", "")) for message in example.prompt),
        "reference": "\n".join(str(message.get("content", "")) for message in example.completion),
        "error": error,
    }


def _sample(model: Any, tokenizer: Any, example: Example, generation: dict[str, Any]) -> dict[str, str]:
    system_prompt = None
    history = list(example.prompt)
    if history and history[0].get("role") == "system":
        system_prompt = str(history[0].get("content"))
        history = history[1:]

    generated = generate_text(
        model,
        tokenizer,
        system_prompt=system_prompt,
        history=history,
        max_new_tokens=int(generation.get("max_new_tokens", 256)),
        temperature=float(generation.get("temperature", 0.7)),
        top_p=float(generation.get("top_p", 0.9)),
        repetition_penalty=float(generation.get("repetition_penalty", 1.05)),
    )
    return {
        "prompt": "\n".join(str(message.get("content", "")) for message in history),
        "reference": "\n".join(str(message.get("content", "")) for message in example.completion),
        "generated": generated,
    }


def metrics_path(adapter: str | None, output_dir: str, override: str | None) -> Path:
    """Dónde se escribe `metrics.json`: junto al adaptador si es una carpeta local."""
    if override:
        return Path(override)
    if adapter and Path(adapter).is_dir():
        return Path(adapter) / "metrics.json"
    # Un repo del Hub (o `none`) no tiene carpeta donde dejarlo.
    return Path(output_dir) / "metrics.json"


def overwrites(destination: Path, source: Path) -> bool:
    """Si escribir en `destination` machacaría `source`.

    `metrics.json` se escribe con `write_text`, que trunca lo que hubiera:
    `--output` apuntando al fichero de evaluación no daba ningún aviso, se
    llevaba por delante el conjunto de datos y encima lo hacía al final, con la
    evaluación ya pagada. Comparar las cadenas no basta - `data/eval.jsonl` y
    `./data/eval.jsonl` son la misma ruta, y un enlace simbólico es el mismo
    fichero con otro nombre-, así que se resuelven las dos, y cuando el destino
    ya existe lo decide el propio sistema de ficheros, que también ve los
    enlaces duros.
    """
    try:
        if destination.exists():
            return destination.samefile(source)
        return destination.resolve() == source.resolve()
    except OSError:
        # Un destino irresoluble no es el fichero de entrada; lo que le pase se
        # verá al escribirlo, que es donde ese error se puede explicar.
        return False


def _labelled(label: str, style: str, text: str) -> Text:
    """`label` con su estilo y `text` literal, sin interpretar su markup."""
    return Text.assemble((label, style), " ", text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evalúa un adaptador entrenado: pérdida y perplejidad.")
    parser.add_argument("--config", default="configs/qwen15b_8gb.yaml")
    parser.add_argument("--eval-file", default=None, help="JSONL de evaluación; por defecto dataset.eval_file.")
    parser.add_argument("--adapter-dir", default=None, help="Carpeta o repo del adaptador; 'none' para el modelo base.")
    # Los dos son cuentas de ejemplos, y los dos acababan en una rebanada:
    # `--max-samples 0` es falso, así que no recortaba nada y evaluaba el
    # fichero entero en silencio; `--max-samples -3` recortaba *los tres
    # últimos*; `--samples -1` generaba para todos menos el último. Ninguna de
    # las tres es la lectura de quien lo escribe, y las tres se veían -si es
    # que se veían- después de cargar el modelo.
    parser.add_argument("--max-samples", type=positive_int, default=None, help="Evalúa sólo los N primeros ejemplos.")
    parser.add_argument(
        "--samples",
        type=not_negative_int,
        default=0,
        help="Genera respuestas para los N primeros ejemplos.",
    )
    parser.add_argument("--output", default=None, help="Dónde escribir metrics.json.")
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--json", action="store_true", help="Imprime el informe en JSON.")
    args = parser.parse_args(argv)

    try:
        config = load_train_config(args.config)
    except (ConfigError, FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    eval_file = args.eval_file or config.dataset.eval_file
    if not eval_file:
        print(
            "No hay fichero de evaluación: configura dataset.eval_file o usa --eval-file.",
            file=sys.stderr,
        )
        return 2
    eval_path = Path(eval_file)
    if not eval_path.is_file():
        print(f"No existe el fichero de evaluación: {eval_path}", file=sys.stderr)
        return 2

    adapter = args.adapter_dir or config.training.final_adapter_dir
    destination = metrics_path(adapter, config.training.output_dir, args.output)

    # Antes de leer nada: el informe se escribe con `write_text`, que trunca, y
    # `--output data/eval.jsonl` borraba el fichero de evaluación al terminar
    # -después de haber pagado la carga del modelo y la evaluación entera-.
    # Se compara la ruta resuelta, no la escrita, porque `./data/eval.jsonl` y
    # un enlace simbólico al mismo fichero son la misma verdad para el disco y
    # dos cadenas distintas aquí.
    if overwrites(destination, eval_path):
        print(
            f"El informe se escribiría sobre el propio fichero de evaluación ({eval_path}): "
            "elige otra ruta con --output.",
            file=sys.stderr,
        )
        return 2

    examples, skipped = load_examples(eval_path, system_prompt=config.dataset.system_prompt)
    if args.max_samples is not None:
        examples = examples[: args.max_samples]
    if not examples:
        print(f"No hay ejemplos que evaluar en {eval_path}.", file=sys.stderr)
        return 2

    model, tokenizer = load_model_for_inference(
        base_model_id=config.model.base_model_id,
        adapter_dir_or_repo=adapter,
        use_4bit=not args.no_4bit and config.model.use_4bit,
        trust_remote_code=config.model.trust_remote_code,
        mixed_precision=config.model.mixed_precision,
        attn_implementation=config.model.attn_implementation,
    )

    result = evaluate(
        model,
        tokenizer,
        examples,
        max_length=config.training.max_length,
        samples=args.samples,
        generation=config.generation.model_dump(),
    )

    report: dict[str, Any] = {
        "base_model_id": config.model.base_model_id,
        "adapter": adapter,
        "eval_file": str(eval_path),
        "max_length": config.training.max_length,
        "skipped_unreadable": skipped,
        **result.to_dict(),
    }

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Sin un solo token puntuado no hay evaluación, sólo un informe de por qué
    # no la hay: cada ejemplo más largo que max_length, o ninguno con respuesta.
    # El informe se escribe igual -esas cuentas son lo único útil aquí- pero
    # salir con 0 hacía que un experimento automatizado diese por buena una
    # medición que nunca se tomó.
    if not result.completion_tokens:
        print(
            f"No se puntuó ningún token: {result.skipped_broken} ejemplos sin respuesta y "
            f"{result.skipped_too_long} más largos que max_length={config.training.max_length}. "
            f"Informe en {destination}.",
            file=sys.stderr,
        )
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        return 2

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    console.print(f"Evaluado {eval_path} con {adapter}")
    console.print(f"  ejemplos: {result.examples} ({result.completion_tokens} tokens de respuesta)")
    console.print(f"  loss: {result.loss:.4f}")
    console.print(f"  perplexity: {result.perplexity:.4f}")
    if skipped or result.skipped_broken or result.skipped_too_long:
        console.print(
            f"  descartados: {skipped} ilegibles, {result.skipped_broken} sin respuesta, "
            f"{result.skipped_too_long} más largos que max_length={config.training.max_length}"
        )
    for sample in result.samples:
        # El texto de las muestras -del dataset y del modelo- va como `Text`, sin
        # pasar por el markup de rich: un `[/INST]` en el prompt o en lo
        # generado reventaba con MarkupError después de la evaluación entera, y
        # un `[texto](url)` se imprimía sin el `[texto]`.
        console.print(_labelled("\nPrompt:", "bold", sample["prompt"]))
        console.print(_labelled("Referencia:", "dim", sample["reference"]))
        # Una muestra que no se pudo generar trae "error" en vez de "generated".
        # Indexar sin mirar reventaba con KeyError al final de una evaluación
        # entera: se pierde la métrica, que es justo lo caro de calcular.
        if "error" in sample:
            console.print(_labelled("Sin generar:", "bold red", sample["error"]))
        else:
            console.print(_labelled("Generado:", "bold green", sample["generated"]))
    console.print(f"\nMétricas escritas en {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
