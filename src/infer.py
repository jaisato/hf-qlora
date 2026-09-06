from __future__ import annotations

import argparse
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from rich.console import Console
from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

from src.chat import (
    ContextBudgetExceeded,
    Message,
    advance_conversation,
    build_chat_messages,
    count_prompt_tokens,
    encode_rendered,
    resolve_context_limit,
    trim_history_to_budget,
)
from src.config import load_config
from src.model_loader import load_model_for_inference

console = Console()


@dataclass
class PreparedPrompt:
    """La conversación ya tokenizada y en el dispositivo, lista para `generate`."""

    inputs: dict[str, Any]
    prompt_tokens: int


def prepare_prompt(
    model: Any,
    tokenizer: Any,
    *,
    prompt: str | None = None,
    system_prompt: str | None = None,
    history: list[Message] | None = None,
    max_new_tokens: int = 256,
) -> PreparedPrompt:
    """Renderiza la conversación, comprueba el presupuesto y la copia al dispositivo.

    Está separado de la generación porque el streaming necesita hacer justo esto
    -y poder fallar con un 422- **antes** de empezar a emitir: una vez abierto el
    flujo SSE ya no se puede cambiar el código de respuesta.

    Raises:
        ContextBudgetExceeded: si la conversación más `max_new_tokens` no cabe.
    """
    messages = build_chat_messages(
        prompt=prompt,
        system_prompt=system_prompt,
        history=history,
    )

    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = encode_rendered(tokenizer, prompt_text, return_tensors="pt")

    # Comprobación real del presupuesto, antes de copiar nada al dispositivo.
    # El tope de caracteres de la API es una aproximación -un carácter no es un
    # token, y la plantilla de chat añade los suyos-, así que una petición puede
    # pasar aquel filtro y no caber igualmente. Sin esto, `generate()` falla
    # dentro de transformers o agota la memoria de la GPU; con esto, la llamada
    # se rechaza con un error que dice exactamente cuánto sobra.
    limit = resolve_context_limit(model, tokenizer)
    prompt_tokens = int(inputs["input_ids"].shape[-1])

    if limit is not None and prompt_tokens + max_new_tokens > limit:
        raise ContextBudgetExceeded(prompt_tokens, max_new_tokens, limit)

    device = next(model.parameters()).device
    return PreparedPrompt({k: v.to(device) for k, v in inputs.items()}, prompt_tokens)


def sampling_kwargs(
    tokenizer: Any,
    *,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    repetition_penalty: float,
) -> dict[str, Any]:
    """Argumentos de muestreo comunes a la generación normal y a la de streaming."""
    do_sample = temperature is not None and temperature > 0
    return {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "temperature": temperature if do_sample else None,
        "top_p": top_p if do_sample else None,
        "repetition_penalty": repetition_penalty,
        "pad_token_id": tokenizer.eos_token_id,
    }


GENERATION_JOIN_TIMEOUT_S = 30.0
"""Cuánto espera el generador a que su hilo termine tras pedirle que pare."""

GENERATION_HANDOVER_TIMEOUT_S = 60.0
"""Cuánto espera una generación a que la anterior suelte el modelo.

Sólo llega a esperar si la anterior se quedó corriendo después de que su
llamador se diera por servido, que es justo lo que este candado impide que pase
inadvertido. Pasado el plazo se avisa en vez de entrar igualmente.
"""

_MODEL_IN_USE = threading.Lock()
"""Un `generate` a la vez en este proceso.

El turno de generación de la API es un semáforo que se suelta en un `finally`,
y `stream_tokens` volvía de ese `finally` en cuanto el `join` con plazo se
cumplía -aunque el hilo siguiera dentro de `model.generate`-. La petición
siguiente tomaba entonces el turno y entraba al mismo modelo en paralelo con
una generación que no había terminado: salida mezclada, o un error de CUDA,
según lo que alcanzase primero. El turno no puede garantizarlo porque no sabe
nada del hilo; este candado sí, porque lo toma el propio hilo que genera y no
lo suelta hasta salir.
"""


class GenerationBusy(RuntimeError):
    """La generación anterior no ha soltado el modelo a tiempo."""


@contextmanager
def _model_in_use(timeout: float | None = None) -> Iterator[None]:
    """Toma el modelo para esta generación, o dice por qué no ha podido.

    El plazo se lee al llamar, no al definir, para que un despliegue -o un
    test- pueda cambiarlo sin tocar las llamadas.
    """
    timeout = GENERATION_HANDOVER_TIMEOUT_S if timeout is None else timeout

    if not _MODEL_IN_USE.acquire(timeout=timeout):
        raise GenerationBusy(
            f"Otra generación sigue ocupando el modelo tras {timeout:.0f}s; no se lanza una segunda en paralelo."
        )

    try:
        yield
    finally:
        _MODEL_IN_USE.release()


def generate_from_prepared(
    model: Any,
    tokenizer: Any,
    prepared: PreparedPrompt,
    *,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
    repetition_penalty: float = 1.05,
    usage: StreamUsage | None = None,
) -> str:
    """Genera a partir de un prompt ya preparado y devuelve sólo el texto nuevo.

    Con `usage`, además, cuántos tokens ha generado: los de verdad, los que
    salieron de `generate`. Contarlos volviendo a tokenizar el texto ya
    decodificado no cuenta lo mismo -`skip_special_tokens` se ha llevado el EOS
    por delante y muchos tokenizadores añaden un BOS al codificar-, de modo que
    una respuesta terminada por el modelo podía llegar a `max_new_tokens` al
    recontarla y cerrarse con `finish_reason: "length"`.
    """
    with _model_in_use(), torch.inference_mode():
        output = model.generate(
            **prepared.inputs,
            **sampling_kwargs(
                tokenizer,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
            ),
        )

    new_tokens = output[0][prepared.inputs["input_ids"].shape[-1] :]
    if usage is not None:
        usage.completion_tokens = len(new_tokens)
    return str(tokenizer.decode(new_tokens, skip_special_tokens=True)).strip()


def generate_text(
    model: Any,
    tokenizer: Any,
    prompt: str | None = None,
    system_prompt: str | None = None,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
    repetition_penalty: float = 1.05,
    history: list[Message] | None = None,
) -> str:
    prepared = prepare_prompt(
        model,
        tokenizer,
        prompt=prompt,
        system_prompt=system_prompt,
        history=history,
        max_new_tokens=max_new_tokens,
    )
    return generate_from_prepared(
        model,
        tokenizer,
        prepared,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
    )


@dataclass
class StreamUsage:
    """Cuántos tokens ha generado un streaming.

    Los trozos que emite `TextIteratorStreamer` no son tokens: decodifica y
    entrega texto cuando tiene un fragmento imprimible, así que varios tokens
    pueden salir en un trozo y algunos no producen texto ninguno. Contar
    trozos daba menos de los que había, y una respuesta que había agotado
    `max_new_tokens` se cerraba con `finish_reason: "stop"` -que le dice al
    cliente que el modelo terminó por su cuenta- en vez de con `"length"`.
    """

    completion_tokens: int = 0


class _CountGeneratedTokens(StoppingCriteria):
    """No para nada: cuenta.

    Los criterios de parada se consultan una vez por token generado, que es
    justo el número que hace falta y que el streamer no puede dar.
    """

    def __init__(self, usage: StreamUsage) -> None:
        self.usage = usage

    def __call__(self, input_ids: Any = None, scores: Any = None, **kwargs: Any) -> bool:
        self.usage.completion_tokens += 1
        return False


class StopWhenSet(StoppingCriteria):
    """Corta la generación en cuanto se marca el evento.

    Es lo que permite abandonar una generación en curso cuando el cliente de
    `/generate/stream` cierra la conexión: sin esto el modelo sigue ocupando la
    GPU hasta `max_new_tokens` para nadie, con el turno de generación tomado y
    las peticiones siguientes esperando.
    """

    def __init__(self, event: threading.Event) -> None:
        self.event = event

    def __call__(self, input_ids: Any = None, scores: Any = None, **kwargs: Any) -> bool:
        return self.event.is_set()


def stream_tokens(
    model: Any,
    tokenizer: Any,
    prepared: PreparedPrompt,
    *,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
    repetition_penalty: float = 1.05,
    stop: threading.Event | None = None,
    usage: StreamUsage | None = None,
) -> Iterator[str]:
    """Genera emitiendo el texto a trozos, según sale.

    `model.generate` es bloqueante y no devuelve nada hasta terminar, así que
    corre en un hilo y publica en un `TextIteratorStreamer`; este generador va
    leyendo de ahí. Si quien consume abandona el iterador (el cliente cerró la
    conexión), se marca `stop` y el hilo termina en el siguiente token.

    Una excepción dentro del hilo -típicamente un OOM- se vuelve a lanzar aquí,
    en el hilo que consume, para que la trate quien llamó y no se pierda en un
    hilo suelto.

    Con un `usage` se rellena el número de tokens generados, que quien llama
    necesita para decir si la respuesta terminó o se quedó sin sitio.
    """
    stop = stop or threading.Event()

    # Quien pedía ya se ha ido. transformers consulta los criterios de parada
    # *después* de producir cada token, así que sin esta comprobación se genera
    # -y se emite- un token entero para un cliente que ya no escucha: un paso
    # completo del modelo, por nada.
    if stop.is_set():
        return

    counted = usage if usage is not None else StreamUsage()
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    failures: list[BaseException] = []

    def _run() -> None:
        try:
            # Tomado dentro del hilo y soltado al salir de él: si el `join` de
            # abajo se cumple sin que este hilo haya terminado, la generación
            # siguiente espera aquí en vez de entrar al modelo en paralelo.
            with _model_in_use(), torch.inference_mode():
                model.generate(
                    **prepared.inputs,
                    **sampling_kwargs(
                        tokenizer,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        repetition_penalty=repetition_penalty,
                    ),
                    streamer=streamer,
                    stopping_criteria=StoppingCriteriaList([_CountGeneratedTokens(counted), StopWhenSet(stop)]),
                )
        except BaseException as exc:  # se relanza en el hilo que consume
            failures.append(exc)
        finally:
            # `generate` cierra el streamer al terminar bien; si ha lanzado, no,
            # y el iterador se quedaría esperando un final que no llega.
            streamer.end()

    worker = threading.Thread(target=_run, name="stream-generate", daemon=True)
    worker.start()
    try:
        for text in streamer:
            if text:
                yield text
    finally:
        stop.set()
        # Un plazo, porque quien consume no puede quedarse colgado de un hilo
        # que no reacciona; que se cumpla no significa que la generación haya
        # terminado, y por eso el modelo lo guarda el hilo y no este `join`.
        worker.join(timeout=GENERATION_JOIN_TIMEOUT_S)

    if failures:
        raise failures[0]


def interactive_loop(
    model: Any,
    tokenizer: Any,
    *,
    system_prompt: str | None,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    repetition_penalty: float,
    read_input: Callable[[str], str] = input,
) -> None:
    """Bucle de chat que conserva el historial de la sesión (`/reset` lo vacía).

    `read_input` se inyecta para poder recorrer el bucle en los tests sin
    terminal: cualquier callable que devuelva la línea siguiente y lance
    `EOFError` o `KeyboardInterrupt` para terminar.
    """
    console.print("[bold]Modo interactivo. Ctrl+C para salir, /reset para empezar de cero.[/bold]")

    # El modo interactivo trataba cada línea como una conversación nueva: el
    # modelo no recordaba nada de lo anterior, así que "¿y eso por qué?" no
    # tenía a qué referirse. Ahora se mantiene el historial de la sesión.
    history: list[Message] = []

    while True:
        try:
            prompt = read_input("\nUsuario> ").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            break
        if not prompt:
            continue
        if prompt == "/reset":
            history = []
            console.print("[dim]Conversación reiniciada.[/dim]")
            continue

        history, answer = advance_conversation(
            history,
            prompt,
            trim=lambda msgs: trim_history_to_budget(
                msgs,
                lambda m: count_prompt_tokens(tokenizer, m, system_prompt),
                resolve_context_limit(model, tokenizer),
                max_new_tokens,
            ),
            generate=lambda msgs: generate_text(
                model,
                tokenizer,
                system_prompt=system_prompt,
                history=msgs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
            ),
        )

        if answer is None:
            # El mensaje no cabía ni por sí solo. advance_conversation ha
            # devuelto la conversación tal y como estaba.
            console.print(
                "\n[bold red]El mensaje no cabe en el contexto del modelo.[/bold red] "
                "[dim]Se ha descartado; la conversación sigue intacta.[/dim]"
            )
            continue

        console.print(f"\n[bold green]Asistente>[/bold green] {answer}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Inferencia local con modelo base + adaptador LoRA.")
    parser.add_argument("--config", default="configs/qwen15b_8gb.yaml")
    parser.add_argument("--base-model-id", default=None)
    parser.add_argument("--adapter-dir", default=None)
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--system-prompt", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--no-4bit", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_config(args.config) if Path(args.config).exists() else {}
    model_cfg = cfg.get("model", {})
    dataset_cfg = cfg.get("dataset", {})
    generation_cfg = cfg.get("generation", {})
    training_cfg = cfg.get("training", {})

    base_model_id = args.base_model_id or model_cfg.get("base_model_id", "Qwen/Qwen2.5-1.5B-Instruct")
    adapter_dir = args.adapter_dir or training_cfg.get("final_adapter_dir")

    model, tokenizer = load_model_for_inference(
        base_model_id=base_model_id,
        adapter_dir_or_repo=adapter_dir,
        use_4bit=not args.no_4bit and bool(model_cfg.get("use_4bit", True)),
        trust_remote_code=bool(model_cfg.get("trust_remote_code", False)),
        mixed_precision=model_cfg.get("mixed_precision", "auto"),
        attn_implementation=model_cfg.get("attn_implementation", "sdpa"),
    )

    system_prompt = args.system_prompt or dataset_cfg.get("system_prompt")
    max_new_tokens = args.max_new_tokens or int(generation_cfg.get("max_new_tokens", 256))
    temperature = args.temperature if args.temperature is not None else float(generation_cfg.get("temperature", 0.7))
    top_p = args.top_p if args.top_p is not None else float(generation_cfg.get("top_p", 0.9))
    repetition_penalty = float(generation_cfg.get("repetition_penalty", 1.05))

    if args.prompt:
        answer = generate_text(
            model,
            tokenizer,
            prompt=args.prompt,
            system_prompt=system_prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
        )
        console.print(answer)
        return

    interactive_loop(
        model,
        tokenizer,
        system_prompt=system_prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
    )


if __name__ == "__main__":
    main()
