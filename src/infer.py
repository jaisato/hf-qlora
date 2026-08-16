from __future__ import annotations

import argparse
from pathlib import Path

import torch
from rich.console import Console

from src.chat import (
    ContextBudgetExceeded,
    build_chat_messages,
    resolve_context_limit,
    trim_history_to_budget,
)
from src.config import load_config
from src.model_loader import load_model_for_inference

console = Console()


def _prompt_tokens(tokenizer, history: list[dict], system_prompt: str | None) -> int:
    """Tokens que ocupa el historial ya renderizado con la plantilla de chat."""
    text = tokenizer.apply_chat_template(
        build_chat_messages(system_prompt=system_prompt, history=history),
        tokenize=False,
        add_generation_prompt=True,
    )
    return len(tokenizer(text)["input_ids"])


def generate_text(
    model,
    tokenizer,
    prompt: str | None = None,
    system_prompt: str | None = None,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
    repetition_penalty: float = 1.05,
    history: list[dict] | None = None,
) -> str:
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
    inputs = tokenizer(prompt_text, return_tensors="pt")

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
    inputs = {k: v.to(device) for k, v in inputs.items()}

    do_sample = temperature is not None and temperature > 0
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature if do_sample else None,
            top_p=top_p if do_sample else None,
            repetition_penalty=repetition_penalty,
            pad_token_id=tokenizer.eos_token_id,
        )

    new_tokens = output[0][inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def main():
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
    args = parser.parse_args()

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

    console.print("[bold]Modo interactivo. Ctrl+C para salir, /reset para empezar de cero.[/bold]")

    # El modo interactivo trataba cada línea como una conversación nueva: el
    # modelo no recordaba nada de lo anterior, así que "¿y eso por qué?" no
    # tenía a qué referirse. Ahora se mantiene el historial de la sesión.
    history: list[dict] = []

    while True:
        try:
            prompt = input("\nUsuario> ").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            break
        if not prompt:
            continue
        if prompt == "/reset":
            history = []
            console.print("[dim]Conversación reiniciada.[/dim]")
            continue

        history.append({"role": "user", "content": prompt})

        # El recorte va ANTES de generar, no después. El historial completo se
        # vuelve a tokenizar en cada turno, así que si se recorta al final, el
        # turno siguiente se envía con lo que quedó del anterior más la pregunta
        # nueva: basta con que eso se pase del límite para que generate_text
        # lance ContextBudgetExceeded, y la excepción se lleva por delante la
        # sesión entera en lugar de descartar los turnos viejos.
        #
        # Contar mensajes no sirve como tope: veinte turnos largos desbordan
        # igual que cien cortos. Se mide con el tokenizador, dejando sitio para
        # la respuesta.
        history = trim_history_to_budget(
            history,
            lambda msgs: _prompt_tokens(tokenizer, msgs, system_prompt),
            resolve_context_limit(model, tokenizer),
            max_new_tokens,
        )

        try:
            answer = generate_text(
                model,
                tokenizer,
                system_prompt=system_prompt,
                history=history,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
            )
        except ContextBudgetExceeded as exc:
            # Sólo puede ocurrir si el propio mensaje ya no cabe: el recorte
            # conserva siempre el último. Se avisa y se sigue, en vez de
            # terminar la sesión.
            console.print(f"\n[bold red]No cabe en el contexto:[/bold red] {exc}")
            history.pop()
            continue

        history.append({"role": "assistant", "content": answer})

        console.print(f"\n[bold green]Asistente>[/bold green] {answer}")


if __name__ == "__main__":
    main()
