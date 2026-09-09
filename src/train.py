from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from peft import LoraConfig
from rich.console import Console
from transformers import set_seed
from trl import SFTConfig, SFTTrainer

from src.config import as_report_to, getenv_bool, load_config, wants_wandb
from src.data_utils import prepare_dataset_for_sft
from src.hub import publish_folder
from src.model_card import check_adapter_card_renders, write_adapter_card
from src.model_loader import load_base_model, load_tokenizer, resolve_dtype
from src.oom import is_out_of_memory

console = Console()

OOM_HINT = (
    "[red]Sin memoria (OOM) durante el entrenamiento.[/red] "
    "Prueba bajar training.max_length a 512, lora.r a 4 o usar configs/qwen05b_smoke.yaml."
)


def _hf_token() -> str | None:
    return os.getenv("HF_TOKEN") or None


def _select_samples(dataset: Any, max_samples: int | None) -> Any:
    if max_samples is None:
        return dataset
    max_samples = int(max_samples)
    if max_samples <= 0:
        return dataset
    return dataset.select(range(min(max_samples, len(dataset))))


def load_train_eval_datasets(cfg: dict[str, Any]) -> tuple[Any, Any | None]:
    ds_cfg = cfg.get("dataset", {})
    system_prompt = ds_cfg.get("system_prompt")
    num_proc = ds_cfg.get("dataset_num_proc", 1)
    seed = int(cfg.get("seed", 42))

    hf_dataset = ds_cfg.get("hf_dataset")
    hf_config = ds_cfg.get("hf_config")
    eval_dataset = None

    if hf_dataset:
        train_dataset = load_dataset(
            hf_dataset,
            hf_config,
            split=ds_cfg.get("train_split", "train"),
            token=_hf_token(),
        )
        eval_split = ds_cfg.get("eval_split")
        if eval_split:
            eval_dataset = load_dataset(
                hf_dataset,
                hf_config,
                split=eval_split,
                token=_hf_token(),
            )
    else:
        train_file = ds_cfg.get("train_file")
        eval_file = ds_cfg.get("eval_file")
        if not train_file:
            raise ValueError("Configura dataset.train_file o dataset.hf_dataset.")
        if not Path(train_file).exists():
            raise FileNotFoundError(f"No existe dataset.train_file: {train_file}")
        train_dataset = load_dataset("json", data_files=train_file, split="train")
        if eval_file:
            # Un eval_file que no existe es un error de configuración, no una
            # opción: antes se ignoraba en silencio y el entrenamiento seguía
            # sin evaluación mientras el YAML decía lo contrario.
            if not Path(eval_file).exists():
                raise FileNotFoundError(
                    f"No existe dataset.eval_file: {eval_file}. Quítalo del YAML o usa "
                    "dataset.eval_ratio para reservar una parte del train como evaluación."
                )
            eval_dataset = load_dataset("json", data_files=eval_file, split="train")

    # `dataset.eval_split` sólo se aplica a datasets del Hub; para ficheros
    # locales la manera de tener evaluación sin un segundo fichero es reservar
    # una fracción del train.
    eval_ratio = float(ds_cfg.get("eval_ratio") or 0.0)
    if eval_dataset is None and eval_ratio > 0:
        if not 0 < eval_ratio < 1:
            raise ValueError("dataset.eval_ratio debe estar entre 0 y 1 (exclusivos).")
        split = train_dataset.train_test_split(test_size=eval_ratio, seed=seed)
        train_dataset, eval_dataset = split["train"], split["test"]

    train_dataset = _select_samples(train_dataset, ds_cfg.get("max_train_samples"))
    if eval_dataset is not None:
        eval_dataset = _select_samples(eval_dataset, ds_cfg.get("max_eval_samples"))

    train_dataset = prepare_dataset_for_sft(train_dataset, system_prompt=system_prompt, num_proc=num_proc)
    if eval_dataset is not None:
        eval_dataset = prepare_dataset_for_sft(eval_dataset, system_prompt=system_prompt, num_proc=num_proc)

    return train_dataset, eval_dataset


CHECKPOINT_PREFIX = "checkpoint-"


def find_latest_checkpoint(output_dir: str | Path) -> Path | None:
    """El `checkpoint-N` con el N más alto de `output_dir`, o None si no hay ninguno.

    Se ordena por el **número de paso**, no por fecha de modificación: copiar o
    restaurar una carpeta cambia las fechas y dejaría `checkpoint-50` como el
    más reciente por delante de `checkpoint-500`, que es reanudar el
    entrenamiento 450 pasos atrás sin que nada lo diga. Y por número, no
    alfabéticamente, que pondría `checkpoint-500` antes que `checkpoint-1000`.
    """
    directory = Path(output_dir)
    if not directory.is_dir():
        return None

    checkpoints: list[tuple[int, Path]] = []
    for candidate in directory.iterdir():
        if not candidate.is_dir() or not candidate.name.startswith(CHECKPOINT_PREFIX):
            continue
        step = candidate.name[len(CHECKPOINT_PREFIX) :]
        if step.isdigit():
            checkpoints.append((int(step), candidate))

    return max(checkpoints)[1] if checkpoints else None


def resolve_resume_checkpoint(value: str | None, output_dir: str | Path) -> str | None:
    """Traduce `--resume-from-checkpoint` a una ruta concreta.

    `auto` busca el checkpoint más reciente de `output_dir`. Se resuelve al
    principio, antes de descargar el modelo y preparar el dataset: enterarse de
    que no había checkpoint después de diez minutos de carga es el peor momento.

    Raises:
        FileNotFoundError: si `auto` no encuentra ninguno, o si la ruta indicada
            no existe.
    """
    if not value:
        return None
    if value.strip().lower() == "auto":
        latest = find_latest_checkpoint(output_dir)
        if latest is None:
            raise FileNotFoundError(
                f"--resume-from-checkpoint auto no encontró ningún {CHECKPOINT_PREFIX}* en {output_dir}. "
                "Entrena sin reanudar, o indica la carpeta del checkpoint."
            )
        return str(latest)
    if not Path(value).is_dir():
        raise FileNotFoundError(f"No existe el checkpoint {value}.")
    return value


def _write_json(path: str | Path, data: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _create_model_card(final_dir: Path, cfg: dict[str, Any], metrics: dict[str, Any] | None = None) -> None:
    write_adapter_card(final_dir, cfg, metrics, template_path=cfg.get("hub", {}).get("model_card_template"))


def _resolve_target_modules(value: Any) -> str | list[str] | None:
    """Módulos a los que se aplica LoRA, en el formato que espera `LoraConfig`.

    Acepta la lista de nombres habitual y también la cadena `all-linear` (todas
    las capas lineales). Antes se hacía `list(value)` sin mirar el tipo, y con
    una cadena eso da sus letras sueltas: `["a", "l", "l", "-", ...]`, que peft
    rechazaba por no coincidir con ningún módulo.
    """
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        return text or None
    modules = [str(item).strip() for item in value if str(item).strip()]
    return modules or None


def build_peft_config(lora_cfg: dict[str, Any]) -> LoraConfig:
    return LoraConfig(
        r=int(lora_cfg.get("r", 8)),
        lora_alpha=int(lora_cfg.get("alpha", 16)),
        lora_dropout=float(lora_cfg.get("dropout", 0.05)),
        bias=str(lora_cfg.get("bias", "none")),
        task_type="CAUSAL_LM",
        target_modules=_resolve_target_modules(lora_cfg.get("target_modules")),
    )


def supports_tf32(cuda: bool) -> bool:
    """Si la GPU tiene TF32, que es lo que `SFTConfig(tf32=True)` exige.

    TF32 es de Ampere (capacidad de cómputo 8.0) en adelante, y
    `TrainingArguments` no lo pide por pedir: en una tarjeta sin él lanza
    `ValueError: --tf32 requires Ampere or a newer GPU`. Se pasaba `True` con
    sólo que hubiera CUDA, así que en una RTX 2070 o 2080 -de 8 GB, justo las
    tarjetas a las que apunta este kit- el entrenamiento moría al construir la
    configuración, antes de tocar el modelo. `allow_tf32` sobre el backend es
    otra cosa: torch lo ignora donde no aplica, y se deja como estaba.
    """
    return cuda and tuple(torch.cuda.get_device_capability(0)) >= (8, 0)


def _warmup_steps(train_cfg: dict[str, Any]) -> float:
    """La proporción de calentamiento del YAML, en la forma que transformers 5 lee.

    transformers 5 fundió `warmup_ratio` en `warmup_steps`: un float en [0, 1)
    es la proporción del total de pasos, y cualquier valor >= 1 son pasos
    exactos (`get_warmup_steps` hace `int(x)`). `warmup_ratio` ya no es un
    campo de `TrainingArguments` y, al ser un dataclass, pasarlo es un
    TypeError; la clave del YAML conserva su nombre para no romper los YAML.

    El 1.0 que la 4.x admitía -calentar durante todo el entrenamiento- no
    tiene traducción: como float sería un solo paso, en silencio, y como pasos
    exactos habría que conocer el total, que depende del dataset y de las
    épocas. El esquema lo rechaza al cargar y aquí se rechaza también, porque
    esta función se llama con diccionarios que no han pasado por él.
    """
    ratio = float(train_cfg.get("warmup_ratio", 0.03))

    if not 0.0 <= ratio < 1.0:
        raise ValueError(
            f"training.warmup_ratio debe estar en [0, 1) y vale {ratio}: transformers 5 lee un "
            "warmup_steps >= 1 como un número de pasos, no como una proporción"
        )

    return ratio


def build_sft_config_kwargs(
    cfg: dict[str, Any],
    *,
    output_dir: str,
    seed: int,
    bf16: bool,
    fp16: bool,
    tf32: bool,
    eval_strategy: str,
    report_to: str | list[str],
) -> dict[str, Any]:
    """Argumentos con los que se construye `SFTConfig`.

    Están separados de `main()` para poder comprobarlos sin trl instalado (la
    suite ligera) y para construir el `SFTConfig` real con ellos en el job
    `heavy-cpu` de CI, que es el que detecta un argumento que trl no acepta.

    Tres ausencias deliberadas:

    - `use_cache`: en transformers 4.x no era un campo de `TrainingArguments` y
      pasarlo era un `TypeError` al arrancar; la 5 lo añade (False por defecto)
      y el Trainer lo escribe en `model.config` al construirse. Se deja en su
      valor por defecto, que es el que se quiere con gradient checkpointing, y
      `load_base_model` deja lo mismo para quien cargue el modelo sin Trainer.
    - `save_safetensors`: desapareció en transformers 5, donde safetensors es
      el único formato de guardado; la opción no tenía nada que seleccionar y
      el comportamiento es el que pedía aquel `True`.
    - `push_to_hub`/`hub_model_id`/`hub_token`: con ellos el Trainer publica
      `output_dir` (checkpoints incluidos) en cada guardado y escribe el token
      dentro de `training_args.bin`, que también sube. La publicación la hace
      `publish_folder` al final, sólo con la carpeta del adaptador y con una
      lista de exclusión.
    """
    train_cfg = cfg.get("training", {})
    return {
        "output_dir": output_dir,
        "run_name": train_cfg.get("run_name", cfg.get("project_name", "hf-qlora-run")),
        "seed": seed,
        "data_seed": seed,
        "num_train_epochs": float(train_cfg.get("num_train_epochs", 3)),
        "max_steps": int(train_cfg.get("max_steps", -1)),
        "per_device_train_batch_size": int(train_cfg.get("per_device_train_batch_size", 1)),
        "per_device_eval_batch_size": int(train_cfg.get("per_device_eval_batch_size", 1)),
        "gradient_accumulation_steps": int(train_cfg.get("gradient_accumulation_steps", 16)),
        "learning_rate": float(train_cfg.get("learning_rate", 2e-4)),
        "lr_scheduler_type": train_cfg.get("lr_scheduler_type", "cosine"),
        "warmup_steps": _warmup_steps(train_cfg),
        "weight_decay": float(train_cfg.get("weight_decay", 0.0)),
        "max_grad_norm": float(train_cfg.get("max_grad_norm", 0.3)),
        "optim": train_cfg.get("optim", "paged_adamw_8bit"),
        "bf16": bf16,
        "fp16": fp16,
        "tf32": tf32,
        "gradient_checkpointing": bool(train_cfg.get("gradient_checkpointing", True)),
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "logging_steps": int(train_cfg.get("logging_steps", 10)),
        "logging_first_step": True,
        "report_to": report_to,
        "eval_strategy": eval_strategy,
        "eval_steps": int(train_cfg.get("eval_steps", 50)),
        "save_strategy": "steps",
        "save_steps": int(train_cfg.get("save_steps", 50)),
        "save_total_limit": int(train_cfg.get("save_total_limit", 2)),
        "max_length": int(train_cfg.get("max_length", 768)),
        "packing": bool(train_cfg.get("packing", False)),
        "completion_only_loss": True,
        "dataset_num_proc": int(cfg.get("dataset", {}).get("dataset_num_proc", 1)),
        "dataloader_num_workers": 0,
        "torch_empty_cache_steps": train_cfg.get("torch_empty_cache_steps", None),
        "push_to_hub": False,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Entrena un adaptador QLoRA con TRL SFTTrainer.")
    parser.add_argument("--config", default="configs/qwen15b_8gb.yaml", help="Ruta YAML de configuración.")
    parser.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help="Carpeta del checkpoint desde el que reanudar, o 'auto' para el más reciente de output_dir.",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    train_cfg = cfg.get("training", {})
    report_to = as_report_to(train_cfg.get("report_to", "none"))

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if wants_wandb(report_to):
        os.environ.setdefault("WANDB_MODE", "offline")
        os.environ.setdefault("WANDB_PROJECT", cfg.get("project_name", "hf-qlora-wsl2"))

    # Se comprueba antes de entrenar: descubrir al cabo de horas que faltaba el
    # repo o el token, y perder la publicación, es el peor momento posible.
    hub_cfg = cfg.get("hub", {})
    push_to_hub = bool(hub_cfg.get("push_to_hub", False))
    repo_id = os.getenv(hub_cfg.get("repo_id_env", "HF_HUB_REPO_ID"), "") or None
    hub_private = getenv_bool(hub_cfg.get("private_env", "HF_HUB_PRIVATE"), default=True)
    hub_token = _hf_token()
    if push_to_hub and not repo_id:
        raise ValueError(
            f"hub.push_to_hub está activo pero {hub_cfg.get('repo_id_env', 'HF_HUB_REPO_ID')} no está definido."
        )
    if push_to_hub and not hub_token:
        raise ValueError("hub.push_to_hub está activo pero falta HF_TOKEN.")

    # Y la plantilla de la card, por lo mismo: la card se escribe *después* de
    # entrenar, evaluar y guardar el adaptador, así que una
    # `hub.model_card_template` que falta, que no se puede leer o que usa un
    # marcador sin valor reventaba justo ahí y se llevaba por delante la
    # publicación. Se renderiza aquí con los valores de verdad y se tira.
    check_adapter_card_renders(cfg, hub_cfg.get("model_card_template"))

    # Igual que la comprobación del Hub: si se pide reanudar y no hay de dónde,
    # que se sepa ahora y no después de cargar modelo y dataset.
    output_dir = train_cfg.get("output_dir", "outputs/run")
    resume_checkpoint = resolve_resume_checkpoint(
        args.resume_from_checkpoint or train_cfg.get("resume_from_checkpoint"), output_dir
    )
    if resume_checkpoint:
        console.print(f"Reanudando desde {resume_checkpoint}")

    cuda = bool(torch.cuda.is_available())
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        console.print(f"[green]GPU:[/green] {torch.cuda.get_device_name(0)}")
        total_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        console.print(f"[green]VRAM total:[/green] {total_gb:.2f} GB")
    else:
        console.print(
            "[yellow]CUDA no disponible. El entrenamiento será muy lento o fallará con modelos grandes.[/yellow]"
        )

    train_dataset, eval_dataset = load_train_eval_datasets(cfg)
    console.print(f"Train samples: {len(train_dataset)}")
    if eval_dataset is not None:
        console.print(f"Eval samples: {len(eval_dataset)}")

    model_cfg = dict(cfg["model"])
    model_cfg["gradient_checkpointing"] = bool(train_cfg.get("gradient_checkpointing", True))

    tokenizer = load_tokenizer(
        model_cfg["base_model_id"], trust_remote_code=bool(model_cfg.get("trust_remote_code", False))
    )
    model = load_base_model(model_cfg, for_training=True)

    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()

    peft_config = build_peft_config(cfg.get("lora", {}))

    final_adapter_dir = train_cfg.get("final_adapter_dir", str(Path(output_dir) / "final_adapter"))
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    dtype = resolve_dtype(model_cfg.get("mixed_precision", "auto"))
    bf16 = bool(cuda and dtype is torch.bfloat16)
    fp16 = bool(cuda and dtype is torch.float16)

    sft_args = SFTConfig(
        **build_sft_config_kwargs(
            cfg,
            output_dir=output_dir,
            seed=seed,
            bf16=bf16,
            fp16=fp16,
            tf32=supports_tf32(cuda),
            eval_strategy="steps" if eval_dataset is not None else "no",
            report_to=report_to,
        )
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    try:
        train_output = trainer.train(resume_from_checkpoint=resume_checkpoint)
    except Exception as exc:
        # `torch.cuda.OutOfMemoryError`, su alias `torch.OutOfMemoryError`,
        # `MemoryError` y el RuntimeError con mensaje de torch antiguo: todos
        # merecen la misma pista antes de propagarse.
        if is_out_of_memory(exc):
            console.print(OOM_HINT)
        raise

    train_metrics = dict(train_output.metrics)
    train_metrics["train_samples"] = len(train_dataset)
    trainer.log_metrics("train", train_metrics)
    trainer.save_metrics("train", train_metrics)
    trainer.save_state()

    final_dir = Path(final_adapter_dir)
    final_dir.mkdir(parents=True, exist_ok=True)
    # Con push_to_hub=False en la configuración, save_model sólo escribe en disco.
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    all_metrics: dict[str, Any] = {"train": train_metrics}
    if eval_dataset is not None:
        eval_metrics = dict(trainer.evaluate())
        eval_metrics["eval_samples"] = len(eval_dataset)
        trainer.log_metrics("eval", eval_metrics)
        trainer.save_metrics("eval", eval_metrics)
        all_metrics["eval"] = eval_metrics

    _write_json(Path(output_dir) / "all_metrics.json", all_metrics)
    _create_model_card(final_dir, cfg, all_metrics)

    if push_to_hub and repo_id and hub_token:
        # La carpeta final con la model card ya escrita, no `output_dir`: el
        # push del Trainer subía los checkpoints intermedios y una card
        # genérica, y dejaba fuera la que acabamos de generar.
        console.print(f"Publicando {final_dir} en {repo_id} (private={hub_private})")
        publish_folder(
            final_dir,
            repo_id,
            token=hub_token,
            private=hub_private,
            commit_message=hub_cfg.get("commit_message") or "End of training",
        )

    console.print(f"[bold green]Entrenamiento terminado.[/bold green] Adaptador guardado en: {final_dir}")


if __name__ == "__main__":
    main()
