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

from src.config import as_report_to, getenv_bool, load_config
from src.data_utils import prepare_dataset_for_sft
from src.model_loader import load_base_model, load_tokenizer, resolve_dtype

console = Console()


def _select_samples(dataset: Any, max_samples: int | None):
    if max_samples is None:
        return dataset
    max_samples = int(max_samples)
    if max_samples <= 0:
        return dataset
    return dataset.select(range(min(max_samples, len(dataset))))


def load_train_eval_datasets(cfg: dict[str, Any]):
    ds_cfg = cfg.get("dataset", {})
    system_prompt = ds_cfg.get("system_prompt")
    num_proc = ds_cfg.get("dataset_num_proc", 1)

    hf_dataset = ds_cfg.get("hf_dataset")
    hf_config = ds_cfg.get("hf_config")

    if hf_dataset:
        train_dataset = load_dataset(
            hf_dataset,
            hf_config,
            split=ds_cfg.get("train_split", "train"),
            token=os.getenv("HF_TOKEN") or None,
        )
        eval_split = ds_cfg.get("eval_split")
        eval_dataset = None
        if eval_split:
            eval_dataset = load_dataset(
                hf_dataset,
                hf_config,
                split=eval_split,
                token=os.getenv("HF_TOKEN") or None,
            )
    else:
        train_file = ds_cfg.get("train_file")
        eval_file = ds_cfg.get("eval_file")
        if not train_file:
            raise ValueError("Configura dataset.train_file o dataset.hf_dataset.")
        train_dataset = load_dataset("json", data_files=train_file, split="train")
        eval_dataset = None
        if eval_file and Path(eval_file).exists():
            eval_dataset = load_dataset("json", data_files=eval_file, split="train")

    train_dataset = _select_samples(train_dataset, ds_cfg.get("max_train_samples"))
    if eval_dataset is not None:
        eval_dataset = _select_samples(eval_dataset, ds_cfg.get("max_eval_samples"))

    train_dataset = prepare_dataset_for_sft(train_dataset, system_prompt=system_prompt, num_proc=num_proc)
    if eval_dataset is not None:
        eval_dataset = prepare_dataset_for_sft(eval_dataset, system_prompt=system_prompt, num_proc=num_proc)

    return train_dataset, eval_dataset


def _write_json(path: str | Path, data: dict[str, Any]):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _create_model_card(final_dir: Path, cfg: dict[str, Any], metrics: dict[str, Any] | None = None):
    model_id = cfg["model"]["base_model_id"]
    metrics = metrics or {}
    content = f"""---
base_model: {model_id}
library_name: peft
pipeline_tag: text-generation
tags:
- qlora
- lora
- sft
- peft
- transformers
---

# Adaptador QLoRA local

Adaptador LoRA entrenado con este proyecto.

## Modelo base

`{model_id}`

## Configuración relevante

- 4-bit: `{cfg["model"].get("use_4bit", True)}`
- LoRA r: `{cfg["lora"].get("r")}`
- LoRA alpha: `{cfg["lora"].get("alpha")}`
- Max length: `{cfg["training"].get("max_length")}`
- Optimizer: `{cfg["training"].get("optim")}`

## Métricas

```json
{json.dumps(metrics, ensure_ascii=False, indent=2)}
```

## Uso

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = "{model_id}"
adapter = "ruta/o/repo/del/adaptador"

tokenizer = AutoTokenizer.from_pretrained(base)
model = AutoModelForCausalLM.from_pretrained(base, device_map="auto")
model = PeftModel.from_pretrained(model, adapter)
```
"""
    (final_dir / "README.md").write_text(content, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Entrena un adaptador QLoRA con TRL SFTTrainer.")
    parser.add_argument("--config", default="configs/qwen15b_8gb.yaml", help="Ruta YAML de configuración.")
    parser.add_argument("--resume-from-checkpoint", default=None, help="Checkpoint local para reanudar.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if str(cfg.get("training", {}).get("report_to", "")).lower() == "wandb":
        os.environ.setdefault("WANDB_MODE", "offline")
        os.environ.setdefault("WANDB_PROJECT", cfg.get("project_name", "hf-qlora-wsl2"))

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        console.print(f"[green]GPU:[/green] {torch.cuda.get_device_name(0)}")
        console.print(f"[green]VRAM total:[/green] {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    else:
        console.print("[yellow]CUDA no disponible. El entrenamiento será muy lento o fallará con modelos grandes.[/yellow]")

    train_dataset, eval_dataset = load_train_eval_datasets(cfg)
    console.print(f"Train samples: {len(train_dataset)}")
    if eval_dataset is not None:
        console.print(f"Eval samples: {len(eval_dataset)}")

    model_cfg = dict(cfg["model"])
    model_cfg["gradient_checkpointing"] = bool(cfg["training"].get("gradient_checkpointing", True))

    tokenizer = load_tokenizer(model_cfg["base_model_id"], trust_remote_code=bool(model_cfg.get("trust_remote_code", False)))
    model = load_base_model(model_cfg, for_training=True)

    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()

    lora_cfg = cfg.get("lora", {})
    peft_config = LoraConfig(
        r=int(lora_cfg.get("r", 8)),
        lora_alpha=int(lora_cfg.get("alpha", 16)),
        lora_dropout=float(lora_cfg.get("dropout", 0.05)),
        bias=str(lora_cfg.get("bias", "none")),
        task_type="CAUSAL_LM",
        target_modules=list(lora_cfg.get("target_modules", [])) or None,
    )

    train_cfg = cfg.get("training", {})
    output_dir = train_cfg.get("output_dir", "outputs/run")
    final_adapter_dir = train_cfg.get("final_adapter_dir", str(Path(output_dir) / "final_adapter"))
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    dtype = resolve_dtype(model_cfg.get("mixed_precision", "auto"))
    bf16 = bool(torch.cuda.is_available() and dtype is torch.bfloat16)
    fp16 = bool(torch.cuda.is_available() and dtype is torch.float16)

    hub_cfg = cfg.get("hub", {})
    repo_id = os.getenv(hub_cfg.get("repo_id_env", "HF_HUB_REPO_ID"), "") or None
    hub_private = getenv_bool(hub_cfg.get("private_env", "HF_HUB_PRIVATE"), default=True)
    push_to_hub = bool(hub_cfg.get("push_to_hub", False)) and repo_id is not None

    report_to = as_report_to(train_cfg.get("report_to", "none"))
    eval_strategy = "steps" if eval_dataset is not None else "no"

    sft_args = SFTConfig(
        output_dir=output_dir,
        run_name=train_cfg.get("run_name", cfg.get("project_name", "hf-qlora-run")),
        seed=seed,
        data_seed=seed,
        num_train_epochs=float(train_cfg.get("num_train_epochs", 3)),
        max_steps=int(train_cfg.get("max_steps", -1)),
        per_device_train_batch_size=int(train_cfg.get("per_device_train_batch_size", 1)),
        per_device_eval_batch_size=int(train_cfg.get("per_device_eval_batch_size", 1)),
        gradient_accumulation_steps=int(train_cfg.get("gradient_accumulation_steps", 16)),
        learning_rate=float(train_cfg.get("learning_rate", 2e-4)),
        lr_scheduler_type=train_cfg.get("lr_scheduler_type", "cosine"),
        # transformers 5 fusionó warmup_ratio dentro de warmup_steps: el campo
        # acepta un entero (pasos exactos) o un float en [0, 1) que se
        # interpreta como proporción del total, que es justo lo que warmup_ratio
        # significaba. warmup_ratio ya no existe en TrainingArguments, y como es
        # un dataclass pasarlo sería un TypeError, no un aviso. El valor de
        # configuración conserva su nombre para no romper los YAML existentes.
        warmup_steps=float(train_cfg.get("warmup_ratio", 0.03)),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
        max_grad_norm=float(train_cfg.get("max_grad_norm", 0.3)),
        optim=train_cfg.get("optim", "paged_adamw_8bit"),
        bf16=bf16,
        fp16=fp16,
        tf32=torch.cuda.is_available(),
        gradient_checkpointing=bool(train_cfg.get("gradient_checkpointing", True)),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        use_cache=False,
        logging_steps=int(train_cfg.get("logging_steps", 10)),
        logging_first_step=True,
        report_to=report_to,
        eval_strategy=eval_strategy,
        eval_steps=int(train_cfg.get("eval_steps", 50)),
        save_strategy="steps",
        save_steps=int(train_cfg.get("save_steps", 50)),
        save_total_limit=int(train_cfg.get("save_total_limit", 2)),
        max_length=int(train_cfg.get("max_length", 768)),
        packing=bool(train_cfg.get("packing", False)),
        completion_only_loss=True,
        dataset_num_proc=int(cfg.get("dataset", {}).get("dataset_num_proc", 1)),
        dataloader_num_workers=0,
        # save_safetensors desapareció en transformers 5: safetensors es ya el
        # único formato de guardado, así que la opción no tenía nada que
        # seleccionar. El comportamiento es el que pedía este True.
        torch_empty_cache_steps=train_cfg.get("torch_empty_cache_steps", None),
        push_to_hub=push_to_hub,
        hub_model_id=repo_id,
        hub_private_repo=hub_private,
        hub_token=os.getenv("HF_TOKEN") or None,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    resume_checkpoint = args.resume_from_checkpoint or train_cfg.get("resume_from_checkpoint")
    try:
        train_output = trainer.train(resume_from_checkpoint=resume_checkpoint)
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            console.print("[red]CUDA OOM detectado.[/red] Prueba bajar training.max_length a 512, lora.r a 4 o usar qwen05b_smoke.yaml.")
        raise

    train_metrics = dict(train_output.metrics)
    train_metrics["train_samples"] = len(train_dataset)
    trainer.log_metrics("train", train_metrics)
    trainer.save_metrics("train", train_metrics)
    trainer.save_state()

    final_dir = Path(final_adapter_dir)
    final_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    all_metrics: dict[str, Any] = {"train": train_metrics}
    if eval_dataset is not None:
        eval_metrics = trainer.evaluate()
        eval_metrics["eval_samples"] = len(eval_dataset)
        trainer.log_metrics("eval", eval_metrics)
        trainer.save_metrics("eval", eval_metrics)
        all_metrics["eval"] = eval_metrics

    _write_json(Path(output_dir) / "all_metrics.json", all_metrics)
    _create_model_card(final_dir, cfg, all_metrics)

    if push_to_hub:
        trainer.push_to_hub(commit_message=hub_cfg.get("commit_message", "End of training"))

    console.print(f"[bold green]Entrenamiento terminado.[/bold green] Adaptador guardado en: {final_dir}")


if __name__ == "__main__":
    main()
