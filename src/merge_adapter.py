from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
from peft import PeftModel
from rich.console import Console
from transformers import AutoModelForCausalLM

from src.config import load_config
from src.model_loader import load_tokenizer, resolve_dtype

console = Console()


def main():
    parser = argparse.ArgumentParser(description="Fusiona un adaptador LoRA con el modelo base.")
    parser.add_argument("--config", default="configs/qwen15b_8gb.yaml")
    parser.add_argument("--adapter-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device-map", default="auto")
    args = parser.parse_args()

    cfg = load_config(args.config)
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]

    base_model_id = model_cfg["base_model_id"]
    adapter_dir = args.adapter_dir or train_cfg["final_adapter_dir"]
    output_dir = Path(args.output_dir or str(Path(train_cfg["output_dir"]) / "merged"))

    dtype = resolve_dtype(model_cfg.get("mixed_precision", "auto"))
    if dtype is torch.float32 and torch.cuda.is_available():
        dtype = torch.float16

    trust_remote_code = bool(model_cfg.get("trust_remote_code", False))

    console.print(f"Cargando modelo base: {base_model_id}")
    # `AutoTokenizer.from_pretrained(base_model_id, token=None)` era el único
    # sitio del repositorio que no pasaba HF_TOKEN ni respetaba
    # trust_remote_code: con un modelo base privado o restringido, entrenar
    # funcionaba y fusionar fallaba con un 401 del Hub. `load_tokenizer` es la
    # misma carga que usan el entrenamiento y la inferencia.
    tokenizer = load_tokenizer(base_model_id, trust_remote_code=trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        # torch_dtype -> dtype: renombrado en transformers 5.
        dtype=dtype,
        device_map=args.device_map if torch.cuda.is_available() else None,
        trust_remote_code=trust_remote_code,
        token=os.getenv("HF_TOKEN") or None,
    )

    console.print(f"Cargando adaptador: {adapter_dir}")
    model = PeftModel.from_pretrained(model, adapter_dir)
    console.print("Fusionando pesos...")
    merged = model.merge_and_unload()

    output_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)
    console.print(f"[bold green]Modelo fusionado guardado en:[/bold green] {output_dir}")


if __name__ == "__main__":
    main()
