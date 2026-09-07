from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from rich.console import Console
from transformers import AutoModelForCausalLM

from src.config import load_config
from src.model_card import write_merged_card
from src.model_loader import load_tokenizer, resolve_dtype

console = Console()

_HUB_REPO_ID = re.compile(r"^[\w.-]+/[\w.-]+$")

_HUB_SCHEME = "hf://"
"""Prefijo con el que se dice "esto es un repo del Hub, no una carpeta"."""


def _hf_token() -> str | None:
    return os.getenv("HF_TOKEN") or None


def resolve_adapter(adapter: str | None) -> str:
    """Valida de dónde sale el adaptador: una carpeta local con `adapter_config.json` o un repo del Hub.

    Sin esta comprobación, una ruta equivocada llegaba hasta `PeftModel.from_pretrained`
    después de cargar el modelo base entero, y fallaba ahí con un error del Hub
    ("Repository Not Found") que no decía que el problema era una carpeta local.
    """
    if not adapter:
        raise ValueError("Indica el adaptador con --adapter-dir o training.final_adapter_dir en el YAML.")

    # `hf://usuario/modelo` zanja la ambigüedad de abajo: dice "esto es del Hub"
    # y no se mira el disco. Es la misma forma que usa `huggingface_hub` para
    # nombrar un repo cuando hace falta distinguirlo de una ruta.
    if adapter.startswith(_HUB_SCHEME):
        repo = adapter[len(_HUB_SCHEME) :]
        if not _HUB_REPO_ID.match(repo):
            raise ValueError(f"{adapter} no nombra un repo del Hub (la forma es {_HUB_SCHEME}usuario/modelo).")
        return repo

    path = Path(adapter)
    if path.is_dir():
        if not (path / "adapter_config.json").exists():
            raise FileNotFoundError(f"{path} no contiene un adaptador PEFT (falta adapter_config.json).")
        return str(path)

    # `outputs/final_adapter` y `usuario/modelo` tienen la misma forma, y la
    # carpeta no está. Si el primer tramo tampoco existe, no hay nada local que
    # pudiera ser: es un repo del Hub.
    if _HUB_REPO_ID.match(adapter):
        if not path.parent.exists():
            return adapter

        # Y si existe, las dos lecturas siguen en pie: una carpeta que falta
        # bajo un directorio que sí está -un `outputs/final_adaptr` mal
        # escrito, que es justo lo que esta función existe para decir a
        # tiempo- o un repo del Hub cuyo espacio de nombres resulta coincidir
        # con un directorio de aquí. Antes ganaba siempre la primera, así que
        # `org/modelo` era inutilizable en un directorio con un `org/` dentro,
        # sin ninguna forma de decir cuál se quería. Ahora se pregunta.
        raise FileNotFoundError(
            f"No existe la carpeta del adaptador: {path}, y «{adapter}» también tiene la forma de un repo "
            f"del Hub. Escribe «./{adapter}» si querías la carpeta o «{_HUB_SCHEME}{adapter}» si querías el repo."
        )

    raise FileNotFoundError(f"No existe la carpeta del adaptador: {path}. Entrena primero o pasa --adapter-dir.")


def resolve_device_map(requested: str, cuda_available: bool) -> Any:
    """`device_map` para cargar el modelo base.

    - `cpu`: se carga entero en RAM (sin `device_map`), útil cuando el modelo
      fusionado en fp16 no cabe en la GPU.
    - `cuda`: todo en la GPU 0.
    - `auto`: lo que decida accelerate si hay GPU; sin GPU equivale a `cpu`.
      Pasar `"auto"` sin CUDA hacía que accelerate calculara un reparto para
      dispositivos que no existen.
    """
    if requested == "cpu" or not cuda_available:
        return None
    if requested == "cuda":
        return {"": 0}
    return "auto"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fusiona un adaptador LoRA con el modelo base.")
    parser.add_argument("--config", default="configs/qwen15b_8gb.yaml")
    parser.add_argument(
        "--adapter-dir",
        default=None,
        help="Carpeta local del adaptador o repo del Hub; `hf://usuario/modelo` fuerza la lectura como repo.",
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device-map", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument(
        "--max-shard-size",
        default="2GB",
        help="Tamaño máximo de cada shard de safetensors (por ejemplo 2GB, 500MB).",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    model_cfg = cfg["model"]
    train_cfg = cfg.get("training", {})

    base_model_id = model_cfg["base_model_id"]
    adapter = resolve_adapter(args.adapter_dir or train_cfg.get("final_adapter_dir"))
    output_dir = Path(args.output_dir or str(Path(train_cfg.get("output_dir", "outputs/run")) / "merged"))
    if Path(adapter).exists() and output_dir.resolve() == Path(adapter).resolve():
        raise ValueError("--output-dir no puede ser la carpeta del adaptador: se sobreescribiría.")

    cuda = bool(torch.cuda.is_available())
    dtype = resolve_dtype(model_cfg.get("mixed_precision", "auto"))
    if dtype is torch.float32 and cuda:
        dtype = torch.float16
    device_map = resolve_device_map(args.device_map, cuda)

    trust_remote_code = bool(model_cfg.get("trust_remote_code", False))

    console.print(f"Cargando modelo base: {base_model_id} (dtype={dtype}, device_map={device_map})")
    # `load_tokenizer` es la misma carga que usan el entrenamiento y la
    # inferencia: pasa HF_TOKEN y respeta trust_remote_code, con lo que un
    # modelo base privado no falla aquí con un 401 después de haber entrenado.
    tokenizer = load_tokenizer(base_model_id, trust_remote_code=trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        dtype=dtype,
        device_map=device_map,
        trust_remote_code=trust_remote_code,
        token=_hf_token(),
    )

    console.print(f"Cargando adaptador: {adapter}")
    model = PeftModel.from_pretrained(model, adapter, token=_hf_token())
    console.print("Fusionando pesos...")
    merged = model.merge_and_unload()

    output_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(output_dir), safe_serialization=True, max_shard_size=args.max_shard_size)
    tokenizer.save_pretrained(str(output_dir))
    write_merged_card(output_dir, base_model_id=base_model_id, adapter=adapter, dtype=str(dtype))
    console.print(f"[bold green]Modelo fusionado guardado en:[/bold green] {output_dir}")


if __name__ == "__main__":
    main()
