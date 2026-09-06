from __future__ import annotations

import os
from typing import Any

import torch
from peft import PeftModel, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def resolve_dtype(mixed_precision: str | None = "auto") -> torch.dtype:
    value = (mixed_precision or "auto").lower()
    if value in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if value in {"fp16", "float16", "half"}:
        return torch.float16
    if value in {"fp32", "float32"}:
        return torch.float32
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if torch.cuda.is_available():
        return torch.float16
    return torch.float32


def build_bnb_config(
    use_4bit: bool,
    compute_dtype: torch.dtype,
    quant_type: str = "nf4",
    double_quant: bool = True,
) -> BitsAndBytesConfig | None:
    if not use_4bit or not torch.cuda.is_available():
        return None
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_quant_type=quant_type,
        bnb_4bit_use_double_quant=double_quant,
    )


def load_tokenizer(base_model_id: str, trust_remote_code: bool = False):
    tokenizer = AutoTokenizer.from_pretrained(
        base_model_id,
        trust_remote_code=trust_remote_code,
        use_fast=True,
        token=os.getenv("HF_TOKEN") or None,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def _from_pretrained_with_fallback(base_model_id: str, kwargs: dict[str, Any]):
    try:
        return AutoModelForCausalLM.from_pretrained(base_model_id, **kwargs)
    except TypeError as exc:
        # Algunos modelos/versions no aceptan attn_implementation.
        if "attn_implementation" in kwargs:
            kwargs = dict(kwargs)
            kwargs.pop("attn_implementation", None)
            return AutoModelForCausalLM.from_pretrained(base_model_id, **kwargs)
        raise exc


def load_base_model(model_cfg: dict[str, Any], for_training: bool = False):
    base_model_id = model_cfg["base_model_id"]
    trust_remote_code = bool(model_cfg.get("trust_remote_code", False))
    use_4bit = bool(model_cfg.get("use_4bit", True))
    mixed_precision = model_cfg.get("mixed_precision", "auto")
    compute_dtype = resolve_dtype(mixed_precision)

    quantization_config = build_bnb_config(
        use_4bit=use_4bit,
        compute_dtype=compute_dtype,
        quant_type=model_cfg.get("bnb_4bit_quant_type", "nf4"),
        double_quant=bool(model_cfg.get("bnb_4bit_use_double_quant", True)),
    )

    kwargs: dict[str, Any] = {
        "trust_remote_code": trust_remote_code,
        "token": os.getenv("HF_TOKEN") or None,
    }

    attn_impl = model_cfg.get("attn_implementation")
    if attn_impl:
        kwargs["attn_implementation"] = attn_impl

    # transformers 5 renombró torch_dtype a dtype. El nombre antiguo sigue
    # aceptándose por compatibilidad, pero emite un aviso de deprecación en cada
    # carga y desaparecerá en la 6.
    if torch.cuda.is_available():
        kwargs["device_map"] = {"": 0}
        kwargs["dtype"] = compute_dtype
        if quantization_config is not None:
            kwargs["quantization_config"] = quantization_config
    else:
        kwargs["dtype"] = torch.float32

    model = _from_pretrained_with_fallback(base_model_id, kwargs)

    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False if for_training else True

    if for_training and quantization_config is not None:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=bool(model_cfg.get("gradient_checkpointing", True)),
        )

    return model


def load_model_for_inference(
    base_model_id: str,
    adapter_dir_or_repo: str | None = None,
    use_4bit: bool = True,
    trust_remote_code: bool = False,
    mixed_precision: str = "auto",
    attn_implementation: str = "sdpa",
):
    model_cfg = {
        "base_model_id": base_model_id,
        "trust_remote_code": trust_remote_code,
        "use_4bit": use_4bit,
        "mixed_precision": mixed_precision,
        "attn_implementation": attn_implementation,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_use_double_quant": True,
    }
    tokenizer = load_tokenizer(base_model_id, trust_remote_code=trust_remote_code)
    model = load_base_model(model_cfg, for_training=False)

    if adapter_dir_or_repo and adapter_dir_or_repo.strip().lower() not in {"none", "base", ""}:
        model = PeftModel.from_pretrained(
            model,
            adapter_dir_or_repo,
            token=os.getenv("HF_TOKEN") or None,
        )

    model.eval()
    return model, tokenizer
