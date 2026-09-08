"""Carga de modelo y tokenizador, con torch/transformers/peft sustituidos por dobles.

Lo que se comprueba es qué se le pide a la pila de ML (dtype, device_map,
cuantización, pad_token, padding_side), que es lo que decide si el modelo cabe
en la GPU y si la generación es correcta.
"""

from __future__ import annotations

import importlib

import pytest

from tests.fakes import FakeTokenizer


def _loader():
    return importlib.import_module("src.model_loader")


class TestResolveDtype:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ("bf16", "bfloat16"),
            ("bfloat16", "bfloat16"),
            ("BF16", "bfloat16"),
            ("fp16", "float16"),
            ("float16", "float16"),
            ("half", "float16"),
            ("fp32", "float32"),
            ("float32", "float32"),
        ],
    )
    def test_explicit_values(self, ml_stubs, value, expected):
        assert _loader().resolve_dtype(value) is getattr(ml_stubs.torch, expected)

    def test_auto_without_cuda_is_float32(self, ml_stubs):
        assert _loader().resolve_dtype("auto") is ml_stubs.torch.float32
        assert _loader().resolve_dtype(None) is ml_stubs.torch.float32

    def test_auto_prefers_bf16_on_a_gpu_that_supports_it(self, stub_factory):
        stubs = stub_factory(cuda=True, bf16=True)
        assert _loader().resolve_dtype("auto") is stubs.torch.bfloat16

    def test_auto_falls_back_to_fp16_on_older_gpus(self, stub_factory):
        stubs = stub_factory(cuda=True, bf16=False)
        assert _loader().resolve_dtype("auto") is stubs.torch.float16


class TestBuildBnbConfig:
    def test_no_quantization_without_cuda(self, ml_stubs):
        loader = _loader()
        assert loader.build_bnb_config(True, ml_stubs.torch.float16) is None

    def test_no_quantization_when_disabled(self, stub_factory):
        stubs = stub_factory(cuda=True)
        assert _loader().build_bnb_config(False, stubs.torch.float16) is None

    def test_nf4_double_quant_by_default(self, stub_factory):
        stubs = stub_factory(cuda=True)
        config = _loader().build_bnb_config(True, stubs.torch.bfloat16)
        assert config.kwargs == {
            "load_in_4bit": True,
            "bnb_4bit_compute_dtype": stubs.torch.bfloat16,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_use_double_quant": True,
        }


class TestLoadTokenizer:
    def test_pad_token_defaults_to_eos(self, ml_stubs):
        tokenizer = _loader().load_tokenizer("org/m")
        assert tokenizer.pad_token == "<eos>"

    def test_an_existing_pad_token_is_kept(self, ml_stubs):
        ml_stubs.tokenizer = FakeTokenizer(pad_token="<pad>")
        assert _loader().load_tokenizer("org/m").pad_token == "<pad>"

    def test_padding_side_is_right_for_training_and_configurable(self, ml_stubs):
        assert _loader().load_tokenizer("org/m").padding_side == "right"
        assert _loader().load_tokenizer("org/m", padding_side="left").padding_side == "left"

    def test_passes_token_and_trust_remote_code(self, ml_stubs, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "hf_secret")
        _loader().load_tokenizer("org/m", trust_remote_code=True)
        call = ml_stubs.calls["AutoTokenizer.from_pretrained"][-1]
        assert call == {"name": "org/m", "trust_remote_code": True, "use_fast": True, "token": "hf_secret"}

    def test_no_token_when_the_env_is_empty(self, ml_stubs, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "")
        _loader().load_tokenizer("org/m")
        assert ml_stubs.calls["AutoTokenizer.from_pretrained"][-1]["token"] is None


class TestFromPretrainedFallback:
    def test_retries_without_attn_implementation(self, ml_stubs):
        ml_stubs.reject_attn_implementation = True
        model = _loader()._from_pretrained_with_fallback("org/m", {"attn_implementation": "sdpa", "dtype": "x"})
        calls = ml_stubs.calls["AutoModelForCausalLM.from_pretrained"]
        assert model is ml_stubs.model
        assert len(calls) == 2
        assert "attn_implementation" in calls[0]
        assert "attn_implementation" not in calls[1]

    def test_other_type_errors_propagate(self, ml_stubs, monkeypatch):
        def broken(name, **kwargs):
            raise TypeError("algo distinto")

        monkeypatch.setattr(ml_stubs.modules["transformers"].AutoModelForCausalLM, "from_pretrained", broken)
        with pytest.raises(TypeError, match="algo distinto"):
            _loader()._from_pretrained_with_fallback("org/m", {"dtype": "x"})


class TestLoadBaseModel:
    def test_cpu_loads_in_float32_without_quantization(self, ml_stubs):
        loader = _loader()
        model = loader.load_base_model({"base_model_id": "org/m", "attn_implementation": "sdpa"}, for_training=True)
        call = ml_stubs.calls["AutoModelForCausalLM.from_pretrained"][-1]
        assert call["dtype"] is ml_stubs.torch.float32
        assert "device_map" not in call
        assert "quantization_config" not in call
        assert call["attn_implementation"] == "sdpa"
        # Nombre nuevo del argumento: `torch_dtype` está deprecado desde transformers 4.56.
        assert "torch_dtype" not in call
        assert model.config.use_cache is False
        assert ml_stubs.calls["prepare_model_for_kbit_training"] == []

    def test_inference_keeps_the_kv_cache(self, ml_stubs):
        model = _loader().load_base_model({"base_model_id": "org/m"}, for_training=False)
        assert model.config.use_cache is True

    def test_cuda_loads_quantized_on_gpu_zero(self, stub_factory):
        stubs = stub_factory(cuda=True, bf16=True)
        _loader().load_base_model(
            {"base_model_id": "org/m", "use_4bit": True, "gradient_checkpointing": False}, for_training=True
        )
        call = stubs.calls["AutoModelForCausalLM.from_pretrained"][-1]
        assert call["device_map"] == {"": 0}
        assert call["dtype"] is stubs.torch.bfloat16
        assert call["quantization_config"].kwargs["load_in_4bit"] is True
        assert stubs.calls["prepare_model_for_kbit_training"] == [{"use_gradient_checkpointing": False}]

    def test_cuda_without_4bit_skips_quantization_and_kbit_prep(self, stub_factory):
        stubs = stub_factory(cuda=True)
        _loader().load_base_model({"base_model_id": "org/m", "use_4bit": False}, for_training=True)
        call = stubs.calls["AutoModelForCausalLM.from_pretrained"][-1]
        assert "quantization_config" not in call
        assert stubs.calls["prepare_model_for_kbit_training"] == []


class TestLoadModelForInference:
    @pytest.mark.parametrize("adapter", [None, "", "none", "BASE", "  base "])
    def test_without_adapter(self, ml_stubs, adapter):
        model, tokenizer = _loader().load_model_for_inference("org/m", adapter_dir_or_repo=adapter)
        assert ml_stubs.calls["PeftModel.from_pretrained"] == []
        assert model.eval_calls == 1
        assert tokenizer.padding_side == "left"

    def test_with_adapter(self, ml_stubs, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "hf_secret")
        model, _ = _loader().load_model_for_inference("org/m", adapter_dir_or_repo="outputs/x/final_adapter")
        assert ml_stubs.calls["PeftModel.from_pretrained"] == [
            {"adapter": "outputs/x/final_adapter", "token": "hf_secret"}
        ]
        assert model.eval_calls == 1

    def test_forwards_the_loading_options(self, stub_factory):
        stubs = stub_factory(cuda=True, bf16=True)
        _loader().load_model_for_inference(
            "org/m", use_4bit=False, trust_remote_code=True, mixed_precision="fp16", attn_implementation="eager"
        )
        call = stubs.calls["AutoModelForCausalLM.from_pretrained"][-1]
        assert call["trust_remote_code"] is True
        assert call["dtype"] is stubs.torch.float16
        assert call["attn_implementation"] == "eager"
        assert "quantization_config" not in call
