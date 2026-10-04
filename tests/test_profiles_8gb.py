"""Los perfiles de 8 GB portados de qlora-rtx8gb, con la pila de ML sustituida por dobles.

Lo que decide si un entrenamiento QLoRA cabe en 8 GB son una docena de valores:
cuantización NF4 con doble cuantización, batch 1 con acumulación, longitud de
secuencia, gradient checkpointing, optimizador paginado de 8 bits y el tamaño
del adaptador. Aquí se fijan los de cada perfil contra los de la fuente y se
comprueba que llegan intactos a lo que se le pide a la pila de ML:
`BitsAndBytesConfig`, `from_pretrained`, `prepare_model_for_kbit_training`,
`LoraConfig` y `SFTConfig`. Que la pila real acepte esos argumentos lo
comprueba `tests/heavy` en CI con todos los YAML de `configs/`.
"""

from __future__ import annotations

import importlib
import os
import re
from typing import Any

import pytest
import yaml

from src.config import load_config, load_train_config
from src.model_card import adapter_card_values
from tests.fakes import REPO_ROOT, write_config

CONFIGS = REPO_ROOT / "configs"

# Lo que cambia de un perfil a otro. De qlora-rtx8gb (configs/rtx8gb_*.yaml),
# con el nombre que tiene en el esquema de este repo, lo que determina la
# memoria; de este kit, `run_name` y la licencia del modelo base para la card
# (`hub.license`, con el identificador que usa el Hub).
PORTED: dict[str, dict[str, Any]] = {
    "llama32_3b_8gb.yaml": {
        "source": "rtx8gb_llama3_2_3b.yaml",
        "base_model_id": "meta-llama/Llama-3.2-3B-Instruct",
        "max_length": 1024,
        "gradient_accumulation_steps": 8,
        "r": 16,
        "alpha": 32,
        "run_name": "llama32-3b-qlora-8gb",
        "license": "llama3.2",
    },
    "llama7b_8gb_tight.yaml": {
        "source": "rtx8gb_llama7b_tight.yaml",
        # La fuente usaba el base `Llama-2-7b-hf`, sin plantilla de chat; ver
        # `test_ported_profiles_train_a_model_with_a_chat_template`.
        "base_model_id": "meta-llama/Llama-2-7b-chat-hf",
        "max_length": 768,
        "gradient_accumulation_steps": 16,
        "r": 8,
        "alpha": 16,
        "run_name": "llama7b-qlora-8gb-tight",
        "license": "llama2",
    },
}

PROFILES = sorted(PORTED)


def _train() -> Any:
    return importlib.import_module("src.train")


def _sft_kwargs(cfg: dict[str, Any]) -> dict[str, Any]:
    return _train().build_sft_config_kwargs(
        cfg,
        output_dir="out",
        seed=cfg["seed"],
        bf16=True,
        fp16=False,
        tf32=True,
        eval_strategy="steps",
        report_to="none",
    )


@pytest.mark.parametrize("name", PROFILES)
class TestPortedProfiles:
    def test_the_quantization_of_the_source(self, name):
        model = load_train_config(CONFIGS / name).model
        assert model.base_model_id == PORTED[name]["base_model_id"]
        assert model.use_4bit is True
        assert model.bnb_4bit_quant_type == "nf4"
        assert model.bnb_4bit_use_double_quant is True
        assert model.attn_implementation == "sdpa"
        assert model.mixed_precision == "auto"

    def test_the_memory_levers_of_the_source(self, name):
        training = load_train_config(CONFIGS / name).training
        expected = PORTED[name]
        assert training.per_device_train_batch_size == 1
        assert training.per_device_eval_batch_size == 1
        assert training.gradient_accumulation_steps == expected["gradient_accumulation_steps"]
        assert training.max_length == expected["max_length"]
        assert training.gradient_checkpointing is True
        assert training.optim == "paged_adamw_8bit"
        assert training.packing is False

    def test_the_schedule_of_the_source(self, name):
        """800 pasos exactos, como la fuente; no es un tope.

        Con `max_steps > 0` transformers ignora `num_train_epochs` y repite el
        dataset hasta completar los pasos. El 1 se queda porque la fuente lo
        trae, pero no tiene efecto: la card publica los pasos, no las épocas.
        """
        training = load_train_config(CONFIGS / name).training
        assert training.learning_rate == pytest.approx(2e-4)
        assert training.lr_scheduler_type == "cosine"
        assert training.warmup_ratio == pytest.approx(0.03)
        assert training.max_grad_norm == pytest.approx(0.3)
        assert training.weight_decay == 0.0
        assert training.max_steps == 800
        assert training.num_train_epochs == 1.0
        assert (training.logging_steps, training.save_steps, training.eval_steps) == (10, 100, 100)
        assert training.save_total_limit == 3

    def test_the_adapter_of_the_source(self, name):
        lora = load_train_config(CONFIGS / name).lora
        assert lora.r == PORTED[name]["r"]
        assert lora.alpha == PORTED[name]["alpha"]
        assert lora.dropout == pytest.approx(0.05)
        assert lora.bias == "none"
        assert lora.target_modules == ["q_proj", "v_proj"]

    def test_outputs_do_not_collide_with_other_profiles(self, name):
        output_dir = load_train_config(CONFIGS / name).training.output_dir
        others = [load_train_config(path).training.output_dir for path in CONFIGS.glob("*.yaml") if path.name != name]
        assert output_dir not in others

    def test_sft_config_receives_the_whole_profile(self, ml_stubs, name):
        """El diccionario entero, como con `LoraConfig`: un valor que no se nombra aquí no pasa."""
        expected = PORTED[name]
        kwargs = _sft_kwargs(load_config(CONFIGS / name))
        assert kwargs == {
            # De la fuente.
            "seed": 42,
            "max_steps": 800,
            "num_train_epochs": 1.0,  # sin efecto con max_steps > 0, como en la fuente
            "per_device_train_batch_size": 1,
            "per_device_eval_batch_size": 1,
            "gradient_accumulation_steps": expected["gradient_accumulation_steps"],
            "learning_rate": pytest.approx(2e-4),
            "lr_scheduler_type": "cosine",
            "warmup_steps": pytest.approx(0.03),  # warmup_ratio, con el nombre de transformers 5
            "weight_decay": 0.0,
            "max_grad_norm": pytest.approx(0.3),
            "optim": "paged_adamw_8bit",
            "gradient_checkpointing": True,
            "gradient_checkpointing_kwargs": {"use_reentrant": False},
            "logging_steps": 10,
            "eval_steps": 100,
            "save_strategy": "steps",
            "save_steps": 100,
            "save_total_limit": 3,
            "max_length": expected["max_length"],
            "completion_only_loss": True,  # train_on_inputs: false
            # De este kit, igual en todos los perfiles; ver docs/PROFILES.md.
            "run_name": expected["run_name"],
            "data_seed": 42,
            "logging_first_step": True,
            "packing": False,
            "dataset_num_proc": 1,
            "dataloader_num_workers": 0,
            "torch_empty_cache_steps": None,
            "push_to_hub": False,
            # Lo que `main()` decide según la GPU, el dataset y el registro.
            "output_dir": "out",
            "bf16": True,
            "fp16": False,
            "tf32": True,
            "eval_strategy": "steps",
            "report_to": "none",
        }

    def test_lora_config_receives_the_adapter(self, ml_stubs, name):
        config = _train().build_peft_config(load_config(CONFIGS / name)["lora"])
        assert config.kwargs == {
            "r": PORTED[name]["r"],
            "lora_alpha": PORTED[name]["alpha"],
            "lora_dropout": pytest.approx(0.05),
            "bias": "none",
            "task_type": "CAUSAL_LM",
            "target_modules": ["q_proj", "v_proj"],
        }

    def test_the_card_tells_what_runs_and_under_which_license(self, name):
        """Los pasos que se dan, no un «Épocas: 1» que transformers ignora."""
        values = adapter_card_values(load_config(CONFIGS / name))
        assert values["training_duration"] == "800 pasos de optimizador"
        assert values["license_metadata"] == f"license: {PORTED[name]['license']}"

    def test_the_base_model_is_loaded_in_nf4_on_gpu_zero(self, stub_factory, name):
        stubs = stub_factory(cuda=True, bf16=True)
        cfg = load_config(CONFIGS / name)
        model_cfg = dict(cfg["model"], gradient_checkpointing=cfg["training"]["gradient_checkpointing"])

        importlib.import_module("src.model_loader").load_base_model(model_cfg, for_training=True)

        assert stubs.calls["BitsAndBytesConfig"] == [
            {
                "load_in_4bit": True,
                "bnb_4bit_compute_dtype": stubs.torch.bfloat16,
                "bnb_4bit_quant_type": "nf4",
                "bnb_4bit_use_double_quant": True,
            }
        ]
        (call,) = stubs.calls["AutoModelForCausalLM.from_pretrained"]
        assert call["name"] == PORTED[name]["base_model_id"]
        # Todo en la GPU 0, como en la fuente: accelerate no deja entrenar un
        # modelo cargado en 4 bits con capas descargadas en CPU o disco.
        assert call["device_map"] == {"": 0}
        assert call["attn_implementation"] == "sdpa"
        assert stubs.calls["prepare_model_for_kbit_training"] == [{"use_gradient_checkpointing": True}]

    def test_main_wires_the_profile_to_the_trainer(self, stub_factory, tmp_path, clean_training_env, name):
        stubs = stub_factory(cuda=True, bf16=True)
        config = write_config(tmp_path, base=f"configs/{name}")

        _train().main(["--config", str(config)])

        (sft_kwargs,) = stubs.calls["SFTConfig"]
        assert sft_kwargs["optim"] == "paged_adamw_8bit"
        assert sft_kwargs["max_length"] == PORTED[name]["max_length"]
        assert sft_kwargs["gradient_accumulation_steps"] == PORTED[name]["gradient_accumulation_steps"]
        assert sft_kwargs["bf16"] is True and sft_kwargs["tf32"] is True
        (trainer_kwargs,) = stubs.calls["SFTTrainer"]
        assert trainer_kwargs["peft_config"].kwargs["target_modules"] == ["q_proj", "v_proj"]
        assert trainer_kwargs["peft_config"].kwargs["r"] == PORTED[name]["r"]
        # La fuente fijaba además max_split_size_mb:128; ver docs/PROFILES.md.
        assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"

        card = (tmp_path / "out" / "final_adapter" / "README.md").read_text(encoding="utf-8")
        assert yaml.safe_load(card.split("---")[1])["license"] == PORTED[name]["license"]
        assert "- Duración: `800 pasos de optimizador`" in card


# Los sufijos con los que los repos del Hub marcan un modelo ajustado para
# conversar: `-Instruct` (Qwen, Llama 3), `-chat` (Llama 2) e `-it` (Gemma).
_CHAT_MODEL = re.compile(r"instruct|chat|-it\b")


def _looks_like_a_chat_model(model_id: str) -> bool:
    return bool(_CHAT_MODEL.search(model_id.lower()))


@pytest.mark.parametrize(
    ("model_id", "is_chat"),
    [
        ("Qwen/Qwen2.5-1.5B-Instruct", True),
        ("meta-llama/Llama-2-7b-chat-hf", True),
        ("google/gemma-2-2b-it", True),
        ("google/gemma-3-1b-it-qat-q4_0-unquantized", True),
        ("meta-llama/Llama-2-7b-hf", False),
        ("Qwen/Qwen2.5-1.5B", False),
        ("google/gemma-2-2b", False),
    ],
)
def test_the_name_check_knows_the_usual_suffixes(model_id, is_chat):
    assert _looks_like_a_chat_model(model_id) is is_chat


@pytest.mark.parametrize("name", PROFILES)
def test_ported_profiles_train_a_model_with_a_chat_template(name):
    """El kit entrena y sirve siempre en formato conversacional.

    `src/data_utils.py` convierte cada fila en mensajes y `SFTTrainer` les
    aplica la plantilla de chat del tokenizador; la inferencia, la evaluación y
    la API hacen lo mismo. Un modelo base sin plantilla (el `Llama-2-7b-hf` del
    perfil 7B de la fuente) falla al preparar el dataset, así que los perfiles
    portados usan variantes instruct/chat. Es una comprobación por nombre: no
    hay red en esta suite para mirar el `tokenizer_config.json`.

    Solo cubre los perfiles portados, cuyos ids conocemos: aplicada a cualquier
    perfil rechazaría modelos de chat válidos cuyo nombre no lleva sufijo
    (`Qwen/Qwen3-4B`) o rutas locales. Para esos, transformers ya falla de forma
    explícita al preparar el dataset si el tokenizador no trae plantilla.
    """
    model_id = load_train_config(CONFIGS / name).model.base_model_id
    assert _looks_like_a_chat_model(model_id), model_id
