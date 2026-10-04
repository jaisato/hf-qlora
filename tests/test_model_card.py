"""Plantillas de model card: rellenado, errores y ficheros generados."""

from __future__ import annotations

import pytest
import yaml

from src.model_card import (
    ADAPTER_TEMPLATE_PATH,
    MERGED_TEMPLATE_PATH,
    adapter_card_values,
    render_model_card,
    write_adapter_card,
    write_merged_card,
)


def test_render_replaces_placeholders_with_or_without_spaces():
    assert render_model_card("a {{x}} b {{ y }}", {"x": 1, "y": "z"}) == "a 1 b z"


def test_render_fails_on_missing_values():
    with pytest.raises(KeyError, match="missing"):
        render_model_card("{{missing}}", {})
    with pytest.raises(KeyError, match="missing"):
        render_model_card("a\n{{missing}}\nb", {})


def test_a_line_that_is_only_an_empty_placeholder_disappears():
    """Para claves opcionales del frontmatter: ni la clave ni una línea en blanco."""
    template = "a\n{{opcional}}\nb {{vacio}} c\n  {{ otro }}  \nd"
    values = {"opcional": "", "vacio": "", "otro": "x"}
    assert render_model_card(template, values) == "a\nb  c\n  x  \nd"


def test_shipped_templates_only_use_known_placeholders(tmp_path):
    cfg = {"model": {"base_model_id": "org/m"}, "lora": {}, "training": {}, "dataset": {}}
    adapter = write_adapter_card(tmp_path / "a", cfg)
    merged = write_merged_card(tmp_path / "m", base_model_id="org/m", adapter="x", dtype="torch.float16")
    for path in (adapter, merged):
        assert "{{" not in path.read_text(encoding="utf-8")
    assert ADAPTER_TEMPLATE_PATH.exists() and MERGED_TEMPLATE_PATH.exists()


def test_adapter_card_values_describe_target_modules():
    base = {"model": {"base_model_id": "org/m"}, "training": {}, "dataset": {}}
    assert adapter_card_values({**base, "lora": {"target_modules": "all-linear"}})["target_modules"] == "all-linear"
    assert adapter_card_values({**base, "lora": {"target_modules": ["a", "b"]}})["target_modules"] == "a, b"
    assert adapter_card_values({**base, "lora": {}})["target_modules"] == "por defecto del modelo"


def test_adapter_card_values_describe_the_dataset():
    base = {"model": {"base_model_id": "org/m"}, "training": {}, "lora": {}}
    assert adapter_card_values({**base, "dataset": {"hf_dataset": "org/ds"}})["dataset"] == "org/ds"
    assert adapter_card_values({**base, "dataset": {"train_file": "data/x.jsonl"}})["dataset"] == "data/x.jsonl"
    assert adapter_card_values({**base, "dataset": {}})["dataset"] == "no especificado"


def test_adapter_card_has_valid_front_matter_and_metrics(tmp_path):
    cfg = {
        "model": {"base_model_id": "org/m", "use_4bit": True},
        "lora": {"r": 8, "alpha": 16, "dropout": 0.05, "target_modules": ["q_proj"]},
        "training": {"max_length": 512, "optim": "adamw", "learning_rate": 1e-4, "num_train_epochs": 1},
        "dataset": {"train_file": "data/train.jsonl"},
    }
    path = write_adapter_card(tmp_path, cfg, {"train": {"train_loss": 0.25}})
    text = path.read_text(encoding="utf-8")
    front_matter = yaml.safe_load(text.split("---")[1])
    assert front_matter == {
        "base_model": "org/m",
        "library_name": "peft",
        "pipeline_tag": "text-generation",
        "tags": ["qlora", "lora", "sft", "peft", "transformers"],
    }
    assert '"train_loss": 0.25' in text
    assert "`q_proj`" in text
    assert "`512`" in text
    assert "- Duración: `1 época`" in text


@pytest.mark.parametrize(
    ("training", "duration"),
    [
        ({"num_train_epochs": 1, "max_steps": 800}, "800 pasos de optimizador"),
        ({"num_train_epochs": 3, "max_steps": 1}, "1 paso de optimizador"),
        ({"num_train_epochs": 2.0, "max_steps": -1}, "2 épocas"),
        ({"num_train_epochs": 1.0, "max_steps": -1}, "1 época"),
        ({"num_train_epochs": 0.5, "max_steps": 0}, "0.5 épocas"),
        # Los valores por defecto de `build_sft_config_kwargs`.
        ({}, "3 épocas"),
    ],
)
def test_the_card_tells_the_training_that_runs(training, duration):
    """Con `max_steps > 0` transformers ignora `num_train_epochs`, así que la card da los pasos."""
    cfg = {"model": {"base_model_id": "org/m"}, "lora": {}, "training": training, "dataset": {}}
    assert adapter_card_values(cfg)["training_duration"] == duration


def test_hub_license_goes_to_the_front_matter_only_when_configured(tmp_path):
    cfg = {"model": {"base_model_id": "org/m"}, "lora": {}, "training": {}, "dataset": {}}

    licensed = write_adapter_card(tmp_path / "con", {**cfg, "hub": {"license": "llama3.2"}}).read_text(encoding="utf-8")
    unlicensed = write_adapter_card(tmp_path / "sin", {**cfg, "hub": {"license": None}}).read_text(encoding="utf-8")

    assert yaml.safe_load(licensed.split("---")[1])["license"] == "llama3.2"
    front_matter = unlicensed.split("---")[1]
    assert "license" not in yaml.safe_load(front_matter)
    assert "\n\n" not in front_matter, "ni una línea en blanco donde iba la licencia"


def test_merged_card(tmp_path):
    path = write_merged_card(tmp_path, base_model_id="org/m", adapter="usuario/adaptador", dtype="torch.float16")
    text = path.read_text(encoding="utf-8")
    front_matter = yaml.safe_load(text.split("---")[1])
    assert front_matter["base_model"] == "org/m"
    assert front_matter["library_name"] == "transformers"
    assert "usuario/adaptador" in text and "torch.float16" in text
