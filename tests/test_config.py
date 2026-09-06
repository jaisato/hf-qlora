"""Carga de configuración YAML y ayudantes de entorno."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.config import as_report_to, getenv_bool, load_config, wants_wandb

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestLoadConfig:
    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_config(tmp_path / "nope.yaml")

    def test_non_mapping_yaml_is_rejected(self, tmp_path):
        path = tmp_path / "list.yaml"
        path.write_text("- a\n- b\n", encoding="utf-8")
        with pytest.raises(ValueError):
            load_config(path)

    def test_empty_file_resolves_to_the_defaults(self, tmp_path):
        """Un YAML vacío ya no es un diccionario vacío: es la configuración por defecto.

        `load_config` pasa por el esquema y devuelve lo resuelto, que es lo que
        de verdad va a usar el entrenamiento (y lo que enseña `--print-config`).
        """
        path = tmp_path / "empty.yaml"
        path.write_text("", encoding="utf-8")

        cfg = load_config(path)

        assert cfg["model"]["base_model_id"] == "Qwen/Qwen2.5-1.5B-Instruct"
        assert cfg["training"]["final_adapter_dir"] == "outputs/run/final_adapter"
        assert cfg["dataset"]["train_file"] is None

    def test_reads_nested_values(self, tmp_path):
        path = tmp_path / "cfg.yaml"
        path.write_text("model:\n  base_model_id: org/m\n", encoding="utf-8")
        assert load_config(path)["model"]["base_model_id"] == "org/m"

    def test_unknown_key_is_rejected_naming_it(self, tmp_path):
        path = tmp_path / "typo.yaml"
        path.write_text("training:\n  lerning_rate: 0.1\n", encoding="utf-8")

        with pytest.raises(ValueError) as excinfo:
            load_config(path)

        assert "training.lerning_rate" in str(excinfo.value)


class TestShippedConfigs:
    """Los YAML de configs/ traen todo lo que train.py lee sin valor por defecto."""

    @pytest.mark.parametrize("path", sorted((REPO_ROOT / "configs").glob("*.yaml")), ids=lambda p: p.name)
    def test_required_keys(self, path):
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert cfg["model"]["base_model_id"]
        assert cfg["training"]["output_dir"]
        assert cfg["training"]["final_adapter_dir"]
        assert "r" in cfg["lora"] and "alpha" in cfg["lora"]
        assert "eval_ratio" in cfg["dataset"]
        dataset = cfg["dataset"]
        assert dataset.get("train_file") or dataset.get("hf_dataset")
        assert cfg["hub"]["push_to_hub"] is False


class TestGetenvBool:
    @pytest.mark.parametrize("value", ["1", "true", "True", "YES", "y", "on", " on "])
    def test_truthy(self, monkeypatch, value):
        monkeypatch.setenv("FLAG", value)
        assert getenv_bool("FLAG") is True

    @pytest.mark.parametrize("value", ["0", "false", "no", "off", "whatever"])
    def test_falsy(self, monkeypatch, value):
        monkeypatch.setenv("FLAG", value)
        assert getenv_bool("FLAG", default=True) is False

    def test_default_when_unset_or_empty(self, monkeypatch):
        monkeypatch.delenv("FLAG", raising=False)
        assert getenv_bool("FLAG", default=True) is True
        monkeypatch.setenv("FLAG", "")
        assert getenv_bool("FLAG", default=True) is True


class TestAsReportTo:
    @pytest.mark.parametrize("value", [None, "", "none", "NONE", "false", "no", "off"])
    def test_disabled(self, value):
        assert as_report_to(value) == "none"

    def test_single_integration(self):
        assert as_report_to("wandb") == ["wandb"]

    def test_comma_separated(self):
        assert as_report_to("wandb, tensorboard") == ["wandb", "tensorboard"]

    def test_list_is_normalised(self):
        assert as_report_to(["wandb", " tensorboard ", ""]) == ["wandb", "tensorboard"]

    def test_empty_list_is_disabled(self):
        assert as_report_to([]) == "none"


class TestWantsWandb:
    """El guard antiguo sólo reconocía la cadena exacta `wandb`; la lista se le escapaba."""

    @pytest.mark.parametrize("value", [["wandb"], ["tensorboard", "wandb"], ["WandB"], "wandb", "all", ["all"]])
    def test_positive(self, value):
        assert wants_wandb(value) is True

    @pytest.mark.parametrize("value", ["none", ["tensorboard"], []])
    def test_negative(self, value):
        assert wants_wandb(value) is False

    def test_round_trip_through_as_report_to(self):
        assert wants_wandb(as_report_to("wandb,tensorboard")) is True
        assert wants_wandb(as_report_to(None)) is False
