"""Reglas del esquema de configuración y el comando que lo imprime."""

from __future__ import annotations

import json

import pytest
import yaml

from src.config_schema import ConfigError, TrainConfig, validate_config
from src.print_config import main as print_config_main


def _write(tmp_path, data):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path


class TestDefaultsAndResolution:
    def test_empty_config_is_valid_and_complete(self):
        config = validate_config({})

        assert config.model.base_model_id
        assert config.training.output_dir == "outputs/run"
        assert config.generation.max_new_tokens == 256
        assert config.lora.bias == "none"

    def test_final_adapter_dir_defaults_under_output_dir(self):
        config = validate_config({"training": {"output_dir": "outputs/mio"}})
        assert config.training.final_adapter_dir == "outputs/mio/final_adapter"

    def test_explicit_final_adapter_dir_wins(self):
        config = validate_config({"training": {"output_dir": "a", "final_adapter_dir": "b/adapter"}})
        assert config.training.final_adapter_dir == "b/adapter"

    def test_run_name_falls_back_to_the_project_name(self):
        assert validate_config({"project_name": "mi-proyecto"}).training.run_name == "mi-proyecto"
        named = validate_config({"project_name": "p", "training": {"run_name": "r"}})
        assert named.training.run_name == "r"

    @pytest.mark.parametrize(
        "scheduler",
        [
            "linear",
            "cosine",
            "cosine_with_restarts",
            "polynomial",
            "constant",
            "constant_with_warmup",
            "inverse_sqrt",
            "reduce_lr_on_plateau",
            "cosine_with_min_lr",
            "cosine_warmup_with_min_lr",
            "warmup_stable_decay",
            "greedy",
        ],
    )
    def test_every_scheduler_transformers_has_is_accepted(self, scheduler):
        """`transformers.SchedulerType`, miembro por miembro.

        El esquema rechaza lo que no esté en la lista, así que una ausencia no
        es una omisión: es un scheduler que el runtime acepta y la validación
        refusa antes de llegar a él. Una configuración que entrenaba con
        `cosine_warmup_with_min_lr` -la validación anterior dejaba pasar
        cualquier nombre- pasó a fallar con ConfigError nada más arrancar.
        """
        assert validate_config({"training": {"lr_scheduler_type": scheduler}}).training.lr_scheduler_type == scheduler

    def test_to_dict_is_a_plain_dict_the_rest_of_the_code_can_read(self):
        data = validate_config({"model": {"base_model_id": "org/m"}}).to_dict()

        assert isinstance(data, dict)
        assert data["model"]["base_model_id"] == "org/m"
        # Mutable: train.py hace `dict(cfg["model"])` y le añade claves.
        data["model"]["gradient_checkpointing"] = True


class TestRejectedConfigurations:
    @pytest.mark.parametrize(
        ("data", "expected_key"),
        [
            ({"training": {"max_lenght": 512}}, "training.max_lenght"),
            ({"modle": {}}, "modle"),
            ({"lora": {"rank": 8}}, "lora.rank"),
            ({"dataset": {"eval_ratio": 1.0}}, "dataset.eval_ratio"),
            ({"lora": {"r": 0}}, "lora.r"),
            ({"lora": {"bias": "todos"}}, "lora.bias"),
            ({"training": {"learning_rate": -1}}, "training.learning_rate"),
            ({"training": {"learning_rate": "rápido"}}, "training.learning_rate"),
            # 1.0 era válido en transformers 4.x; la 5 lo leería como un solo
            # paso de calentamiento, así que se rechaza en vez de traducirlo mal.
            ({"training": {"warmup_ratio": 1.0}}, "training.warmup_ratio"),
            ({"training": {"lr_scheduler_type": "cosino"}}, "training.lr_scheduler_type"),
            # Un nombre que Transformers no tiene tampoco pasa por parecerse a
            # los que sí: el esquema es la lista, no un prefijo.
            ({"training": {"lr_scheduler_type": "cosine_warmup"}}, "training.lr_scheduler_type"),
            ({"training": {"num_train_epochs": 0}}, "training.num_train_epochs"),
            ({"training": {"max_steps": -5}}, "training.max_steps"),
            ({"model": {"mixed_precision": "bf116"}}, "model.mixed_precision"),
            ({"model": {"attn_implementation": "sdap"}}, "model.attn_implementation"),
            ({"model": {"use_4bit": "quizás"}}, "model.use_4bit"),
            ({"generation": {"max_new_tokens": 0}}, "generation.max_new_tokens"),
            ({"seed": -1}, "seed"),
            # Va tal cual al frontmatter de la card: sólo identificadores del Hub.
            ({"hub": {"license": "Llama 3.2 Community"}}, "hub.license"),
            ({"hub": {"license": "llama3.2\nlibrary_name: otra"}}, "hub.license"),
        ],
    )
    def test_the_message_names_the_offending_key(self, data, expected_key):
        with pytest.raises(ConfigError) as excinfo:
            validate_config(data, source="config.yaml")

        message = str(excinfo.value)
        assert expected_key in message
        assert "config.yaml" in message

    def test_a_typo_is_reported_as_such(self):
        with pytest.raises(ConfigError) as excinfo:
            validate_config({"training": {"lerning_rate": 1}})
        assert "errata" in str(excinfo.value)

    def test_every_problem_is_reported_at_once(self):
        with pytest.raises(ConfigError) as excinfo:
            validate_config({"lora": {"r": 0, "dropout": 2.0}})

        assert len(excinfo.value.problems) == 2

    def test_top_p_zero_needs_greedy_decoding(self):
        with pytest.raises(ConfigError):
            validate_config({"generation": {"top_p": 0.0, "temperature": 0.7}})
        # Con temperature 0 no se muestrea y top_p ni se envía: es válido.
        assert validate_config({"generation": {"top_p": 0.0, "temperature": 0.0}}).generation.top_p == 0.0

    def test_config_error_is_a_value_error(self):
        """Quien ya capturaba ValueError de load_config sigue funcionando."""
        assert issubclass(ConfigError, ValueError)


class TestAcceptedShapes:
    @pytest.mark.parametrize("value", ["wandb", "wandb,tensorboard", ["wandb", "tensorboard"], "none", None])
    def test_report_to_accepts_every_documented_shape(self, value):
        assert validate_config({"training": {"report_to": value}}).training.report_to == value

    @pytest.mark.parametrize("value", ["all-linear", ["q_proj", "v_proj"], None])
    def test_target_modules_accepts_the_string_and_the_list(self, value):
        assert validate_config({"lora": {"target_modules": value}}).lora.target_modules == value

    @pytest.mark.parametrize("value", ["apache-2.0", "llama3.2", "llama2", "other", "openrail++", None])
    def test_hub_license_accepts_the_hub_identifiers(self, value):
        assert validate_config({"hub": {"license": value}}).hub.license == value

    def test_resume_from_checkpoint_accepts_auto(self):
        assert (
            validate_config({"training": {"resume_from_checkpoint": "auto"}}).training.resume_from_checkpoint == "auto"
        )

    def test_train_config_can_be_built_directly(self):
        assert TrainConfig().training.output_dir == "outputs/run"


class TestPrintConfigCommand:
    def test_prints_the_resolved_yaml(self, tmp_path, capsys):
        path = _write(tmp_path, {"model": {"base_model_id": "org/m"}, "training": {"output_dir": "salida"}})

        assert print_config_main(["--config", str(path)]) == 0

        printed = yaml.safe_load(capsys.readouterr().out)
        assert printed["model"]["base_model_id"] == "org/m"
        assert printed["training"]["final_adapter_dir"] == "salida/final_adapter"
        assert printed["generation"]["max_new_tokens"] == 256

    def test_json_output(self, tmp_path, capsys):
        path = _write(tmp_path, {"project_name": "p"})

        assert print_config_main(["--config", str(path), "--json"]) == 0

        assert json.loads(capsys.readouterr().out)["project_name"] == "p"

    def test_single_section(self, tmp_path, capsys):
        path = _write(tmp_path, {"lora": {"r": 4}})

        assert print_config_main(["--config", str(path), "--section", "lora"]) == 0

        printed = yaml.safe_load(capsys.readouterr().out)
        assert printed == {"r": 4, "alpha": 16, "dropout": 0.05, "bias": "none", "target_modules": None}

    def test_scalar_section(self, tmp_path, capsys):
        path = _write(tmp_path, {"seed": 7})

        assert print_config_main(["--config", str(path), "--section", "seed"]) == 0

        assert yaml.safe_load(capsys.readouterr().out) == {"seed": 7}

    def test_unknown_section_exits_with_an_error(self, tmp_path, capsys):
        path = _write(tmp_path, {})

        assert print_config_main(["--config", str(path), "--section", "loraa"]) == 1

        assert "loraa" in capsys.readouterr().err

    def test_invalid_config_exits_with_the_schema_message(self, tmp_path, capsys):
        path = _write(tmp_path, {"training": {"max_lenght": 512}})

        assert print_config_main(["--config", str(path)]) == 1

        assert "training.max_lenght" in capsys.readouterr().err

    def test_missing_file_exits_with_an_error(self, tmp_path, capsys):
        assert print_config_main(["--config", str(tmp_path / "nope.yaml")]) == 1
        assert "No existe" in capsys.readouterr().err

    def test_shipped_config_by_default(self, capsys):
        assert print_config_main([]) == 0
        assert yaml.safe_load(capsys.readouterr().out)["model"]["base_model_id"]
