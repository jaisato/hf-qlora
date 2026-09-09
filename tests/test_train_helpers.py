"""`src/train.py` con la pila de ML sustituida por dobles.

La regresión importante está en `TestMainPublishing`: lo que se sube al Hub es
la carpeta final del adaptador con una lista de exclusión que deja fuera
`training_args.bin` (el pickle que llevaba HF_TOKEN), y nunca a través de
`trainer.push_to_hub()`.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest
import yaml
from huggingface_hub.utils import filter_repo_objects

from tests.fakes import REPO_ROOT, FakeDataset, write_config


def _train():
    return importlib.import_module("src.train")


class TestFindLatestCheckpoint:
    def test_no_directory_no_checkpoint(self, ml_stubs, tmp_path):
        assert _train().find_latest_checkpoint(tmp_path / "no-existe") is None

    def test_empty_directory(self, ml_stubs, tmp_path):
        assert _train().find_latest_checkpoint(tmp_path) is None

    def test_picks_the_highest_step_not_the_alphabetical_last(self, ml_stubs, tmp_path):
        for step in (500, 1000, 50):
            (tmp_path / f"checkpoint-{step}").mkdir()

        assert _train().find_latest_checkpoint(tmp_path) == tmp_path / "checkpoint-1000"

    def test_ignores_anything_that_is_not_a_numbered_checkpoint_directory(self, ml_stubs, tmp_path):
        (tmp_path / "checkpoint-2").mkdir()
        (tmp_path / "checkpoint-final").mkdir()
        (tmp_path / "final_adapter").mkdir()
        (tmp_path / "checkpoint-9").write_text("no soy una carpeta", encoding="utf-8")

        assert _train().find_latest_checkpoint(tmp_path) == tmp_path / "checkpoint-2"

    def test_the_newest_by_step_wins_over_the_newest_by_mtime(self, ml_stubs, tmp_path):
        """Copiar una carpeta cambia las fechas; el número de paso no."""
        import os
        import time

        (tmp_path / "checkpoint-1000").mkdir()
        (tmp_path / "checkpoint-10").mkdir()
        os.utime(tmp_path / "checkpoint-10", (time.time() + 100, time.time() + 100))

        assert _train().find_latest_checkpoint(tmp_path) == tmp_path / "checkpoint-1000"


class TestResolveResumeCheckpoint:
    @pytest.mark.parametrize("value", [None, ""])
    def test_nothing_to_resume(self, ml_stubs, tmp_path, value):
        assert _train().resolve_resume_checkpoint(value, tmp_path) is None

    def test_auto_resolves_to_the_latest(self, ml_stubs, tmp_path):
        (tmp_path / "checkpoint-3").mkdir()

        assert _train().resolve_resume_checkpoint("AUTO", tmp_path) == str(tmp_path / "checkpoint-3")

    def test_auto_without_checkpoints_says_where_it_looked(self, ml_stubs, tmp_path):
        with pytest.raises(FileNotFoundError) as excinfo:
            _train().resolve_resume_checkpoint("auto", tmp_path)

        assert str(tmp_path) in str(excinfo.value)

    def test_an_explicit_path_is_kept(self, ml_stubs, tmp_path):
        checkpoint = tmp_path / "checkpoint-3"
        checkpoint.mkdir()

        assert _train().resolve_resume_checkpoint(str(checkpoint), tmp_path) == str(checkpoint)

    def test_an_explicit_path_that_does_not_exist_is_an_error(self, ml_stubs, tmp_path):
        with pytest.raises(FileNotFoundError, match="No existe el checkpoint"):
            _train().resolve_resume_checkpoint(str(tmp_path / "nope"), tmp_path)


class TestSelectSamples:
    @pytest.mark.parametrize("max_samples", [None, 0, -3])
    def test_no_limit(self, ml_stubs, max_samples):
        dataset = FakeDataset([{"a": i} for i in range(5)])
        assert _train()._select_samples(dataset, max_samples) is dataset

    def test_limits_to_the_first_n(self, ml_stubs):
        dataset = FakeDataset([{"a": i} for i in range(5)])
        assert [r["a"] for r in _train()._select_samples(dataset, 2)] == [0, 1]

    def test_a_limit_above_the_size_keeps_everything(self, ml_stubs):
        dataset = FakeDataset([{"a": i} for i in range(5)])
        assert len(_train()._select_samples(dataset, "50")) == 5


class TestResolveTargetModules:
    def test_none_and_blank(self, ml_stubs):
        resolve = _train()._resolve_target_modules
        assert resolve(None) is None
        assert resolve("   ") is None
        assert resolve([]) is None

    def test_all_linear_is_passed_through_as_a_string(self, ml_stubs):
        """`list("all-linear")` daba letras sueltas."""
        assert _train()._resolve_target_modules("all-linear") == "all-linear"

    def test_lists_are_cleaned(self, ml_stubs):
        assert _train()._resolve_target_modules(["q_proj", " v_proj ", ""]) == ["q_proj", "v_proj"]

    def test_build_peft_config_uses_it(self, ml_stubs):
        config = _train().build_peft_config({"r": 4, "alpha": 8, "target_modules": "all-linear"})
        assert config.kwargs["target_modules"] == "all-linear"
        assert config.kwargs["r"] == 4
        assert config.kwargs["lora_alpha"] == 8
        assert config.kwargs["task_type"] == "CAUSAL_LM"


class TestBuildSftConfigKwargs:
    @pytest.fixture
    def kwargs(self, ml_stubs):
        cfg = yaml.safe_load((REPO_ROOT / "configs" / "qwen15b_8gb.yaml").read_text(encoding="utf-8"))
        return _train().build_sft_config_kwargs(
            cfg,
            output_dir="out",
            seed=7,
            bf16=True,
            fp16=False,
            tf32=True,
            eval_strategy="steps",
            report_to=["wandb"],
        )

    def test_use_cache_is_left_to_its_default(self, kwargs):
        """El TypeError que impedía arrancar el entrenamiento, y su secuela.

        En transformers 4.x `use_cache` no era un campo de `TrainingArguments` y
        pasarlo rompía al arrancar; la 5 lo añade con False por defecto y el
        Trainer lo escribe en `model.config`. Como el valor que se quiere es el
        defecto, no se pasa: el mismo kwargs vale para cualquier 5.x, tuviera o
        no el campo. tests/heavy fija el defecto contra la pila real.
        """
        assert "use_cache" not in kwargs

    def test_no_hub_credentials_reach_training_arguments(self, kwargs):
        """Con hub_token dentro, Trainer lo serializaba en training_args.bin y lo subía."""
        assert "hub_token" not in kwargs
        assert "hub_model_id" not in kwargs
        assert "hub_private_repo" not in kwargs
        assert kwargs["push_to_hub"] is False

    def test_values_come_from_the_yaml(self, kwargs):
        assert kwargs["max_length"] == 768
        assert kwargs["per_device_train_batch_size"] == 1
        assert kwargs["gradient_accumulation_steps"] == 16
        assert kwargs["optim"] == "paged_adamw_8bit"
        assert kwargs["learning_rate"] == 0.0002
        assert kwargs["torch_empty_cache_steps"] == 10
        assert kwargs["run_name"] == "qwen15b-qlora-asus-8gb"

    def test_passthrough_arguments(self, kwargs):
        assert kwargs["output_dir"] == "out"
        assert kwargs["seed"] == 7 and kwargs["data_seed"] == 7
        assert kwargs["bf16"] is True and kwargs["fp16"] is False and kwargs["tf32"] is True
        assert kwargs["eval_strategy"] == "steps"
        assert kwargs["report_to"] == ["wandb"]
        assert kwargs["completion_only_loss"] is True
        assert kwargs["gradient_checkpointing_kwargs"] == {"use_reentrant": False}

    def test_transformers_5_spelling_of_the_arguments(self, kwargs):
        """`warmup_ratio` y `save_safetensors` ya no son campos: pasarlos es un TypeError."""
        assert "warmup_ratio" not in kwargs
        assert kwargs["warmup_steps"] == 0.03, "la proporción del YAML viaja como float en [0, 1)"
        assert "save_safetensors" not in kwargs

    def test_a_full_training_warmup_has_no_spelling_in_transformers_5(self, ml_stubs):
        """`warmup_ratio: 1.0` viajaba como `warmup_steps=1.0`, que la 5 lee como un solo paso."""
        with pytest.raises(ValueError, match="warmup_ratio"):
            _train().build_sft_config_kwargs(
                {"training": {"warmup_ratio": 1.0}},
                output_dir="o",
                seed=1,
                bf16=False,
                fp16=False,
                tf32=False,
                eval_strategy="no",
                report_to="none",
            )

    def test_defaults_when_the_yaml_is_sparse(self, ml_stubs):
        kwargs = _train().build_sft_config_kwargs(
            {}, output_dir="o", seed=1, bf16=False, fp16=False, tf32=False, eval_strategy="no", report_to="none"
        )
        assert kwargs["max_length"] == 768
        assert kwargs["num_train_epochs"] == 3.0
        assert kwargs["torch_empty_cache_steps"] is None
        assert kwargs["dataset_num_proc"] == 1


class TestLoadTrainEvalDatasets:
    def test_local_files(self, ml_stubs):
        cfg = {
            "dataset": {
                "train_file": str(REPO_ROOT / "data" / "train.jsonl"),
                "eval_file": str(REPO_ROOT / "data" / "eval.jsonl"),
                "system_prompt": "Sistema",
            }
        }
        train, evaluation = _train().load_train_eval_datasets(cfg)
        assert len(train) == 16 and len(evaluation) == 4
        assert set(train.column_names) == {"prompt", "completion"}
        assert train[0]["prompt"][0] == {"role": "system", "content": "Sistema"}

    def test_max_samples_are_applied(self, ml_stubs):
        cfg = {
            "dataset": {
                "train_file": str(REPO_ROOT / "data" / "train.jsonl"),
                "eval_file": str(REPO_ROOT / "data" / "eval.jsonl"),
                "max_train_samples": 3,
                "max_eval_samples": 2,
            }
        }
        train, evaluation = _train().load_train_eval_datasets(cfg)
        assert len(train) == 3 and len(evaluation) == 2

    def test_missing_train_file_is_an_error(self, ml_stubs, tmp_path):
        with pytest.raises(FileNotFoundError, match="train_file"):
            _train().load_train_eval_datasets({"dataset": {"train_file": str(tmp_path / "nope.jsonl")}})

    def test_missing_eval_file_is_an_error_not_a_silent_skip(self, ml_stubs, tmp_path):
        cfg = {
            "dataset": {
                "train_file": str(REPO_ROOT / "data" / "train.jsonl"),
                "eval_file": str(tmp_path / "nope.jsonl"),
            }
        }
        with pytest.raises(FileNotFoundError, match="eval_file"):
            _train().load_train_eval_datasets(cfg)

    def test_no_source_is_an_error(self, ml_stubs):
        with pytest.raises(ValueError, match="train_file"):
            _train().load_train_eval_datasets({"dataset": {}})

    def test_eval_ratio_splits_the_train_file(self, ml_stubs):
        cfg = {"seed": 3, "dataset": {"train_file": str(REPO_ROOT / "data" / "train.jsonl"), "eval_ratio": 0.25}}
        train, evaluation = _train().load_train_eval_datasets(cfg)
        assert len(evaluation) == 4
        assert len(train) + len(evaluation) == 16

    def test_eval_ratio_is_ignored_when_there_is_an_eval_file(self, ml_stubs):
        cfg = {
            "dataset": {
                "train_file": str(REPO_ROOT / "data" / "train.jsonl"),
                "eval_file": str(REPO_ROOT / "data" / "eval.jsonl"),
                "eval_ratio": 0.5,
            }
        }
        train, evaluation = _train().load_train_eval_datasets(cfg)
        assert len(train) == 16 and len(evaluation) == 4

    @pytest.mark.parametrize("ratio", [1.0, 1.5])
    def test_eval_ratio_must_be_a_fraction(self, ml_stubs, ratio):
        cfg = {"dataset": {"train_file": str(REPO_ROOT / "data" / "train.jsonl"), "eval_ratio": ratio}}
        with pytest.raises(ValueError, match="eval_ratio"):
            _train().load_train_eval_datasets(cfg)

    def test_hub_dataset_with_eval_split(self, ml_stubs, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "hf_secret")
        rows = [{"prompt": "P", "completion": "C"}]
        ml_stubs.hub_datasets[("org/ds", "train_sft[:10]")] = rows * 3
        ml_stubs.hub_datasets[("org/ds", "test_sft")] = rows
        cfg = {"dataset": {"hf_dataset": "org/ds", "train_split": "train_sft[:10]", "eval_split": "test_sft"}}
        train, evaluation = _train().load_train_eval_datasets(cfg)
        assert len(train) == 3 and len(evaluation) == 1
        calls = ml_stubs.calls["load_dataset"]
        assert [c["split"] for c in calls] == ["train_sft[:10]", "test_sft"]
        assert all(c["token"] == "hf_secret" for c in calls)

    def test_hub_dataset_without_eval_split(self, ml_stubs):
        ml_stubs.hub_datasets[("org/ds", "train")] = [{"prompt": "P", "completion": "C"}]
        train, evaluation = _train().load_train_eval_datasets({"dataset": {"hf_dataset": "org/ds"}})
        assert len(train) == 1 and evaluation is None


class TestModelCard:
    def test_front_matter_and_metrics(self, ml_stubs, tmp_path):
        cfg = yaml.safe_load((REPO_ROOT / "configs" / "qwen15b_8gb.yaml").read_text(encoding="utf-8"))
        _train()._create_model_card(tmp_path, cfg, {"train": {"train_loss": 0.5}})
        text = (tmp_path / "README.md").read_text(encoding="utf-8")
        front_matter = yaml.safe_load(text.split("---")[1])
        assert front_matter["base_model"] == "Qwen/Qwen2.5-1.5B-Instruct"
        assert front_matter["library_name"] == "peft"
        assert "qlora" in front_matter["tags"]
        assert '"train_loss": 0.5' in text
        assert "{{" not in text

    def test_custom_template_from_the_yaml(self, ml_stubs, tmp_path):
        template = tmp_path / "card.md"
        template.write_text("# {{base_model_id}} r={{lora_r}}\n", encoding="utf-8")
        cfg = {
            "model": {"base_model_id": "org/m"},
            "lora": {"r": 4},
            "training": {},
            "hub": {"model_card_template": str(template)},
        }
        _train()._create_model_card(tmp_path / "adapter", cfg)
        assert (tmp_path / "adapter" / "README.md").read_text(encoding="utf-8") == "# org/m r=4\n"

    @pytest.mark.parametrize(
        ("template", "error"),
        [
            (None, OSError),
            ("# {{no_existe}}\n", KeyError),
        ],
        ids=["a template that is not there", "a placeholder with no value"],
    )
    def test_a_broken_template_is_found_before_training(self, ml_stubs, tmp_path, clean_training_env, template, error):
        """La card se escribe *después* de entrenar, evaluar y guardar.

        Una `hub.model_card_template` que falta, que no se puede leer o que usa
        un marcador sin valor no se descubría hasta ahí, y la excepción se
        llevaba por delante la publicación automática al Hub tras horas de
        trabajo. Ahora se renderiza al arrancar, con los valores de verdad, y se
        tira el resultado.
        """
        path = tmp_path / "card.md"
        if template is not None:
            path.write_text(template, encoding="utf-8")

        config = write_config(tmp_path, {"hub": {"model_card_template": str(path)}})
        train = _train()

        with pytest.raises(error):
            train.main(["--config", str(config)])

        assert ml_stubs.calls["SFTTrainer"] == [], "ni se llegó a construir el entrenador"


@pytest.fixture
def clean_training_env(monkeypatch):
    for name in ("WANDB_MODE", "WANDB_PROJECT", "TOKENIZERS_PARALLELISM", "PYTORCH_CUDA_ALLOC_CONF", "HF_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("HF_HUB_REPO_ID", raising=False)


class TestMainWithoutPublishing:
    def test_end_to_end_with_stubs(self, ml_stubs, tmp_path, clean_training_env):
        config = write_config(tmp_path)
        train = _train()

        train.main(["--config", str(config)])

        # Datos y semilla.
        assert ml_stubs.calls["set_seed"] == [42]
        trainer_kwargs = ml_stubs.calls["SFTTrainer"][0]
        assert len(trainer_kwargs["train_dataset"]) == 12  # max_train_samples del YAML de humo
        assert len(trainer_kwargs["eval_dataset"]) == 4
        assert trainer_kwargs["processing_class"] is ml_stubs.tokenizer
        assert trainer_kwargs["peft_config"].kwargs["target_modules"] == [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]

        # Argumentos del SFTConfig real.
        sft_kwargs = ml_stubs.calls["SFTConfig"][0]
        assert "use_cache" not in sft_kwargs
        assert "hub_token" not in sft_kwargs
        assert sft_kwargs["push_to_hub"] is False
        assert sft_kwargs["eval_strategy"] == "steps"
        assert sft_kwargs["bf16"] is False and sft_kwargs["fp16"] is False and sft_kwargs["tf32"] is False
        assert sft_kwargs["report_to"] == ["wandb"]

        # Salidas.
        final_dir = tmp_path / "out" / "final_adapter"
        assert ml_stubs.calls["save_model"] == [str(final_dir)]
        assert ml_stubs.tokenizer.saved_to == [str(final_dir)]
        metrics = json.loads((tmp_path / "out" / "all_metrics.json").read_text(encoding="utf-8"))
        assert metrics["train"]["train_samples"] == 12
        assert metrics["eval"]["eval_samples"] == 4
        assert metrics["eval"]["eval_loss"] == 0.7
        assert (final_dir / "README.md").exists()

        # Nada se publica, y menos a través del Trainer.
        assert ml_stubs.calls["trainer.push_to_hub"] == []

        # W&B offline por defecto.
        import os

        assert os.environ["WANDB_MODE"] == "offline"
        assert os.environ["WANDB_PROJECT"] == "hf-qlora-wsl2-smoke"

    def test_wandb_guard_also_covers_the_list_form(self, ml_stubs, tmp_path, clean_training_env):
        config = write_config(tmp_path, {"training": {"report_to": ["wandb", "tensorboard"]}})
        _train().main(["--config", str(config)])
        import os

        assert os.environ["WANDB_MODE"] == "offline"
        assert ml_stubs.calls["SFTConfig"][0]["report_to"] == ["wandb", "tensorboard"]

    def test_no_wandb_env_when_reporting_is_off(self, ml_stubs, tmp_path, clean_training_env):
        config = write_config(tmp_path, {"training": {"report_to": "none"}})
        _train().main(["--config", str(config)])
        import os

        assert "WANDB_MODE" not in os.environ
        assert ml_stubs.calls["SFTConfig"][0]["report_to"] == "none"

    def test_without_eval_there_is_no_evaluation(self, ml_stubs, tmp_path, clean_training_env):
        config = write_config(tmp_path, {"dataset": {"eval_file": None, "max_eval_samples": None}})
        _train().main(["--config", str(config)])
        assert ml_stubs.calls["SFTConfig"][0]["eval_strategy"] == "no"
        assert ml_stubs.calls["evaluate"] == []
        metrics = json.loads((tmp_path / "out" / "all_metrics.json").read_text(encoding="utf-8"))
        assert "eval" not in metrics

    def test_resume_from_checkpoint_is_forwarded(self, ml_stubs, tmp_path, clean_training_env):
        config = write_config(tmp_path)
        checkpoint = tmp_path / "out" / "checkpoint-5"
        checkpoint.mkdir(parents=True)
        _train().main(["--config", str(config), "--resume-from-checkpoint", str(checkpoint)])
        assert ml_stubs.calls["train"] == [str(checkpoint)]

    def test_resume_auto_picks_the_highest_step(self, ml_stubs, tmp_path, clean_training_env, capsys):
        config = write_config(tmp_path)
        for step in (5, 500, 1000):
            (tmp_path / "out" / f"checkpoint-{step}").mkdir(parents=True)

        _train().main(["--config", str(config), "--resume-from-checkpoint", "auto"])

        assert ml_stubs.calls["train"] == [str(tmp_path / "out" / "checkpoint-1000")]
        assert "Reanudando desde" in capsys.readouterr().out

    def test_resume_auto_from_the_yaml_works_too(self, ml_stubs, tmp_path, clean_training_env):
        config = write_config(tmp_path, {"training": {"resume_from_checkpoint": "auto"}})
        (tmp_path / "out" / "checkpoint-7").mkdir(parents=True)

        _train().main(["--config", str(config)])

        assert ml_stubs.calls["train"] == [str(tmp_path / "out" / "checkpoint-7")]

    def test_resume_auto_without_checkpoints_fails_before_loading_anything(
        self, ml_stubs, tmp_path, clean_training_env
    ):
        config = write_config(tmp_path)

        with pytest.raises(FileNotFoundError, match="checkpoint-"):
            _train().main(["--config", str(config), "--resume-from-checkpoint", "auto"])

        # Ni modelo ni dataset: el error llega en milisegundos.
        assert ml_stubs.calls["AutoModelForCausalLM.from_pretrained"] == []
        assert ml_stubs.calls["load_dataset"] == []

    def test_a_checkpoint_that_does_not_exist_fails_early(self, ml_stubs, tmp_path, clean_training_env):
        config = write_config(tmp_path)

        with pytest.raises(FileNotFoundError, match="No existe el checkpoint"):
            _train().main(["--config", str(config), "--resume-from-checkpoint", str(tmp_path / "chekpoint-5")])

    def test_gpu_settings_when_cuda_is_available(self, stub_factory, tmp_path, clean_training_env):
        stubs = stub_factory(cuda=True, bf16=True)
        config = write_config(tmp_path)
        _train().main(["--config", str(config)])
        sft_kwargs = stubs.calls["SFTConfig"][0]
        assert sft_kwargs["bf16"] is True and sft_kwargs["fp16"] is False and sft_kwargs["tf32"] is True
        assert stubs.torch.backends.cuda.matmul.allow_tf32 is True
        # Cuantizado y preparado para k-bit.
        assert stubs.calls["prepare_model_for_kbit_training"] == [{"use_gradient_checkpointing": True}]

    def test_tf32_is_not_requested_from_a_gpu_that_does_not_have_it(self, stub_factory, tmp_path, clean_training_env):
        """TF32 es de Ampere (capacidad 8.0) en adelante; una Turing no lo tiene.

        `tf32=True` se pasaba a `SFTConfig` con sólo que hubiera CUDA, y
        `TrainingArguments` lo comprueba de verdad: en una RTX 2070 o 2080 -de
        8 GB, justo las tarjetas a las que apunta este kit- lanzaba
        `ValueError: --tf32 requires Ampere or a newer GPU` antes de entrenar
        nada. `allow_tf32` sobre el backend se queda como estaba, que en esas
        tarjetas es un ajuste que torch ignora.
        """
        stubs = stub_factory(cuda=True, bf16=False, compute_capability=(7, 5))
        config = write_config(tmp_path)
        _train().main(["--config", str(config)])
        sft_kwargs = stubs.calls["SFTConfig"][0]
        assert sft_kwargs["tf32"] is False
        assert sft_kwargs["fp16"] is True and sft_kwargs["bf16"] is False

    def test_oom_prints_a_hint_and_propagates(self, ml_stubs, tmp_path, clean_training_env, capsys):
        ml_stubs.train_raises = ml_stubs.torch.cuda.OutOfMemoryError("CUDA out of memory")
        config = write_config(tmp_path)
        with pytest.raises(ml_stubs.torch.cuda.OutOfMemoryError):
            _train().main(["--config", str(config)])
        assert "Sin memoria" in capsys.readouterr().out

    def test_other_training_errors_propagate_without_the_hint(self, ml_stubs, tmp_path, clean_training_env, capsys):
        ml_stubs.train_raises = RuntimeError("otra cosa")
        config = write_config(tmp_path)
        with pytest.raises(RuntimeError, match="otra cosa"):
            _train().main(["--config", str(config)])
        assert "Sin memoria" not in capsys.readouterr().out


class TestMainPublishing:
    @pytest.fixture
    def hub_calls(self, monkeypatch):
        """Sustituye las tres llamadas al Hub por registros."""
        import src.hub as hub

        calls: dict[str, list] = {"create_repo": [], "update_repo_settings": [], "upload_folder": []}

        def record(name):
            def fn(**kwargs):
                calls[name].append(kwargs)
                return f"{name}-ok"

            return fn

        for name in calls:
            monkeypatch.setattr(hub, name, record(name))
        return calls

    def test_publishes_the_final_adapter_folder_without_training_args(
        self, ml_stubs, tmp_path, clean_training_env, monkeypatch, hub_calls
    ):
        monkeypatch.setenv("HF_TOKEN", "hf_secret")
        monkeypatch.setenv("HF_HUB_REPO_ID", "usuario/adaptador")
        monkeypatch.setenv("HF_HUB_PRIVATE", "false")
        config = write_config(tmp_path, {"hub": {"push_to_hub": True, "commit_message": "Fin"}})

        _train().main(["--config", str(config)])

        final_dir = tmp_path / "out" / "final_adapter"
        # El Trainer no publica nada: ni en save_model ni con push_to_hub().
        assert ml_stubs.calls["trainer.push_to_hub"] == []
        assert ml_stubs.calls["SFTConfig"][0]["push_to_hub"] is False

        assert hub_calls["create_repo"] == [
            {
                "repo_id": "usuario/adaptador",
                "repo_type": "model",
                "private": False,
                "exist_ok": True,
                "token": "hf_secret",
            }
        ]
        assert hub_calls["update_repo_settings"] == [
            {"repo_id": "usuario/adaptador", "private": False, "repo_type": "model", "token": "hf_secret"}
        ]
        (upload,) = hub_calls["upload_folder"]
        assert upload["folder_path"] == str(final_dir)
        assert upload["repo_id"] == "usuario/adaptador"
        assert upload["commit_message"] == "Fin"
        assert "training_args.bin" in upload["ignore_patterns"]

        # Con la semántica real de patrones de huggingface_hub: el pickle de los
        # argumentos queda fuera, el adaptador y la card van dentro.
        files = [p.relative_to(final_dir).as_posix() for p in final_dir.rglob("*") if p.is_file()]
        assert "training_args.bin" in files
        uploaded = set(filter_repo_objects(files, ignore_patterns=upload["ignore_patterns"]))
        assert "training_args.bin" not in uploaded
        assert {"adapter_model.safetensors", "adapter_config.json", "README.md", "tokenizer_config.json"} <= uploaded

    def test_the_model_card_is_written_before_publishing(
        self, ml_stubs, tmp_path, clean_training_env, monkeypatch, hub_calls
    ):
        monkeypatch.setenv("HF_TOKEN", "hf_secret")
        monkeypatch.setenv("HF_HUB_REPO_ID", "usuario/adaptador")
        import src.hub as hub

        seen_readme = {}

        def upload_folder(**kwargs):
            seen_readme["exists"] = (Path(kwargs["folder_path"]) / "README.md").exists()
            return "ok"

        monkeypatch.setattr(hub, "upload_folder", upload_folder)
        config = write_config(tmp_path, {"hub": {"push_to_hub": True}})
        _train().main(["--config", str(config)])
        assert seen_readme == {"exists": True}

    def test_private_by_default(self, ml_stubs, tmp_path, clean_training_env, monkeypatch, hub_calls):
        monkeypatch.setenv("HF_TOKEN", "hf_secret")
        monkeypatch.setenv("HF_HUB_REPO_ID", "usuario/adaptador")
        monkeypatch.delenv("HF_HUB_PRIVATE", raising=False)
        config = write_config(tmp_path, {"hub": {"push_to_hub": True}})
        _train().main(["--config", str(config)])
        assert hub_calls["update_repo_settings"][0]["private"] is True

    def test_missing_repo_id_fails_before_training(
        self, ml_stubs, tmp_path, clean_training_env, monkeypatch, hub_calls
    ):
        monkeypatch.setenv("HF_TOKEN", "hf_secret")
        config = write_config(tmp_path, {"hub": {"push_to_hub": True}})
        with pytest.raises(ValueError, match="HF_HUB_REPO_ID"):
            _train().main(["--config", str(config)])
        assert ml_stubs.calls["train"] == []
        assert hub_calls["upload_folder"] == []

    def test_missing_token_fails_before_training(self, ml_stubs, tmp_path, clean_training_env, monkeypatch, hub_calls):
        monkeypatch.setenv("HF_HUB_REPO_ID", "usuario/adaptador")
        config = write_config(tmp_path, {"hub": {"push_to_hub": True}})
        with pytest.raises(ValueError, match="HF_TOKEN"):
            _train().main(["--config", str(config)])
        assert ml_stubs.calls["train"] == []

    def test_push_disabled_ignores_hub_env(self, ml_stubs, tmp_path, clean_training_env, monkeypatch, hub_calls):
        monkeypatch.setenv("HF_TOKEN", "hf_secret")
        monkeypatch.setenv("HF_HUB_REPO_ID", "usuario/adaptador")
        config = write_config(tmp_path, {"hub": {"push_to_hub": False}})
        _train().main(["--config", str(config)])
        assert hub_calls["upload_folder"] == []
        assert hub_calls["create_repo"] == []
