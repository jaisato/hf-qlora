"""`src.merge_adapter` con torch/transformers/peft sustituidos por dobles."""

from __future__ import annotations

import importlib

import pytest
import yaml

from tests.fakes import write_config


def _merge():
    return importlib.import_module("src.merge_adapter")


@pytest.fixture
def adapter_dir(tmp_path):
    folder = tmp_path / "out" / "final_adapter"
    folder.mkdir(parents=True)
    (folder / "adapter_config.json").write_text("{}", encoding="utf-8")
    return folder


class TestResolveAdapter:
    def test_none_is_an_error(self, ml_stubs):
        with pytest.raises(ValueError, match="adapter-dir"):
            _merge().resolve_adapter(None)

    def test_local_folder_must_contain_an_adapter(self, ml_stubs, tmp_path):
        with pytest.raises(FileNotFoundError, match=r"adapter_config\.json"):
            _merge().resolve_adapter(str(tmp_path))

    def test_local_folder_with_adapter(self, ml_stubs, adapter_dir):
        assert _merge().resolve_adapter(str(adapter_dir)) == str(adapter_dir)

    def test_missing_local_path_is_an_error(self, ml_stubs, tmp_path):
        with pytest.raises(FileNotFoundError, match="No existe"):
            _merge().resolve_adapter(str(tmp_path / "out" / "nope"))

    def test_two_segment_path_under_an_existing_folder_is_ambiguous(self, ml_stubs, tmp_path, monkeypatch):
        """Las dos lecturas siguen en pie, y sólo quien lo escribió sabe cuál era.

        Una carpeta que falta bajo un directorio que sí está -un
        `outputs/final_adaptr` mal escrito- o un repo del Hub cuyo espacio de
        nombres coincide con un directorio de aquí. El error dice cómo zanjarlo
        en cualquiera de los dos sentidos.
        """
        monkeypatch.chdir(tmp_path)
        (tmp_path / "outputs").mkdir()

        with pytest.raises(FileNotFoundError) as refused:
            _merge().resolve_adapter("outputs/final_adapter")

        assert "./outputs/final_adapter" in str(refused.value)
        assert "hf://outputs/final_adapter" in str(refused.value)

    def test_hub_repo_id(self, ml_stubs, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        assert _merge().resolve_adapter("usuario/adaptador-qlora") == "usuario/adaptador-qlora"

    def test_a_hub_repo_is_usable_even_beside_a_folder_of_the_same_name(self, ml_stubs, tmp_path, monkeypatch):
        """`hf://` dice "esto es del Hub" y no se mira el disco.

        Sin esa forma, un `org/` local -por casualidad, en el directorio desde
        el que se ejecuta- hacía inutilizable el `org/modelo` que la ayuda del
        comando documenta: se rechazaba como carpeta que falta y no había manera
        de decir que se quería el repo.
        """
        monkeypatch.chdir(tmp_path)
        (tmp_path / "usuario").mkdir()

        assert _merge().resolve_adapter("hf://usuario/adaptador-qlora") == "usuario/adaptador-qlora"

    def test_the_hub_prefix_still_has_to_name_a_repo(self, ml_stubs, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)

        with pytest.raises(ValueError, match="no nombra un repo del Hub"):
            _merge().resolve_adapter("hf://usuario/modelo/extra")

    def test_a_relative_folder_is_never_read_as_a_repo(self, ml_stubs, tmp_path, monkeypatch):
        """La otra mitad de la salida: `./` dice "esto es una carpeta"."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "usuario").mkdir()

        with pytest.raises(FileNotFoundError, match="No existe la carpeta del adaptador"):
            _merge().resolve_adapter("./usuario/adaptador-qlora")


class TestResolveDeviceMap:
    @pytest.mark.parametrize(
        ("requested", "cuda", "expected"),
        [
            ("auto", False, None),
            ("cpu", False, None),
            ("cuda", False, None),
            ("cpu", True, None),
            ("cuda", True, {"": 0}),
            ("auto", True, "auto"),
        ],
    )
    def test_matrix(self, ml_stubs, requested, cuda, expected):
        assert _merge().resolve_device_map(requested, cuda) == expected


class TestMain:
    def test_merges_and_saves_with_tokenizer_and_card(self, ml_stubs, tmp_path, adapter_dir, monkeypatch):
        monkeypatch.setenv("HF_TOKEN", "hf_secret")
        config = write_config(tmp_path, {"model": {"mixed_precision": "fp32"}})
        output = tmp_path / "merged"

        _merge().main(["--config", str(config), "--output-dir", str(output)])

        load = ml_stubs.calls["AutoModelForCausalLM.from_pretrained"][-1]
        assert load["name"] == "Qwen/Qwen2.5-0.5B-Instruct"
        assert load["dtype"] is ml_stubs.torch.float32
        assert "torch_dtype" not in load
        assert load["device_map"] is None
        assert load["token"] == "hf_secret"
        assert ml_stubs.calls["PeftModel.from_pretrained"] == [{"adapter": str(adapter_dir), "token": "hf_secret"}]

        (saved,) = ml_stubs.model.saved_to
        assert saved["path"] == str(output)
        assert saved["safe_serialization"] is True
        assert saved["max_shard_size"] == "2GB"
        assert ml_stubs.tokenizer.saved_to == [str(output)]

        card = (output / "README.md").read_text(encoding="utf-8")
        front_matter = yaml.safe_load(card.split("---")[1])
        assert front_matter["base_model"] == "Qwen/Qwen2.5-0.5B-Instruct"
        assert front_matter["library_name"] == "transformers"
        assert str(adapter_dir) in card
        assert "{{" not in card

    def test_default_output_dir_is_merged_under_output_dir(self, ml_stubs, tmp_path, adapter_dir):
        config = write_config(tmp_path)
        _merge().main(["--config", str(config)])
        assert ml_stubs.model.saved_to[0]["path"] == str(tmp_path / "out" / "merged")

    def test_shard_size_and_explicit_adapter(self, ml_stubs, tmp_path):
        other = tmp_path / "otro_adaptador"
        other.mkdir()
        (other / "adapter_config.json").write_text("{}", encoding="utf-8")
        config = write_config(tmp_path)
        _merge().main(
            ["--config", str(config), "--adapter-dir", str(other), "--max-shard-size", "500MB", "--device-map", "cpu"]
        )
        assert ml_stubs.calls["PeftModel.from_pretrained"][0]["adapter"] == str(other)
        assert ml_stubs.model.saved_to[0]["max_shard_size"] == "500MB"

    def test_refuses_to_overwrite_the_adapter(self, ml_stubs, tmp_path, adapter_dir):
        config = write_config(tmp_path)
        with pytest.raises(ValueError, match="sobreescribir"):
            _merge().main(["--config", str(config), "--output-dir", str(adapter_dir)])

    def test_missing_adapter_fails_before_loading_the_base_model(self, ml_stubs, tmp_path):
        config = write_config(tmp_path)
        with pytest.raises(FileNotFoundError):
            _merge().main(["--config", str(config)])
        assert ml_stubs.calls["AutoModelForCausalLM.from_pretrained"] == []

    def test_on_gpu_fp32_becomes_fp16_and_auto_device_map(self, stub_factory, tmp_path, adapter_dir):
        stubs = stub_factory(cuda=True)
        config = write_config(tmp_path, {"model": {"mixed_precision": "fp32"}})
        _merge().main(["--config", str(config)])
        load = stubs.calls["AutoModelForCausalLM.from_pretrained"][-1]
        assert load["dtype"] is stubs.torch.float16
        assert load["device_map"] == "auto"
