"""Los YAML de `configs/` contra el esquema real.

Antes esto sólo comprobaba que el fichero fuera YAML y trajera tres claves de
primer nivel, que es justo lo que no falla nunca. Ahora cada fichero se valida
con el esquema (`src/config_schema.py`): un valor fuera de rango, una clave con
una errata o un tipo equivocado en cualquiera de los perfiles que se
distribuyen rompe la suite aquí, no en mitad de un entrenamiento.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.config import load_train_config
from src.config_schema import TrainConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted((REPO_ROOT / "configs").glob("*.yaml"))


def test_there_are_configs_to_check():
    """Si el glob deja de encontrar ficheros, los tests de abajo pasan sin probar nada."""
    assert CONFIGS


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
class TestShippedConfigsValidate:
    def test_validates_against_the_schema(self, path):
        assert isinstance(load_train_config(path), TrainConfig)

    def test_declares_a_dataset(self, path):
        """El esquema no lo exige (infer y merge usan el mismo fichero); un perfil de entrenamiento sí."""
        dataset = load_train_config(path).dataset
        assert dataset.train_file or dataset.hf_dataset

    def test_output_paths_are_resolved_and_consistent(self, path):
        training = load_train_config(path).training
        assert training.final_adapter_dir
        assert Path(training.final_adapter_dir).is_relative_to(Path(training.output_dir))
        assert training.run_name

    def test_nothing_is_lost_in_the_round_trip(self, path):
        """Todo lo que el YAML declara sobrevive a la validación con el mismo valor."""
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        resolved = load_train_config(path).to_dict()

        for section, value in raw.items():
            if not isinstance(value, dict):
                assert resolved[section] == value, section
                continue
            for key, expected in value.items():
                actual = resolved[section][key]
                if isinstance(expected, (int, float)) and not isinstance(expected, bool):
                    # num_train_epochs se declara entero y el esquema lo tipa float.
                    assert actual == pytest.approx(expected), f"{section}.{key}"
                else:
                    assert actual == expected, f"{section}.{key}"

    def test_the_lora_profile_fits_in_8gb(self, path):
        """Los perfiles que se distribuyen están pensados para 8 GB de VRAM."""
        config = load_train_config(path)
        assert config.model.use_4bit is True
        assert config.lora.r <= 16
        assert config.training.per_device_train_batch_size == 1
        assert config.training.max_length <= 1024
