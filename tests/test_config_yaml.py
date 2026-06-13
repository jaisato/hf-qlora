from pathlib import Path

import yaml


def test_configs_are_valid_yaml():
    for path in Path("configs").glob("*.yaml"):
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        assert isinstance(data, dict)
        assert "model" in data
        assert "training" in data
        assert "lora" in data
