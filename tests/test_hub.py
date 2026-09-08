"""Publicación en el Hub: una sola vía, con lista de exclusión y visibilidad aplicada."""

from __future__ import annotations

import pytest
from huggingface_hub.utils import filter_repo_objects

import src.hub as hub


@pytest.fixture
def hub_calls(monkeypatch):
    calls: dict[str, list] = {"create_repo": [], "update_repo_settings": [], "upload_folder": []}

    def record(name):
        def fn(**kwargs):
            calls[name].append(kwargs)
            return f"{name}-ok"

        return fn

    for name in calls:
        monkeypatch.setattr(hub, name, record(name))
    return calls


def test_the_ignore_list_covers_the_trainer_leftovers():
    """Lo que Trainer deja junto al adaptador y no debe salir de la máquina."""
    files = [
        "adapter_model.safetensors",
        "adapter_config.json",
        "README.md",
        "tokenizer.json",
        "tokenizer_config.json",
        "training_args.bin",
        "optimizer.pt",
        "scheduler.pt",
        "scaler.pt",
        "rng_state.pth",
        "rng_state_0.pth",
        "checkpoint-50/adapter_model.safetensors",
        "checkpoint-50/training_args.bin",
    ]
    kept = set(filter_repo_objects(files, ignore_patterns=list(hub.ADAPTER_UPLOAD_IGNORE_PATTERNS)))
    assert kept == {
        "adapter_model.safetensors",
        "adapter_config.json",
        "README.md",
        "tokenizer.json",
        "tokenizer_config.json",
    }


def test_publish_folder_creates_sets_visibility_and_uploads(tmp_path, hub_calls):
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    result = hub.publish_folder(tmp_path, "usuario/modelo", token="hf_x", private=False, commit_message="msg")

    assert result == "upload_folder-ok"
    assert hub_calls["create_repo"] == [
        {"repo_id": "usuario/modelo", "repo_type": "model", "private": False, "exist_ok": True, "token": "hf_x"}
    ]
    # create_repo(exist_ok=True) no cambia la visibilidad de un repo existente; esto sí.
    assert hub_calls["update_repo_settings"] == [
        {"repo_id": "usuario/modelo", "private": False, "repo_type": "model", "token": "hf_x"}
    ]
    (upload,) = hub_calls["upload_folder"]
    assert upload["folder_path"] == str(tmp_path)
    assert upload["repo_id"] == "usuario/modelo"
    assert upload["repo_type"] == "model"
    assert upload["token"] == "hf_x"
    assert upload["commit_message"] == "msg"
    assert upload["ignore_patterns"] == list(hub.ADAPTER_UPLOAD_IGNORE_PATTERNS)


def test_publish_folder_accepts_custom_ignore_patterns(tmp_path, hub_calls):
    hub.publish_folder(
        tmp_path, "usuario/modelo", token="hf_x", private=True, commit_message="m", ignore_patterns=["*.tmp"]
    )
    assert hub_calls["upload_folder"][0]["ignore_patterns"] == ["*.tmp"]


def test_publish_folder_refuses_a_missing_folder(tmp_path, hub_calls):
    with pytest.raises(FileNotFoundError):
        hub.publish_folder(tmp_path / "nope", "usuario/modelo", token="hf_x", private=True, commit_message="m")
    assert hub_calls["create_repo"] == []
