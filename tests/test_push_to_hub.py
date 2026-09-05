"""CLI `src.push_to_hub` con las llamadas al Hub sustituidas por registros."""

from __future__ import annotations

import pytest

import src.hub as hub
from src.push_to_hub import main
from tests.fakes import write_config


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


@pytest.fixture
def adapter_dir(tmp_path):
    folder = tmp_path / "out" / "final_adapter"
    folder.mkdir(parents=True)
    (folder / "adapter_config.json").write_text("{}", encoding="utf-8")
    (folder / "training_args.bin").write_bytes(b"pickle")
    return folder


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    monkeypatch.setenv("HF_HUB_REPO_ID", "usuario/adaptador")
    monkeypatch.delenv("HF_HUB_PRIVATE", raising=False)


def test_happy_path_uses_the_yaml_folder_and_env_repo(tmp_path, adapter_dir, env, hub_calls):
    config = write_config(tmp_path, {"hub": {"commit_message": "Subida"}})

    main(["--config", str(config)])

    assert hub_calls["create_repo"][0]["repo_id"] == "usuario/adaptador"
    assert hub_calls["create_repo"][0]["private"] is True
    assert hub_calls["update_repo_settings"] == [
        {"repo_id": "usuario/adaptador", "private": True, "repo_type": "model", "token": "hf_secret"}
    ]
    (upload,) = hub_calls["upload_folder"]
    assert upload["folder_path"] == str(adapter_dir)
    assert upload["commit_message"] == "Subida"
    assert "training_args.bin" in upload["ignore_patterns"]


def test_cli_overrides(tmp_path, adapter_dir, env, hub_calls):
    other = tmp_path / "otra"
    other.mkdir()
    config = write_config(tmp_path)

    main(
        [
            "--config",
            str(config),
            "--folder",
            str(other),
            "--repo-id",
            "otro/repo",
            "--private",
            "false",
            "--commit-message",
            "Manual",
        ]
    )

    assert hub_calls["update_repo_settings"][0] == {
        "repo_id": "otro/repo",
        "private": False,
        "repo_type": "model",
        "token": "hf_secret",
    }
    (upload,) = hub_calls["upload_folder"]
    assert upload["folder_path"] == str(other)
    assert upload["commit_message"] == "Manual"


def test_private_env_variable_is_honoured(tmp_path, adapter_dir, env, monkeypatch, hub_calls):
    monkeypatch.setenv("HF_HUB_PRIVATE", "false")
    main(["--config", str(write_config(tmp_path))])
    assert hub_calls["update_repo_settings"][0]["private"] is False


def test_missing_token(tmp_path, adapter_dir, env, monkeypatch, hub_calls):
    monkeypatch.delenv("HF_TOKEN")
    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        main(["--config", str(write_config(tmp_path))])
    assert hub_calls["upload_folder"] == []


def test_missing_folder(tmp_path, env, hub_calls):
    with pytest.raises(FileNotFoundError):
        main(["--config", str(write_config(tmp_path))])
    assert hub_calls["create_repo"] == []


def test_missing_repo_id(tmp_path, adapter_dir, env, monkeypatch, hub_calls):
    monkeypatch.delenv("HF_HUB_REPO_ID")
    with pytest.raises(RuntimeError, match="repo id"):
        main(["--config", str(write_config(tmp_path))])
    assert hub_calls["create_repo"] == []
