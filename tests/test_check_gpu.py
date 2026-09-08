"""`src.check_gpu` con torch de mentira y sin nvidia-smi."""

from __future__ import annotations

import importlib
import subprocess


def test_reports_the_gpu_and_nvidia_smi(stub_factory, monkeypatch, capsys):
    stub_factory(cuda=True, bf16=True)
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "NVIDIA-SMI ok")
    importlib.import_module("src.check_gpu").main()
    out = capsys.readouterr().out
    assert "torch.cuda.is_available(): True" in out
    assert "GPU 0: Fake GPU" in out
    assert "VRAM total GB: 8.00" in out
    assert "BF16 supported: True" in out
    assert "NVIDIA-SMI ok" in out


def test_without_gpu_or_nvidia_smi(ml_stubs, monkeypatch, capsys):
    def missing(*a, **kw):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(subprocess, "check_output", missing)
    importlib.import_module("src.check_gpu").main()
    out = capsys.readouterr().out
    assert "torch.cuda.is_available(): False" in out
    assert "GPU 0" not in out
    assert "No pude ejecutar nvidia-smi" in out
