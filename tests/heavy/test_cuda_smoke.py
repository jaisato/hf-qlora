"""Compatibilidad CUDA real sin pesos remotos ni entrenamiento de modelos."""

from __future__ import annotations

import importlib
import os

import pytest

pytestmark = pytest.mark.heavy


def _dependency(name: str):
    if os.environ.get("REQUIRE_CUDA") == "1":
        return importlib.import_module(name)
    return pytest.importorskip(name)


torch = _dependency("torch")
triton = _dependency("triton")
tl = _dependency("triton.language")
bnb = _dependency("bitsandbytes")


@pytest.fixture(scope="module", autouse=True)
def require_cuda():
    if not torch.cuda.is_available():
        if os.environ.get("REQUIRE_CUDA") == "1":
            pytest.fail("REQUIRE_CUDA=1 pero torch no puede utilizar CUDA")
        pytest.skip("Esta comprobación necesita una GPU CUDA")


def test_matmul_and_backward_on_cuda():
    torch.manual_seed(42)
    x = torch.randn(32, 32, device="cuda", requires_grad=True)
    y = x @ x.T
    y.square().mean().backward()
    torch.cuda.synchronize()
    assert y.is_cuda and torch.isfinite(y).all()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_bitsandbytes_nf4_roundtrip_on_cuda():
    torch.manual_seed(42)
    x = torch.randn(64, 64, device="cuda", dtype=torch.float16)
    packed, state = bnb.functional.quantize_4bit(x, quant_type="nf4")
    restored = bnb.functional.dequantize_4bit(packed, state)
    torch.cuda.synchronize()
    relative_error = (restored.float() - x.float()).norm() / x.float().norm()
    assert restored.is_cuda and restored.shape == x.shape
    assert torch.isfinite(restored).all() and relative_error.item() < 0.15


@triton.jit
def _add_one(source, destination, count: tl.constexpr, block: tl.constexpr):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    values = tl.load(source + offsets, mask=offsets < count, other=0)
    tl.store(destination + offsets, values + 1, mask=offsets < count)


def test_triton_compiles_and_runs_with_python_headers():
    x = torch.arange(257, device="cuda", dtype=torch.float32)
    result = torch.empty_like(x)
    _add_one[(triton.cdiv(x.numel(), 128),)](x, result, x.numel(), 128)
    torch.cuda.synchronize()
    torch.testing.assert_close(result, x + 1, rtol=0, atol=0)
