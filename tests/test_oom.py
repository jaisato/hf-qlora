"""Detección de falta de memoria con distintos torch (de mentira)."""

from __future__ import annotations

import importlib


def _oom():
    return importlib.import_module("src.oom")


def test_types_include_torch_oom_and_memory_error_without_duplicates(ml_stubs):
    types_ = _oom().oom_exception_types()
    assert ml_stubs.torch.cuda.OutOfMemoryError in types_
    assert MemoryError in types_
    assert len(types_) == len(set(types_))


def test_types_when_torch_has_no_oom_class(ml_stubs):
    del ml_stubs.torch.OutOfMemoryError
    del ml_stubs.torch.cuda.OutOfMemoryError
    assert _oom().oom_exception_types() == (MemoryError,)


def test_is_out_of_memory(ml_stubs):
    oom = _oom()
    assert oom.is_out_of_memory(ml_stubs.torch.cuda.OutOfMemoryError("x")) is True
    assert oom.is_out_of_memory(MemoryError()) is True
    # torch antiguo: RuntimeError con el mensaje.
    assert oom.is_out_of_memory(RuntimeError("CUDA out of memory. Tried to allocate")) is True
    assert oom.is_out_of_memory(RuntimeError("otra cosa")) is False
    assert oom.is_out_of_memory(ValueError("out of memory")) is False


def test_free_cuda_cache_only_touches_cuda_when_available(stub_factory):
    stubs = stub_factory(cuda=False)
    _oom().free_cuda_cache()
    assert stubs.calls["empty_cache"] == []

    stubs = stub_factory(cuda=True)
    _oom().free_cuda_cache()
    assert stubs.calls["empty_cache"] == [True]
