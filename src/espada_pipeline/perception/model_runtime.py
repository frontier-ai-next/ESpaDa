"""Provides model compatibility and GPU timing utilities."""

from __future__ import annotations

import sys
import time
from types import ModuleType

import torch


def cuda_sync() -> None:
    """Synchronizes the default CUDA stream when a GPU is available."""

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def gpu_peak_mb() -> float:
    """Returns peak allocated CUDA memory in megabytes since the last reset."""

    if not torch.cuda.is_available():
        return 0.0
    return round(torch.cuda.max_memory_allocated() / 1024**2, 2)


class GpuTimer:
    """Measures wall-clock time and peak CUDA allocation for a code block."""

    label: str
    elapsed_ms: float
    peak_mb: float
    _start: float

    def __init__(self, label: str) -> None:
        self.label = label
        self.elapsed_ms = 0.0
        self.peak_mb = 0.0
        self._start = 0.0

    def __enter__(self) -> "GpuTimer":
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        cuda_sync()
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_exc: object) -> None:
        cuda_sync()
        self.elapsed_ms = round((time.perf_counter() - self._start) * 1000, 2)
        self.peak_mb = gpu_peak_mb()


def _identity_decorator(function: object) -> object:
    """Returns a function unchanged for the legacy Torch compatibility shim."""

    return function


def _dummy_compiler_disable(*_args: object, **_kwargs: object) -> object:
    """Returns the no-op decorator expected by newer Transformers versions."""

    return _identity_decorator


def _is_compiling() -> bool:
    """Uses the legacy Dynamo predicate when Torch exposes it."""
    try:
        from torch._dynamo import is_compiling
    except ImportError:
        return False
    return is_compiling()


def install_torch_compiler_compatibility() -> None:
    """Installs the source Torch compiler shim when absent."""

    if not hasattr(torch, "compiler"):
        compiler_mock = ModuleType("compiler")
        compiler_mock.disable = _dummy_compiler_disable
        torch.compiler = compiler_mock
        sys.modules["torch.compiler"] = compiler_mock
    if not hasattr(torch.compiler, "is_compiling"):
        torch.compiler.is_compiling = _is_compiling


def install_transformers_modeling_compatibility() -> None:
    """Exposes legacy Transformers modeling imports required by RAM++."""

    from transformers import modeling_utils, pytorch_utils

    helper_names = (
        "apply_chunking_to_forward",
        "find_pruneable_heads_and_indices",
        "prune_linear_layer",
    )
    for name in helper_names:
        if not hasattr(modeling_utils, name):
            setattr(modeling_utils, name, getattr(pytorch_utils, name))
