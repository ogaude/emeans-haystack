# SPDX-FileCopyrightText: 2026-present ogaude <ogaude.code@proton.me>
#
# SPDX-License-Identifier: Apache-2.0

"""
Haystack-side helpers around emeans-core: device names, precision resolution, fit report and AMD hint.

This module imports neither torch nor faiss; `emeans_core` itself loads them lazily.
"""

import sys
import warnings
from typing import Any

from emeans_core import FitOutput, backend_info

DEVICES: tuple[str, ...] = ("auto", "cpu", "gpu", "rocm", "cuda")

_CUDA_WARNED: set[str] = set()  # holds "cuda" once the deprecation warning was emitted in this process

# `pip install emeans-core[rocm]` installs emeans-rocm, so this wording stays valid.
_EMEANS_ROCM_HINT = "(pip install emeans-rocm for Triton kernels and BF16/FP16 on RX 9000 GPUs)"


def _reset_warnings() -> None:
    """Forget which once-per-process warnings were emitted (used by tests)."""
    _CUDA_WARNED.clear()


def map_device(device: str) -> str:
    """
    Validate a `device` value and map the deprecated `"cuda"` alias to `"gpu"`.

    emeans-core never sees `"cuda"`, so its own deprecation warning cannot reach users; the warning is emitted
    here once per process.

    :param device: One of `DEVICES`.
    :returns: The device name to hand to emeans-core.
    :raises ValueError: If `device` is not in `DEVICES`.
    """
    if device not in DEVICES:
        msg = f"device must be one of {DEVICES}, got {device!r}"
        raise ValueError(msg)
    if device != "cuda":
        return device
    if "cuda" not in _CUDA_WARNED:
        _CUDA_WARNED.add("cuda")
        warnings.warn(
            "device='cuda' is deprecated: use device='gpu' (any GPU) or device='rocm' (AMD only)",
            DeprecationWarning,
            stacklevel=3,
        )
    return "gpu"


def resolve_precision(backend: Any, requested: str, *, spherical: bool) -> tuple[str, str | None]:
    """
    Resolve the requested precision against what the selected backend supports.

    Any precision but fp32 is checked with emeans-core's probe, a small training run cached per process: without it
    the answer can be a static table that lists precisions the GPU cannot run. `"auto"` picks bf16 when the probe
    passes, otherwise fp32 without a warning. An explicit precision that does not pass falls back to fp32 on the same
    backend and returns a warning text for the caller to log.

    :param backend: The `emeans_core.Backend` chosen for the fit.
    :param requested: `"auto"`, `"fp32"`, `"bf16"` or `"fp16"`.
    :param spherical: Whether the fit is spherical.
    :returns: The precision to use and an optional warning message.
    """
    if requested == "fp32":
        return "fp32", None
    supported = backend.supported_precisions(spherical=spherical, probe=True)
    wanted = "bf16" if requested == "auto" else requested
    if wanted in supported:
        return wanted, None
    if requested == "auto":
        return "fp32", None
    return "fp32", f"precision '{requested}' is not supported on the {backend.name} backend; using fp32"


def source_label(engine: str, faiss_version: str | None) -> str:
    """
    Return the `emeans_source` label recorded in model metadata for an emeans-core engine string.

    0.1.3's "(source checkout)" labels have no emeans-core equivalent.
    """
    if engine.startswith("emeans-rocm"):
        return engine
    if engine.startswith("faiss-cpu "):
        return " ".join(engine.split()[:2])
    return f"faiss-cpu {faiss_version}"


def fit_report(out: FitOutput) -> dict[str, Any]:
    """Map a `FitOutput` to the stats and metadata keys of 0.1.3 plus `rung`, `engine` and `fallback_code`."""
    info = out.info
    imbalance = info.get("imbalance")
    alpha0 = info.get("alpha0")
    return {
        "backend": info["backend_detail"],
        "assignment_backend": info["assignment_backend"],
        "device_name": info["device_name"],
        "precision_used": out.precision,
        "fallback_reason": info.get("fallback_reason") or info.get("selection_note"),
        "memory_estimate_bytes": info["memory_estimate_bytes"],
        "emeans_source": source_label(info["engine"], info.get("faiss_version")),
        "faiss_version": info["faiss_version"],
        "nepochs": float(info["nepochs"]),
        "batch_size": info["batch_size"],
        "alpha0": None if alpha0 is None else float(alpha0),
        "n_splits": info["n_splits"],
        "imbalance": float("nan") if imbalance is None else float(imbalance),
        "unused_threshold": float(info["unused_threshold"]),
        "train_seconds": info["train_ns"] / 1e9,
        "n_train": info["n_train"],
        "recipe": info["recipe"],
        "rung": info.get("rung"),
        "engine": info["engine"],
        "fallback_code": info.get("fallback_code"),
    }


def backend_hint(out: FitOutput) -> str | None:
    """Return the emeans-rocm install hint for a ROCm torch on the native rung without usable emeans-rocm."""
    if out.backend != "gpu":
        return None
    torch = sys.modules.get("torch")  # never import torch here
    if torch is None or getattr(getattr(torch, "version", None), "hip", None) is None:
        return None
    if out.info.get("assignment_backend") != "native":
        return None
    if backend_info()["emeans_rocm_usable"]:
        return None
    return _EMEANS_ROCM_HINT
