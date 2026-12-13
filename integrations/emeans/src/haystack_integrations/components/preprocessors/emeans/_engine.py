# SPDX-FileCopyrightText: 2026-present ogaude <ogaude.code@proton.me>
#
# SPDX-License-Identifier: Apache-2.0

"""
Haystack-side helpers around emeans-core: device names, backend selection warnings, precision, fit report, AMD hint.

This module imports neither torch nor faiss; `emeans_core` itself loads them lazily.
"""

import dataclasses
import sys
import warnings
from typing import Any

import numpy as np
from emeans_core import Backend, EnvInfo, FitOutput, GpuMemoryError, GpuRung, backend_info, default_rungs, fit
from emeans_core import select_backend as core_select_backend
from haystack import logging

logger = logging.getLogger(__name__)

DEVICES: tuple[str, ...] = ("auto", "cpu", "gpu", "rocm", "cuda")

_CUDA_WARNED: set[str] = set()  # holds "cuda" once the deprecation warning was emitted in this process
_NATIVE_NOTES_WARNED: set[str] = set()  # notes already logged; only "Triton rung failed, using native" is logged once
_STOCK_ENGINE = "faiss"  # `Backend.engine` of the stock faiss e-means engine on the GPU

# The `rocm` extra is `emeans-core[rocm]`: emeans-core sets the supported emeans-rocm range.
_EMEANS_ROCM_HINT = '(pip install "emeans-haystack[rocm]" for Triton kernels and BF16/FP16 on RX 9000 GPUs)'


def _reset_warnings() -> None:
    """Forget which once-per-process warnings were emitted (used by tests)."""
    _CUDA_WARNED.clear()
    _NATIVE_NOTES_WARNED.clear()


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
        warnings.warn(
            "device='cuda' is deprecated: use device='gpu' (any GPU) or device='rocm' (AMD only)",
            DeprecationWarning,
            stacklevel=3,
        )
        _CUDA_WARNED.add("cuda")  # after the warning: with warnings as errors every call raises, not only the first
    return "gpu"


class _RecordingRung:
    """
    A GPU rung that notes when its probe raises, which emeans-core's rungs do only when out of GPU memory.

    emeans-core reports such a rung in its own log line but not on the `Backend` it returns.
    """

    def __init__(self, rung: GpuRung, raised: list[str]) -> None:
        self._rung = rung
        self._raised = raised
        self.name = rung.name
        self.assignment_backend = rung.assignment_backend
        self.engine: str | None = getattr(rung, "engine", None)

    def applies(self, env: EnvInfo) -> bool:
        applies = getattr(self._rung, "applies", None)
        return applies is None or bool(applies(env))

    def usable(self, env: EnvInfo) -> str | None:
        try:
            return self._rung.usable(env)
        except Exception:
            self._raised.append(self.name)
            raise


def select_backend(*, device: str, n: int, k: int, gpu_threshold: float, warn: bool = True) -> Backend:
    """
    Select the backend with emeans-core and log what the user should know about the choice, on every call.

    emeans-core logs each selection warning once per process, so its warnings are turned off here and logged by this
    function instead.

    :param device: A device name of emeans-core, from `map_device`.
    :param n: Number of embeddings.
    :param k: Number of clusters.
    :param gpu_threshold: With `device="auto"`, a GPU is considered only when `n * k` reaches this value.
    :param warn: Log the warnings. Pass `False` when the same run logs them elsewhere.
    :returns: The backend emeans-core chose.
    :raises RuntimeError: If an explicit GPU device is requested and no GPU backend is usable.
    """
    out_of_memory: list[str] = []
    rungs = [_RecordingRung(rung, out_of_memory) for rung in default_rungs()]
    backend = core_select_backend(device=device, n=n, k=k, gpu_threshold=gpu_threshold, rungs=rungs, warn=False)
    if warn:
        _log_selection(backend, out_of_memory)
    return backend


def _log_selection(backend: Backend, out_of_memory: list[str]) -> None:
    """Log the selection warnings of 0.1.3: each run, except the native-instead-of-Triton note (once per process)."""
    reason = backend.fallback_reason
    if backend.kind == "gpu":
        if out_of_memory:
            logger.warning(
                "GPU probe ran out of memory on {rungs}; using {rung}",
                rungs=", ".join(out_of_memory),
                rung=backend.name,
            )
        if reason is not None and (backend.engine == _STOCK_ENGINE or reason not in _NATIVE_NOTES_WARNED):
            _NATIVE_NOTES_WARNED.add(reason)
            logger.warning("{reason}", reason=reason)
        return
    # A machine without a GPU or without PyTorch uses the CPU silently; a GPU that cannot be used is worth a warning.
    if backend.fallback_code == "no_gpu_backend" or (
        backend.fallback_code == "no_gpu" and backend_info()["gpu_problem"] is not None
    ):
        logger.warning("{reason}", reason=reason)


def resolve_precision(backend: Any, requested: str, *, spherical: bool) -> tuple[str, str | None]:
    """
    Resolve the requested precision against what the selected backend supports.

    Any precision but fp32 is checked with emeans-core's probe, a small training run cached per process: without it
    the answer can be a static table that lists precisions the GPU cannot run. `"auto"` picks bf16 when the probe
    passes, otherwise fp32. An explicit precision that does not pass falls back to fp32 on the same backend.

    The warning text says whether the backend lacks the precision or lists it and the probe did not pass; emeans-core
    does not tell a probe that ran out of GPU memory from one that failed. Only `"auto"` on a backend that lacks bf16
    gives no warning.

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
    if wanted in backend.supported_precisions(spherical=spherical, probe=False):
        return "fp32", (
            f"precision '{wanted}' did not pass its probe on the {backend.name} backend: the GPU may be out of memory "
            "or unable to run it; using fp32"
        )
    if requested == "auto":
        return "fp32", None
    return "fp32", f"precision '{requested}' is not supported on the {backend.name} backend; using fp32"


_KMEANS_PP_MAX_WORK = 1e7  # up to this `n * k`, emeans-core resolves `init="auto"` to k-means++, above it to "sample"
_FIT_FALLBACKS = ("gpu_memory", "gpu_error")  # CPU fallbacks decided during the fit, after the backend was selected


def fit_or_use_cpu(
    x: np.ndarray, k: int, *, backend: Backend, precision: str, device: str, init: str, **kwargs: Any
) -> FitOutput:
    """
    Run `emeans_core.fit`; with `device="auto"`, warn and train on the CPU when the GPU fit cannot run or fails.

    emeans-core has the same fallback, but up to 0.2.6 logs it once per process and cause, so a later CPU fit could run
    for a long time before the user learns of it. Here the warning comes before every such CPU fit that starts
    from random rows: `init="sample"`, and `init="auto"` with `n * k` above 1e7.

    The other fits run k-means++, which is slow and no GPU work. They keep emeans-core's fallback: it reuses
    the seeds of the failed GPU fit and raises a seeding error as it is. Its own warning comes before the first CPU fit
    of the process; the warning added here for every run comes after the fit.

    :param x: Prepared embeddings.
    :param k: Number of clusters.
    :param backend: The backend chosen by `select_backend`.
    :param precision: The precision from `resolve_precision`.
    :param device: A device name of emeans-core, from `map_device`.
    :param init: The seeding method.
    :param kwargs: Other arguments of `emeans_core.fit`.
    :returns: The fit; after a fallback its info has `fallback_code` (`"gpu_memory"` or `"gpu_error"`) and
        `fallback_reason`.
    """
    if device != "auto" or backend.kind != "gpu":
        return fit(x, k, backend=backend, precision=precision, device=device, init=init, **kwargs)
    if init == "k-means++" or (init == "auto" and float(len(x)) * k <= _KMEANS_PP_MAX_WORK):
        out = fit(x, k, backend=backend, precision=precision, device=device, init=init, **kwargs)
        if out.info.get("fallback_code") in _FIT_FALLBACKS:
            logger.warning("{reason}", reason=out.info["fallback_reason"])
        return out
    estimate: int | None = None
    try:
        return fit(
            x,
            k,
            backend=backend,
            precision=precision,
            device=device,
            init=init,
            cpu_fallback=False,
            gpu_memory_strict=True,
            **kwargs,
        )
    except GpuMemoryError as error:
        estimate = error.estimate_bytes
        code = "gpu_memory"
        reason = (
            f"The GPU fit needs about {estimate / 2**30:.1f} GiB of GPU memory and {error.limit_bytes / 2**30:.1f} GiB "
            "are free; used the CPU"
        )
    except Exception as error:
        code = "gpu_error"
        reason = f"GPU e-means failed on rung '{backend.name}' ({type(error).__name__}: {error}); used the CPU"
    # Outside the except blocks: the exception, which can hold GPU tensors, is gone before the CPU fit starts.
    logger.warning("{reason}. The CPU fit starts now and can take much longer.", reason=reason)
    out = fit(x, k, backend=Backend("cpu", "cpu"), precision="fp32", device="cpu", init=init, **kwargs)
    info = {**out.info, "fallback_code": code, "fallback_reason": reason, "memory_estimate_bytes": estimate}
    return dataclasses.replace(out, info=info)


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
    """Map a `FitOutput` to the stats and metadata keys of 0.1.3 plus `init`, `rung`, `engine` and `fallback_code`."""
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
        "init": info.get("init"),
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
