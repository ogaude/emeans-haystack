# SPDX-FileCopyrightText: 2026-present ogaude <ogaude.code@proton.me>
#
# SPDX-License-Identifier: Apache-2.0

"""
Haystack-side helpers around emeans-core: device names, backend selection warnings, precision, fit report, AMD hint.

This module imports neither torch nor faiss; `emeans_core` itself loads them lazily.
"""

import logging as std_logging
import sys
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from emeans_core import Backend, EnvInfo, FitOutput, GpuRung, backend_info, default_rungs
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


_FIT_FALLBACKS = ("gpu_memory", "gpu_error")  # CPU fallbacks decided during the fit, after the backend was selected

# The warnings forwarded so far by the active `core_warnings_in_haystack_logs`, or None outside it.
_forwarded_core_warnings: ContextVar[list[str] | None] = ContextVar("emeans_forwarded_core_warnings", default=None)


class _CoreWarningFilter(std_logging.Filter):
    """Pass warnings of `emeans_core` to this module's logger while `core_warnings_in_haystack_logs` is active."""

    def filter(self, record: std_logging.LogRecord) -> bool:
        """Log the warning here and drop the original; leave every other record alone."""
        forwarded = _forwarded_core_warnings.get()
        if record.levelno != std_logging.WARNING or forwarded is None:
            return True
        message = record.getMessage()
        forwarded.append(message)
        logger.warning("{core_warning}", core_warning=message)
        return False


# One filter per process. It does nothing outside `core_warnings_in_haystack_logs`, also for other users of emeans-core.
std_logging.getLogger("emeans_core").addFilter(_CoreWarningFilter())


@contextmanager
def core_warnings_in_haystack_logs() -> Iterator[list[str]]:
    """
    Send emeans-core's warnings through the logger of this package, for the calls made in this context.

    Haystack puts its log handler on its own loggers only, not on `emeans_core`. Without this, the warning that a GPU
    fit moves to the CPU would miss Haystack's structured logs.

    :returns: A context manager that gives the list of forwarded warnings, for `warn_of_silent_fallback`.
    """
    forwarded: list[str] = []
    token = _forwarded_core_warnings.set(forwarded)
    try:
        yield forwarded
    finally:
        _forwarded_core_warnings.reset(token)


def warn_of_silent_fallback(out: FitOutput, forwarded: list[str]) -> None:
    """
    Warn that the fit moved to the CPU when emeans-core's own warning could not be logged.

    A logging setup can disable the `emeans_core` logger or raise its level, for example `logging.config.dictConfig`
    with its default `disable_existing_loggers=True`. No record is created then, so there is nothing to forward. This
    warning can only come after the CPU fit.

    :param out: The fit.
    :param forwarded: The warnings forwarded during the fit.
    """
    if not forwarded and out.info.get("fallback_code") in _FIT_FALLBACKS:
        logger.warning("{reason}", reason=out.info["fallback_reason"])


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
