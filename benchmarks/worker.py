# SPDX-FileCopyrightText: 2026-present ogaude <ogaude.code@proton.me>
#
# SPDX-License-Identifier: Apache-2.0

"""Run one benchmark cell in a fresh process and print one JSON record."""

import argparse
import importlib.metadata
import json
import os
import platform
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from data import DATASETS, load_dataset, starts
from methods import METHODS, SETTINGS, Setting


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _gpu_versions() -> dict[str, str | None]:
    import torch  # noqa: PLC0415

    return {"torch": str(torch.__version__), "hip": torch.version.hip}


def _gpu_name() -> str:
    import torch  # noqa: PLC0415

    return str(torch.cuda.get_device_name(0))


def _emeans_source(method: str | None) -> str | None:
    """
    Return the e-means engine label of `method`, independent of the env the cell runs in.

    CPU e-means always uses the stock faiss-cpu `NumpyEmeans`. GPU e-means uses `emeans_rocm` when it is usable,
    else the stock engine. Lloyd baselines are not e-means and run no e-means engine, so they get `None`. Without a
    method (the precision study, GPU only) the GPU label is returned.
    """
    import faiss  # noqa: PLC0415
    from emeans_core import backend_info  # noqa: PLC0415
    from haystack_integrations.components.preprocessors.emeans._engine import source_label  # noqa: PLC0415

    facts = backend_info(include_gpu=False)
    faiss_version = str(faiss.__version__)
    if method is None:
        return source_label(facts["gpu_engine"], faiss_version)
    spec = METHODS[method]
    if spec.engine != "e-means":
        return None
    engine = facts["cpu_engine"] if spec.device == "cpu" else facts["gpu_engine"]
    return source_label(engine, faiss_version)


def _fit_overhead_seconds(info: dict[str, Any]) -> float:
    """Return the labelling and host-to-GPU copy time recorded in a fit's `info` (0.0 when absent)."""
    if "assign_ns" not in info:
        return 0.0
    return (info["assign_ns"] + (info.get("transfer_ns") or 0)) / 1e9


def _versions(method: str | None = None) -> dict[str, str | None]:
    import faiss  # noqa: PLC0415

    try:
        import sklearn  # noqa: PLC0415

        sk: str | None = sklearn.__version__
    except ImportError:
        sk = None
    try:
        package: str | None = importlib.metadata.version("emeans-haystack")
    except importlib.metadata.PackageNotFoundError:
        package = None

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "faiss": str(faiss.__version__),
        "sklearn": sk,
        "emeans_haystack": package,
        "emeans_core": importlib.metadata.version("emeans-core"),
        "emeans_source": _emeans_source(method),
    }


def _host() -> dict[str, object]:
    return {
        "label": os.environ.get("BENCH_HOST_LABEL", "unlabelled"),
        "cpu": _cpu_model(),
        "cores": os.cpu_count(),
        "omp_threads": os.environ.get("OMP_NUM_THREADS"),
    }


def _passes_requested(passes: float | None, setting: Setting | None, default: float) -> float | None:
    if setting is not None:
        return setting.nepochs
    return passes if passes is not None else default


def main() -> int:
    """Train one cell, time it cold (and warm), save the centroids and print the record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=sorted(METHODS))
    parser.add_argument("--data", required=True, choices=sorted(DATASETS))
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--d", type=int, default=768)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--passes", type=float, default=None)
    parser.add_argument("--setting", choices=list(SETTINGS), default=None)
    parser.add_argument("--warm", choices=["yes", "no"], default="no")
    parser.add_argument("--scratch", required=True)
    parser.add_argument("--clear-triton-cache", action="store_true")
    args = parser.parse_args()
    if args.setting is not None and args.passes is not None:
        parser.error("--setting cannot be combined with --passes")
    setting = SETTINGS[args.setting] if args.setting is not None else None

    method = METHODS[args.method]
    is_gpu = method.device == "gpu"
    triton_cache = "persistent"
    if is_gpu and args.clear_triton_cache:
        # A fresh cache directory must be set before torch or Triton is imported.
        Path(args.scratch).mkdir(parents=True, exist_ok=True)
        os.environ["TRITON_CACHE_DIR"] = tempfile.mkdtemp(prefix="triton-cache-", dir=args.scratch)
        triton_cache = "cleared"
    reason = method.available()
    if reason is not None:
        sys.stderr.write(f"method {args.method} unavailable: {reason}\n")
        return 1
    spec = DATASETS[args.data]
    x, data_info = load_dataset(args.data, args.n, args.d)
    kwargs: dict[str, Any] = {"k": args.k, "spherical": spec.spherical, "seed": args.seed, "passes": args.passes}
    if setting is None:
        init: np.ndarray | None = starts(x, args.k, args.seed)
    else:
        # The fit seeds itself, and the imports happen before the clock starts: they would hide a fit of milliseconds.
        init = None
        kwargs["setting"] = setting
        method.prepare()

    begin = time.perf_counter()
    result = method.train(x, init, **kwargs)
    cold_s = time.perf_counter() - begin
    warm_s: float | None = None
    warm_status = "skipped (cost)"
    warm_result = None
    if args.warm == "yes":
        begin = time.perf_counter()
        warm_result = method.train(x, init, **kwargs)
        warm_s = time.perf_counter() - begin
        warm_status = "measured"
    info = dict(result.info)
    # cold_s = wall - (assign_ns + transfer_ns)/1e9: train plus backend selection, probe and JIT, without core's
    # labelling pass and host-to-GPU copy. 0.1.3's fit_model also copied to the GPU on every call (the old worker
    # subtracted a separately timed copy); only the labelling pass is new. warm_s uses the warm fit's own info.
    cold_s -= _fit_overhead_seconds(result.info)
    if warm_s is not None and warm_result is not None:
        warm_s -= _fit_overhead_seconds(warm_result.info)
    transfer_ns = result.info.get("transfer_ns")
    transfer_s = transfer_ns / 1e9 if transfer_ns is not None else None
    # The warm fit has its own copy: the reports add each copy back to the time it was subtracted from.
    warm_transfer_ns = warm_result.info.get("transfer_ns") if warm_result is not None else None
    warm_transfer_s = warm_transfer_ns / 1e9 if warm_transfer_ns is not None else None
    if "train_seconds" in result.info:
        info["train_seconds_cold"] = result.info.get("train_seconds")
        info["train_seconds_warm"] = warm_result.info.get("train_seconds") if warm_result is not None else None
    if "assign_ns" in result.info:
        info["assign_seconds_cold"] = result.info["assign_ns"] / 1e9
        warm_assign = warm_result.info.get("assign_ns") if warm_result is not None else None
        info["assign_seconds_warm"] = None if warm_assign is None else warm_assign / 1e9
    if is_gpu:
        info["triton_cache"] = triton_cache

    scratch = Path(args.scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    passes_tag = "default" if args.passes is None else f"{args.passes:g}"
    setting_tag = "" if setting is None else f"-r{setting.name}"
    path = scratch / f"{args.method}-{args.data}-n{args.n}-k{args.k}-s{args.seed}-p{passes_tag}{setting_tag}.npy"
    np.save(path, result.centroids, allow_pickle=False)

    versions = _versions(args.method)
    # The label comes from the fit itself: a GPU fit that fell back to the stock engine reports that engine.
    if info.get("emeans_source"):
        versions["emeans_source"] = info["emeans_source"]
    # The warm fit can take another engine (a probe fallback); then `warm_s` is not from the cold fit's engine.
    warm_source = warm_result.info.get("emeans_source") if warm_result is not None else None
    if warm_source and warm_source != info.get("emeans_source"):
        info["emeans_source_warm"] = warm_source
        cold_source = info.get("emeans_source") or "not recorded"
        versions["emeans_source"] = "mixed: " + ", ".join(sorted({cold_source, warm_source}))
    host = _host()
    if is_gpu:
        versions.update(_gpu_versions())
        host["gpu"] = _gpu_name()
    record = {
        "method": args.method,
        "data": args.data,
        "n": args.n,
        "d": args.d,
        "k": args.k,
        "seed": args.seed,
        "passes_requested": _passes_requested(args.passes, setting, method.default_passes),
        "passes_used": result.passes_used,
        "cold_s": cold_s,
        "warm_s": warm_s,
        "warm_status": warm_status,
        "transfer_s": transfer_s,
        "warm_transfer_s": warm_transfer_s,
        "backend": result.info.get("backend", method.engine),
        "precision": result.info.get("precision_used", "fp32"),
        "centroids_path": str(path),
        "info": info,
        "versions": versions,
        "host": host,
        "data_info": data_info,
    }
    sys.stdout.write(json.dumps(record, default=str) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
