"""Shared benchmark records and bounded GPU memory sampling."""

import hashlib
import importlib.metadata
import json
import socket
import statistics
import threading
from collections.abc import Callable
from contextlib import suppress
from datetime import UTC
from functools import cache
from pathlib import Path


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def digest(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def summarize(samples: list[float], tokens: int = 0) -> dict:
    median = statistics.median(samples)
    quartiles = statistics.quantiles(samples, n=4, method="inclusive") if len(samples) > 1 else [median] * 3
    return {
        "samples_seconds": samples,
        "median_seconds": median,
        "iqr_seconds": quartiles[2] - quartiles[0],
        "tokens_per_second": tokens / median if tokens else None,
    }


def environment(device: int | None = None) -> dict:
    import torch

    result = {"hostname": socket.gethostname(), "torch": torch.__version__, "cuda": torch.version.cuda, "packages": {}}
    for name in ("transformers", "flash-attn", "tilelang", "triton", "cut-cross-entropy", "nvidia-ml-py"):
        with suppress(importlib.metadata.PackageNotFoundError):
            result["packages"][name] = importlib.metadata.version(name)
    if device is not None:
        properties = torch.cuda.get_device_properties(device)
        result.update(gpu=properties.name, gpu_uuid=str(properties.uuid), total_memory_bytes=properties.total_memory)
    return result


@cache
def _device_total_memory(device: int) -> int:
    import pynvml
    import torch

    # NVML's fixed capacity includes device reservations excluded by CUDA's total.
    return pynvml.nvmlDeviceGetMemoryInfo(torch.cuda._get_pynvml_handler(device)).total


def _device_memory(device: int) -> tuple[int, int]:
    import torch

    free, _ = torch.cuda.mem_get_info(device)
    return _device_total_memory(device) - free, torch.cuda.memory_reserved(device)


class MemoryMonitor:
    """Sample only one measurement window; join before exposing its final peaks.

    Callers synchronize before entering and leaving. Only those stable boundaries
    can separate non-Torch memory from allocator memory: concurrent readings are
    not atomic. During execution, sample total device usage without subtraction.
    CUDA memory queries avoid NVML's delayed readings. Sampling errors propagate.
    """

    def __init__(self, device: int = 0):
        self.device = device
        self.peaks = {"sampled_device_peak_bytes": 0, "sampled_non_torch_peak_bytes": 0}
        self._stop = threading.Event()
        self._error: Exception | None = None
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self, *, baseline: bool = False) -> None:
        used, reserved = _device_memory(self.device)
        self.peaks["sampled_device_peak_bytes"] = max(self.peaks["sampled_device_peak_bytes"], used)
        if baseline:
            self.peaks["sampled_non_torch_peak_bytes"] = max(
                self.peaks["sampled_non_torch_peak_bytes"], used - reserved
            )

    def _run(self) -> None:
        try:
            while not self._stop.wait(0.01):
                self._sample()
        except Exception as error:
            self._error = error

    def __enter__(self):
        self._sample(baseline=True)  # Fail synchronously before entering the timed region.
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self._stop.set()
        self._thread.join()
        if exc is None:
            if self._error is not None:
                raise RuntimeError("GPU memory sampling failed") from self._error
            self._sample(baseline=True)  # No background writer remains at this boundary.


def create_run(output: Path, kind: str, protocol: dict) -> Path:
    from datetime import datetime

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ") + "-" + kind
    directory = output.resolve() / run_id
    directory.mkdir(parents=True, exist_ok=False)
    write_json(
        directory / "run.json",
        {
            "schema_version": 1,
            "run_id": run_id,
            "kind": kind,
            "completed_cases": None,
            "protocol": protocol,
        },
    )
    return directory


def finish_run(directory: Path, case_ids: list[str]) -> None:
    path = directory / "run.json"
    run = json.loads(path.read_text())
    run["completed_cases"] = sorted(case_ids)
    write_json(path, run)


def fits_memory(case: dict, limit: float) -> bool:
    return case["status"] == "ok" and case["result"]["memory"]["budget_accounted_bytes"] <= limit


def record_case(path: Path, case: dict, measure: Callable[[], dict]) -> None:
    """Persist outcomes, recording OOM separately from unexpected failures."""
    import traceback

    import torch
    from torch._dynamo.exc import BackendCompilerFailed

    try:
        result = measure()
        case.update(status="profiled" if case["workload"].get("profile") else "ok", result=result)
    except (torch.OutOfMemoryError, BackendCompilerFailed) as error:
        if isinstance(error, BackendCompilerFailed) and not isinstance(error.inner_exception, torch.OutOfMemoryError):
            case.update(status="failed", error=str(error))
            traceback.print_exc()
        else:
            case.update(status="cuda_oom", error=str(error))
    except Exception as error:
        case.update(status="failed", error=str(error))
        traceback.print_exc()
    write_json(path, case)
