"""
experiments_v2/common/runner.py
Standardized experiment infrastructure (Section 26):
- Atomic JSON persistence & resume support
- SHA256 provenance for checkpoints, mutant sets, and datasets
- Git commit + hardware/PyTorch/CUDA/CPU-thread provenance
- Strict IEEE-754 FP32 / deterministic CUDA control
- Consistent warm-up & randomized method execution order
- Real peak RSS and CUDA memory tracking
"""
import hashlib
import json
import os
import platform
import random
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments_v2.correctness.exactness import verify_exactness


def sha256_file(path: Path) -> Optional[str]:
    if not path or not Path(path).exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tensors(*tensors: torch.Tensor) -> str:
    h = hashlib.sha256()
    for t in tensors:
        arr = t.detach().cpu().contiguous().numpy()
        h.update(str(arr.shape).encode())
        h.update(str(arr.dtype).encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def get_git_provenance(repo_dir: Path = ROOT) -> Dict[str, Any]:
    def _cmd(args):
        try:
            return subprocess.check_output(args, cwd=str(repo_dir), stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            return None

    return {
        "commit": _cmd(["git", "rev-parse", "HEAD"]),
        "branch": _cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "dirty": bool(_cmd(["git", "status", "--porcelain"])),
    }


def get_env_provenance(device: torch.device) -> Dict[str, Any]:
    info = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": platform.node(),
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "device": str(device),
        "num_threads": torch.get_num_threads(),
        "num_interop_threads": torch.get_num_interop_threads(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "omp_wait_policy": os.environ.get("OMP_WAIT_POLICY"),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32) if torch.cuda.is_available() else None,
        "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32) if torch.cuda.is_available() else None,
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic) if torch.cuda.is_available() else None,
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark) if torch.cuda.is_available() else None,
    }
    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index if device.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        info["gpu_name"] = props.name
        info["gpu_total_mem_mb"] = round(props.total_memory / (1024 ** 2), 1)
    try:
        info["cpu_affinity"] = sorted(list(os.sched_getaffinity(0)))[:16]
        info["cpu_affinity_count"] = len(os.sched_getaffinity(0))
    except Exception:
        info["cpu_affinity"] = None
    return info


def configure_precision(device: torch.device, strict_fp32: bool = True):
    if device.type == "cuda" and torch.cuda.is_available():
        if strict_fp32:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        else:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = False


def sync_device(device: torch.device):
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def get_peak_rss_mb() -> float:
    # Linux: ru_maxrss is in KiB
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss_kb / 1024.0


def get_current_rss_mb() -> float:
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except Exception:
        pass
    return -1.0


def atomic_save_json(path: Path, payload: Dict[str, Any]):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def load_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    path = Path(path)
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None


def warmup_model(model: torch.nn.Module, x_test: torch.Tensor, device: torch.device, n: int = 32):
    model.eval().to(device)
    with torch.no_grad():
        xb = x_test[: min(n, x_test.shape[0])].to(device)
        for _ in range(2):
            _ = model(xb)
    sync_device(device)


def timed_call(fn: Callable[[], Any], device: torch.device) -> Tuple[Any, Dict[str, float]]:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        sync_device(device)
    rss_before = get_current_rss_mb()
    t0 = time.perf_counter()
    res = fn()
    sync_device(device)
    wall = time.perf_counter() - t0
    rss_after = get_current_rss_mb()
    stats = {
        "wall_time_s": wall,
        "rss_before_mb": rss_before,
        "rss_after_mb": rss_after,
        "peak_rss_mb": get_peak_rss_mb(),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        stats["cuda_peak_alloc_mb"] = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        stats["cuda_peak_reserved_mb"] = torch.cuda.max_memory_reserved(device) / (1024 ** 2)
    return res, stats
