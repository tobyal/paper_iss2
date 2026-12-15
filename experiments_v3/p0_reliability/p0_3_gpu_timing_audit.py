"""
experiments_v3/p0_reliability/p0_3_gpu_timing_audit.py
P0.3: GPU Timing Reliability & Anomaly Dissection

Directly reproduces and investigates the v2 anomaly where on mobilenetv2-cifar10 1%
`Mure-GPU+Margin-ES(1GB)` (1.13s) vs `SIEVE-Hybrid-GPU(1GB)` (6.91s) showed a ~6.1x-6.4x
discrepancy despite 0 unresolved Phase B classes!

Protocol:
  - Runs strictly on an idle GPU (logs nvidia-smi util & free VRAM before/after every run).
  - Adequate warmup + strict FP32 + CUDA synchronization before & after timing.
  - Randomized method execution order per repetition across 7 repetitions
    (auto-escalates to 11 repetitions if any method's CV > 5.0%!).
  - Explicitly verifies code-path identity (Phase B unresolved count, VRAM allocated/reserved)
    and exactness (D_diff == 0 against Vanilla-GPU).
  - Evaluates mobilenetv2-cifar10 (FO, 1%), resnet10-cifar10 (FO, 1%), and vit-cifar10 (FO, 1%).
"""
import argparse
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

ROOT = Path("/mnt/sda/ubuntu/lkx/papers/paper_dmt")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "common"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "correctness"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "baselines"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "gpu_profiling"))

import run_locked_eval as rle
from baselines import run_vanilla
from sieve import run_sieve_score
from lossless_baselines import run_vanilla_es
from run_gpu_strong_baselines import run_mure_gpu_resident, run_gpu_margin_es
from exactness import verify_exactness
from runner import atomic_save_json, configure_precision, get_env_provenance, get_git_provenance, warmup_model

OUT_DIR = ROOT / "experiments_v3" / "p0_reliability"


def query_gpu_telemetry() -> Dict:
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", vis, "--query-gpu=index,utilization.gpu,utilization.memory,memory.used,memory.free,temperature.gpu,clocks.gr",
             "--format=csv,noheader,nounits"],
            text=True, timeout=5
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        return {
            "gpu_id": parts[0],
            "util_gpu_pct": int(parts[1]),
            "util_mem_pct": int(parts[2]),
            "mem_used_mib": int(parts[3]),
            "mem_free_mib": int(parts[4]),
            "temp_c": int(parts[5]),
            "clock_mhz": int(parts[6]),
        }
    except Exception as e:
        return {"error": str(e)}


def summarize_times(times: List[float]) -> Dict:
    arr = np.array(times, dtype=np.float64)
    med = float(np.median(arr))
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    q25, q75 = float(np.percentile(arr, 25)), float(np.percentile(arr, 75))
    iqr = q75 - q25
    cv_pct = (100.0 * std / mean) if mean > 0 else 0.0
    return {
        "n_reps": len(times),
        "raw_times_s": [round(float(t), 5) for t in times],
        "median_s": round(med, 5),
        "mean_s": round(mean, 5),
        "std_s": round(std, 5),
        "iqr_s": round(iqr, 5),
        "q25_s": round(q25, 5),
        "q75_s": round(q75, 5),
        "min_s": round(float(arr.min()), 5),
        "max_s": round(float(arr.max()), 5),
        "cv_pct": round(cv_pct, 3),
    }


def benchmark_config(m_name: str, ratio: float, seed: int, base_reps: int = 7, max_reps: int = 11):
    r_tag = "FO" if ratio == 0.0 else f"r{int(round(ratio * 100))}"
    print(f"\n=== [P0.3 GPU Audit] {m_name} {r_tag} s{seed} (base_reps={base_reps}) ===")
    dev = torch.device("cuda:0")
    configure_precision(dev, strict_fp32=True)

    model, x_te, y_te, nc, _ = rle.load_model_and_data(m_name)
    muts, _ = rle.get_locked_mutants(model, m_name, x_te, y_te, ratio, seed, gen_device="cuda")
    bs = rle.MODEL_BATCH_SIZES[m_name]
    y_np = y_te.numpy()

    # Substantial warmup (20 forward passes) to lock GPU boost clock & cuDNN autotune
    model.eval().to("cuda")
    warmup_model(model, x_te, dev, n=min(bs, 256))
    with torch.no_grad():
        xb_w = x_te[:bs].to("cuda")
        for _ in range(15):
            _ = model(xb_w)
    torch.cuda.synchronize()
    pre_tel = query_gpu_telemetry()
    print(f"  [Pre-Run Telemetry] {pre_tel}")

    MB = 1024 * 1024
    GB = 1024 * MB

    # Define method callables cleanly
    method_fns = {
        "Vanilla-GPU": lambda: run_vanilla(model, x_te, y_te, muts, nc, batch_size=bs, device="cuda", return_kill_matrix=True),
        "Vanilla+Margin-ES-GPU": lambda: run_vanilla_es(model, x_te, y_te, muts, nc, ordering="margin", batch_size=bs, device="cuda"),
        "Mure-Opt-GPU-Res(2GB)": lambda: run_mure_gpu_resident(model, x_te, y_te, muts, nc, batch_size=bs, device="cuda", single_pass_cache=True, vram_budget_bytes=2 * GB, return_kill_matrix=True),
        "Mure-GPU+Margin-ES(512MB)": lambda: run_gpu_margin_es(model, x_te, y_te, muts, nc, batch_size=bs, device="cuda", vram_budget_bytes=512 * MB, phase_b_gpu=True, method_name="Mure-GPU+Margin-ES(512MB)"),
        "Mure-GPU+Margin-ES(1GB)": lambda: run_gpu_margin_es(model, x_te, y_te, muts, nc, batch_size=bs, device="cuda", vram_budget_bytes=1 * GB, phase_b_gpu=True, method_name="Mure-GPU+Margin-ES(1GB)"),
        "Mure-GPU+Margin-ES(2GB)": lambda: run_gpu_margin_es(model, x_te, y_te, muts, nc, batch_size=bs, device="cuda", vram_budget_bytes=2 * GB, phase_b_gpu=True, method_name="Mure-GPU+Margin-ES(2GB)"),
        "SIEVE-Hybrid-GPU(512MB)": lambda: run_gpu_margin_es(model, x_te, y_te, muts, nc, batch_size=bs, device="cuda", vram_budget_bytes=512 * MB, phase_b_gpu=False, method_name="SIEVE-Hybrid-GPU(512MB)"),
        "SIEVE-Hybrid-GPU(1GB)": lambda: run_gpu_margin_es(model, x_te, y_te, muts, nc, batch_size=bs, device="cuda", vram_budget_bytes=1 * GB, phase_b_gpu=False, method_name="SIEVE-Hybrid-GPU(1GB)"),
        "SIEVE-Hybrid-GPU(2GB)": lambda: run_gpu_margin_es(model, x_te, y_te, muts, nc, batch_size=bs, device="cuda", vram_budget_bytes=2 * GB, phase_b_gpu=False, method_name="SIEVE-Hybrid-GPU(2GB)"),
        "SIEVE-Lite-CPU-Cache": lambda: run_sieve_score(model, x_te, y_te, muts, nc, batch_size=bs, device="cuda", use_certified_prune=False, use_prog_cert=False, use_sparse_delta=False, use_zero_delta_prune=False, use_streaming=True),
        "SIEVE-Score-CPU-Cache": lambda: run_sieve_score(model, x_te, y_te, muts, nc, batch_size=bs, device="cuda", use_certified_prune=True, use_prog_cert=True, use_sparse_delta=True, use_zero_delta_prune=True, use_streaming=True),
    }

    method_names = list(method_fns.keys())
    # Single unrecorded warmup call of one fast & one full method to ensure all CUDA allocators warmed
    ref_van = method_fns["Vanilla-GPU"]()
    _ = method_fns["Mure-GPU+Margin-ES(1GB)"]()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    records = {m: {"times_s": [], "peak_alloc_mb": [], "peak_res_mb": [], "pre_util": [], "post_util": [], "extra_sample": None, "exactness": None} for m in method_names}
    rep_orders = []

    def _run_one(mname: str):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        tel_pre = query_gpu_telemetry()
        t0 = time.perf_counter()
        res = method_fns[mname]()
        torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0
        tel_post = query_gpu_telemetry()
        pk_alloc = torch.cuda.max_memory_allocated() / (1024 * 1024)
        pk_res = torch.cuda.max_memory_reserved() / (1024 * 1024)

        records[mname]["times_s"].append(wall_s)
        records[mname]["peak_alloc_mb"].append(round(pk_alloc, 2))
        records[mname]["peak_res_mb"].append(round(pk_res, 2))
        records[mname]["pre_util"].append(tel_pre.get("util_gpu_pct", -1))
        records[mname]["post_util"].append(tel_post.get("util_gpu_pct", -1))
        if records[mname]["exactness"] is None:
            req_k = mname in ("Vanilla-GPU", "Mure-Opt-GPU-Res(2GB)")
            records[mname]["exactness"] = verify_exactness(ref_van, res, y_np, nc, require_kill_matrix=req_k)
            records[mname]["extra_sample"] = res.extra if isinstance(res.extra, dict) else {}

    for rep in range(base_reps):
        order = method_names.copy()
        rng = random.Random(1000 + rep * 37 + seed)
        rng.shuffle(order)
        rep_orders.append(order)
        for mname in order:
            _run_one(mname)
        print(f"  [Rep {rep+1}/{base_reps} done] Van={records['Vanilla-GPU']['times_s'][-1]:.3f}s | "
              f"Mure-GPU+ES(1G)={records['Mure-GPU+Margin-ES(1GB)']['times_s'][-1]:.3f}s | "
              f"SIEVE-Hyb(1G)={records['SIEVE-Hybrid-GPU(1GB)']['times_s'][-1]:.3f}s")

    # Check CV > 5% and auto-escalate up to max_reps!
    high_cv = [m for m in method_names if summarize_times(records[m]["times_s"])["cv_pct"] > 5.0]
    if high_cv and max_reps > base_reps:
        print(f"  [Auto-Escalating] Methods with CV > 5%: {high_cv} -> running {max_reps - base_reps} extra randomized reps...")
        for rep in range(base_reps, max_reps):
            order = high_cv.copy()
            random.Random(2000 + rep * 41).shuffle(order)
            rep_orders.append(order)
            for mname in order:
                _run_one(mname)

    van_med = summarize_times(records["Vanilla-GPU"]["times_s"])["median_s"]
    summary = {}
    print(f"\n  {'Method':<28s} | {'Med(s)':>7s} | {'IQR(s)':>7s} | {'CV(%)':>6s} | {'Spd(med)':>8s} | {'PeakMB':>7s} | {'Exact':>5s}")
    print("  " + "-" * 84)
    for mname in method_names:
        st = summarize_times(records[mname]["times_s"])
        sp = van_med / max(1e-9, st["median_s"])
        pk_a = float(np.median(records[mname]["peak_alloc_mb"]))
        pk_r = float(np.median(records[mname]["peak_res_mb"]))
        ex = records[mname]["exactness"]
        summary[mname] = {
            **st,
            "speedup_median": round(sp, 4),
            "peak_alloc_mb_median": round(pk_a, 2),
            "peak_reserved_mb_median": round(pk_r, 2),
            "pre_gpu_util_pcts": records[mname]["pre_util"],
            "post_gpu_util_pcts": records[mname]["post_util"],
            "exact_ok": ex["exact_ok"],
            "D_diff": ex["class_matrix_diff"],
            "K_diff": ex["kill_matrix_diff"],
            "extra_sample": records[mname]["extra_sample"],
        }
        print(f"  {mname:<28s} | {st['median_s']:7.4f} | {st['iqr_s']:7.4f} | {st['cv_pct']:6.2f} | {sp:7.2f}x | {pk_a:7.1f} | {str(ex['exact_ok']):>5s}")

    # Direct anomaly diagnostic ratio: SIEVE-Hybrid-GPU(1GB) / Mure-GPU+Margin-ES(1GB)
    r_1g = summary["SIEVE-Hybrid-GPU(1GB)"]["median_s"] / max(1e-9, summary["Mure-GPU+Margin-ES(1GB)"]["median_s"])
    r_2g = summary["SIEVE-Hybrid-GPU(2GB)"]["median_s"] / max(1e-9, summary["Mure-GPU+Margin-ES(2GB)"]["median_s"])
    print(f"  [Anomaly Check] Ratio SIEVE-Hybrid/Mure-GPU+ES: @1GB={r_1g:.4f}x, @2GB={r_2g:.4f}x")

    return {
        "model": m_name, "ratio": ratio, "ratio_tag": r_tag, "seed": seed,
        "num_mutants": len(muts), "batch_size": bs,
        "pre_telemetry": pre_tel,
        "rep_orders": rep_orders,
        "anomaly_ratio_1gb": round(r_1g, 4),
        "anomaly_ratio_2gb": round(r_2g, 4),
        "methods": summary,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=7)
    args = ap.parse_args()

    configs = [
        ("mobilenetv2-cifar10", 0.01, 42),  # primary anomaly target!
        ("mobilenetv2-cifar10", 0.0, 42),
        ("resnet10-cifar10", 0.0, 42),
        ("resnet10-cifar10", 0.01, 42),
        ("vit-cifar10", 0.0, 42),
        ("vit-cifar10", 0.01, 42),
    ]
    all_res = {}
    for m, r, s in configs:
        r_tag = "FO" if r == 0.0 else f"r{int(round(r * 100))}"
        key = f"{m}_{r_tag}_s{s}"
        all_res[key] = benchmark_config(m, r, s, base_reps=args.reps, max_reps=11)
        # Atomic incremental save after every config!
        atomic_save_json(
            OUT_DIR / "p0_3_gpu_timing_audit.json",
            {
                "configs": all_res,
                "provenance": {"git": get_git_provenance(ROOT), "env": get_env_provenance(torch.device("cuda:0"))},
            },
        )
    print(f"\n[SAVED] {OUT_DIR / 'p0_3_gpu_timing_audit.json'}")


if __name__ == "__main__":
    main()
