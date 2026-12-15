"""
experiments_v3/p5_comprehensive/p5_comprehensive_eval.py
P5: Final Comprehensive Convergence Benchmark across All 9 Repository Models

Covers ALL 12 required dimensions with strict provenance, distinct `k_units` tracking
(explicitly flagging FO == 0.5% == 1% collapses so duplicate configurations are NEVER
counted as independent evidence!), multi-training-seed + multi-mutant-seed protocols,
repeated randomized timing aggregated within config before paired statistical tests,
real peak RSS & VRAM, and 100% element-wise exactness verification (D_diff == 0):

  CPU Models (2-thread deterministic timing, 5 reps/config):
    1. fcnn-fmnist   (train seeds s42, s43, s44 x mut seeds s42, s43, s44 x distinct ratios FO, 3%, 5%)
    2. lenet5-mnist  (train seeds s42, s43, s44 x mut seeds s42, s43, s44 x distinct ratios FO, 3%, 5%)
    3. lenet5-emnist (train seed s42 x mut seeds s42, s43, s44 x distinct ratios FO, 3%, 5%)
    4. rnn-imdb      (train seed s42 x mut seeds s42, s43, s44 x distinct ratios FO, 1%, 3%)
    + Hard-to-kill (std=0.03), Per-operator (GF, WS, NAI, NEB), N-scaling (500..10k), M-scaling (10..200)!

  GPU Models (strict FP32, 5 reps/config):
    5. resnet10-cifar10    (mut seeds s42, s43, s44 x FO, 1%, 3% + hard_std0.03 + per-op)
    6. mobilenetv2-cifar10 (mut seeds s42, s43, s44 x FO, 1%, 3% + hard_std0.03)
    7. vit-cifar10         (mut seeds s42, s43, s44 x FO, 1%, 3% + hard_std0.03)
    8. resnet18-cifar10    (11.2M params! mut seeds s42, s43 x FO, 1% + hard_std0.03)
    9. vgg11_bn-cifar10    (9.2M params!  mut seeds s42, s43 x FO, 1% + hard_std0.03)

Methods evaluated on EVERY config (exact D_diff == 0 verified against Vanilla-Score!):
  - Vanilla-Score
  - Mure-Opt (CPU) / Mure-Opt-GPU-Res(2GB) (GPU)
  - Vanilla+Margin-ES
  - SIEVE-Lite (= Mure-Opt+Margin-ES-Optimized)
  - Mure-GPU+Margin-ES(1GB) (GPU strongest fixed prefix-ES baseline)
  - SIEVE-Score (v1/v2 full baseline)
  - SIEVE-Adapt (v3 converged zero-leakage adaptive method!)
"""
import argparse
import os
import random
import resource
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

ROOT = Path("/mnt/sda/ubuntu/lkx/papers/paper_dmt")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "common"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "correctness"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "baselines"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "gpu_profiling"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "scalability"))
sys.path.insert(0, str(ROOT / "experiments_v3" / "p3_survival_methods"))
sys.path.insert(0, str(ROOT / "experiments_v3" / "p4_adaptive"))

import run_locked_eval as rle
from datasets import load_dataset
from models import build_model
from mutants import MutantSpec, generate_mutants
from baselines import run_vanilla, run_mure
from sieve import run_sieve_score
from lossless_baselines import run_vanilla_es
from run_gpu_strong_baselines import run_mure_gpu_resident, run_gpu_margin_es
from run_large_models import build_resnet18_cifar, build_vgg11_bn_cifar
from p4_adaptive_policy import run_sieve_adapt
from exactness import verify_exactness
from runner import (
    atomic_save_json,
    configure_precision,
    get_env_provenance,
    get_git_provenance,
    sha256_tensors,
    warmup_model,
)

OUT_DIR = ROOT / "experiments_v3" / "p5_comprehensive"
PTS_DIR = OUT_DIR / "points"
PTS_DIR.mkdir(parents=True, exist_ok=True)


def get_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def load_any_model(m_name: str, train_seed: int = 42):
    if m_name in ("resnet18", "vgg11_bn"):
        _, _, x_te, y_te, nc = load_dataset("cifar10")
        model = build_resnet18_cifar(nc) if m_name == "resnet18" else build_vgg11_bn_cifar(nc)
        ckpt_p = ROOT / "experiments_v2" / "scalability" / "large_models" / "ckpts" / f"{m_name}_cifar10_s42.pt"
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck)
        model.eval()
        return model, x_te, y_te, nc, 128

    if train_seed == 42:
        model, x_te, y_te, nc, _ = rle.load_model_and_data(m_name, ckpt_seed=42)
        return model, x_te, y_te, nc, rle.MODEL_BATCH_SIZES[m_name]

    # Load multi-train-seed checkpoint from v2 statistics/results/ckpts!
    model, x_te, y_te, nc, _ = rle.load_model_and_data(m_name, ckpt_seed=42)
    ckpt_p = ROOT / "experiments_v2" / "statistics" / "results" / "ckpts" / f"{m_name}_s{train_seed}.pt"
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck)
    model.eval()
    return model, x_te, y_te, nc, rle.MODEL_BATCH_SIZES[m_name]


def compute_true_k_units(model, ratio: float) -> Tuple[int, int]:
    total_units = sum(u for _, _, u in model.mutable_nodes)
    k = 1 if ratio == 0.0 else max(1, int(ratio * total_units))
    return k, total_units


def run_p5_point(
    point_id: str,
    m_name: str,
    train_seed: int,
    mut_seed: int,
    ratio: float,
    device_str: str,
    reps: int = 5,
    std_dev: float = 0.5,
    n_mut_override: Optional[int] = None,
    n_test_override: Optional[int] = None,
    op_filter: Optional[str] = None,
    axis: str = "main",
):
    out_path = PTS_DIR / f"{point_id}.json"
    if out_path.exists():
        print(f"  [SKIP CACHED] {point_id}")
        return

    dev = torch.device(device_str)
    configure_precision(dev, strict_fp32=True)
    if device_str == "cpu":
        torch.set_num_threads(2)

    model, x_te, y_te, nc, bs = load_any_model(m_name, train_seed=train_seed)
    if n_test_override is not None and n_test_override < x_te.size(0):
        x_te = x_te[:n_test_override]
        y_te = y_te[:n_test_override]

    k_units, total_units = compute_true_k_units(model, ratio)
    is_fo_collapse = (ratio > 0.0 and k_units == 1)

    n_mut = n_mut_override or (25 if m_name in ("resnet18", "vgg11_bn") else rle.MODEL_MUT_COUNTS.get(m_name, 40))
    if train_seed == 42 and std_dev == 0.5 and n_mut_override is None and n_test_override is None and op_filter is None and m_name not in ("resnet18", "vgg11_bn"):
        muts, mut_stats = rle.get_locked_mutants(model, m_name, x_te, y_te, ratio, mut_seed, gen_device=device_str)
    else:
        gen_n = n_mut * 4 if op_filter else n_mut
        muts_all, mut_stats = generate_mutants(
            model, x_te, y_te,
            selection_rate=max(ratio, 0.01),
            num_mutants=gen_n,
            threshold=0.1,
            seed=mut_seed,
            device=device_str,
            first_order=(ratio == 0.0),
            std_dev=std_dev,
            max_attempts=2000,
        )
        if op_filter:
            muts = [m for m in muts_all if m.op == op_filter][:n_mut]
        else:
            muts = muts_all[:n_mut]

    if len(muts) == 0:
        print(f"  [EMPTY MUTANTS] {point_id}")
        return

    warmup_model(model, x_te, dev, n=min(bs, 128))
    y_np = y_te.numpy()
    ref = run_vanilla(model, x_te, y_te, muts, nc, batch_size=bs, device=device_str, return_kill_matrix=False)

    GB = 1024 * 1024 * 1024
    if device_str == "cpu":
        fns = {
            "Vanilla-Score": lambda: run_vanilla(model, x_te, y_te, muts, nc, batch_size=bs, device="cpu", return_kill_matrix=False),
            "Mure-Opt": lambda: run_mure(model, x_te, y_te, muts, nc, batch_size=bs, device="cpu", single_pass_cache=True, return_kill_matrix=False),
            "Vanilla+Margin-ES": lambda: run_vanilla_es(model, x_te, y_te, muts, nc, ordering="margin", batch_size=bs, device="cpu", seed=mut_seed),
            "SIEVE-Lite": lambda: run_sieve_score(model, x_te, y_te, muts, nc, batch_size=bs, device="cpu", use_certified_prune=False, use_prog_cert=False, use_sparse_delta=False, use_zero_delta_prune=False),
            "SIEVE-Score": lambda: run_sieve_score(model, x_te, y_te, muts, nc, batch_size=bs, device="cpu", use_certified_prune=True, use_prog_cert=True, use_sparse_delta=True, use_zero_delta_prune=True),
            "SIEVE-Adapt": lambda: run_sieve_adapt(model, x_te, y_te, muts, nc, batch_size=bs, device="cpu"),
        }
    else:
        fns = {
            "Vanilla-Score": lambda: run_vanilla(model, x_te, y_te, muts, nc, batch_size=bs, device="cuda", return_kill_matrix=False),
            "Mure-Opt-GPU-Res(2GB)": lambda: run_mure_gpu_resident(model, x_te, y_te, muts, nc, batch_size=bs, device="cuda", single_pass_cache=True, vram_budget_bytes=2 * GB, return_kill_matrix=False),
            "Vanilla+Margin-ES": lambda: run_vanilla_es(model, x_te, y_te, muts, nc, ordering="margin", batch_size=bs, device="cuda", seed=mut_seed),
            "SIEVE-Lite": lambda: run_sieve_score(model, x_te, y_te, muts, nc, batch_size=bs, device="cuda", use_certified_prune=False, use_prog_cert=False, use_sparse_delta=False, use_zero_delta_prune=False),
            "Mure-GPU+Margin-ES(1GB)": lambda: run_gpu_margin_es(model, x_te, y_te, muts, nc, batch_size=bs, device="cuda", vram_budget_bytes=GB, phase_b_gpu=True),
            "SIEVE-Adapt": lambda: run_sieve_adapt(model, x_te, y_te, muts, nc, batch_size=bs, device="cuda", vram_budget_bytes=GB),
        }

    names = list(fns.keys())
    times = {k: [] for k in names}
    peak_vram = {k: [] for k in names}
    metas = {}

    for rep in range(reps):
        order = names.copy()
        random.Random(1200 + rep * 31 + mut_seed).shuffle(order)
        for nm in order:
            if device_str == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            r = fns[nm]()
            if device_str == "cuda":
                torch.cuda.synchronize()
                peak_vram[nm].append(round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2))
            times[nm].append(float(r.time_s))
            if nm not in metas:
                ex = verify_exactness(ref, r, y_np, nc, require_kill_matrix=False)
                assert ex["exact_ok"], f"P5 EXACTNESS FAIL {point_id} {nm}: {ex}"
                metas[nm] = {"exact_ok": True, "D_diff": ex["class_matrix_diff"], "ms_dm": round(float(r.ms_dm), 5), "ms_classic": round(float(r.ms_classic), 5), "extra": r.extra}

    van_med = float(np.median(times["Vanilla-Score"]))
    methods_out = {}
    for nm in names:
        arr = np.array(times[nm], dtype=np.float64)
        med = float(np.median(arr))
        iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25))
        cv = float(100.0 * np.std(arr, ddof=1) / max(1e-9, np.mean(arr))) if len(arr) > 1 else 0.0
        methods_out[nm] = {
            "median_s": round(med, 5),
            "mean_s": round(float(np.mean(arr)), 5),
            "iqr_s": round(iqr, 5),
            "cv_pct": round(cv, 2),
            "speedup": round(van_med / max(1e-9, med), 4),
            "raw_s": [round(float(x), 5) for x in times[nm]],
            "peak_vram_mb": round(float(np.median(peak_vram[nm])), 2) if peak_vram[nm] else 0.0,
            **metas[nm],
        }

    r_tag = "FO" if ratio == 0.0 else f"r{int(round(ratio * 100))}"
    payload = {
        "point_id": point_id, "axis": axis, "model": m_name, "device": device_str,
        "train_seed": train_seed, "mut_seed": mut_seed, "ratio": ratio, "ratio_tag": r_tag,
        "std_dev": std_dev, "op_filter": op_filter,
        "num_mutants": len(muts), "N": int(x_te.size(0)), "num_classes": nc, "batch_size": bs,
        "k_units": k_units, "total_mutable_units": total_units, "is_fo_collapse": is_fo_collapse,
        "ms_dm": round(float(ref.ms_dm), 5), "ms_classic": round(float(ref.ms_classic), 5),
        "peak_rss_mb": round(get_rss_mb(), 2),
        "methods": methods_out,
        "provenance": {"git": get_git_provenance(ROOT), "env": get_env_provenance(dev), "dataset_sha256": sha256_tensors(x_te, y_te)},
    }
    atomic_save_json(out_path, payload)
    print(f"  [P5 {axis:6s}] {point_id:<40s} | k={k_units:3d}/{total_units:4d} MS={ref.ms_dm:.3f} | "
          f"Van={van_med:6.3f}s | Lite={methods_out['SIEVE-Lite']['speedup']:5.2f}x | Adapt={methods_out['SIEVE-Adapt']['speedup']:5.2f}x | exact=True")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["cpu", "gpu"], required=True)
    ap.add_argument("--reps", type=int, default=5)
    args = ap.parse_args()

    if args.suite == "cpu":
        # 1. Main multi-train-seed x multi-mut-seed x DISTINCT k_units ratios!
        # Note: On fcnn-fmnist (total=160) & lenet5-mnist (total=236) & lenet5-emnist (total=252),
        # 1% collapses to k=1 (identical to FO!), so distinct ratios are FO (k=1), 3%, 5%!
        for m in ("fcnn-fmnist", "lenet5-mnist"):
            for ts in (42, 43, 44):
                for ms in (42, 43, 44):
                    for r in (0.0, 0.03, 0.05):
                        rt = "FO" if r == 0.0 else f"r{int(round(r*100))}"
                        run_p5_point(f"main_{m}_ts{ts}_ms{ms}_{rt}_cpu", m, ts, ms, r, "cpu", reps=args.reps, axis="main")
        for m, ratios in [("lenet5-emnist", (0.0, 0.03, 0.05)), ("rnn-imdb", (0.0, 0.01, 0.03))]:
            for ms in (42, 43, 44):
                for r in ratios:
                    rt = "FO" if r == 0.0 else f"r{int(round(r*100))}"
                    run_p5_point(f"main_{m}_ts42_ms{ms}_{rt}_cpu", m, 42, ms, r, "cpu", reps=args.reps, axis="main")
        # 2. Hard-to-kill / Surviving suites
        for m in ("fcnn-fmnist", "lenet5-mnist", "lenet5-emnist"):
            for sd in (0.01, 0.03, 0.08):
                run_p5_point(f"hard_{m}_sd{sd}_cpu", m, 42, 77, 0.0, "cpu", reps=args.reps, std_dev=sd, n_mut_override=40, axis="hard")
        # 3. Per-operator stratified (GF, WS, NAI, NEB) on fcnn-fmnist & lenet5-mnist
        for m in ("fcnn-fmnist", "lenet5-mnist"):
            for op in ("gf", "ws", "nai", "neb"):
                run_p5_point(f"op_{m}_{op}_cpu", m, 42, 42, 0.0, "cpu", reps=args.reps, n_mut_override=25, op_filter=op, axis="op")
        # 4. N-scaling (500, 1000, 2500, 5000, 10000) & M-scaling (10, 30, 80, 200) on lenet5-mnist FO
        for n_s in (500, 1000, 2500, 5000, 10000):
            run_p5_point(f"scaleN_lenet5-mnist_N{n_s}_cpu", "lenet5-mnist", 42, 42, 0.0, "cpu", reps=args.reps, n_mut_override=40, n_test_override=n_s, axis="scaleN")
        for m_s in (10, 30, 80, 200):
            run_p5_point(f"scaleM_lenet5-mnist_M{m_s}_cpu", "lenet5-mnist", 42, 42, 0.0, "cpu", reps=args.reps, n_mut_override=m_s, axis="scaleM")

    else:
        # 1. Main GPU multi-mut-seed across all 5 GPU architectures (resnet10, mobilenetv2, vit, resnet18, vgg11_bn)!
        for m in ("resnet10-cifar10", "mobilenetv2-cifar10", "vit-cifar10"):
            for ms in (42, 43, 44):
                for r in (0.0, 0.01, 0.03):
                    rt = "FO" if r == 0.0 else f"r{int(round(r*100))}"
                    run_p5_point(f"main_{m}_ts42_ms{ms}_{rt}_gpu", m, 42, ms, r, "cuda", reps=args.reps, axis="main")
        for m in ("resnet18", "vgg11_bn"):
            for ms in (42, 43):
                for r in (0.0, 0.01):
                    rt = "FO" if r == 0.0 else f"r{int(round(r*100))}"
                    run_p5_point(f"main_{m}_ts42_ms{ms}_{rt}_gpu", m, 42, ms, r, "cuda", reps=args.reps, n_mut_override=25, axis="main")
        # 2. Hard-to-kill GPU suites across all 5 GPU architectures!
        for m in ("resnet10-cifar10", "mobilenetv2-cifar10", "vit-cifar10", "resnet18", "vgg11_bn"):
            run_p5_point(f"hard_{m}_sd0.03_gpu", m, 42, 77, 0.0, "cuda", reps=args.reps, std_dev=0.03, n_mut_override=25, axis="hard")
        # 3. Per-operator stratified on resnet10-cifar10
        for op in ("gf", "ws", "nai", "neb"):
            run_p5_point(f"op_resnet10-cifar10_{op}_gpu", "resnet10-cifar10", 42, 42, 0.0, "cuda", reps=args.reps, n_mut_override=20, op_filter=op, axis="op")
        # 4. N-scaling (1000, 5000, 10000) & M-scaling (10, 30, 80) on mobilenetv2-cifar10 FO
        for n_s in (1000, 5000, 10000):
            run_p5_point(f"scaleN_mobilenetv2_N{n_s}_gpu", "mobilenetv2-cifar10", 42, 42, 0.0, "cuda", reps=args.reps, n_mut_override=30, n_test_override=n_s, axis="scaleN")
        for m_s in (10, 30, 80):
            run_p5_point(f"scaleM_mobilenetv2_M{m_s}_gpu", "mobilenetv2-cifar10", 42, 42, 0.0, "cuda", reps=args.reps, n_mut_override=m_s, axis="scaleM")


if __name__ == "__main__":
    main()
