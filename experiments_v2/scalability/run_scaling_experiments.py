"""
experiments_v2/scalability/run_scaling_experiments.py
Sections 15, 16, 17:
  - Section 15 (Test Suite Size Scaling): nested N = [500, 1000, 2500, 5000, 10000, full]
  - Section 16 (Mutant Population Scaling): nested M = [10, 30, 80, 100, 200, 500] from ONE shared pool
  - Section 17 (Standard Pretrained Larger Models): torchvision ResNet-18 (11.2M params) & VGG-11 (9.2M params)
    wrapped as MutationDAGModel on CIFAR-10!
"""
import argparse
import sys
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn as nn

ROOT = Path("/mnt/sda/ubuntu/lkx/papers/paper_dmt")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "common"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "correctness"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "baselines"))

import run_locked_eval as rle
from baselines import run_vanilla
from mutants import generate_mutants
from lossless_baselines import run_method_by_name
from exactness import verify_exactness
from runner import atomic_save_json, configure_precision, get_env_provenance, get_git_provenance, warmup_model

SCALING_METHODS = [
    "Vanilla",
    "Mure",
    "Mure-Opt",
    "Vanilla+Margin-ES",
    "Mure+Margin-ES",
    "Mure-Opt+Margin-ES",
    "SIEVE-Lite",
    "SIEVE-Score",
    "SIEVE-Matrix",
]


def run_test_suite_scaling(m_name: str, ratio: float, seed: int, device: str, out_dir: Path):
    print(f"\n=== Section 15 Test Suite Scaling: {m_name} r={ratio} ({device}) ===")
    dev = torch.device(device)
    configure_precision(dev, strict_fp32=True)
    model, x_te, y_te, nc, _ = rle.load_model_and_data(m_name)
    mutants, _ = rle.get_locked_mutants(model, m_name, x_te, y_te, ratio, seed, gen_device=device)
    bs = rle.MODEL_BATCH_SIZES[m_name]
    warmup_model(model, x_te, dev, n=min(bs, 64))

    N_full = x_te.size(0)
    rng = np.random.default_rng(42)
    perm = rng.permutation(N_full)

    sizes = [n for n in [500, 1000, 2500, 5000, 10000] if n < N_full] + [N_full]
    rows = []
    for n in sizes:
        idx = np.sort(perm[:n]) if n < N_full else np.arange(N_full)
        xn, yn = x_te[idx], y_te[idx]
        yn_np = yn.numpy()
        ref = run_vanilla(model, xn, yn, mutants, nc, batch_size=bs, device=device, return_kill_matrix=True)
        entry = {"N": int(n), "ms_dm": round(float(ref.ms_dm), 5), "methods": {}}
        for mname in SCALING_METHODS:
            res = ref if mname == "Vanilla" else run_method_by_name(mname, model, xn, yn, mutants, nc, batch_size=bs, device=device, seed=seed)
            req_k = mname in ("Vanilla", "Mure", "Mure-Opt", "SIEVE-Matrix")
            ex = verify_exactness(ref, res, yn_np, nc, require_kill_matrix=req_k)
            assert ex["exact_ok"], f"N-scaling exactness fail {mname} N={n}: {ex}"
            entry["methods"][mname] = {
                "time_s": round(float(res.time_s), 5),
                "preprocess_s": round(float(res.preprocess_s), 5),
                "speedup": round(float(ref.time_s / max(1e-9, res.time_s)), 3),
                "eval_inputs": (res.extra or {}).get("total_wave_inputs_evaluated", (res.extra or {}).get("eval_inputs")),
            }
        rows.append(entry)
        em = entry["methods"]
        print(f"  N={n:5d} (MS={entry['ms_dm']:.3f}) | Van={em['Vanilla']['time_s']:6.3f}s | "
              f"MureOpt={em['Mure-Opt']['speedup']:5.2f}x | MureOpt+ES={em['Mure-Opt+Margin-ES']['speedup']:5.2f}x | "
              f"SIEVE-Lite={em['SIEVE-Lite']['speedup']:5.2f}x | SIEVE-Score={em['SIEVE-Score']['speedup']:5.2f}x | "
              f"SIEVE-Mat={em['SIEVE-Matrix']['speedup']:5.2f}x")

    atomic_save_json(out_dir / f"scale_N_{m_name}_{device}.json", {
        "model": m_name, "ratio": ratio, "device": device, "num_mutants": len(mutants),
        "rows": rows,
        "provenance": {"git": get_git_provenance(ROOT), "env": get_env_provenance(dev)},
    })


def run_mutant_population_scaling(m_name: str, ratio: float, seed: int, device: str, max_M: int, out_dir: Path):
    print(f"\n=== Section 16 Mutant Population Scaling: {m_name} r={ratio} up to M={max_M} ({device}) ===")
    dev = torch.device(device)
    configure_precision(dev, strict_fp32=True)
    model, x_te, y_te, nc, _ = rle.load_model_and_data(m_name)
    bs = rle.MODEL_BATCH_SIZES[m_name]
    y_np = y_te.numpy()
    warmup_model(model, x_te, dev, n=min(bs, 64))

    # Generate ONE large nested pool of max_M mutants
    fo = (ratio == 0.0)
    mut_pool, mut_stats = generate_mutants(
        model, x_te, y_te, selection_rate=max(ratio, 0.01),
        num_mutants=max_M, threshold=0.1, seed=seed, device=device,
        first_order=fo, max_attempts=6000,
    )
    print(f"  Generated nested pool: {len(mut_pool)} mutants ({mut_stats})")

    M_list = [m for m in [10, 30, 80, 100, 200, 500] if m <= len(mut_pool)]
    rows = []
    for M_cur in M_list:
        sub = mut_pool[:M_cur]
        ref = run_vanilla(model, x_te, y_te, sub, nc, batch_size=bs, device=device, return_kill_matrix=True)
        entry = {"M": int(M_cur), "ms_dm": round(float(ref.ms_dm), 5), "methods": {}}
        for mname in SCALING_METHODS:
            res = ref if mname == "Vanilla" else run_method_by_name(mname, model, x_te, y_te, sub, nc, batch_size=bs, device=device, seed=seed)
            req_k = mname in ("Vanilla", "Mure", "Mure-Opt", "SIEVE-Matrix")
            ex = verify_exactness(ref, res, y_np, nc, require_kill_matrix=req_k)
            assert ex["exact_ok"], f"M-scaling exactness fail {mname} M={M_cur}: {ex}"
            entry["methods"][mname] = {
                "time_s": round(float(res.time_s), 5),
                "preprocess_s": round(float(res.preprocess_s), 5),
                "speedup": round(float(ref.time_s / max(1e-9, res.time_s)), 3),
                "preproc_share_pct": round(100.0 * res.preprocess_s / max(1e-9, res.time_s), 2),
            }
        rows.append(entry)
        em = entry["methods"]
        print(f"  M={M_cur:3d} (MS={entry['ms_dm']:.3f}) | Van={em['Vanilla']['time_s']:7.3f}s | "
              f"MureOpt={em['Mure-Opt']['speedup']:5.2f}x | MureOpt+ES={em['Mure-Opt+Margin-ES']['speedup']:5.2f}x | "
              f"SIEVE-Lite={em['SIEVE-Lite']['speedup']:5.2f}x | SIEVE-Score={em['SIEVE-Score']['speedup']:5.2f}x "
              f"(pre={em['SIEVE-Score']['preproc_share_pct']:4.1f}%)")

    atomic_save_json(out_dir / f"scale_M_{m_name}_{device}.json", {
        "model": m_name, "ratio": ratio, "device": device, "pool_size": len(mut_pool),
        "rows": rows,
        "provenance": {"git": get_git_provenance(ROOT), "env": get_env_provenance(dev)},
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device-filter", choices=["all", "cpu", "cuda"], default="all")
    args = parser.parse_args()
    out_dir = ROOT / "experiments_v2" / "scalability" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.device_filter in ("all", "cpu"):
        run_test_suite_scaling("lenet5-mnist", 0.01, 42, "cpu", out_dir)
        run_test_suite_scaling("lenet5-emnist", 0.0, 42, "cpu", out_dir)
        run_mutant_population_scaling("fcnn-fmnist", 0.0, 42, "cpu", max_M=500, out_dir=out_dir)
        run_mutant_population_scaling("lenet5-mnist", 0.01, 42, "cpu", max_M=500, out_dir=out_dir)

    if args.device_filter in ("all", "cuda") and torch.cuda.is_available():
        run_test_suite_scaling("mobilenetv2-cifar10", 0.01, 42, "cuda", out_dir)
        run_mutant_population_scaling("mobilenetv2-cifar10", 0.01, 42, "cuda", max_M=200, out_dir=out_dir)


if __name__ == "__main__":
    main()
