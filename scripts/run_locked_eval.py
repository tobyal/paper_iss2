"""
Master Locked Evaluation Suite for SIEVE vs. Vanilla, Mure (ISSTA 2026), Mure-Opt, DM# (ASE 2025), BSS, RMS.

Generates and caches deterministic locked mutant sets under data/mutants_cache/
so ALL methods, ablations, and hardware backends evaluate the EXACT SAME mutants.

Supports sub-commands:
  --stage rq1        : 10-model x 3-seed comprehensive benchmark (FO & 1%, deterministic CPU)
  --stage rq2        : Selection ratio scaling law (FO, 1%, 3%, 5%) x 3 seeds across 6 diverse models
  --stage rq3        : Complete component ablation (C1..C5 + ML-Cert + Random-Order Waves)
  --stage rq4_gpu    : Cross-hardware GPU validation (RTX A6000) across 5 heavy models
  --stage audit_all  : First-principles bottleneck audit across all 10 trained models
"""
import argparse
import json
import os
import pickle
import sys
import time
import numpy as np
import torch

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_dmt/src")
from datasets import load_dataset
from models import build_model
from mutants import generate_mutants
from baselines import run_vanilla, run_mure, run_dm_sharp, run_bss, run_rms
from sieve import run_sieve_score, run_sieve_matrix

BASE_DIR = "/mnt/sda/ubuntu/lkx/papers/paper_dmt"
CKPT_DIR = os.path.join(BASE_DIR, "checkpoints")
MUT_CACHE = os.path.join(BASE_DIR, "data", "mutants_cache")
RES_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(MUT_CACHE, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)


MODEL_MUT_COUNTS = {
    "fcnn-mnist": 80,
    "fcnn-fmnist": 80,
    "fcnn-kmnist": 80,
    "lenet5-mnist": 80,
    "lenet5-fmnist": 80,
    "lenet5-emnist": 60,
    "resnet10-cifar10": 30,
    "mobilenetv2-cifar10": 40,
    "rnn-imdb": 30,
    "vit-cifar10": 40,
}

MODEL_BATCH_SIZES = {
    "fcnn-mnist": 512,
    "fcnn-fmnist": 512,
    "fcnn-kmnist": 512,
    "lenet5-mnist": 512,
    "lenet5-fmnist": 512,
    "lenet5-emnist": 512,
    "resnet10-cifar10": 256,
    "mobilenetv2-cifar10": 256,
    "rnn-imdb": 512,
    "vit-cifar10": 256,
}


def load_model_and_data(model_name: str, ckpt_seed: int = 42):
    ckpt_path = os.path.join(CKPT_DIR, f"{model_name}_s{ckpt_seed}.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    _, _, x_te, y_te, num_classes = load_dataset(ckpt["dataset"])
    model = build_model(model_name, num_classes)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, x_te, y_te, num_classes, ckpt


def get_locked_mutants(model, model_name, x_te, y_te, ratio: float, seed: int, gen_device: str = "cpu"):
    fo = (ratio == 0.0)
    tag = "FO" if fo else f"r{int(round(ratio * 100))}"
    n_mut = MODEL_MUT_COUNTS.get(model_name, 60)
    cache_path = os.path.join(MUT_CACHE, f"{model_name}_{tag}_n{n_mut}_s{seed}.pkl")
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            d = pickle.load(f)
        return d["mutants"], d["stats"]

    # Heavy CNNs/ViT generate much faster on GPU if available
    use_dev = gen_device
    if use_dev == "auto":
        use_dev = "cuda" if (torch.cuda.is_available() and model_name in ("resnet10-cifar10", "mobilenetv2-cifar10", "vit-cifar10")) else "cpu"

    mutants, stats = generate_mutants(
        model, x_te, y_te,
        selection_rate=max(ratio, 0.01),
        num_mutants=n_mut,
        threshold=0.1,
        seed=seed,
        device=use_dev,
        first_order=fo,
        max_attempts=2500,
    )
    model.cpu()
    with open(cache_path, "wb") as f:
        pickle.dump({"mutants": mutants, "stats": stats}, f)
    return mutants, stats


def pack_row(r, r_van, model_name, tag, seed, device):
    t_v = r_van.time_s
    ms_v = r_van.ms_dm
    km_v = r_van.kill_matrix
    gain = (t_v - r.time_s) / t_v * 100.0
    sp = t_v / max(r.time_s, 1e-9)
    loss = abs(ms_v - r.ms_dm) / max(ms_v, 1e-12) * 100.0
    pm_diff = int(np.abs(r.per_mutant_killed_classes - r_van.per_mutant_killed_classes).sum()) if r.per_mutant_killed_classes is not None else -1
    mat_diff = int((r.kill_matrix != km_v).sum()) if (r.kill_matrix is not None and km_v is not None) else -1
    return {
        "model": model_name,
        "ratio": tag,
        "seed": seed,
        "device": device,
        "method": r.method,
        "time_s": round(r.time_s, 5),
        "preprocess_s": round(r.preprocess_s, 5),
        "gain_pct": round(gain, 4),
        "speedup": round(sp, 4),
        "ms_dm": round(r.ms_dm, 6),
        "ms_classic": round(r.ms_classic, 6),
        "ms_loss_pct": round(loss, 5),
        "per_mut_kc_diff": pm_diff,
        "kill_matrix_diff": mat_diff,
        "extra": r.extra,
    }


def run_benchmark_point(model_name: str, ratio: float, seed: int, device: str = "cpu",
                        include_lossy: bool = True, collect_stats: bool = False):
    model, x_te, y_te, nc, ckpt = load_model_and_data(model_name)
    mutants, mstats = get_locked_mutants(model, model_name, x_te, y_te, ratio, seed, gen_device="auto")
    if len(mutants) == 0:
        print(f"[WARN] {model_name} ratio={ratio} seed={seed}: 0 mutants!")
        return []
    bs = MODEL_BATCH_SIZES.get(model_name, 512)
    tag = "FO" if ratio == 0.0 else f"{int(round(ratio * 100))}%"

    # Warmup
    model.eval().to(device)
    with torch.no_grad():
        _ = model(x_te[:min(32, len(x_te))].to(device))

    r_van = run_vanilla(model, x_te, y_te, mutants, nc, batch_size=bs, device=device, return_kill_matrix=True)
    r_mure = run_mure(model, x_te, y_te, mutants, nc, batch_size=bs, device=device, single_pass_cache=False, return_kill_matrix=True)
    r_mopt = run_mure(model, x_te, y_te, mutants, nc, batch_size=bs, device=device, single_pass_cache=True, return_kill_matrix=True)
    results = [r_van, r_mure, r_mopt]
    if include_lossy:
        results.append(run_dm_sharp(model, x_te, y_te, mutants, nc, samples_per_class=10, batch_size=bs, device=device))
        results.append(run_bss(model, x_te, y_te, mutants, nc, bss_threshold=10.0, batch_size=bs, device=device))
        results.append(run_rms(model, x_te, y_te, mutants, nc, fraction=0.3, seed=seed, batch_size=bs, device=device))
    results.append(run_sieve_matrix(model, x_te, y_te, mutants, nc, batch_size=bs, device=device, collect_stats=collect_stats))
    results.append(run_sieve_score(model, x_te, y_te, mutants, nc, batch_size=bs, device=device, collect_stats=collect_stats))

    rows = [pack_row(r, r_van, model_name, tag, seed, device) for r in results]
    # Print concise summary line
    summary_parts = [f"{row['method']}={row['gain_pct']:+.1f}%({row['speedup']:.2f}x,L={row['ms_loss_pct']:.2f}%,md={row['kill_matrix_diff']})" for row in rows if row["method"] != "Vanilla"]
    print(f"[{model_name:<19s} {tag:>3s} s{seed} {device:>4s} M={len(mutants):2d} Van={r_van.time_s:6.2f}s MS={r_van.ms_dm:.3f}] " + " | ".join(summary_parts))
    return rows


def run_ablation_point(model_name: str, ratio: float, seed: int, device: str = "cpu"):
    model, x_te, y_te, nc, ckpt = load_model_and_data(model_name)
    mutants, _ = get_locked_mutants(model, model_name, x_te, y_te, ratio, seed, gen_device="auto")
    if len(mutants) == 0:
        return []
    bs = MODEL_BATCH_SIZES.get(model_name, 512)
    tag = "FO" if ratio == 0.0 else f"{int(round(ratio * 100))}%"
    model.eval().to(device)
    with torch.no_grad():
        _ = model(x_te[:min(32, len(x_te))].to(device))

    r_van = run_vanilla(model, x_te, y_te, mutants, nc, batch_size=bs, device=device, return_kill_matrix=True)
    abls = [
        r_van,
        run_sieve_matrix(model, x_te, y_te, mutants, nc, batch_size=bs, device=device,
                         use_dead_prune=True, use_prefix_memo=False, use_sparse_delta=False, use_certified_prune=False,
                         method_name="A1:+DeadPrune"),
        run_sieve_matrix(model, x_te, y_te, mutants, nc, batch_size=bs, device=device,
                         use_dead_prune=True, use_prefix_memo=True, use_sparse_delta=False, use_certified_prune=False,
                         method_name="A2:+PrefixMemo"),
        run_sieve_matrix(model, x_te, y_te, mutants, nc, batch_size=bs, device=device,
                         use_dead_prune=True, use_prefix_memo=True, use_sparse_delta=True, use_certified_prune=False,
                         method_name="A3:+SparseDelta"),
        run_sieve_matrix(model, x_te, y_te, mutants, nc, batch_size=bs, device=device,
                         use_dead_prune=True, use_prefix_memo=True, use_sparse_delta=True, use_certified_prune=True,
                         use_multilayer_cert=False, collect_stats=True,
                         method_name="A4:SIEVE-Matrix"),
        run_sieve_matrix(model, x_te, y_te, mutants, nc, batch_size=bs, device=device,
                         use_dead_prune=True, use_prefix_memo=True, use_sparse_delta=True, use_certified_prune=True,
                         use_multilayer_cert=True, collect_stats=True,
                         method_name="A4b:+MLCert(Neg)"),
        run_sieve_score(model, x_te, y_te, mutants, nc, batch_size=bs, device=device,
                        use_dead_prune=True, use_prefix_memo=True, use_sparse_delta=True, use_certified_prune=True,
                        use_wave_early_stop=True, random_order_waves=True, collect_stats=True,
                        method_name="A5r:+RandWaves"),
        run_sieve_score(model, x_te, y_te, mutants, nc, batch_size=bs, device=device,
                        use_dead_prune=True, use_prefix_memo=True, use_sparse_delta=True, use_certified_prune=True,
                        use_wave_early_stop=True, random_order_waves=False, collect_stats=True,
                        method_name="A5:SIEVE-Score"),
    ]
    rows = [pack_row(r, r_van, model_name, tag, seed, device) for r in abls]
    print(f"[ABL {model_name:<19s} {tag:>3s} s{seed} Van={r_van.time_s:6.2f}s] " +
          " | ".join(f"{row['method']}={row['gain_pct']:+.1f}%({row['speedup']:.2f}x,md={row['kill_matrix_diff']})" for row in rows[1:]))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True, choices=["rq1", "rq2", "rq3", "rq4_gpu"])
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--models", nargs="+", default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--out", default=None)
    p.add_argument("--max_mutants", type=int, default=None)
    args = p.parse_args()

    if args.max_mutants is not None:
        for k in list(MODEL_MUT_COUNTS.keys()):
            MODEL_MUT_COUNTS[k] = min(MODEL_MUT_COUNTS[k], args.max_mutants)

    torch.set_num_threads(args.threads)

    available = [
        m for m in [
            "fcnn-mnist", "fcnn-fmnist", "fcnn-kmnist",
            "lenet5-mnist", "lenet5-fmnist", "lenet5-emnist",
            "mobilenetv2-cifar10", "resnet10-cifar10",
            "rnn-imdb", "vit-cifar10",
        ]
        if os.path.exists(os.path.join(CKPT_DIR, f"{m}_s42.pt"))
    ]
    if args.models:
        available = [m for m in args.models if m in available]

    print(f"=== STAGE {args.stage} | models={available} | seeds={args.seeds} | threads={args.threads} ===")
    all_rows = []

    if args.stage == "rq1":
        for m in available:
            for r in [0.0, 0.01]:
                for s in args.seeds:
                    all_rows.extend(run_benchmark_point(m, ratio=r, seed=s, device="cpu", include_lossy=True, collect_stats=(s == 42)))
        out_path = os.path.join(RES_DIR, "rq1_locked_cpu.json")

    elif args.stage == "rq2":
        rq2_models = args.models if args.models else [
            m for m in ["fcnn-fmnist", "fcnn-kmnist", "lenet5-mnist", "lenet5-fmnist", "mobilenetv2-cifar10", "rnn-imdb", "vit-cifar10"]
            if m in available
        ]
        for m in rq2_models:
            for r in [0.0, 0.01, 0.03, 0.05]:
                for s in args.seeds:
                    all_rows.extend(run_benchmark_point(m, ratio=r, seed=s, device="cpu", include_lossy=(s == 42), collect_stats=(s == 42)))
        out_path = os.path.join(RES_DIR, "rq2_scaling_cpu.json")

    elif args.stage == "rq3":
        rq3_models = args.models if args.models else [
            m for m in ["fcnn-fmnist", "lenet5-mnist", "mobilenetv2-cifar10", "rnn-imdb", "vit-cifar10"]
            if m in available
        ]
        for m in rq3_models:
            for r in [0.0, 0.01, 0.03]:
                for s in args.seeds[:2]:
                    all_rows.extend(run_ablation_point(m, ratio=r, seed=s, device="cpu"))
        out_path = os.path.join(RES_DIR, "rq3_ablation_cpu.json")

    elif args.stage == "rq4_gpu":
        gpu_models = args.models if args.models else [
            m for m in ["lenet5-emnist", "mobilenetv2-cifar10", "resnet10-cifar10", "rnn-imdb", "vit-cifar10"]
            if m in available
        ]
        for m in gpu_models:
            for r in [0.0, 0.01]:
                for s in args.seeds[:2]:
                    all_rows.extend(run_benchmark_point(m, ratio=r, seed=s, device="cuda", include_lossy=True, collect_stats=(s == 42)))
        out_path = os.path.join(RES_DIR, "rq4_gpu.json")

    if args.out:
        out_path = os.path.join(RES_DIR, args.out)
    with open(out_path, "w") as f:
        json.dump(all_rows, f, indent=2)
    print(f"SAVED {len(all_rows)} rows to {out_path}")
