"""
experiments_v2/ablations/run_phase4_ablations.py
Section 12: Complete Incremental Ablation (12.1) + Leave-One-Out (LOO) Ablation (12.2)
with full runtime, preprocessing, evaluated inputs, certification/zero-delta stats,
peak RSS/CUDA memory, and strict exactness verification against Vanilla.
"""
import argparse
import sys
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
import torch

ROOT = Path("/mnt/sda/ubuntu/lkx/papers/paper_dmt")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "common"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "correctness"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "baselines"))

import run_locked_eval as rle
from baselines import run_vanilla
from lossless_baselines import run_vanilla_dead
from sieve import run_sieve_matrix, run_sieve_score
from exactness import verify_exactness
from runner import atomic_save_json, configure_precision, get_env_provenance, get_git_provenance, timed_call, warmup_model


def run_ablation_for_config(m_name: str, ratio: float, seed: int, device: str, out_dir: Path):
    r_tag = "FO" if ratio == 0.0 else f"r{ratio:.3g}"
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    dev = torch.device(device)
    configure_precision(dev, strict_fp32=True)

    print(f"\n=== Section 12 Ablations: {m_name} | {r_tag} | s{seed} | {device} ===")
    model, x_te, y_te, nc, _ = rle.load_model_and_data(m_name)
    mutants, _ = rle.get_locked_mutants(model, m_name, x_te, y_te, ratio, seed, gen_device=device)
    bs = rle.MODEL_BATCH_SIZES[m_name]
    y_np = y_te.numpy()
    warmup_model(model, x_te, dev, n=min(bs, 64))

    ref, ref_hw = timed_call(
        lambda: run_vanilla(model, x_te, y_te, mutants, nc, batch_size=bs, device=device, return_kill_matrix=True),
        dev,
    )

    def _run_var(name: str, fn: Callable, req_k: bool):
        res, hw = timed_call(fn, dev)
        ex = verify_exactness(ref, res, y_np, nc, require_kill_matrix=req_k)
        assert ex["exact_ok"], f"Ablation exactness failure in {name}: {ex}"
        sp = ref.time_s / max(1e-9, res.time_s)
        extra = res.extra or {}
        print(
            f"  {name:<30s} | {res.time_s:7.3f}s (pre={res.preprocess_s:6.3f}s) | {sp:6.2f}x | "
            f"wave_in={extra.get('total_wave_inputs_evaluated', extra.get('eval_inputs', '-'))} | "
            f"cert={extra.get('certified_skipped', 0)}+{extra.get('prog_certified_skipped', 0)} | "
            f"zd={extra.get('zero_delta_skipped', 0)} | exact={ex['exact_ok']}"
        )
        return {
            "variant": name,
            "time_s": round(float(res.time_s), 5),
            "preprocess_s": round(float(res.preprocess_s), 5),
            "speedup_vs_vanilla": round(float(sp), 4),
            "peak_rss_mb": round(float(hw["peak_rss_mb"]), 2),
            "cuda_peak_alloc_mb": hw.get("cuda_peak_alloc_mb"),
            "exactness": ex,
            "extra": {k: v for k, v in extra.items() if isinstance(v, (int, float, bool, str))},
        }

    # --- 12.1 Incremental Ablation ---
    print("  --- 12.1 Incremental Ablation ---")
    inc_variants: List[Tuple[str, Callable, bool]] = [
        ("0_Vanilla", lambda: ref, True),
        ("1_+DeadPruning", lambda: run_vanilla_dead(model, x_te, y_te, mutants, nc, batch_size=bs, device=device), False),
        ("2_+PrefixMemo", lambda: run_sieve_matrix(
            model, x_te, y_te, mutants, nc, batch_size=bs, device=device,
            use_dead_prune=True, use_prefix_memo=True, use_sparse_delta=False,
            use_zero_delta_prune=False, use_certified_prune=False, use_prog_cert=False, collect_stats=True,
        ), True),
        ("3_+SparseDelta", lambda: run_sieve_matrix(
            model, x_te, y_te, mutants, nc, batch_size=bs, device=device,
            use_dead_prune=True, use_prefix_memo=True, use_sparse_delta=True,
            use_zero_delta_prune=True, use_certified_prune=False, use_prog_cert=False, collect_stats=True,
        ), True),
        ("4_+CertifiedPruning", lambda: run_sieve_matrix(
            model, x_te, y_te, mutants, nc, batch_size=bs, device=device,
            use_dead_prune=True, use_prefix_memo=True, use_sparse_delta=True,
            use_zero_delta_prune=True, use_certified_prune=True, use_prog_cert=True, collect_stats=True,
        ), True),
        ("5_+ClassES_RandomFixed", lambda: run_sieve_score(
            model, x_te, y_te, mutants, nc, batch_size=bs, device=device,
            use_dead_prune=True, use_prefix_memo=True, use_sparse_delta=True,
            use_zero_delta_prune=True, use_certified_prune=True, use_prog_cert=True,
            use_wave_early_stop=True, random_order_waves=True, fast_waves=(28,), tail_mid_wave=0, collect_stats=True,
        ), False),
        ("6_+MarginOrdering", lambda: run_sieve_score(
            model, x_te, y_te, mutants, nc, batch_size=bs, device=device,
            use_dead_prune=True, use_prefix_memo=True, use_sparse_delta=True,
            use_zero_delta_prune=True, use_certified_prune=True, use_prog_cert=True,
            use_wave_early_stop=True, random_order_waves=False, fast_waves=(28,), tail_mid_wave=0, collect_stats=True,
        ), False),
        ("7_+AdaptiveWaves_Full", lambda: run_sieve_score(
            model, x_te, y_te, mutants, nc, batch_size=bs, device=device, collect_stats=True,
        ), False),
    ]
    inc_results = [_run_var(n, fn, rk) for n, fn, rk in inc_variants]

    # --- 12.2 Leave-One-Out (LOO) Ablation from Full SIEVE-Score ---
    print("  --- 12.2 Leave-One-Out (LOO) Ablation ---")
    loo_variants: List[Tuple[str, Callable, bool]] = [
        ("Full_SIEVE_Score", lambda: run_sieve_score(
            model, x_te, y_te, mutants, nc, batch_size=bs, device=device, collect_stats=True,
        ), False),
        ("LOO_-DeadPruning", lambda: run_sieve_score(
            model, x_te, y_te, mutants, nc, batch_size=bs, device=device, use_dead_prune=False, collect_stats=True,
        ), False),
        ("LOO_-MarginOrdering", lambda: run_sieve_score(
            model, x_te, y_te, mutants, nc, batch_size=bs, device=device, random_order_waves=True, collect_stats=True,
        ), False),
        ("LOO_-ClassRetirement", lambda: run_sieve_score(
            model, x_te, y_te, mutants, nc, batch_size=bs, device=device, use_wave_early_stop=False, collect_stats=True,
        ), False),
        ("LOO_-AdaptiveWaves", lambda: run_sieve_score(
            model, x_te, y_te, mutants, nc, batch_size=bs, device=device, fast_waves=(28,), tail_mid_wave=0, collect_stats=True,
        ), False),
        ("LOO_-PrefixMemo", lambda: run_sieve_score(
            model, x_te, y_te, mutants, nc, batch_size=bs, device=device, use_prefix_memo=False, collect_stats=True,
        ), False),
        ("LOO_-SparseDelta", lambda: run_sieve_score(
            model, x_te, y_te, mutants, nc, batch_size=bs, device=device, use_sparse_delta=False, collect_stats=True,
        ), False),
        ("LOO_-ZeroDeltaPrune", lambda: run_sieve_score(
            model, x_te, y_te, mutants, nc, batch_size=bs, device=device, use_zero_delta_prune=False, collect_stats=True,
        ), False),
        ("LOO_-AllCertification", lambda: run_sieve_score(
            model, x_te, y_te, mutants, nc, batch_size=bs, device=device, use_certified_prune=False, use_prog_cert=False, collect_stats=True,
        ), False),
        ("LOO_-ProgCertification", lambda: run_sieve_score(
            model, x_te, y_te, mutants, nc, batch_size=bs, device=device, use_prog_cert=False, collect_stats=True,
        ), False),
        ("LOO_-Streaming_ForceRAM", lambda: run_sieve_score(
            model, x_te, y_te, mutants, nc, batch_size=bs, device=device, use_streaming=False, collect_stats=True,
        ), False),
        ("PLUS_+SoundFrontierCert", lambda: run_sieve_score(
            model, x_te, y_te, mutants, nc, batch_size=bs, device=device, use_frontier_cert=True, collect_stats=True,
        ), False),
    ]
    loo_results = [_run_var(n, fn, rk) for n, fn, rk in loo_variants]

    # Compute LOO delta vs Full_SIEVE_Score (positive delta_pct = removing component made it SLOWER => component helps!)
    full_t = loo_results[0]["time_s"]
    for item in loo_results:
        item["delta_time_s_vs_full"] = round(item["time_s"] - full_t, 5)
        item["delta_pct_vs_full"] = round(100.0 * (item["time_s"] - full_t) / max(1e-9, full_t), 2)

    payload = {
        "model": m_name,
        "ratio": ratio,
        "ratio_tag": r_tag,
        "seed": seed,
        "device": device,
        "ms_dm": float(ref.ms_dm),
        "vanilla_time_s": float(ref.time_s),
        "incremental": inc_results,
        "leave_one_out": loo_results,
        "provenance": {"git": get_git_provenance(ROOT), "env": get_env_provenance(dev)},
    }
    atomic_save_json(out_dir / f"ablation_{m_name}_{r_tag}_s{seed}_{device}.json", payload)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device-filter", choices=["all", "cpu", "cuda"], default="all")
    args = parser.parse_args()

    specs = [
        ("fcnn-fmnist",         0.0,  42, "cpu"),
        ("fcnn-fmnist",         0.03, 42, "cpu"),
        ("lenet5-mnist",        0.0,  42, "cpu"),
        ("lenet5-mnist",        0.01, 42, "cpu"),
        ("lenet5-mnist",        0.03, 42, "cpu"),
        ("mobilenetv2-cifar10", 0.0,  42, "cuda"),
        ("mobilenetv2-cifar10", 0.01, 42, "cuda"),
        ("resnet10-cifar10",    0.0,  42, "cuda"),
        ("resnet10-cifar10",    0.01, 42, "cuda"),
    ]
    out_dir = ROOT / "experiments_v2" / "ablations" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    for m, r, s, d in specs:
        if d == "cuda" and not torch.cuda.is_available():
            d = "cpu"
        if args.device_filter != "all" and d != args.device_filter:
            continue
        run_ablation_for_config(m, r, s, d, out_dir)


if __name__ == "__main__":
    main()
