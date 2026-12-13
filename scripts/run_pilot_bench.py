"""
Pilot End-to-End Benchmark:
Compares Vanilla, Mure (ISSTA 2026), Mure-Opt, DM# (ASE 2025), BSS, SIEVE-Matrix, and SIEVE-Score
on CPU (deterministic, matching Mure ISSTA 2026) AND checks exact 0.0000% error + bit-exact kill matrix!
"""
import argparse
import json
import os
import sys
import numpy as np
import torch

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_dmt/src")
from datasets import load_dataset
from models import build_model
from mutants import generate_mutants
from baselines import run_vanilla, run_mure, run_dm_sharp, run_bss, run_rms
from sieve import run_sieve_score, run_sieve_matrix

CKPT_DIR = "/mnt/sda/ubuntu/lkx/papers/paper_dmt/checkpoints"
OUT_DIR = "/mnt/sda/ubuntu/lkx/papers/paper_dmt/results"


def eval_one(model_name: str, ratio: float = 0.01, first_order: bool = False,
             num_mutants: int = 80, seed: int = 42, device: str = "cpu",
             gen_device: str = "cuda", batch_size: int = 512):
    ckpt = torch.load(os.path.join(CKPT_DIR, f"{model_name}_s42.pt"), map_location="cpu", weights_only=False)
    _, _, x_te, y_te, num_classes = load_dataset(ckpt["dataset"])
    model = build_model(model_name, num_classes)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    mutants, mstats = generate_mutants(
        model, x_te, y_te,
        selection_rate=max(ratio, 0.01),
        num_mutants=num_mutants,
        threshold=0.1,
        seed=seed,
        device=gen_device,
        first_order=first_order,
        max_attempts=2000,
    )
    model.to(device)
    tag = "FO" if first_order else f"{int(ratio*100)}%"
    print(f"\n=== BENCHMARK {model_name} [{tag}, M={len(mutants)}, dev={device}, bs={batch_size}] ===")

    # Warmup
    with torch.no_grad():
        _ = model(x_te[:min(64, len(x_te))].to(device))

    r_van = run_vanilla(model, x_te, y_te, mutants, num_classes, batch_size=batch_size, device=device, return_kill_matrix=True)
    r_mure = run_mure(model, x_te, y_te, mutants, num_classes, batch_size=batch_size, device=device, single_pass_cache=False, return_kill_matrix=True)
    r_mopt = run_mure(model, x_te, y_te, mutants, num_classes, batch_size=batch_size, device=device, single_pass_cache=True, return_kill_matrix=True)
    r_dms = run_dm_sharp(model, x_te, y_te, mutants, num_classes, samples_per_class=10, batch_size=batch_size, device=device)
    r_bss = run_bss(model, x_te, y_te, mutants, num_classes, bss_threshold=10.0, batch_size=batch_size, device=device)
    r_smat = run_sieve_matrix(model, x_te, y_te, mutants, num_classes, batch_size=batch_size, device=device)
    r_sscr = run_sieve_score(model, x_te, y_te, mutants, num_classes, batch_size=batch_size, device=device)

    results = [r_van, r_mure, r_mopt, r_dms, r_bss, r_smat, r_sscr]
    rows = []
    t_v = r_van.time_s
    ms_v = r_van.ms_dm
    km_v = r_van.kill_matrix

    header = f"{'Method':<14} | {'Time(s)':>8} | {'Gain(%)':>8} | {'Speedup':>8} | {'MS_DM':>7} | {'MS_Loss%':>8} | {'PerMutDiff':>10} | {'MatDiff':>8}"
    print(header)
    print("-" * len(header))
    for r in results:
        gain = (t_v - r.time_s) / t_v * 100.0
        sp = t_v / max(r.time_s, 1e-9)
        loss = abs(ms_v - r.ms_dm) / max(ms_v, 1e-12) * 100.0
        pm_diff = int(np.abs(r.per_mutant_killed_classes - r_van.per_mutant_killed_classes).sum()) if r.per_mutant_killed_classes is not None else -1
        mat_diff = int((r.kill_matrix != km_v).sum()) if r.kill_matrix is not None else -1
        print(f"{r.method:<14} | {r.time_s:8.3f} | {gain:7.2f}% | {sp:7.2f}x | {r.ms_dm:7.4f} | {loss:7.3f}% | {pm_diff:10d} | {mat_diff:8d}")
        rows.append({
            "method": r.method,
            "time_s": r.time_s,
            "preprocess_s": r.preprocess_s,
            "gain_pct": gain,
            "speedup": sp,
            "ms_dm": r.ms_dm,
            "ms_classic": r.ms_classic,
            "ms_loss_pct": loss,
            "per_mut_kc_diff": pm_diff,
            "kill_matrix_diff": mat_diff,
            "extra": r.extra,
        })
    print(f"  SIEVE-Matrix stats: {r_smat.extra}")
    print(f"  SIEVE-Score  stats: {r_sscr.extra}")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["fcnn-fmnist", "lenet5-mnist"])
    p.add_argument("--ratios", nargs="+", type=float, default=[0.0, 0.01, 0.03, 0.05])
    p.add_argument("--num_mutants", type=int, default=80)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch_size", type=int, default=512)
    args = p.parse_args()

    torch.set_num_threads(8)  # deterministic fixed CPU threads for clean reproducible timing
    all_out = {}
    for m in args.models:
        all_out[m] = {}
        for r in args.ratios:
            fo = (r == 0.0)
            tag = "FO" if fo else f"{int(r*100)}%"
            all_out[m][tag] = eval_one(m, ratio=r, first_order=fo, num_mutants=args.num_mutants, device=args.device, batch_size=args.batch_size)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, f"pilot_bench_{args.device}.json"), "w") as f:
        json.dump(all_out, f, indent=2)
