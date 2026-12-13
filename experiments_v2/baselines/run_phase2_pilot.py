"""
experiments_v2/baselines/run_phase2_pilot.py
Phase 2 Pilot Experiment (Sections 7, 8, 25, 26):
Evaluates ALL 15 lossless/score baselines + 4 lossy baselines across the 6 representative models
with randomized execution order, warm-up, SHA256 provenance, atomic per-config JSON saving,
and full D [M, C] & K [M, N] exactness verification against Vanilla.
"""
import argparse
import os
import random
import sys
import traceback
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

import run_locked_eval as rle
from runner import (
    atomic_save_json,
    configure_precision,
    get_env_provenance,
    get_git_provenance,
    load_json_if_exists,
    sha256_file,
    sha256_tensors,
    timed_call,
    warmup_model,
)
from exactness import verify_exactness
from lossless_baselines import run_method_by_name

ALL_LOSSLESS_MATRIX = ["Vanilla", "Mure", "Mure-Opt", "SIEVE-Matrix"]
ALL_LOSSLESS_SCORE = [
    "Vanilla-Score",
    "Vanilla+Dead",
    "Vanilla+Random-ES",
    "Vanilla+Margin-ES",
    "BSS-Exact",
    "Mure+Random-ES",
    "Mure+Margin-ES",
    "Mure-Opt+Margin-ES",
    "SIEVE-Lite",
    "SIEVE-NoCert",
    "SIEVE-Score",
]
ALL_LOSSY = ["DM#", "DM#-Graph", "BSS", "RMS"]

DEFAULT_PILOT_SPECS = [
    # (model_name, ratio, seed, device)
    ("fcnn-fmnist",         0.0,  42, "cpu"),
    ("fcnn-fmnist",         0.03, 42, "cpu"),
    ("lenet5-mnist",        0.0,  42, "cpu"),
    ("lenet5-mnist",        0.01, 42, "cpu"),
    ("lenet5-mnist",        0.03, 42, "cpu"),
    ("rnn-imdb",            0.0,  42, "cpu"),
    ("rnn-imdb",            0.03, 42, "cpu"),
    ("mobilenetv2-cifar10", 0.0,  42, "cuda"),
    ("mobilenetv2-cifar10", 0.01, 42, "cuda"),
    ("resnet10-cifar10",    0.0,  42, "cuda"),
    ("resnet10-cifar10",    0.01, 42, "cuda"),
    ("vit-cifar10",         0.0,  42, "cuda"),
    ("vit-cifar10",         0.01, 42, "cuda"),
]


def run_single_config(
    m_name: str,
    ratio: float,
    seed: int,
    device_str: str,
    out_dir: Path,
    reps: int = 1,
    force: bool = False,
):
    r_tag = "FO" if ratio == 0.0 else f"r{ratio:.3g}"
    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "cpu"
    out_path = out_dir / f"{m_name}_{r_tag}_s{seed}_{device_str}.json"
    if not force:
        existing = load_json_if_exists(out_path)
        if existing and existing.get("status") == "completed":
            print(f"[SKIP] {out_path.name} already completed.")
            return existing

    dev = torch.device(device_str)
    configure_precision(dev, strict_fp32=True)

    print(f"\n=== Phase 2 Pilot: {m_name} | {r_tag} | seed={seed} | dev={device_str} | reps={reps} ===")
    model, x_te, y_te, nc, ckpt = rle.load_model_and_data(m_name)
    mutants, mut_meta = rle.get_locked_mutants(model, m_name, x_te, y_te, ratio, seed, gen_device=device_str)
    bs = rle.MODEL_BATCH_SIZES[m_name]
    y_np = y_te.numpy()

    ckpt_path = Path(rle.CKPT_DIR) / f"{m_name}_s42.pt"
    tag_m = "FO" if ratio == 0.0 else f"r{int(round(ratio * 100))}"
    n_mut_cfg = rle.MODEL_MUT_COUNTS.get(m_name, 60)
    mut_path = Path(rle.MUT_CACHE) / f"{m_name}_{tag_m}_n{n_mut_cfg}_s{seed}.pkl"
    orig_acc = float(ckpt.get("test_acc", ckpt.get("acc", -1.0))) if isinstance(ckpt, dict) else -1.0

    warmup_model(model, x_te, dev, n=min(bs, 64))

    # First run Vanilla reference once for exactness verification (and keep its timing if rep==0)
    methods_all = ALL_LOSSLESS_MATRIX + ALL_LOSSLESS_SCORE + ALL_LOSSY
    results_by_method: Dict[str, List[Dict]] = {m: [] for m in methods_all}
    ref_van = None

    for rep in range(reps):
        order = list(methods_all)
        rng = random.Random(seed * 100 + rep)
        rng.shuffle(order)
        # Ensure Vanilla runs first in rep 0 so we can verify exactness immediately, while still shuffling all others
        if rep == 0:
            order.remove("Vanilla")
            order.insert(0, "Vanilla")

        for mname in order:
            try:
                res, hw = timed_call(
                    lambda: run_method_by_name(
                        mname, model, x_te, y_te, mutants, nc,
                        batch_size=bs, device=device_str, seed=seed,
                    ),
                    dev,
                )
                if mname == "Vanilla" and ref_van is None:
                    ref_van = res

                is_lossless_mat = mname in ALL_LOSSLESS_MATRIX
                is_lossless_score = mname in ALL_LOSSLESS_SCORE
                ex = verify_exactness(
                    ref_van, res, y_np, nc,
                    require_kill_matrix=is_lossless_mat,
                )

                rec = {
                    "rep": rep,
                    "exec_order_idx": order.index(mname),
                    "method": mname,
                    "category": (
                        "lossless_matrix" if is_lossless_mat
                        else ("lossless_score" if is_lossless_score else "lossy")
                    ),
                    "ms_dm": float(res.ms_dm),
                    "ms_classic": float(res.ms_classic),
                    "time_s": float(res.time_s),
                    "preprocess_s": float(res.preprocess_s),
                    "wall_time_s": float(hw["wall_time_s"]),
                    "peak_rss_mb": float(hw["peak_rss_mb"]),
                    "cuda_peak_alloc_mb": hw.get("cuda_peak_alloc_mb"),
                    "cuda_peak_reserved_mb": hw.get("cuda_peak_reserved_mb"),
                    "exactness": ex,
                    "extra": res.extra or {},
                }
                results_by_method[mname].append(rec)

                if is_lossless_mat or is_lossless_score:
                    assert ex["exact_ok"], f"EXACTNESS FAILURE in {mname} on {m_name} {r_tag}: {ex}"

                sp = ref_van.time_s / max(1e-9, res.time_s)
                ex_tag = (
                    f"K={ex['kill_matrix_diff']},D={ex['class_matrix_diff']}"
                    if is_lossless_mat
                    else f"D={ex['class_matrix_diff']},MS_err={ex['ms_dm_diff']:.4f}"
                )
                print(
                    f"  [rep {rep}] {mname:<20s} | {res.time_s:7.3f}s (pre={res.preprocess_s:6.3f}s) | "
                    f"speedup={sp:6.2f}x | MS_DM={res.ms_dm:.4f} | {ex_tag}"
                )
            except Exception as e:
                print(f"  [ERROR] {mname}: {e}")
                traceback.print_exc()
                results_by_method[mname].append({"rep": rep, "method": mname, "error": str(e)})

    # Build summary table per method
    van_mean_t = float(np.mean([r["time_s"] for r in results_by_method["Vanilla"] if "time_s" in r]))
    summary = {}
    for mname, runs in results_by_method.items():
        valid = [r for r in runs if "time_s" in r]
        if not valid:
            summary[mname] = {"error": runs[0].get("error", "failed")}
            continue
        ts = [r["time_s"] for r in valid]
        summary[mname] = {
            "mean_time_s": float(np.mean(ts)),
            "median_time_s": float(np.median(ts)),
            "std_time_s": float(np.std(ts)),
            "mean_preproc_s": float(np.mean([r["preprocess_s"] for r in valid])),
            "speedup_vs_vanilla": float(van_mean_t / max(1e-9, float(np.mean(ts)))),
            "ms_dm": float(valid[0]["ms_dm"]),
            "ms_classic": float(valid[0]["ms_classic"]),
            "exact_ok_all_reps": all(r["exactness"]["exact_ok"] for r in valid),
            "class_matrix_diff": valid[0]["exactness"]["class_matrix_diff"],
            "kill_matrix_diff": valid[0]["exactness"]["kill_matrix_diff"],
            "ms_dm_diff": valid[0]["exactness"]["ms_dm_diff"],
            "eval_inputs": valid[0]["extra"].get("eval_inputs"),
        }

    payload = {
        "status": "completed",
        "config": {
            "model": m_name,
            "ratio": ratio,
            "ratio_tag": r_tag,
            "seed": seed,
            "device": device_str,
            "batch_size": bs,
            "num_mutants": len(mutants),
            "num_inputs": int(x_te.size(0)),
            "num_classes": int(nc),
            "orig_acc": float(orig_acc),
            "reps": reps,
        },
        "provenance": {
            "git": get_git_provenance(ROOT),
            "env": get_env_provenance(dev),
            "checkpoint_sha256": sha256_file(ckpt_path),
            "mutants_sha256": sha256_file(mut_path),
            "dataset_sha256": sha256_tensors(x_te, y_te),
            "mutant_meta": mut_meta,
        },
        "summary": summary,
        "runs": results_by_method,
    }
    atomic_save_json(out_path, payload)
    print(f"[SAVED] {out_path}")
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device-filter", choices=["all", "cpu", "cuda"], default="all")
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    out_dir = ROOT / "experiments_v2" / "baselines" / "pilot"
    out_dir.mkdir(parents=True, exist_ok=True)

    for m_name, ratio, seed, dev in DEFAULT_PILOT_SPECS:
        if args.device_filter != "all" and dev != args.device_filter:
            continue
        if args.models and m_name not in args.models:
            continue
        run_single_config(m_name, ratio, seed, dev, out_dir, reps=args.reps, force=args.force)


if __name__ == "__main__":
    main()
