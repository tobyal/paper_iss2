"""
experiments_v2/reverify/run_reverify_v1.py
Section 20:
  Part A: Comprehensive Audit of ALL historical v1 JSON files under `results/`
          (detecting duplicates, missing configs, derived/inferred metrics, stdout-reconstructed points,
           inconsistent mutant counts, missing exactness fields).
  Part B: Clean re-execution of ALL 8 RQ1 stdout-reconstructed points (mobilenetv2 FO/1% x 3 seeds,
          resnet10 FO s43/s44) and ALL 36 RQ2 stdout-reconstructed points (fcnn-fmnist, rnn-imdb, vit-cifar10
          x 4 ratios x 3 seeds) with atomic JSON saving, full D & K verify_exactness, and strict provenance!
"""
import argparse
import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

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
from lossless_baselines import run_method_by_name
from exactness import verify_exactness
from runner import atomic_save_json, configure_precision, get_env_provenance, get_git_provenance, load_json_if_exists, warmup_model


def audit_historical_jsons():
    res_dir = ROOT / "results"
    files = sorted(glob.glob(str(res_dir / "*.json")))
    audit = {"files_scanned": len(files), "file_reports": {}}

    for fpath in files:
        fname = Path(fpath).name
        try:
            data = json.load(open(fpath))
        except Exception as e:
            audit["file_reports"][fname] = {"parse_error": str(e)}
            continue

        if not isinstance(data, list):
            audit["file_reports"][fname] = {"type": type(data).__name__, "keys": list(data.keys())[:20] if isinstance(data, dict) else None}
            continue

        keys_seen = Counter()
        methods = Counter()
        models = Counter()
        ratios = Counter()
        missing_exact = 0
        negative_pm_diff = 0
        nonzero_mat_diff = []
        nonzero_pm_diff = []
        has_class_matrix_diff = 0

        for row in data:
            if not isinstance(row, dict):
                continue
            k = (row.get("model"), row.get("ratio"), row.get("seed"), row.get("device"), row.get("method"))
            keys_seen[k] += 1
            methods[row.get("method")] += 1
            models[row.get("model")] += 1
            ratios[row.get("ratio")] += 1
            if "class_matrix_diff" in row:
                has_class_matrix_diff += 1
            if row.get("per_mut_kc_diff") is None:
                missing_exact += 1
            elif row.get("per_mut_kc_diff") == -1:
                negative_pm_diff += 1
            elif isinstance(row.get("per_mut_kc_diff"), (int, float)) and row["per_mut_kc_diff"] > 0:
                if row.get("method") in ("Mure", "Mure-Opt", "SIEVE-Score", "SIEVE-Matrix", "Vanilla"):
                    nonzero_pm_diff.append({"key": list(k), "val": row["per_mut_kc_diff"]})
            if isinstance(row.get("kill_matrix_diff"), (int, float)) and row["kill_matrix_diff"] > 0:
                nonzero_mat_diff.append({"key": list(k), "val": row["kill_matrix_diff"]})

        dups = [list(k) for k, c in keys_seen.items() if c > 1]
        audit["file_reports"][fname] = {
            "num_rows": len(data),
            "duplicate_keys_count": len(dups),
            "duplicate_keys_sample": dups[:5],
            "models": dict(models),
            "ratios": dict(ratios),
            "methods": dict(methods),
            "has_class_matrix_diff_field": has_class_matrix_diff,
            "missing_per_mut_kc_diff": missing_exact,
            "sentinel_neg1_per_mut_kc_diff": negative_pm_diff,
            "nonzero_lossless_pm_diff": nonzero_pm_diff,
            "nonzero_kill_matrix_diff": nonzero_mat_diff,
        }

    # Also check merge_results.py provenance flags
    audit["known_reconstructed_points_in_v1"] = {
        "rq1_stdout_reconstructed_count": 8,
        "rq1_points": [
            ["mobilenetv2-cifar10", "FO", 42], ["mobilenetv2-cifar10", "FO", 43], ["mobilenetv2-cifar10", "FO", 44],
            ["mobilenetv2-cifar10", "1%", 42], ["mobilenetv2-cifar10", "1%", 43], ["mobilenetv2-cifar10", "1%", 44],
            ["resnet10-cifar10", "FO", 43], ["resnet10-cifar10", "FO", 44],
        ],
        "rq2_stdout_reconstructed_count": 36,
        "rq2_models": ["fcnn-fmnist", "rnn-imdb", "vit-cifar10"],
        "rq2_ratios": ["FO", "1%", "3%", "5%"],
        "rq2_seeds": [42, 43, 44],
        "v1_merge_defects": [
            "per_mut_kc_diff was inferred as 0 from stdout L=0.00% rather than verified from exact D matrix",
            "Vanilla MS_DM was used to backfill unlogged SIEVE-Score MS_DM when L=0.00%",
            "Full class_kill_matrix [M, C] identity was never checked in v1 (only per-mutant killed class count)",
        ],
    }

    out_path = ROOT / "experiments_v2" / "reverify" / "historical_json_audit.json"
    atomic_save_json(out_path, audit)
    print(f"[SAVED] Historical JSON audit: {out_path} ({audit['files_scanned']} files scanned)")
    return audit


def reverify_point(m_name: str, ratio: float, seed: int, device: str, out_dir: Path, force: bool = False):
    r_tag = "FO" if ratio == 0.0 else f"r{int(round(ratio*100))}"
    out_path = out_dir / f"reverify_{m_name}_{r_tag}_s{seed}_{device}.json"
    if not force:
        ex_prev = load_json_if_exists(out_path)
        if ex_prev and ex_prev.get("status") == "completed":
            print(f"[SKIP] {out_path.name}")
            return

    dev = torch.device(device)
    configure_precision(dev, strict_fp32=True)
    model, x_te, y_te, nc, _ = rle.load_model_and_data(m_name)
    mutants, _ = rle.get_locked_mutants(model, m_name, x_te, y_te, ratio, seed, gen_device=device)
    bs = rle.MODEL_BATCH_SIZES[m_name]
    y_np = y_te.numpy()
    warmup_model(model, x_te, dev, n=min(bs, 64))

    ref = run_vanilla(model, x_te, y_te, mutants, nc, batch_size=bs, device=device, return_kill_matrix=True)
    methods = ["Vanilla", "Mure-Opt", "Mure-Opt+Margin-ES", "SIEVE-Lite", "SIEVE-Score", "SIEVE-Matrix"]
    rows = {}
    for mname in methods:
        res = ref if mname == "Vanilla" else run_method_by_name(mname, model, x_te, y_te, mutants, nc, batch_size=bs, device=device, seed=seed)
        req_k = mname in ("Vanilla", "Mure-Opt", "SIEVE-Matrix")
        ex = verify_exactness(ref, res, y_np, nc, require_kill_matrix=req_k)
        assert ex["exact_ok"], f"Reverify FAILED {mname} on {m_name} {r_tag} s{seed}: {ex}"
        rows[mname] = {
            "time_s": round(float(res.time_s), 5),
            "preprocess_s": round(float(res.preprocess_s), 5),
            "speedup": round(float(ref.time_s / max(1e-9, res.time_s)), 4),
            "ms_dm": float(res.ms_dm),
            "ms_classic": float(res.ms_classic),
            "exactness": ex,
        }

    print(
        f"  [REVERIFIED] {m_name:<20s} {r_tag:3s} s{seed} ({device}) | MS={ref.ms_dm:.4f} | "
        f"MureOpt={rows['Mure-Opt']['speedup']:5.2f}x | MureOpt+ES={rows['Mure-Opt+Margin-ES']['speedup']:5.2f}x | "
        f"SIEVE-Lite={rows['SIEVE-Lite']['speedup']:5.2f}x | SIEVE-Score={rows['SIEVE-Score']['speedup']:5.2f}x | "
        f"SIEVE-Mat={rows['SIEVE-Matrix']['speedup']:5.2f}x | ALL EXACT=True"
    )
    atomic_save_json(out_path, {
        "status": "completed",
        "source_provenance": "fresh_reexecution_replacing_v1_stdout_reconstruction",
        "model": m_name, "ratio": ratio, "ratio_tag": r_tag, "seed": seed, "device": device,
        "num_mutants": len(mutants), "num_classes": nc,
        "methods": rows,
        "provenance": {"git": get_git_provenance(ROOT), "env": get_env_provenance(dev)},
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--device-filter", choices=["all", "cpu", "cuda"], default="all")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    out_dir = ROOT / "experiments_v2" / "reverify" / "points"
    out_dir.mkdir(parents=True, exist_ok=True)
    audit_historical_jsons()
    if args.audit_only:
        return

    # All 8 RQ1 + 36 RQ2 stdout-reconstructed points (44 points total!)
    points = []
    # 8 RQ1 points (run on GPU for heavy CNNs under strict FP32)
    for r in (0.0, 0.01):
        for s in (42, 43, 44):
            points.append(("mobilenetv2-cifar10", r, s, "cuda"))
    for s in (43, 44):
        points.append(("resnet10-cifar10", 0.0, s, "cuda"))

    # 36 RQ2 points
    for r in (0.0, 0.01, 0.03, 0.05):
        for s in (42, 43, 44):
            points.append(("fcnn-fmnist", r, s, "cpu"))
            points.append(("rnn-imdb", r, s, "cuda"))
            points.append(("vit-cifar10", r, s, "cuda"))

    for m, r, s, d in points:
        if d == "cuda" and not torch.cuda.is_available():
            d = "cpu"
        if args.device_filter != "all" and d != args.device_filter:
            continue
        reverify_point(m, r, s, d, out_dir, force=args.force)


if __name__ == "__main__":
    main()
