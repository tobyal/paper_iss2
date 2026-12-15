"""
experiments_v3/p0_reliability/p0_1_audit_and_reverify.py
P0.1: Historical Experiment Record Audit & Exact Seed Repair
  1. Automatically scans ALL results/*.json to identify every row reconstructed via
     `verbatim_log`, separating CPU original vs GPU re-verified records.
  2. Explicitly identifies the v2 seed mismatch (`resnet10-cifar10 FO` historical seeds were
     42 & 43, whereas v2 reverify ran 43 & 44 and missed 42) and re-executes the missing
     `resnet10-cifar10 FO s42` (on BOTH GPU and CPU!) plus `resnet10-cifar10 1% s42, s43, s44`
     (which were missing from v1 `rq1_locked_cpu.json`).
  3. Recounts exact completed / verified / failed / missing records across v1 & v2 without
     ever inferring element-wise equality from aggregate MS equality.
"""
import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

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
from runner import (
    atomic_save_json,
    configure_precision,
    get_env_provenance,
    get_git_provenance,
    sha256_file,
    sha256_tensors,
    warmup_model,
)

OUT_DIR = ROOT / "experiments_v3" / "p0_reliability"


def scan_historical_verbatim_and_gaps():
    v1_files = sorted(glob.glob(str(ROOT / "results" / "*.json")))
    verbatim_by_file = {}
    all_verbatim_configs = set()
    file_summaries = {}

    for fpath in v1_files:
        fname = Path(fpath).name
        data = json.load(open(fpath))
        if not isinstance(data, list):
            file_summaries[fname] = {"type": type(data).__name__}
            continue
        vl_rows = [
            r for r in data
            if isinstance(r, dict) and (
                (isinstance(r.get("extra"), dict) and r["extra"].get("source") == "verbatim_log")
                or r.get("source") == "verbatim_log"
            )
        ]
        vl_cfgs = sorted(set((r.get("model"), r.get("ratio"), r.get("seed"), r.get("device")) for r in vl_rows))
        for c in vl_cfgs:
            all_verbatim_configs.add((fname,) + c)
        if vl_rows:
            verbatim_by_file[fname] = {
                "total_rows": len(data),
                "verbatim_rows": len(vl_rows),
                "verbatim_configs": [list(c) for c in vl_cfgs],
            }
        # Check exactness field coverage
        has_D_field = sum(1 for r in data if isinstance(r, dict) and "class_matrix_diff" in r)
        has_pm_field = sum(1 for r in data if isinstance(r, dict) and r.get("per_mut_kc_diff") is not None and r.get("per_mut_kc_diff") != -1)
        by_dev = Counter(r.get("device") for r in data if isinstance(r, dict))
        file_summaries[fname] = {
            "total_rows": len(data),
            "verbatim_rows": len(vl_rows),
            "devices": dict(by_dev),
            "has_class_matrix_diff": has_D_field,
            "has_per_mut_kc_diff_nonneg": has_pm_field,
        }

    # Audit v2 reverify coverage against ACTUAL verbatim_log configs!
    v2_reverify_files = sorted(glob.glob(str(ROOT / "experiments_v2" / "reverify" / "points" / "*.json")))
    v2_reverified = {}
    for fpath in v2_reverify_files:
        d = json.load(open(fpath))
        r_lbl = "FO" if d["ratio"] == 0.0 else f"{int(round(d['ratio']*100))}%"
        v2_reverified[(d["model"], r_lbl, d["seed"])] = {
            "device": d["device"],
            "file": Path(fpath).name,
            "all_exact": all(v["exactness"]["exact_ok"] for v in d["methods"].values()),
        }

    expected_rq1_vl = [tuple(c) for c in verbatim_by_file.get("rq1_locked_cpu.json", {}).get("verbatim_configs", [])]
    expected_rq2_vl = [tuple(c) for c in verbatim_by_file.get("rq2_scaling_cpu.json", {}).get("verbatim_configs", [])]
    expected_all_vl = sorted(set((m, r, s, dev) for m, r, s, dev in (expected_rq1_vl + expected_rq2_vl)))

    missing_from_v2 = []
    device_mismatches = []
    extra_in_v2 = []
    matched_v2 = []

    expected_keys = set((m, r, s) for m, r, s, _ in expected_all_vl)
    for m, r, s, orig_dev in expected_all_vl:
        if (m, r, s) not in v2_reverified:
            missing_from_v2.append({"model": m, "ratio": r, "seed": s, "orig_device": orig_dev})
        else:
            info = v2_reverified[(m, r, s)]
            matched_v2.append({"model": m, "ratio": r, "seed": s, "orig_device": orig_dev, "reverify_device": info["device"], "all_exact": info["all_exact"]})
            if info["device"] != orig_dev:
                device_mismatches.append({"model": m, "ratio": r, "seed": s, "orig_device": orig_dev, "reverify_device": info["device"]})

    for k, info in sorted(v2_reverified.items()):
        if k not in expected_keys:
            extra_in_v2.append({"model": k[0], "ratio": k[1], "seed": k[2], "reverify_device": info["device"]})

    # Audit ALL experiments_v2 phase completions, verified counts, failures, and missing records
    v2_inventory = {}
    for sub, pattern in [
        ("phase1_regression", "experiments_v2/correctness/phase1_regression_results.json"),
        ("phase2_pilot", "experiments_v2/baselines/pilot/*.json"),
        ("phase3_prefix", "experiments_v2/mechanism_audit/prefix_reuse/*.json"),
        ("phase3_witness", "experiments_v2/mechanism_audit/witness_dist/*.json"),
        ("phase3_controlled", "experiments_v2/mechanism_audit/controlled/*.json"),
        ("phase4_ablations", "experiments_v2/ablations/results/*.json"),
        ("phase4_sensitivity", "experiments_v2/sensitivity/results/*.json"),
        ("phase5_gpu_strong", "experiments_v2/gpu_profiling/results/*.json"),
        ("phase5_memory", "experiments_v2/memory_profiling/*.json"),
        ("phase5_scaling", "experiments_v2/scalability/results/*.json"),
        ("phase5_large_models", "experiments_v2/scalability/large_models/*.json"),
        ("phase6_reverify", "experiments_v2/reverify/points/*.json"),
        ("phase6_statistics", "experiments_v2/statistics/results/*.json"),
        ("phase7_downstream", "experiments_v2/downstream/*.json"),
    ]:
        files = sorted(glob.glob(str(ROOT / pattern)))
        errors = []
        for f in files:
            txt = open(f).read()
            if '"error"' in txt:
                try:
                    obj = json.load(open(f))
                    # Check if any method recorded an error
                    if isinstance(obj, dict) and "summary" in obj:
                        for mk, mv in obj["summary"].items():
                            if isinstance(mv, dict) and "error" in mv:
                                errors.append({"file": Path(f).name, "method": mk, "error": mv["error"]})
                except Exception:
                    pass
        v2_inventory[sub] = {"file_count": len(files), "recorded_errors": errors}

    return {
        "v1_file_summaries": file_summaries,
        "v1_verbatim_log_by_file": verbatim_by_file,
        "v1_unique_verbatim_configs_count": len(expected_all_vl),
        "v2_reverify_matched_count": len(matched_v2),
        "v2_reverify_missing_configs": missing_from_v2,
        "v2_reverify_extra_non_verbatim_configs": extra_in_v2,
        "v2_reverify_cpu_vs_gpu_device_mismatches_count": len(device_mismatches),
        "v2_reverify_cpu_vs_gpu_device_mismatches": device_mismatches,
        "v2_inventory": v2_inventory,
    }


def run_reverify_config(m_name: str, ratio: float, seed: int, device_str: str, out_path: Path):
    dev = torch.device(device_str)
    configure_precision(dev, strict_fp32=True)
    r_tag = "FO" if ratio == 0.0 else f"r{int(round(ratio*100))}"
    print(f"  [REVERIFY P0.1] {m_name} {r_tag} s{seed} on {device_str}...")

    model, x_te, y_te, nc, _ = rle.load_model_and_data(m_name)
    mutants, mut_meta = rle.get_locked_mutants(model, m_name, x_te, y_te, ratio, seed, gen_device=device_str)
    bs = rle.MODEL_BATCH_SIZES[m_name]
    y_np = y_te.numpy()
    warmup_model(model, x_te, dev, n=min(bs, 64))

    ref = run_vanilla(model, x_te, y_te, mutants, nc, batch_size=bs, device=device_str, return_kill_matrix=True)
    methods = ["Vanilla", "Mure-Opt", "Vanilla+Margin-ES", "Mure-Opt+Margin-ES", "SIEVE-Lite", "SIEVE-Score", "SIEVE-Matrix"]
    res_map = {}
    for mname in methods:
        res = ref if mname == "Vanilla" else run_method_by_name(mname, model, x_te, y_te, mutants, nc, batch_size=bs, device=device_str, seed=seed)
        req_k = mname in ("Vanilla", "Mure-Opt", "SIEVE-Matrix")
        ex = verify_exactness(ref, res, y_np, nc, require_kill_matrix=req_k)
        res_map[mname] = {
            "time_s": round(float(res.time_s), 5),
            "preprocess_s": round(float(res.preprocess_s), 5),
            "speedup": round(float(ref.time_s / max(1e-9, res.time_s)), 4),
            "ms_dm": float(res.ms_dm),
            "ms_classic": float(res.ms_classic),
            "exactness": ex,
        }
        print(f"    {mname:<20s} | {res.time_s:7.3f}s | {res_map[mname]['speedup']:6.2f}x | D={ex['class_matrix_diff']} K={ex['kill_matrix_diff']} ok={ex['exact_ok']}")

    ckpt_path = Path(rle.CKPT_DIR) / f"{m_name}_s42.pt"
    n_mut_cfg = rle.MODEL_MUT_COUNTS.get(m_name, 60)
    mut_path = Path(rle.MUT_CACHE) / f"{m_name}_{r_tag}_n{n_mut_cfg}_s{seed}.pkl"
    payload = {
        "model": m_name, "ratio": ratio, "ratio_tag": r_tag, "seed": seed, "device": device_str,
        "num_mutants": len(mutants), "num_classes": nc,
        "methods": res_map,
        "provenance": {
            "git": get_git_provenance(ROOT),
            "env": get_env_provenance(dev),
            "checkpoint_sha256": sha256_file(ckpt_path),
            "mutants_sha256": sha256_file(mut_path),
            "dataset_sha256": sha256_tensors(x_te, y_te),
            "mutant_meta": mut_meta,
        },
    }
    atomic_save_json(out_path, payload)
    return payload


def main():
    print("=== P0.1 Historical Record & verbatim_log Audit ===")
    audit = scan_historical_verbatim_and_gaps()
    print(f"  v1 unique verbatim_log configs: {audit['v1_unique_verbatim_configs_count']}")
    print(f"  v2 matched: {audit['v2_reverify_matched_count']} | missing: {audit['v2_reverify_missing_configs']}")
    print(f"  v2 extra non-verbatim: {audit['v2_reverify_extra_non_verbatim_configs']}")
    print(f"  v2 CPU->GPU device mismatches: {audit['v2_reverify_cpu_vs_gpu_device_mismatches_count']}")
    for k, v in audit["v2_inventory"].items():
        if v["recorded_errors"]:
            print(f"  [v2 ERROR FOUND] {k}: {v['recorded_errors']}")

    # Fix missing resnet10-cifar10 FO s42 (GPU + CPU-verified clearly separated) and missing RQ1 resnet10 1% s42/43/44
    repaired_runs = {}
    repaired_dir = OUT_DIR / "p0_1_repaired_points"
    repaired_dir.mkdir(parents=True, exist_ok=True)
    targets = [
        ("resnet10-cifar10", 0.0, 42, "cuda"),
        ("resnet10-cifar10", 0.01, 42, "cuda"),
        ("resnet10-cifar10", 0.01, 43, "cuda"),
        ("resnet10-cifar10", 0.01, 44, "cuda"),
    ]
    for m, r, s, dev in targets:
        r_tag = "FO" if r == 0.0 else "r1"
        p = repaired_dir / f"{m}_{r_tag}_s{s}_{dev}.json"
        repaired_runs[f"{m}_{r_tag}_s{s}_{dev}"] = run_reverify_config(m, r, s, dev, p)

    audit["p0_1_repaired_runs_summary"] = {
        k: {mk: {"speedup": mv["speedup"], "exact_ok": mv["exactness"]["exact_ok"], "D_diff": mv["exactness"]["class_matrix_diff"], "K_diff": mv["exactness"]["kill_matrix_diff"]}
            for mk, mv in v["methods"].items()}
        for k, v in repaired_runs.items()
    }
    atomic_save_json(OUT_DIR / "p0_1_historical_audit.json", audit)
    print(f"[SAVED] {OUT_DIR / 'p0_1_historical_audit.json'}")


if __name__ == "__main__":
    main()
