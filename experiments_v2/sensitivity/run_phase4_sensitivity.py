"""
experiments_v2/sensitivity/run_phase4_sensitivity.py
Sections 13 & 14:
  - Section 13: Wave Scheduling Sensitivity (fixed wave sizes 1..256, geometric, (2,6,20), cost-aware)
  - Section 14: Certification Parameter Sensitivity (L_threshold = 5, 10, 25, 50, 100, disabled;
                flops_gate_coeff; single-layer vs multi-layer vs progressive DAG-cut vs sound frontier)
"""
import argparse
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

ROOT = Path("/mnt/sda/ubuntu/lkx/papers/paper_dmt")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "common"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "correctness"))

import run_locked_eval as rle
from baselines import run_vanilla
from sieve import run_sieve_score, run_sieve_matrix
from exactness import verify_exactness
from runner import atomic_save_json, configure_precision, get_env_provenance, get_git_provenance, warmup_model


def run_wave_sensitivity(m_name: str, ratio: float, seed: int, device: str, out_dir: Path):
    r_tag = "FO" if ratio == 0.0 else f"r{ratio:.3g}"
    dev = torch.device(device)
    configure_precision(dev, strict_fp32=True)
    model, x_te, y_te, nc, _ = rle.load_model_and_data(m_name)
    mutants, _ = rle.get_locked_mutants(model, m_name, x_te, y_te, ratio, seed, gen_device=device)
    bs = rle.MODEL_BATCH_SIZES[m_name]
    y_np = y_te.numpy()
    warmup_model(model, x_te, dev, n=min(bs, 64))

    ref = run_vanilla(model, x_te, y_te, mutants, nc, batch_size=bs, device=device, return_kill_matrix=True)

    # Wave schedules: fixed wave sizes (1..256), geometric, default (2,6,20), wide (4,12,32)
    configs = [
        ("Fixed_1",    (1, 1, 1, 1, 1, 1, 1, 1), 0, (1, 1, 1, 1, None)),
        ("Fixed_2",    (2, 2, 2, 2, 2, 2),       0, (2, 2, 2, None)),
        ("Fixed_4",    (4, 4, 4, 4),             0, (4, 4, None)),
        ("Fixed_8",    (8, 8, 8),                0, (8, 8, None)),
        ("Fixed_16",   (16, 16),                 0, (16, 16, None)),
        ("Fixed_28",   (28,),                    0, (28, None)),
        ("Fixed_32",   (32,),                    0, (32, None)),
        ("Fixed_64",   (64,),                    0, (64, None)),
        ("Fixed_128",  (128,),                   0, (128, None)),
        ("Fixed_256",  (256,),                   0, (256, None)),
        ("Geom_1_2_4_8_16", (1, 2, 4, 8, 16),   64, (64, 256, None)),
        ("Default_2_6_20",  (2, 6, 20),         96, (256, 1024, None)),
        ("Wide_4_12_32",    (4, 12, 32),       128, (256, 1024, None)),
    ]

    print(f"\n=== Section 13 Wave Sensitivity: {m_name} | {r_tag} | {device} ===")
    rows = []
    for label, fw, mid_w, tail_sched in configs:
        res = run_sieve_score(
            model, x_te, y_te, mutants, nc, batch_size=bs, device=device,
            fast_waves=fw, tail_mid_wave=mid_w, tail_wave_schedule=tail_sched,
            collect_stats=True,
        )
        ex = verify_exactness(ref, res, y_np, nc, require_kill_matrix=False)
        assert ex["exact_ok"], f"Wave {label} failed exactness: {ex}"
        sp = ref.time_s / max(1e-9, res.time_s)
        ev_in = (res.extra or {}).get("total_wave_inputs_evaluated", 0)
        rows.append({
            "schedule": label,
            "fast_waves": list(fw),
            "tail_mid_wave": mid_w,
            "time_s": round(float(res.time_s), 5),
            "preprocess_s": round(float(res.preprocess_s), 5),
            "speedup": round(float(sp), 4),
            "wave_inputs_evaluated": int(ev_in),
            "phase_a_killed": int((res.extra or {}).get("phase_a_killed_pairs", 0)),
            "phase_b_entered": int((res.extra or {}).get("phase_b_surviving_pairs_entered", 0)),
            "exact_ok": ex["exact_ok"],
        })
        print(f"  {label:<18s} | {res.time_s:7.3f}s | {sp:6.2f}x | wave_in={ev_in:7d} | exact={ex['exact_ok']}")

    atomic_save_json(out_dir / f"wave_{m_name}_{r_tag}_{device}.json", {
        "model": m_name, "ratio": ratio, "ratio_tag": r_tag, "device": device,
        "vanilla_time_s": float(ref.time_s), "ms_dm": float(ref.ms_dm),
        "rows": rows,
        "provenance": {"git": get_git_provenance(ROOT), "env": get_env_provenance(dev)},
    })


def run_cert_sensitivity(m_name: str, ratio: float, seed: int, device: str, out_dir: Path):
    r_tag = "FO" if ratio == 0.0 else f"r{ratio:.3g}"
    dev = torch.device(device)
    configure_precision(dev, strict_fp32=True)
    model, x_te, y_te, nc, _ = rle.load_model_and_data(m_name)
    mutants, _ = rle.get_locked_mutants(model, m_name, x_te, y_te, ratio, seed, gen_device=device)
    bs = rle.MODEL_BATCH_SIZES[m_name]
    y_np = y_te.numpy()
    warmup_model(model, x_te, dev, n=min(bs, 64))

    ref = run_vanilla(model, x_te, y_te, mutants, nc, batch_size=bs, device=device, return_kill_matrix=True)

    print(f"\n=== Section 14 Certification Sensitivity: {m_name} | {r_tag} | {device} ===")
    rows = []

    # 1. Sweep L_threshold on both SIEVE-Matrix (where cert has max exposure!) and SIEVE-Score
    for mode_name, runner_fn, req_k in [("SIEVE-Matrix", run_sieve_matrix, True), ("SIEVE-Score", run_sieve_score, False)]:
        for label, kwargs in [
            ("disabled",            {"use_certified_prune": False, "use_prog_cert": False, "use_frontier_cert": False}),
            ("L5_single_prog",      {"lip_threshold": 5.0,   "use_certified_prune": True, "use_prog_cert": True}),
            ("L10_single_prog",     {"lip_threshold": 10.0,  "use_certified_prune": True, "use_prog_cert": True}),
            ("L25_single_prog",     {"lip_threshold": 25.0,  "use_certified_prune": True, "use_prog_cert": True}),
            ("L50_single_prog",     {"lip_threshold": 50.0,  "use_certified_prune": True, "use_prog_cert": True}),
            ("L100_single_prog",    {"lip_threshold": 100.0, "use_certified_prune": True, "use_prog_cert": True}),
            ("L25_single_only",     {"lip_threshold": 25.0,  "use_certified_prune": True, "use_prog_cert": False}),
            ("L25_multilayer",      {"lip_threshold": 25.0,  "use_certified_prune": True, "use_multilayer_cert": True, "use_prog_cert": True}),
            ("L25_frontier_sound",  {"lip_threshold": 25.0,  "use_certified_prune": True, "use_prog_cert": True, "use_frontier_cert": True}),
            ("L25_fgate_0.0",       {"lip_threshold": 25.0,  "flops_gate_coeff": 0.0,  "use_certified_prune": True, "use_prog_cert": True}),
            ("L25_fgate_4.0",       {"lip_threshold": 25.0,  "flops_gate_coeff": 4.0,  "use_certified_prune": True, "use_prog_cert": True}),
            ("L25_fgate_24.0",      {"lip_threshold": 25.0,  "flops_gate_coeff": 24.0, "use_certified_prune": True, "use_prog_cert": True}),
            ("L25_fgate_48.0",      {"lip_threshold": 25.0,  "flops_gate_coeff": 48.0, "use_certified_prune": True, "use_prog_cert": True}),
        ]:
            res = runner_fn(model, x_te, y_te, mutants, nc, batch_size=bs, device=device, collect_stats=True, **kwargs)
            ex = verify_exactness(ref, res, y_np, nc, require_kill_matrix=req_k)
            assert ex["exact_ok"], f"Cert {mode_name} {label} failed exactness: {ex}"
            extra = res.extra or {}
            c_s = int(extra.get("certified_skipped", 0))
            c_ml = int(extra.get("ml_certified_skipped", 0))
            c_p = int(extra.get("prog_certified_skipped", 0))
            tot_att = max(1, int(extra.get("total_attempted_inputs", extra.get("total_wave_inputs_evaluated", 1))))
            sp = ref.time_s / max(1e-9, res.time_s)
            rows.append({
                "mode": mode_name,
                "config": label,
                "time_s": round(float(res.time_s), 5),
                "preprocess_s": round(float(res.preprocess_s), 5),
                "speedup": round(float(sp), 4),
                "certified_skipped": c_s,
                "ml_certified_skipped": c_ml,
                "prog_certified_skipped": c_p,
                "total_cert_skipped": c_s + c_ml + c_p,
                "attempted_inputs": tot_att,
                "cert_rate_of_attempted_pct": round(100.0 * (c_s + c_ml + c_p) / tot_att, 3),
                "exact_ok": ex["exact_ok"],
            })
            print(f"  {mode_name:12s} {label:<20s} | {res.time_s:7.3f}s (pre={res.preprocess_s:5.3f}s) | "
                  f"{sp:5.2f}x | cert={c_s+c_ml+c_p:7d} ({rows[-1]['cert_rate_of_attempted_pct']:5.2f}%)")

    atomic_save_json(out_dir / f"cert_{m_name}_{r_tag}_{device}.json", {
        "model": m_name, "ratio": ratio, "ratio_tag": r_tag, "device": device,
        "vanilla_time_s": float(ref.time_s), "ms_dm": float(ref.ms_dm),
        "rows": rows,
        "provenance": {"git": get_git_provenance(ROOT), "env": get_env_provenance(dev)},
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device-filter", choices=["all", "cpu", "cuda"], default="all")
    args = parser.parse_args()

    out_dir = ROOT / "experiments_v2" / "sensitivity" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("fcnn-fmnist",         0.0,  42, "cpu"),
        ("lenet5-mnist",        0.0,  42, "cpu"),
        ("lenet5-mnist",        0.01, 42, "cpu"),
        ("mobilenetv2-cifar10", 0.0,  42, "cuda"),
        ("resnet10-cifar10",    0.0,  42, "cuda"),
    ]
    for m, r, s, d in specs:
        if d == "cuda" and not torch.cuda.is_available():
            d = "cpu"
        if args.device_filter != "all" and d != args.device_filter:
            continue
        run_wave_sensitivity(m, r, s, d, out_dir)
        run_cert_sensitivity(m, r, s, d, out_dir)


if __name__ == "__main__":
    main()
