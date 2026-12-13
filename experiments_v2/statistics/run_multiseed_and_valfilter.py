"""
experiments_v2/statistics/run_multiseed_and_valfilter.py
Sections 21 & 22:
  - Part A (Section 21 Multi-Layer Randomness Control):
      Trains 2 additional independent model checkpoints (seeds 43, 44) alongside existing seed 42
      for fcnn-fmnist & lenet5-mnist -> 3 training seeds x 3 mutant seeds x 3 runtime repetitions
      with randomized method ordering per repetition!
  - Part B (Section 22 Held-Out Validation-Set Mutant Quality Filtering):
      Splits a 20% held-out validation set from the training split for mutant quality filtering
      (so the evaluated test suite NEVER participates in mutant selection!) and compares against
      the original Mure/DeepMutation++ test-set filtering protocol!
"""
import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path("/mnt/sda/ubuntu/lkx/papers/paper_dmt")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "common"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "correctness"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "baselines"))

import run_locked_eval as rle
from datasets import load_dataset
from models import build_model
from mutants import generate_mutants, eval_accuracy
from baselines import run_vanilla
from lossless_baselines import run_method_by_name
from exactness import verify_exactness
from runner import atomic_save_json, configure_precision, get_env_provenance, get_git_provenance, warmup_model

METHODS = [
    "Vanilla",
    "Mure-Opt",
    "Vanilla+Margin-ES",
    "Mure-Opt+Margin-ES",
    "SIEVE-Lite",
    "SIEVE-NoCert",
    "SIEVE-Score",
    "SIEVE-Matrix",
]


def ensure_checkpoint(model_name: str, ckpt_seed: int, out_ckpt_dir: Path, device: str = "cpu"):
    """Uses locked s42 checkpoint from checkpoints/, or trains s43/s44 into experiments_v2/statistics/ckpts/."""
    if ckpt_seed == 42:
        model, x_te, y_te, nc, ckpt = rle.load_model_and_data(model_name, ckpt_seed=42)
        x_tr, y_tr, _, _, _ = load_dataset(ckpt["dataset"])
        return model, x_tr, y_tr, x_te, y_te, nc

    out_ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_ckpt_dir / f"{model_name}_s{ckpt_seed}.pt"
    _, _, _, _, orig_ckpt = rle.load_model_and_data(model_name, ckpt_seed=42)
    ds_name = orig_ckpt["dataset"]
    x_tr, y_tr, x_te, y_te, nc = load_dataset(ds_name)

    if ckpt_path.exists():
        d = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = build_model(model_name, nc)
        model.load_state_dict(d["state_dict"])
        model.eval()
        return model, x_tr, y_tr, x_te, y_te, nc

    print(f"  [TRAIN] Training {model_name} checkpoint seed={ckpt_seed} on {device}...")
    torch.manual_seed(ckpt_seed)
    np.random.seed(ckpt_seed)
    random.seed(ckpt_seed)
    model = build_model(model_name, nc).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    epochs = 6 if "fcnn" in model_name else 5
    bs = 128
    n_tr = x_tr.size(0)
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n_tr)
        for s in range(0, n_tr, bs):
            idx = perm[s:s+bs]
            xb, yb = x_tr[idx].to(device), y_tr[idx].to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
    model.eval()
    acc = eval_accuracy(model, x_te, y_te, batch_size=512, device=device)
    print(f"  [TRAINED] {model_name} s{ckpt_seed}: test_acc={acc:.4f}")
    model.cpu()
    torch.save({"state_dict": model.state_dict(), "dataset": ds_name, "test_acc": acc, "seed": ckpt_seed}, ckpt_path)
    return model, x_tr, y_tr, x_te, y_te, nc


def run_multiseed_study(out_dir: Path):
    ckpt_dir = out_dir / "ckpts"
    all_records = []
    dev = torch.device("cpu")
    configure_precision(dev, strict_fp32=True)

    specs = [
        ("fcnn-fmnist", 0.0, 60),
        ("fcnn-fmnist", 0.03, 60),
        ("lenet5-mnist", 0.0, 60),
        ("lenet5-mnist", 0.01, 60),
    ]
    for m_name, ratio, n_mut in specs:
        r_tag = "FO" if ratio == 0.0 else f"r{int(round(ratio*100))}"
        print(f"\n=== Section 21 Multi-Seed Study: {m_name} {r_tag} (3 train seeds x 3 mut seeds x 3 reps) ===")
        for tr_seed in (42, 43, 44):
            model, x_tr, y_tr, x_te, y_te, nc = ensure_checkpoint(m_name, tr_seed, ckpt_dir, device="cpu")
            bs = rle.MODEL_BATCH_SIZES[m_name]
            y_np = y_te.numpy()
            warmup_model(model, x_te, dev, n=min(bs, 64))

            for mut_seed in (42, 43, 44):
                mutants, mstats = generate_mutants(
                    model, x_te, y_te, selection_rate=max(ratio, 0.01),
                    num_mutants=n_mut, threshold=0.1, seed=mut_seed,
                    device="cpu", first_order=(ratio == 0.0), max_attempts=2500,
                )
                ref = None
                for rep in range(3):
                    order = list(METHODS)
                    rng = random.Random(tr_seed * 1000 + mut_seed * 10 + rep)
                    rng.shuffle(order)
                    if rep == 0:
                        order.remove("Vanilla")
                        order.insert(0, "Vanilla")

                    rep_times = {}
                    for mname in order:
                        res = run_method_by_name(mname, model, x_te, y_te, mutants, nc, batch_size=bs, device="cpu", seed=mut_seed)
                        if mname == "Vanilla" and ref is None:
                            ref = res
                        req_k = mname in ("Vanilla", "Mure-Opt", "SIEVE-Matrix")
                        ex = verify_exactness(ref, res, y_np, nc, require_kill_matrix=req_k)
                        assert ex["exact_ok"], f"Multi-seed exactness fail {mname}"
                        rep_times[mname] = float(res.time_s)
                        all_records.append({
                            "model": m_name, "ratio": r_tag, "train_seed": tr_seed,
                            "mut_seed": mut_seed, "rep": rep, "exec_order": order.index(mname),
                            "method": mname, "time_s": round(float(res.time_s), 5),
                            "preprocess_s": round(float(res.preprocess_s), 5),
                            "ms_dm": round(float(res.ms_dm), 6),
                            "exact_ok": ex["exact_ok"],
                        })
                print(
                    f"  tr={tr_seed} mut={mut_seed} (MS={ref.ms_dm:.3f}) | "
                    f"Van={rep_times['Vanilla']:.3f}s | MureOpt+ES={rep_times['Vanilla']/rep_times['Mure-Opt+Margin-ES']:.2f}x | "
                    f"SIEVE-Lite={rep_times['Vanilla']/rep_times['SIEVE-Lite']:.2f}x | "
                    f"SIEVE-Score={rep_times['Vanilla']/rep_times['SIEVE-Score']:.2f}x"
                )
        atomic_save_json(out_dir / "multiseed_3x3x3.json", {
            "records": all_records,
            "provenance": {"git": get_git_provenance(ROOT), "env": get_env_provenance(dev)},
        })


def run_valfilter_comparison(out_dir: Path):
    print("\n=== Section 22 Held-Out Validation-Set vs Test-Set Quality Filtering Comparison ===")
    dev = torch.device("cpu")
    configure_precision(dev, strict_fp32=True)
    rows = []
    for m_name, ratio in [("fcnn-fmnist", 0.0), ("fcnn-fmnist", 0.03), ("lenet5-mnist", 0.0), ("lenet5-mnist", 0.01)]:
        r_tag = "FO" if ratio == 0.0 else f"r{int(round(ratio*100))}"
        model, x_tr, y_tr, x_te, y_te, nc = ensure_checkpoint(m_name, 42, out_dir / "ckpts", device="cpu")
        bs = rle.MODEL_BATCH_SIZES[m_name]
        y_np = y_te.numpy()

        # Construct deterministic 20% held-out validation slice from training set
        n_val = min(10000, x_tr.size(0) // 5)
        x_val, y_val = x_tr[-n_val:], y_tr[-n_val:]

        for proto_name, x_flt, y_flt in [("TestSet_Filter_MureOrig", x_te, y_te), ("HeldOut_ValSet_Filter", x_val, y_val)]:
            mutants, mstats = generate_mutants(
                model, x_flt, y_flt, selection_rate=max(ratio, 0.01),
                num_mutants=60, threshold=0.1, seed=42, device="cpu",
                first_order=(ratio == 0.0), max_attempts=2500,
            )
            ref = run_vanilla(model, x_te, y_te, mutants, nc, batch_size=bs, device="cpu", return_kill_matrix=True)
            res_map = {}
            for mname in ["Vanilla", "Mure-Opt", "Mure-Opt+Margin-ES", "SIEVE-Lite", "SIEVE-Score", "SIEVE-Matrix"]:
                res = ref if mname == "Vanilla" else run_method_by_name(mname, model, x_te, y_te, mutants, nc, batch_size=bs, device="cpu", seed=42)
                req_k = mname in ("Vanilla", "Mure-Opt", "SIEVE-Matrix")
                ex = verify_exactness(ref, res, y_np, nc, require_kill_matrix=req_k)
                assert ex["exact_ok"]
                res_map[mname] = {
                    "time_s": round(float(res.time_s), 5),
                    "speedup": round(float(ref.time_s / max(1e-9, res.time_s)), 3),
                }
            row = {
                "model": m_name, "ratio": r_tag, "protocol": proto_name,
                "num_mutants": len(mutants), "op_counts": mstats,
                "mean_mmi": round(float(np.mean([m.mmi for m in mutants])), 3),
                "ms_dm": round(float(ref.ms_dm), 5),
                "ms_classic": round(float(ref.ms_classic), 5),
                "methods": res_map,
            }
            rows.append(row)
            print(
                f"  {m_name:<14s} {r_tag:3s} | {proto_name:<24s} | MS={row['ms_dm']:.4f} mmi={row['mean_mmi']} | "
                f"MureOpt={res_map['Mure-Opt']['speedup']:5.2f}x | MureOpt+ES={res_map['Mure-Opt+Margin-ES']['speedup']:5.2f}x | "
                f"SIEVE-Lite={res_map['SIEVE-Lite']['speedup']:5.2f}x | SIEVE-Score={res_map['SIEVE-Score']['speedup']:5.2f}x"
            )
    atomic_save_json(out_dir / "valfilter_comparison.json", {
        "rows": rows,
        "provenance": {"git": get_git_provenance(ROOT), "env": get_env_provenance(dev)},
    })


def main():
    out_dir = ROOT / "experiments_v2" / "statistics" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    run_valfilter_comparison(out_dir)
    run_multiseed_study(out_dir)


if __name__ == "__main__":
    main()
