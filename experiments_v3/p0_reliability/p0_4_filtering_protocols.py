"""
experiments_v3/p0_reliability/p0_4_filtering_protocols.py
P0.4: Mutant Filtering Protocol Comparison (3 Rigorous Scenarios)

Compares end-to-end timing, mutant acceptance, mutation scores, and exactness across:
  Scenario 1 (Locked Mutant Set): Pre-locked mutants evaluated independently on x_test.
  Scenario 2 (Truly Independent Unseen Validation Set): Model trained strictly on 80% of
      training split (`x_tr_fit`), holding out 20% (`x_val`) 100% UNSEEN during training!
      Mutants are quality-filtered on `x_val`, then formally evaluated on `x_test`.
  Scenario 3 (Test-Set Filtering with Direct Prediction Reuse): Mutants are quality-filtered
      directly on `x_test`, and the mutant predictions already computed during filtering are
      reused directly to compute exact MS_DM, MS_classic, D, and K at zero extra inference cost!

Models: fcnn-fmnist (CPU), lenet5-mnist (CPU), resnet10-cifar10 (GPU) x ratios (FO, 1%).
Records generation, quality filtering, cache build, formal eval, and total workflow times!
"""
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path("/mnt/sda/ubuntu/lkx/papers/paper_dmt")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "common"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "correctness"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "baselines"))

from datasets import load_dataset
from models import build_model
from mutants import MutantSpec, _apply_op_to_params, apply_patch_inplace, restore_patch_inplace
from baselines import run_vanilla, _predict_full
from lossless_baselines import run_method_by_name
from exactness import verify_exactness
from runner import atomic_save_json, configure_precision, get_env_provenance, get_git_provenance, sha256_tensors, warmup_model

OUT_DIR = ROOT / "experiments_v3" / "p0_reliability"
CKPT_OUT = OUT_DIR / "holdout_ckpts"
CKPT_OUT.mkdir(parents=True, exist_ok=True)


def train_holdout_model(model_name: str, ds_name: str, seed: int = 101, device: str = "cuda"):
    """
    Trains model strictly on 80% of training data (`x_fit`), holding out 20% (`x_val`)
    that NEVER enters training, optimizer updates, or BN running stats!
    """
    x_tr, y_tr, x_te, y_te, nc = load_dataset(ds_name)
    # Deterministic stratified-like permutation split 80/20
    g = torch.Generator().manual_seed(2026)
    perm = torch.randperm(x_tr.size(0), generator=g)
    n_fit = int(0.8 * x_tr.size(0))
    fit_idx, val_idx = perm[:n_fit], perm[n_fit:]
    x_fit, y_fit = x_tr[fit_idx], y_tr[fit_idx]
    x_val, y_val = x_tr[val_idx], y_tr[val_idx]

    ckpt_path = CKPT_OUT / f"{model_name}_holdout80_s{seed}.pt"
    model = build_model(model_name, nc)
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        return model, x_val, y_val, x_te, y_te, nc, ck["meta"]

    print(f"  [Train Holdout-80%] {model_name} (n_fit={n_fit}, n_val={len(val_idx)}, dev={device})...")
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)
    model.to(dev).train()

    if model_name == "fcnn-fmnist":
        epochs, lr, bs = 12, 1e-3, 128
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        sched = None
    elif model_name == "lenet5-mnist":
        epochs, lr, bs = 10, 1e-3, 128
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        sched = None
    else:  # resnet10-cifar10
        epochs, lr, bs = 35, 0.05, 128
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    loader = DataLoader(TensorDataset(x_fit, y_fit), batch_size=bs, shuffle=True)
    crit = nn.CrossEntropyLoss()
    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
        if sched is not None:
            sched.step()
    train_s = time.perf_counter() - t0
    model.eval()
    with torch.no_grad():
        val_acc = float((_predict_full(model, x_val, 256, device).argmax(1) == y_val).float().mean().item())
        te_acc = float((_predict_full(model, x_te, 256, device).argmax(1) == y_te).float().mean().item())
    model.cpu()
    meta = {
        "n_fit": n_fit, "n_val": int(len(val_idx)), "n_test": int(x_te.size(0)),
        "val_acc": round(val_acc, 4), "test_acc": round(te_acc, 4), "train_s": round(train_s, 2),
        "val_sha256": sha256_tensors(x_val, y_val), "test_sha256": sha256_tensors(x_te, y_te),
    }
    torch.save({"state_dict": model.state_dict(), "meta": meta}, ckpt_path)
    print(f"    done in {train_s:.1f}s | unseen val_acc={val_acc:.4f} | test_acc={te_acc:.4f}")
    return model, x_val, y_val, x_te, y_te, nc, meta


@torch.no_grad()
def generate_and_filter_with_timing(
    model, x_filt: torch.Tensor, y_filt: torch.Tensor,
    ratio: float, num_mutants: int, seed: int, device: str,
    threshold: float = 0.1, save_filter_preds: bool = False, batch_size: int = 256,
):
    """
    Faithful quality-filtering mutant generator matching src/mutants.py semantics,
    instrumented to separate:
      - original filter-set forward time
      - candidate patch sampling time
      - quality-filter inference time
      - optional direct prediction reuse (Scenario 3!)
    """
    model.eval().to(device)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t_total0 = time.perf_counter()

    # Original accuracy on filter set
    t0 = time.perf_counter()
    orig_logits = _predict_full(model, x_filt, batch_size, device)
    orig_preds = orig_logits.argmax(dim=1)
    orig_acc = float((orig_preds == y_filt).float().mean().item())
    acc_lb = orig_acc * (1.0 - threshold)
    acc_ub = orig_acc * (1.0 + threshold)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t_orig_filt = time.perf_counter() - t0

    py_rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    fo = (ratio == 0.0)
    sel_rate = max(ratio, 0.01)

    pool = []
    for node_idx, _, units in model.mutable_nodes:
        for u in range(units):
            pool.append((node_idx, u))
    total_units = len(pool)
    k_units = 1 if fo else max(1, int(sel_rate * total_units))
    ops = ["gf", "ws", "nai", "neb"]

    mutants = []
    reused_preds = []
    op_stats = {op: 0 for op in ops}
    attempts = 0
    candidate_evals = 0
    accepted = 0
    t_sample_s = 0.0
    t_infer_s = 0.0
    uid = 0

    while len(mutants) < num_mutants and attempts < 2000:
        attempts += 1
        targets = py_rng.sample(pool, k_units)
        by_layer: Dict[int, List[int]] = {}
        for ni, u in targets:
            by_layer.setdefault(ni, []).append(u)

        for op in ops:
            if len(mutants) >= num_mutants:
                break
            candidate_evals += 1
            ts0 = time.perf_counter()
            patches = {}
            for ni, us in by_layer.items():
                mod, kind = model.get_mutable_module(ni)
                _, new_p = _apply_op_to_params(mod, kind, us, op, np_rng, std_dev=0.5)
                patches[ni] = new_p
            t_sample_s += time.perf_counter() - ts0

            ti0 = time.perf_counter()
            bk = apply_patch_inplace(model, patches, device=device)
            preds_m = _predict_full(model, x_filt, batch_size, device).argmax(dim=1)
            restore_patch_inplace(model, bk)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            t_infer_s += time.perf_counter() - ti0

            acc_m = float((preds_m == y_filt).float().mean().item())
            if acc_lb <= acc_m <= acc_ub:
                mutants.append(MutantSpec(uid=uid, op=op, targets=targets, patches=patches))
                op_stats[op] += 1
                if save_filter_preds:
                    reused_preds.append(preds_m.numpy())
                uid += 1
                accepted += 1

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t_total = time.perf_counter() - t_total0
    return {
        "mutants": mutants,
        "reused_preds": reused_preds,
        "orig_preds": orig_preds.numpy(),
        "orig_acc": round(orig_acc, 4),
        "attempts": candidate_evals,
        "accepted": accepted,
        "op_stats": op_stats,
        "acceptance_rate_pct": round(100.0 * accepted / max(1, candidate_evals), 2),
        "k_units": k_units,
        "t_orig_filt_s": round(t_orig_filt, 4),
        "t_sample_s": round(t_sample_s, 4),
        "t_filter_infer_s": round(t_infer_s, 4),
        "t_gen_filter_total_s": round(t_total, 4),
    }


def eval_formal_suite(model, x_te, y_te, nc, mutants, bs, dev_str):
    y_np = y_te.numpy()
    ref = run_vanilla(model, x_te, y_te, mutants, nc, batch_size=bs, device=dev_str, return_kill_matrix=True)
    out = {}
    for mname in ["Vanilla", "Mure-Opt", "Vanilla+Margin-ES", "Mure-Opt+Margin-ES", "SIEVE-Lite", "SIEVE-Score"]:
        r = ref if mname == "Vanilla" else run_method_by_name(mname, model, x_te, y_te, mutants, nc, batch_size=bs, device=dev_str, seed=42)
        req_k = mname in ("Vanilla", "Mure-Opt")
        ex = verify_exactness(ref, r, y_np, nc, require_kill_matrix=req_k)
        out[mname] = {
            "formal_eval_s": round(float(r.time_s), 5),
            "cache_preproc_s": round(float(r.preprocess_s), 5),
            "formal_speedup": round(float(ref.time_s / max(1e-9, r.time_s)), 4),
            "ms_dm": round(float(r.ms_dm), 5),
            "ms_classic": round(float(r.ms_classic), 5),
            "exact_ok": ex["exact_ok"],
            "D_diff": ex["class_matrix_diff"],
        }
    return ref, out


def run_all_scenarios():
    configs = [
        ("fcnn-fmnist", "fmnist", "cpu", 40, 512, [0.0, 0.01]),
        ("lenet5-mnist", "mnist", "cpu", 40, 512, [0.0, 0.01]),
        ("resnet10-cifar10", "cifar10", "cuda", 30, 256, [0.0, 0.01]),
    ]
    results = {}
    for m_name, ds_name, eval_dev, n_mut, bs, ratios in configs:
        train_dev = "cuda" if torch.cuda.is_available() else "cpu"
        model, x_val, y_val, x_te, y_te, nc, meta = train_holdout_model(m_name, ds_name, seed=101, device=train_dev)
        configure_precision(torch.device(eval_dev), strict_fp32=True)
        warmup_model(model, x_te, torch.device(eval_dev), n=min(bs, 64))

        for ratio in ratios:
            r_tag = "FO" if ratio == 0.0 else f"r{int(round(ratio * 100))}"
            key = f"{m_name}_{r_tag}_{eval_dev}"
            print(f"\n=== [P0.4 Filtering Protocols] {key} (n_mut={n_mut}) ===")

            # Scenario 2: Filter on truly UNSEEN validation set x_val, then evaluate on x_test
            s2_gen = generate_and_filter_with_timing(model, x_val, y_val, ratio, n_mut, seed=42, device=eval_dev, save_filter_preds=False, batch_size=bs)
            s2_ref, s2_eval = eval_formal_suite(model, x_te, y_te, nc, s2_gen["mutants"], bs, eval_dev)
            s2_e2e = {}
            van_e2e_s2 = s2_gen["t_gen_filter_total_s"] + s2_eval["Vanilla"]["formal_eval_s"]
            for mn, mv in s2_eval.items():
                tot = s2_gen["t_gen_filter_total_s"] + mv["formal_eval_s"]
                s2_e2e[mn] = {
                    **mv,
                    "gen_filter_s": s2_gen["t_gen_filter_total_s"],
                    "end_to_end_s": round(tot, 5),
                    "end_to_end_speedup": round(van_e2e_s2 / max(1e-9, tot), 4),
                }

            # Scenario 1: Locked mutant set (same mutants from S2, amortized/pre-generated) -> formal eval only!
            s1_summary = {mn: {k: v for k, v in mv.items()} for mn, mv in s2_eval.items()}

            # Scenario 3: Filter on x_test directly & REUSE predictions computed during filtering!
            s3_gen = generate_and_filter_with_timing(model, x_te, y_te, ratio, n_mut, seed=42, device=eval_dev, save_filter_preds=True, batch_size=bs)
            t_reuse0 = time.perf_counter()
            y_np = y_te.numpy()
            orig_ok = (s3_gen["orig_preds"] == y_np)
            M3 = len(s3_gen["mutants"])
            K3 = np.zeros((M3, len(y_np)), dtype=np.bool_)
            D3 = np.zeros((M3, nc), dtype=np.bool_)
            for mi, mp in enumerate(s3_gen["reused_preds"]):
                killed = orig_ok & (mp != y_np)
                K3[mi] = killed
                kcls = np.unique(y_np[killed])
                if len(kcls) > 0:
                    D3[mi, kcls] = True
            ms_dm_reuse = float(D3.sum() / (M3 * nc))
            ms_cl_reuse = float(K3.any(axis=1).mean())
            t_reuse_s = time.perf_counter() - t_reuse0

            # Verify Scenario 3 reused K3/D3 matches Vanilla on S3 mutants 100% identically!
            s3_ref, s3_eval = eval_formal_suite(model, x_te, y_te, nc, s3_gen["mutants"], bs, eval_dev)
            reuse_K_diff = int(np.sum(K3 != s3_ref.kill_matrix))
            reuse_D_diff = int(np.sum(D3 != s3_ref.class_kill_matrix))
            assert reuse_K_diff == 0 and reuse_D_diff == 0, f"S3 reuse mismatch! K={reuse_K_diff}, D={reuse_D_diff}"

            print(f"  [S1 Locked Eval-Only]   Van={s1_summary['Vanilla']['formal_eval_s']:.3f}s | Mure-Opt={s1_summary['Mure-Opt']['formal_eval_s']:.3f}s ({s1_summary['Mure-Opt']['formal_speedup']:.2f}x) | SIEVE-Lite={s1_summary['SIEVE-Lite']['formal_eval_s']:.3f}s ({s1_summary['SIEVE-Lite']['formal_speedup']:.2f}x)")
            print(f"  [S2 Unseen-Val Filter]  gen+filt={s2_gen['t_gen_filter_total_s']:.3f}s (acc={s2_gen['acceptance_rate_pct']}%, {s2_gen['accepted']}/{s2_gen['attempts']}) | E2E Van={van_e2e_s2:.3f}s | E2E SIEVE-Lite={s2_e2e['SIEVE-Lite']['end_to_end_s']:.3f}s ({s2_e2e['SIEVE-Lite']['end_to_end_speedup']:.2f}x)")
            print(f"  [S3 Test-Filter+Reuse]  gen+filt={s3_gen['t_gen_filter_total_s']:.3f}s (acc={s3_gen['acceptance_rate_pct']}%) | reuse_post={t_reuse_s:.5f}s | exact K_diff={reuse_K_diff} D_diff={reuse_D_diff} | S3_MS={ms_dm_reuse:.4f} vs S2_MS={s2_eval['Vanilla']['ms_dm']:.4f}")

            results[key] = {
                "model": m_name, "dataset": ds_name, "ratio": ratio, "ratio_tag": r_tag, "eval_device": eval_dev,
                "holdout_model_meta": meta,
                "scenario_1_locked_eval": s1_summary,
                "scenario_2_unseen_val_filter": {
                    "filter_stats": {k: v for k, v in s2_gen.items() if k not in ("mutants", "reused_preds", "orig_preds")},
                    "methods_e2e": s2_e2e,
                },
                "scenario_3_test_filter_reuse": {
                    "filter_stats": {k: v for k, v in s3_gen.items() if k not in ("mutants", "reused_preds", "orig_preds")},
                    "reuse_postproc_s": round(t_reuse_s, 6),
                    "end_to_end_reuse_s": round(s3_gen["t_gen_filter_total_s"] + t_reuse_s, 5),
                    "ms_dm": round(ms_dm_reuse, 5),
                    "ms_classic": round(ms_cl_reuse, 5),
                    "reuse_exact_vs_vanilla": {"K_diff": reuse_K_diff, "D_diff": reuse_D_diff},
                    "separate_eval_without_reuse": s3_eval,
                },
            }

    atomic_save_json(
        OUT_DIR / "p0_4_filtering_protocols.json",
        {
            "results": results,
            "provenance": {"git": get_git_provenance(ROOT), "env": get_env_provenance(torch.device("cuda" if torch.cuda.is_available() else "cpu"))},
        },
    )
    print(f"\n[SAVED] {OUT_DIR / 'p0_4_filtering_protocols.json'}")


if __name__ == "__main__":
    run_all_scenarios()
