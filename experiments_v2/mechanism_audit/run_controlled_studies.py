"""
experiments_v2/mechanism_audit/run_controlled_studies.py
Section 11: Controlled Variable Experiments A-F to rigorously disentangle:
  - Prefix reuse collapse vs Mutation score saturation vs Witness rank vs Operator effects
  - Hard-to-kill & 100%-surviving mutants (Acceptance Question #5)
  - Test-suite quality regimes (pre-defined, no post-hoc selection)
"""
import argparse
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

ROOT = Path("/mnt/sda/ubuntu/lkx/papers/paper_dmt")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "common"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "correctness"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "baselines"))

import run_locked_eval as rle
from mutants import MutantSpec, _apply_op_to_params, apply_patch_inplace, restore_patch_inplace, eval_accuracy
from baselines import run_vanilla
from lossless_baselines import run_method_by_name
from exactness import verify_exactness
from runner import atomic_save_json, configure_precision, get_env_provenance, get_git_provenance

CORE_METHODS = [
    "Vanilla",
    "Mure-Opt",
    "Vanilla+Margin-ES",
    "Mure-Opt+Margin-ES",
    "SIEVE-Lite",
    "SIEVE-NoCert",
    "SIEVE-Score",
    "SIEVE-Matrix",
]


def _gen_layer_restricted_mutants(
    model, x_te, y_te, allowed_nodes: List[int], sample_size: int,
    n_mut: int, ops: List[str], std_dev: float, seed: int, device: str,
    quality_filter: bool = True, threshold: float = 0.1,
    require_multi_layer: bool = False,
) -> Tuple[List[MutantSpec], float]:
    model.eval().to(device)
    orig_acc = eval_accuracy(model, x_te, y_te, batch_size=512, device=device)
    acc_lb, acc_ub = orig_acc * (1.0 - threshold), orig_acc * (1.0 + threshold)

    pools_by_node = {}
    pool = []
    for ni, _, units in model.mutable_nodes:
        if ni in allowed_nodes:
            pools_by_node[ni] = [(ni, u) for u in range(units)]
            pool.extend(pools_by_node[ni])

    py_rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    muts: List[MutantSpec] = []
    attempts = 0
    accepted = 0
    uid = 0

    while len(muts) < n_mut and attempts < 2000:
        attempts += 1
        if require_multi_layer and len(allowed_nodes) >= 2:
            # Ensure at least one unit from first allowed node and one from last allowed node
            t1 = py_rng.choice(pools_by_node[allowed_nodes[0]])
            t2 = py_rng.choice(pools_by_node[allowed_nodes[-1]])
            rem = [p for p in pool if p != t1 and p != t2]
            extra_k = max(0, min(sample_size - 2, len(rem)))
            targets = [t1, t2] + (py_rng.sample(rem, extra_k) if extra_k > 0 else [])
        else:
            targets = py_rng.sample(pool, min(sample_size, len(pool)))

        by_layer: Dict[int, List[int]] = {}
        for ni, u in targets:
            by_layer.setdefault(ni, []).append(u)

        for op in ops:
            if len(muts) >= n_mut:
                break
            patches = {}
            for ni, us in by_layer.items():
                mod, kind = model.get_mutable_module(ni)
                _, new_p = _apply_op_to_params(mod, kind, us, op, np_rng, std_dev=std_dev)
                patches[ni] = new_p
            if quality_filter:
                bk = apply_patch_inplace(model, patches, device=device)
                m_acc = eval_accuracy(model, x_te, y_te, batch_size=512, device=device)
                restore_patch_inplace(model, bk)
                if not (acc_lb <= m_acc <= acc_ub):
                    continue
            accepted += 1
            muts.append(MutantSpec(uid=uid, op=op, targets=targets, patches=patches))
            uid += 1
    return muts, orig_acc


def _eval_suite(model, x_te, y_te, muts, nc, bs, device, methods=CORE_METHODS, seed=42):
    if not muts:
        return {"empty": True}
    y_np = y_te.numpy()
    ref = run_vanilla(model, x_te, y_te, muts, nc, batch_size=bs, device=device, return_kill_matrix=True)

    # Also compute exact first-witness median rank under margin ordering
    with torch.no_grad():
        logits = []
        model.eval().to(device)
        for s in range(0, x_te.size(0), bs):
            logits.append(model(x_te[s:s+bs].to(device)).cpu())
        logits = torch.cat(logits, dim=0)
        top2 = torch.topk(logits, 2, dim=1).values
        margins = (top2[:, 0] - top2[:, 1]).numpy()
        corr = (logits.argmax(dim=1) == y_te).numpy()
    ranks = []
    for c in range(nc):
        idx = np.where(corr & (y_np == c))[0]
        if len(idx) == 0:
            continue
        idx = idx[np.argsort(margins[idx], kind="mergesort")]
        for mi in range(len(muts)):
            hits = ref.kill_matrix[mi, idx]
            if hits.any():
                ranks.append(int(np.argmax(hits)) + 1)

    out = {
        "num_mutants": len(muts),
        "ms_dm": round(float(ref.ms_dm), 5),
        "ms_classic": round(float(ref.ms_classic), 5),
        "killed_pair_frac": round(float(ref.class_kill_matrix.mean()), 5),
        "mean_mmi": round(float(np.mean([m.mmi for m in muts])), 3),
        "median_witness_rank_killed": round(float(np.median(ranks)), 2) if ranks else None,
        "methods": {},
    }
    for mname in methods:
        res = ref if mname == "Vanilla" else run_method_by_name(
            mname, model, x_te, y_te, muts, nc, batch_size=bs, device=device, seed=seed
        )
        req_k = mname in ("Vanilla", "Mure-Opt", "SIEVE-Matrix")
        ex = verify_exactness(ref, res, y_np, nc, require_kill_matrix=req_k)
        assert ex["exact_ok"], f"Controlled study exactness failure in {mname}: {ex}"
        out["methods"][mname] = {
            "time_s": round(float(res.time_s), 5),
            "preprocess_s": round(float(res.preprocess_s), 5),
            "speedup": round(float(ref.time_s / max(1e-9, res.time_s)), 3),
            "exact_ok": ex["exact_ok"],
            "extra": {
                k: v for k, v in (res.extra or {}).items()
                if isinstance(v, (int, float, bool, str))
            },
        }
    return out


def run_all_controlled_for_model(m_name: str, device: str, out_dir: Path):
    print(f"\n================ Section 11 Controlled Studies: {m_name} ({device}) ================")
    dev = torch.device(device)
    configure_precision(dev, strict_fp32=True)
    model, x_te, y_te, nc, _ = rle.load_model_and_data(m_name)
    bs = rle.MODEL_BATCH_SIZES[m_name]
    mut_nodes = [ni for ni, _, _ in model.mutable_nodes]
    n_mut_eval = 32 if m_name in ("fcnn-fmnist", "lenet5-mnist") else 20

    report = {"model": m_name, "device": device, "mutable_nodes": mut_nodes}

    # --- Experiment A: Fixed sample size, varied mutation location ---
    print("  [Exp A] Fixed rate, varied location (Early / Middle / Late / Multi-layer)")
    early_nodes = [mut_nodes[0]]
    mid_nodes = [mut_nodes[len(mut_nodes) // 2]]
    late_nodes = [mut_nodes[-1]]
    k_loc = 2 if len(mut_nodes) >= 3 else 1
    exp_a = {}
    for label, nodes, req_ml in [
        ("Early", early_nodes, False),
        ("Middle", mid_nodes, False),
        ("Late", late_nodes, False),
        ("MultiLayer", [mut_nodes[0], mut_nodes[-1]], True),
    ]:
        muts, _ = _gen_layer_restricted_mutants(
            model, x_te, y_te, nodes, sample_size=k_loc, n_mut=n_mut_eval,
            ops=["gf", "ws", "nai", "neb"], std_dev=0.5, seed=42, device=device,
            quality_filter=True, require_multi_layer=req_ml,
        )
        exp_a[label] = _eval_suite(model, x_te, y_te, muts, nc, bs, device)
        if not exp_a[label].get("empty"):
            m = exp_a[label]["methods"]
            print(f"    {label:<10s} (n={len(muts):2d}, MS={exp_a[label]['ms_dm']:.3f}): "
                  f"MureOpt={m['Mure-Opt']['speedup']:5.2f}x | MureOpt+ES={m['Mure-Opt+Margin-ES']['speedup']:5.2f}x | "
                  f"SIEVE-Lite={m['SIEVE-Lite']['speedup']:5.2f}x | SIEVE-Score={m['SIEVE-Score']['speedup']:5.2f}x")
    report["exp_a_location"] = exp_a

    # --- Experiment B: Fixed location (middle), varied perturbation magnitude (GF std_dev) ---
    print("  [Exp B] Fixed middle location, varied GF std_dev")
    exp_b = {}
    for sd in [0.02, 0.05, 0.1, 0.25, 0.5, 1.0]:
        muts, orig_acc = _gen_layer_restricted_mutants(
            model, x_te, y_te, mid_nodes, sample_size=2, n_mut=n_mut_eval,
            ops=["gf"], std_dev=sd, seed=42, device=device, quality_filter=False,
        )
        # Measure mean accuracy drop
        accs = []
        for mt in muts:
            bk = apply_patch_inplace(model, mt.patches, device=device)
            accs.append(eval_accuracy(model, x_te, y_te, batch_size=bs, device=device))
            restore_patch_inplace(model, bk)
        res_b = _eval_suite(model, x_te, y_te, muts, nc, bs, device)
        res_b["mean_acc_drop"] = round(float(orig_acc - np.mean(accs)), 5)
        exp_b[f"std_{sd}"] = res_b
        m = res_b["methods"]
        print(f"    std={sd:<4g} (acc_drop={res_b['mean_acc_drop']:+.4f}, MS={res_b['ms_dm']:.3f}, medR={res_b['median_witness_rank_killed']}): "
              f"MureOpt={m['Mure-Opt']['speedup']:5.2f}x | MureOpt+ES={m['Mure-Opt+Margin-ES']['speedup']:5.2f}x | "
              f"SIEVE-Score={m['SIEVE-Score']['speedup']:5.2f}x")
    report["exp_b_magnitude"] = exp_b

    # --- Experiment C: Matched Mutation Score Bands (disentangling prefix reuse vs MS saturation) ---
    print("  [Exp C] Matched Mutation Score Bands across FO vs 3%")
    muts_fo, _ = rle.get_locked_mutants(model, m_name, x_te, y_te, 0.0, 42, gen_device=device)
    muts_r3, _ = rle.get_locked_mutants(model, m_name, x_te, y_te, 0.03, 42, gen_device=device)
    exp_c = {}
    for rtag, pool_m in [("FO", muts_fo), ("r3", muts_r3)]:
        ref_p = run_vanilla(model, x_te, y_te, pool_m, nc, batch_size=bs, device=device, return_kill_matrix=False)
        kc_frac = ref_p.per_mutant_killed_classes / float(nc)
        exp_c[rtag] = {}
        for bname, lo, hi in [("low_0_0.3", -0.01, 0.3), ("mid_0.3_0.7", 0.3, 0.7), ("high_0.7_1.0", 0.7, 1.01)]:
            sub = [pool_m[i] for i in range(len(pool_m)) if lo < kc_frac[i] <= hi]
            if len(sub) >= 4:
                exp_c[rtag][bname] = _eval_suite(model, x_te, y_te, sub, nc, bs, device)
                m = exp_c[rtag][bname]["methods"]
                print(f"    {rtag:2s} {bname:<12s} (n={len(sub):2d}, MS={exp_c[rtag][bname]['ms_dm']:.3f}, mmi={exp_c[rtag][bname]['mean_mmi']}): "
                      f"MureOpt={m['Mure-Opt']['speedup']:5.2f}x | MureOpt+ES={m['Mure-Opt+Margin-ES']['speedup']:5.2f}x | "
                      f"SIEVE-Score={m['SIEVE-Score']['speedup']:5.2f}x")
            else:
                exp_c[rtag][bname] = {"num_mutants": len(sub), "skipped_too_few": True}
    report["exp_c_matched_ms"] = exp_c

    # --- Experiment D: Per-Operator Breakdown (GF, WS, NAI, NEB) on locked FO & 1% ---
    print("  [Exp D] Per-Operator Breakdown (GF, WS, NAI, NEB)")
    muts_r1, _ = rle.get_locked_mutants(model, m_name, x_te, y_te, 0.01, 42, gen_device=device)
    exp_d = {}
    for rtag, pool_m in [("FO", muts_fo), ("1%", muts_r1)]:
        exp_d[rtag] = {}
        for op in ["gf", "ws", "nai", "neb"]:
            sub = [m for m in pool_m if m.op == op]
            if len(sub) >= 2:
                exp_d[rtag][op] = _eval_suite(model, x_te, y_te, sub, nc, bs, device)
                m = exp_d[rtag][op]["methods"]
                print(f"    {rtag:2s} {op.upper():3s} (n={len(sub):2d}, MS={exp_d[rtag][op]['ms_dm']:.3f}): "
                      f"MureOpt+ES={m['Mure-Opt+Margin-ES']['speedup']:5.2f}x | SIEVE-Score={m['SIEVE-Score']['speedup']:5.2f}x")
    report["exp_d_operators"] = exp_d

    # --- Experiment E: Hard-to-Kill & Surviving Mutants Suite (Acceptance Q#5!) ---
    print("  [Exp E] Hard-to-Kill & 100%-Surviving Mutants")
    # Generate subtle GF (std=0.01, 0.03, 0.06) + single-neuron NEB/WS across all layers and classify by actual MS
    cand_hard = []
    for sd in [0.005, 0.02, 0.05]:
        cm, _ = _gen_layer_restricted_mutants(
            model, x_te, y_te, mut_nodes, sample_size=1, n_mut=30,
            ops=["gf"], std_dev=sd, seed=100 + int(sd * 1000), device=device, quality_filter=False,
        )
        cand_hard.extend(cm)
    ref_h = run_vanilla(model, x_te, y_te, cand_hard, nc, batch_size=bs, device=device, return_kill_matrix=True)
    kc_h = ref_h.per_mutant_killed_classes / float(nc)
    surv_only = [cand_hard[i] for i in range(len(cand_hard)) if kc_h[i] == 0.0][:20]
    low_ms = [cand_hard[i] for i in range(len(cand_hard)) if 0.0 < kc_h[i] <= 0.3][:20]
    mixed_hard = (surv_only[:10] + low_ms[:10])
    exp_e = {}
    for hname, hmuts in [("AllSurviving_MS0", surv_only), ("LowMS_0_to_0.3", low_ms), ("MixedHard", mixed_hard)]:
        if len(hmuts) >= 4:
            exp_e[hname] = _eval_suite(model, x_te, y_te, hmuts, nc, bs, device)
            m = exp_e[hname]["methods"]
            print(f"    {hname:<18s} (n={len(hmuts):2d}, MS={exp_e[hname]['ms_dm']:.3f}): "
                  f"MureOpt={m['Mure-Opt']['speedup']:5.2f}x | MureOpt+ES={m['Mure-Opt+Margin-ES']['speedup']:5.2f}x | "
                  f"SIEVE-Lite={m['SIEVE-Lite']['speedup']:5.2f}x | SIEVE-NoCert={m['SIEVE-NoCert']['speedup']:5.2f}x | "
                  f"SIEVE-Score={m['SIEVE-Score']['speedup']:5.2f}x")
        else:
            exp_e[hname] = {"num_mutants": len(hmuts), "skipped_too_few": True}
    report["exp_e_hard_to_kill"] = exp_e

    # --- Experiment F: Pre-Defined Test Suite Quality Regimes ---
    print("  [Exp F] Pre-Defined Test Suite Quality Regimes (on locked FO mutants)")
    with torch.no_grad():
        logits = []
        model.eval().to(device)
        for s in range(0, x_te.size(0), bs):
            logits.append(model(x_te[s:s+bs].to(device)).cpu())
        logits = torch.cat(logits, dim=0)
        top2 = torch.topk(logits, 2, dim=1).values
        margins = (top2[:, 0] - top2[:, 1]).numpy()

    N = x_te.size(0)
    sub_n = min(2500, N // 2)
    rng = np.random.default_rng(777)
    idx_rand = np.sort(rng.choice(N, size=sub_n, replace=False))
    idx_low_m = np.sort(np.argsort(margins)[:sub_n])
    idx_high_m = np.sort(np.argsort(-margins)[:sub_n])
    per_c = sub_n // nc
    bal_parts = []
    y_np = y_te.numpy()
    for c in range(nc):
        ci = np.where(y_np == c)[0]
        bal_parts.append(rng.choice(ci, size=min(per_c, len(ci)), replace=False))
    idx_bal = np.sort(np.concatenate(bal_parts))

    exp_f = {}
    for qname, qidx in [
        ("Random_2500", idx_rand),
        ("LowMargin_2500", idx_low_m),
        ("HighMargin_2500", idx_high_m),
        ("Balanced_2500", idx_bal),
        ("Full", np.arange(N)),
    ]:
        exp_f[qname] = _eval_suite(model, x_te[qidx], y_te[qidx], muts_fo[:n_mut_eval], nc, bs, device)
        m = exp_f[qname]["methods"]
        print(f"    {qname:<16s} (N={len(qidx):5d}, MS={exp_f[qname]['ms_dm']:.3f}, medR={exp_f[qname]['median_witness_rank_killed']}): "
              f"MureOpt+ES={m['Mure-Opt+Margin-ES']['speedup']:5.2f}x | SIEVE-Score={m['SIEVE-Score']['speedup']:5.2f}x")
    report["exp_f_test_quality"] = exp_f

    report["provenance"] = {"git": get_git_provenance(ROOT), "env": get_env_provenance(dev)}
    atomic_save_json(out_dir / f"controlled_{m_name}_{device}.json", report)
    print(f"[SAVED] controlled_{m_name}_{device}.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="*", default=["fcnn-fmnist", "lenet5-mnist", "mobilenetv2-cifar10", "resnet10-cifar10"])
    parser.add_argument("--device-map", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    out_dir = ROOT / "experiments_v2" / "mechanism_audit" / "controlled"
    out_dir.mkdir(parents=True, exist_ok=True)
    for m in args.models:
        if args.device_map == "auto":
            dev = "cuda" if (torch.cuda.is_available() and m in ("mobilenetv2-cifar10", "resnet10-cifar10", "vit-cifar10")) else "cpu"
        else:
            dev = args.device_map
        run_all_controlled_for_model(m, dev, out_dir)


if __name__ == "__main__":
    main()
