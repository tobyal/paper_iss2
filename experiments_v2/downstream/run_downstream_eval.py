"""
experiments_v2/downstream/run_downstream_eval.py
Phase 7 (Section 24): Downstream Mutation Testing Applications:
  24.1 Test Suite Adequacy Ranking:
       Constructs 10 diverse test suites of varying mutation adequacy (mixing random, low-margin,
       high-margin, and class-skewed subsets) on fcnn-fmnist & lenet5-mnist, compares rankings
       produced by Vanilla, SIEVE-Score, SIEVE-Lite, DM#, BSS, and RMS(30%) using Kendall's tau,
       Spearman rho, pairwise ranking inversion count, and best-suite selection accuracy!
  24.2 Test Input Prioritization (Kill-Matrix Dependent):
       Runs greedy additional-mutant-killing prioritization (APFD / cumulative kill curve)
       using full Kill Matrix K [M, N] from Vanilla, Mure-Opt, and SIEVE-Matrix, verifying 0
       prioritization inversions and comparing runtime!
"""
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import kendalltau, spearmanr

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
from runner import atomic_save_json, configure_precision, get_env_provenance, get_git_provenance


def count_inversions(ref_scores, cand_scores) -> int:
    n = len(ref_scores)
    inv = 0
    for i in range(n):
        for j in range(i + 1, n):
            d_ref = ref_scores[i] - ref_scores[j]
            d_cand = cand_scores[i] - cand_scores[j]
            if abs(d_ref) > 1e-12 and (d_ref * d_cand < 0 or (abs(d_cand) <= 1e-12)):
                inv += 1
    return inv


def greedy_additional_prioritization(K_mat: np.ndarray, top_k: int = 50):
    """Standard greedy additional-mutant-killing test input prioritization on K [M, N]."""
    M, N = K_mat.shape
    uncovered = np.ones(M, dtype=bool)
    order = []
    cum_killed = []
    chosen = np.zeros(N, dtype=bool)
    for _ in range(min(top_k, N)):
        if not uncovered.any():
            break
        gains = K_mat[uncovered].sum(axis=0)
        gains[chosen] = -1
        best = int(np.argmax(gains))
        if gains[best] <= 0:
            break
        order.append(best)
        chosen[best] = True
        uncovered[K_mat[:, best]] = False
        cum_killed.append(int((~uncovered).sum()))
    apfd_proxy = float(np.mean(cum_killed) / max(1, M)) if cum_killed else 0.0
    return order, cum_killed, apfd_proxy


def run_downstream_for_model(m_name: str, ratio: float, device: str = "cpu"):
    dev = torch.device(device)
    configure_precision(dev, strict_fp32=True)
    model, x_te, y_te, nc, _ = rle.load_model_and_data(m_name)
    mutants, _ = rle.get_locked_mutants(model, m_name, x_te, y_te, ratio, 42, gen_device=device)
    bs = rle.MODEL_BATCH_SIZES[m_name]

    # --- 24.1 Test Suite Adequacy Ranking (10 suites of N=1500 varying in boundary density) ---
    print(f"\n=== Section 24.1 Adequacy Ranking: {m_name} r={ratio} ===")
    with torch.no_grad():
        logits = torch.cat([model(x_te[s:s+bs]) for s in range(0, x_te.size(0), bs)], dim=0)
        top2 = torch.topk(logits, 2, dim=1).values
        margins = (top2[:, 0] - top2[:, 1]).numpy()
    order_m = np.argsort(margins)
    N = x_te.size(0)
    rng = np.random.default_rng(123)

    # 10 suites spanning high-adequacy (boundary-heavy) to low-adequacy (interior-heavy)
    suites = {}
    for idx_s, frac_low in enumerate([0.0, 0.05, 0.10, 0.15, 0.25, 0.35, 0.50, 0.65, 0.80, 1.0]):
        n_low = int(1500 * frac_low)
        n_high = 1500 - n_low
        low_pool = order_m[:3000]
        high_pool = order_m[3000:]
        sel_l = rng.choice(low_pool, size=n_low, replace=False) if n_low > 0 else np.array([], dtype=np.int64)
        sel_h = rng.choice(high_pool, size=n_high, replace=False) if n_high > 0 else np.array([], dtype=np.int64)
        suites[f"S{idx_s}_low{int(frac_low*100)}"] = np.sort(np.concatenate([sel_l, sel_h]))

    methods_rank = ["Vanilla", "SIEVE-Lite", "SIEVE-Score", "DM#", "BSS", "RMS"]
    scores_by_m = {m: [] for m in methods_rank}
    times_by_m = {m: 0.0 for m in methods_rank}

    for sname, sidx in suites.items():
        xs, ys = x_te[sidx], y_te[sidx]
        for mname in methods_rank:
            res = run_method_by_name(mname, model, xs, ys, mutants, nc, batch_size=bs, device=device, seed=42)
            scores_by_m[mname].append(float(res.ms_dm))
            times_by_m[mname] += float(res.time_s)

    ref_s = np.array(scores_by_m["Vanilla"])
    best_ref = int(np.argmax(ref_s))
    rank_report = {}
    for mname in methods_rank:
        cs = np.array(scores_by_m[mname])
        tau, tau_p = kendalltau(ref_s, cs)
        rho, rho_p = spearmanr(ref_s, cs)
        inv = count_inversions(ref_s, cs)
        mae = float(np.mean(np.abs(ref_s - cs)))
        best_ok = bool(int(np.argmax(cs)) == best_ref)
        rank_report[mname] = {
            "scores": [round(x, 5) for x in cs.tolist()],
            "total_time_s": round(times_by_m[mname], 4),
            "kendall_tau": round(float(tau), 5) if np.isfinite(tau) else None,
            "spearman_rho": round(float(rho), 5) if np.isfinite(rho) else None,
            "inversions_of_45": int(inv),
            "mae_ms_dm": round(mae, 5),
            "best_suite_match": best_ok,
        }
        print(f"  {mname:<14s} | tau={rank_report[mname]['kendall_tau']} | rho={rank_report[mname]['spearman_rho']} | "
              f"inv={inv:2d}/45 | MAE={mae:.4f} | best_ok={best_ok} | time={times_by_m[mname]:.2f}s")

    # --- 24.2 Test Input Prioritization (Full Kill Matrix K [M, N]) ---
    print(f"=== Section 24.2 Test Input Prioritization (Full K): {m_name} r={ratio} ===")
    prio_report = {}
    ref_van = run_vanilla(model, x_te, y_te, mutants, nc, batch_size=bs, device=device, return_kill_matrix=True)
    ref_ord, ref_curve, ref_apfd = greedy_additional_prioritization(ref_van.kill_matrix, top_k=50)
    prio_report["Vanilla"] = {"time_s": round(ref_van.time_s, 4), "len_order": len(ref_ord), "apfd_proxy": round(ref_apfd, 5), "exact_order_match": True}

    for mname in ["Mure-Opt", "SIEVE-Matrix"]:
        res = run_method_by_name(mname, model, x_te, y_te, mutants, nc, batch_size=bs, device=device, seed=42)
        ord_m, curve_m, apfd_m = greedy_additional_prioritization(res.kill_matrix, top_k=50)
        exact_match = (ord_m == ref_ord) and (curve_m == ref_curve)
        prio_report[mname] = {
            "time_s": round(res.time_s, 4),
            "speedup": round(ref_van.time_s / max(1e-9, res.time_s), 3),
            "len_order": len(ord_m),
            "apfd_proxy": round(apfd_m, 5),
            "exact_order_match": exact_match,
            "kill_matrix_diff": int(np.sum(res.kill_matrix != ref_van.kill_matrix)),
        }
        print(f"  {mname:<14s} | time={res.time_s:.3f}s ({prio_report[mname]['speedup']:.2f}x) | exact_prio_match={exact_match} | K_diff={prio_report[mname]['kill_matrix_diff']}")

    return {"model": m_name, "ratio": ratio, "adequacy_ranking": rank_report, "prioritization": prio_report}


def main():
    out_dir = ROOT / "experiments_v2" / "downstream"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for m, r in [("fcnn-fmnist", 0.0), ("lenet5-mnist", 0.0), ("lenet5-mnist", 0.01)]:
        results.append(run_downstream_for_model(m, r, device="cpu"))
    atomic_save_json(out_dir / "downstream_results.json", {
        "results": results,
        "provenance": {"git": get_git_provenance(ROOT), "env": get_env_provenance(torch.device("cpu"))},
    })
    print("[SAVED] downstream_results.json")


if __name__ == "__main__":
    main()
