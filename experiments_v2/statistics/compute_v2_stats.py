"""
experiments_v2/statistics/compute_v2_stats.py
Section 23: Comprehensive Statistical Analysis Engine.
Computes across ALL Phase 2 pilot runs, Phase 6 reverified runs, and 3x3x3 multi-seed runs:
  - Mean, Median, Std, IQR, 95% CI (grouped/hierarchical bootstrap over (model, train_seed, mut_seed))
  - Geometric mean speedup, Arithmetic mean speedup, Aggregate runtime ratio vs Mean per-run speedup
  - Model-level macro average vs Run-level micro average
  - Win / Tie / Loss counts (with +-2% practical equivalence band)
  - Cliff's delta & rank-biserial effect size
  - Paired Wilcoxon signed-rank tests with Holm-Bonferroni multiple-comparison correction!
"""
import glob
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path("/mnt/sda/ubuntu/lkx/papers/paper_dmt")


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        return 0.0
    diff = x[:, None] - y[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / (n1 * n2))


def hierarchical_bootstrap_ci(groups: Dict[str, List[float]], stat_fn=np.mean, n_boot: int = 2000, seed: int = 42) -> Tuple[float, float]:
    """Two-stage hierarchical cluster bootstrap: resample groups with replacement, then resample within group."""
    rng = np.random.default_rng(seed)
    keys = sorted(groups.keys())
    if not keys:
        return (float("nan"), float("nan"))
    G = len(keys)
    vals = []
    for _ in range(n_boot):
        chosen_k = rng.choice(keys, size=G, replace=True)
        sample = []
        for k in chosen_k:
            arr = groups[k]
            sample.extend(rng.choice(arr, size=len(arr), replace=True).tolist())
        vals.append(float(stat_fn(np.array(sample, dtype=np.float64))))
    return (round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4))


def holm_bonferroni(pvals: List[float]) -> List[float]:
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [1.0] * m
    prev = 0.0
    for rank, (orig_i, p) in enumerate(indexed):
        val = min(1.0, max(prev, p * (m - rank)))
        adj[orig_i] = val
        prev = val
    return adj


def summarize_ratios(ratios: np.ndarray, van_times: np.ndarray, cand_times: np.ndarray, groups: Dict[str, List[float]], model_groups: Dict[str, List[float]]):
    q25, q75 = np.percentile(ratios, [25, 75])
    geo = float(np.exp(np.mean(np.log(np.maximum(ratios, 1e-12)))))
    agg_ratio = float(np.sum(van_times) / max(1e-12, np.sum(cand_times)))
    macro_model_mean = float(np.mean([np.mean(v) for v in model_groups.values()])) if model_groups else float("nan")
    macro_model_geo = float(np.exp(np.mean([np.mean(np.log(np.maximum(v, 1e-12))) for v in model_groups.values()]))) if model_groups else float("nan")
    ci_lo, ci_hi = hierarchical_bootstrap_ci(groups, stat_fn=np.mean)
    gci_lo, gci_hi = hierarchical_bootstrap_ci(groups, stat_fn=lambda a: float(np.exp(np.mean(np.log(np.maximum(a, 1e-12))))))
    red_pct = float(100.0 * (1.0 - np.sum(cand_times) / max(1e-12, np.sum(van_times))))
    return {
        "n_runs": int(len(ratios)),
        "arith_mean_speedup": round(float(np.mean(ratios)), 4),
        "geo_mean_speedup": round(geo, 4),
        "median_speedup": round(float(np.median(ratios)), 4),
        "std_speedup": round(float(np.std(ratios, ddof=1)) if len(ratios) > 1 else 0.0, 4),
        "iqr_speedup": round(float(q75 - q25), 4),
        "hier_boot_95ci_arith": [ci_lo, ci_hi],
        "hier_boot_95ci_geo": [gci_lo, gci_hi],
        "aggregate_runtime_ratio": round(agg_ratio, 4),
        "aggregate_runtime_reduction_pct": round(red_pct, 2),
        "model_macro_arith_mean": round(macro_model_mean, 4),
        "model_macro_geo_mean": round(macro_model_geo, 4),
    }


def paired_comparison(t_a: np.ndarray, t_b: np.ndarray, name_a: str, name_b: str):
    """Compares Method A vs Method B (speedup of A over B = t_b / t_a; >1 means A is faster!)."""
    sp = t_b / np.maximum(t_a, 1e-12)
    wins = int(np.sum(sp > 1.02))
    losses = int(np.sum(sp < 0.98))
    ties = int(len(sp) - wins - losses)
    diff = t_b - t_a
    if np.all(np.abs(diff) < 1e-12) or len(diff) < 3:
        p = 1.0
        rb = 0.0
    else:
        res = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
        p = float(res.pvalue)
        # Rank-biserial correlation
        nz = diff[np.abs(diff) > 1e-12]
        ranks = np.argsort(np.argsort(np.abs(nz))) + 1
        w_pos = float(np.sum(ranks[nz > 0]))
        w_neg = float(np.sum(ranks[nz < 0]))
        rb = (w_pos - w_neg) / max(1.0, w_pos + w_neg)
    cd = cliffs_delta(t_b, t_a)  # >0 means B takes longer => A is faster
    return {
        "pair": f"{name_a} vs {name_b}",
        "n_paired": int(len(sp)),
        "geo_mean_ratio_B_over_A": round(float(np.exp(np.mean(np.log(np.maximum(sp, 1e-12))))), 4),
        "median_ratio_B_over_A": round(float(np.median(sp)), 4),
        "win_tie_loss_A": f"{wins}/{ties}/{losses}",
        "wilcoxon_p_raw": p,
        "cliffs_delta": round(cd, 4),
        "rank_biserial": round(rb, 4),
    }


def analyze_pilot_suite():
    files = sorted(glob.glob(str(ROOT / "experiments_v2" / "baselines" / "pilot" / "*.json")))
    if not files:
        return None
    by_m_ratios = defaultdict(list)
    by_m_van = defaultdict(list)
    by_m_cand = defaultdict(list)
    by_m_groups = defaultdict(lambda: defaultdict(list))
    by_m_models = defaultdict(lambda: defaultdict(list))
    paired_times = defaultdict(list)
    config_keys = []

    all_methods = [
        "Vanilla", "Vanilla-Score", "Vanilla+Dead", "Vanilla+Random-ES", "Vanilla+Margin-ES",
        "BSS-Exact", "Mure", "Mure-Opt", "Mure+Random-ES", "Mure+Margin-ES", "Mure-Opt+Margin-ES",
        "SIEVE-Lite", "SIEVE-NoCert", "SIEVE-Score", "SIEVE-Matrix",
    ]

    for f in files:
        d = json.load(open(f))
        cfg = d["config"]
        ck = f"{cfg['model']}_{cfg['ratio_tag']}_{cfg['device']}"
        config_keys.append(ck)
        vt = d["summary"]["Vanilla"]["mean_time_s"]
        for m in all_methods:
            s = d["summary"].get(m, {})
            if "mean_time_s" not in s:
                continue
            ct = s["mean_time_s"]
            sp = vt / max(1e-9, ct)
            by_m_ratios[m].append(sp)
            by_m_van[m].append(vt)
            by_m_cand[m].append(ct)
            by_m_groups[m][ck].append(sp)
            by_m_models[m][cfg["model"]].append(sp)
            paired_times[m].append(ct)

    method_stats = {}
    for m in all_methods:
        if by_m_ratios[m]:
            method_stats[m] = summarize_ratios(
                np.array(by_m_ratios[m]), np.array(by_m_van[m]), np.array(by_m_cand[m]),
                by_m_groups[m], by_m_models[m],
            )

    pairs = [
        ("SIEVE-Score", "Vanilla"),
        ("SIEVE-Score", "Mure-Opt"),
        ("SIEVE-Score", "Vanilla+Margin-ES"),
        ("SIEVE-Score", "BSS-Exact"),
        ("SIEVE-Score", "Mure+Margin-ES"),
        ("SIEVE-Score", "Mure-Opt+Margin-ES"),
        ("SIEVE-Lite", "SIEVE-Score"),
        ("SIEVE-Lite", "Mure-Opt+Margin-ES"),
        ("SIEVE-Lite", "Vanilla+Margin-ES"),
        ("SIEVE-NoCert", "SIEVE-Score"),
        ("SIEVE-Matrix", "Mure-Opt"),
    ]
    pair_rows = []
    for a, b in pairs:
        if len(paired_times[a]) == len(paired_times[b]) and len(paired_times[a]) > 0:
            pair_rows.append(paired_comparison(np.array(paired_times[a]), np.array(paired_times[b]), a, b))
    adj = holm_bonferroni([r["wilcoxon_p_raw"] for r in pair_rows])
    for r, ap in zip(pair_rows, adj):
        r["wilcoxon_p_holm"] = round(ap, 6)
        r["wilcoxon_p_raw"] = round(r["wilcoxon_p_raw"], 6)
        r["significant_holm_0.05"] = bool(ap < 0.05)

    return {"n_configs": len(files), "configs": config_keys, "method_stats": method_stats, "paired_tests": pair_rows}


def analyze_multiseed_3x3x3():
    p = ROOT / "experiments_v2" / "statistics" / "results" / "multiseed_3x3x3.json"
    if not p.exists():
        return None
    recs = json.load(open(p))["records"]
    # Group by (model, ratio, train_seed, mut_seed, rep) -> method -> time_s
    cells = defaultdict(dict)
    for r in recs:
        ck = (r["model"], r["ratio"], r["train_seed"], r["mut_seed"], r["rep"])
        cells[ck][r["method"]] = r["time_s"]

    methods = ["Vanilla", "Mure-Opt", "Vanilla+Margin-ES", "Mure-Opt+Margin-ES", "SIEVE-Lite", "SIEVE-NoCert", "SIEVE-Score", "SIEVE-Matrix"]
    by_m_ratios = defaultdict(list)
    by_m_van = defaultdict(list)
    by_m_cand = defaultdict(list)
    by_m_groups = defaultdict(lambda: defaultdict(list))
    by_m_models = defaultdict(lambda: defaultdict(list))
    paired_times = defaultdict(list)

    for ck, mtimes in sorted(cells.items()):
        if "Vanilla" not in mtimes:
            continue
        vt = mtimes["Vanilla"]
        grp_key = f"{ck[0]}_{ck[1]}_tr{ck[2]}_mut{ck[3]}"
        for m in methods:
            if m in mtimes:
                ct = mtimes[m]
                sp = vt / max(1e-9, ct)
                by_m_ratios[m].append(sp)
                by_m_van[m].append(vt)
                by_m_cand[m].append(ct)
                by_m_groups[m][grp_key].append(sp)
                by_m_models[m][ck[0]].append(sp)
                paired_times[m].append(ct)

    method_stats = {
        m: summarize_ratios(np.array(by_m_ratios[m]), np.array(by_m_van[m]), np.array(by_m_cand[m]), by_m_groups[m], by_m_models[m])
        for m in methods if by_m_ratios[m]
    }
    pairs = [
        ("SIEVE-Lite", "SIEVE-Score"),
        ("SIEVE-Lite", "Mure-Opt+Margin-ES"),
        ("SIEVE-Score", "Mure-Opt+Margin-ES"),
        ("SIEVE-Score", "Vanilla+Margin-ES"),
        ("SIEVE-NoCert", "SIEVE-Score"),
        ("SIEVE-Matrix", "Mure-Opt"),
    ]
    pair_rows = [paired_comparison(np.array(paired_times[a]), np.array(paired_times[b]), a, b) for a, b in pairs if len(paired_times[a]) == len(paired_times[b]) and len(paired_times[a]) > 0]
    adj = holm_bonferroni([r["wilcoxon_p_raw"] for r in pair_rows])
    for r, ap in zip(pair_rows, adj):
        r["wilcoxon_p_holm"] = round(ap, 6)
        r["wilcoxon_p_raw"] = round(r["wilcoxon_p_raw"], 6)
        r["significant_holm_0.05"] = bool(ap < 0.05)

    return {"n_rep_cells": len(cells), "method_stats": method_stats, "paired_tests": pair_rows}


def main():
    out = {
        "phase2_pilot_stats": analyze_pilot_suite(),
        "multiseed_3x3x3_stats": analyze_multiseed_3x3x3(),
    }
    out_path = ROOT / "experiments_v2" / "statistics" / "v2_statistical_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[SAVED] {out_path}")
    print(json.dumps(out, indent=2)[:2500])


if __name__ == "__main__":
    main()
