"""
experiments_v3/p5_comprehensive/p5_compute_statistics.py
P5: Rigorous Hierarchical Paired Statistical Analysis

Reads ALL completed atomic JSON points in `experiments_v3/p5_comprehensive/points/*.json`.
Protocol:
  1. Aggregates repeated timings WITHIN each `(model, train_seed, mut_seed, ratio)` config
     first (using median_s) so repetitions NEVER artificially inflate sample size N!
  2. Explicitly separates `distinct_k_main` (excluding any `is_fo_collapse=True` points)
     from all points, and separates CPU vs GPU, Main vs Hard-to-Kill vs Per-Operator vs Scaling!
  3. Computes for every method pair:
     - Geometric Mean Speedup & Median Speedup
     - Aggregate Runtime Reduction (%) = (sum(T_ref) - sum(T_cand)) / sum(T_ref)
     - Win / Tie / Loss (with 1% tie band)
     - 95% Hierarchical/Grouped Bootstrap CI (resampling at model-seed cluster level, B=5000)
     - Paired Wilcoxon Signed-Rank Test (two-sided) + Holm-Bonferroni correction
     - Rank-Biserial Correlation (r_rb) and Cliff's delta effect size
  4. Audits 100% element-wise exactness (D_diff == 0) across EVERY point & method.
"""
import glob
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import stats

ROOT = Path("/mnt/sda/ubuntu/lkx/papers/paper_dmt")
PTS_DIR = ROOT / "experiments_v3" / "p5_comprehensive" / "points"
OUT_PATH = ROOT / "experiments_v3" / "p5_comprehensive" / "p5_statistics_summary.json"


def holm_bonferroni(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.ones(m, dtype=np.float64)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        val = max(prev, val)
        adj[idx] = val
        prev = val
    return [round(float(x), 6) for x in adj]


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    gt = 0
    lt = 0
    for a in x:
        gt += int(np.sum(a > y))
        lt += int(np.sum(a < y))
    return float((gt - lt) / max(1, len(x) * len(y)))


def grouped_bootstrap_geomean_ci(ratios: np.ndarray, groups: List[str], n_boot: int = 5000, seed: int = 42) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    by_g = defaultdict(list)
    for r, g in zip(ratios, groups):
        by_g[g].append(float(r))
    g_keys = list(by_g.keys())
    n_g = len(g_keys)
    if n_g <= 1:
        val = float(np.exp(np.mean(np.log(np.maximum(ratios, 1e-12)))))
        return round(val, 4), round(val, 4)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        picked = rng.integers(0, n_g, size=n_g)
        vals = []
        for gi in picked:
            gvals = by_g[g_keys[gi]]
            # Hierarchical: resample within chosen cluster too!
            vals.extend(rng.choice(gvals, size=len(gvals), replace=True).tolist())
        boots[b] = float(np.exp(np.mean(np.log(np.maximum(vals, 1e-12)))))
    return round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)


def compare_pair(points: List[Dict], cand: str, ref: str) -> Dict:
    valid = [p for p in points if cand in p["methods"] and ref in p["methods"]]
    if not valid:
        return {"n": 0}
    t_cand = np.array([p["methods"][cand]["median_s"] for p in valid], dtype=np.float64)
    t_ref = np.array([p["methods"][ref]["median_s"] for p in valid], dtype=np.float64)
    ratios = t_ref / np.maximum(t_cand, 1e-12)
    groups = [f"{p['model']}_ts{p['train_seed']}" for p in valid]

    geomean = float(np.exp(np.mean(np.log(np.maximum(ratios, 1e-12)))))
    med_sp = float(np.median(ratios))
    agg_red = float(100.0 * (t_ref.sum() - t_cand.sum()) / max(1e-12, t_ref.sum()))
    agg_ratio = float(t_ref.sum() / max(1e-12, t_cand.sum()))

    wins = int(np.sum(ratios > 1.01))
    losses = int(np.sum(ratios < 1.0 / 1.01))
    ties = len(ratios) - wins - losses

    ci_lo, ci_hi = grouped_bootstrap_geomean_ci(ratios, groups)
    log_diff = np.log(np.maximum(ratios, 1e-12))
    if np.allclose(log_diff, 0.0) or len(log_diff) < 3:
        p_wilc = 1.0
        r_rb = 0.0
    else:
        w_res = stats.wilcoxon(log_diff, zero_method="wilcox", alternative="two-sided")
        p_wilc = float(w_res.pvalue)
        # Rank-biserial correlation: (W+ - W-) / (W+ + W-)
        nz = log_diff[log_diff != 0]
        ranks = stats.rankdata(np.abs(nz))
        w_pos = float(np.sum(ranks[nz > 0]))
        w_neg = float(np.sum(ranks[nz < 0]))
        r_rb = float((w_pos - w_neg) / max(1e-12, w_pos + w_neg))

    c_delta = cliffs_delta(t_ref, t_cand)
    return {
        "n_configs": len(valid),
        "n_clusters": len(set(groups)),
        "geomean_speedup": round(geomean, 4),
        "median_speedup": round(med_sp, 4),
        "ci95_geomean": [ci_lo, ci_hi],
        "aggregate_runtime_reduction_pct": round(agg_red, 2),
        "aggregate_runtime_ratio": round(agg_ratio, 4),
        "sum_ref_s": round(float(t_ref.sum()), 3),
        "sum_cand_s": round(float(t_cand.sum()), 3),
        "win_tie_loss": [wins, ties, losses],
        "wilcoxon_p": round(p_wilc, 6),
        "rank_biserial_r": round(r_rb, 4),
        "cliffs_delta": round(c_delta, 4),
    }


def main():
    files = sorted(glob.glob(str(PTS_DIR / "*.json")))
    pts = [json.load(open(f)) for f in files]
    print(f"Loaded {len(pts)} P5 evaluation points.")

    # Exactness audit across ALL points & methods
    total_method_evals = 0
    exact_pass = 0
    exact_fails = []
    fo_collapses = []
    for p in pts:
        if p.get("is_fo_collapse"):
            fo_collapses.append(p["point_id"])
        for mn, mv in p["methods"].items():
            total_method_evals += 1
            if mv.get("exact_ok"):
                exact_pass += 1
            else:
                exact_fails.append((p["point_id"], mn, mv.get("D_diff")))

    # Split groups cleanly
    cpu_main = [p for p in pts if p["device"] == "cpu" and p["axis"] == "main" and not p.get("is_fo_collapse")]
    gpu_main = [p for p in pts if p["device"] == "cuda" and p["axis"] == "main" and not p.get("is_fo_collapse")]
    cpu_hard = [p for p in pts if p["device"] == "cpu" and p["axis"] == "hard"]
    gpu_hard = [p for p in pts if p["device"] == "cuda" and p["axis"] == "hard"]
    cpu_op = [p for p in pts if p["device"] == "cpu" and p["axis"] == "op"]
    gpu_op = [p for p in pts if p["device"] == "cuda" and p["axis"] == "op"]

    def _run_group(label: str, group_pts: List[Dict], pairs: List[Tuple[str, str]]):
        res = {}
        pvals = []
        keys = []
        for cand, ref in pairs:
            r = compare_pair(group_pts, cand, ref)
            if r["n_configs"] > 0:
                k = f"{cand} vs {ref}"
                res[k] = r
                pvals.append(r["wilcoxon_p"])
                keys.append(k)
        if pvals:
            adj = holm_bonferroni(pvals)
            for k, ap in zip(keys, adj):
                res[k]["holm_p"] = ap
        print(f"\n=== [{label}] (n={len(group_pts)} distinct configs) ===")
        for k, r in res.items():
            print(f"  {k:<46s} | Geo={r['geomean_speedup']:6.2f}x CI={r['ci95_geomean']} | Med={r['median_speedup']:6.2f}x | AggRed={r['aggregate_runtime_reduction_pct']:+6.2f}% | W/T/L={r['win_tie_loss']} | p_holm={r['holm_p']:.4g} | r_rb={r['rank_biserial_r']:+.3f}")
        return res

    cpu_pairs = [
        ("Mure-Opt", "Vanilla-Score"),
        ("Vanilla+Margin-ES", "Vanilla-Score"),
        ("SIEVE-Lite", "Vanilla-Score"),
        ("SIEVE-Score", "Vanilla-Score"),
        ("SIEVE-Adapt", "Vanilla-Score"),
        ("SIEVE-Lite", "Mure-Opt"),
        ("SIEVE-Adapt", "Mure-Opt"),
        ("SIEVE-Adapt", "Vanilla+Margin-ES"),
        ("SIEVE-Adapt", "SIEVE-Lite"),
        ("SIEVE-Adapt", "SIEVE-Score"),
    ]
    gpu_pairs = [
        ("Mure-Opt-GPU-Res(2GB)", "Vanilla-Score"),
        ("Vanilla+Margin-ES", "Vanilla-Score"),
        ("SIEVE-Lite", "Vanilla-Score"),
        ("Mure-GPU+Margin-ES(1GB)", "Vanilla-Score"),
        ("SIEVE-Adapt", "Vanilla-Score"),
        ("SIEVE-Adapt", "Mure-Opt-GPU-Res(2GB)"),
        ("SIEVE-Adapt", "Vanilla+Margin-ES"),
        ("SIEVE-Adapt", "SIEVE-Lite"),
        ("SIEVE-Adapt", "Mure-GPU+Margin-ES(1GB)"),
    ]

    summary = {
        "total_points": len(pts),
        "total_method_evals": total_method_evals,
        "exact_pass": exact_pass,
        "exact_fails": exact_fails,
        "fo_collapse_excluded_count": len(fo_collapses),
        "cpu_main": _run_group("CPU Main (Distinct k)", cpu_main, cpu_pairs),
        "gpu_main": _run_group("GPU Main (Distinct k)", gpu_main, gpu_pairs),
        "cpu_hard": _run_group("CPU Hard-to-Kill", cpu_hard, cpu_pairs),
        "gpu_hard": _run_group("GPU Hard-to-Kill", gpu_hard, gpu_pairs),
        "per_model_main": {},
        "per_operator": {},
        "scaling": {},
    }

    # Per-model main breakdown
    by_model = defaultdict(list)
    for p in (cpu_main + gpu_main):
        by_model[(p["model"], p["device"])].append(p)
    for (m, dv), mp in sorted(by_model.items()):
        m_res = {"n_configs": len(mp), "mean_ms_dm": round(float(np.mean([p["ms_dm"] for p in mp])), 4)}
        for mn in mp[0]["methods"]:
            if mn == "Vanilla-Score": continue
            c = compare_pair(mp, mn, "Vanilla-Score")
            m_res[mn] = {"geomean": c["geomean_speedup"], "median": c["median_speedup"], "agg_red_pct": c["aggregate_runtime_reduction_pct"],
                         "peak_vram_mb": round(float(np.median([p["methods"][mn].get("peak_vram_mb", 0.0) for p in mp])), 1)}
        summary["per_model_main"][f"{m}_{dv}"] = m_res

    # Per-op & scaling summaries
    for p in (cpu_op + gpu_op):
        summary["per_operator"][p["point_id"]] = {
            "ms_dm": p["ms_dm"],
            "speedups": {mn: mv["speedup"] for mn, mv in p["methods"].items()},
        }
    for p in pts:
        if p["axis"] in ("scaleN", "scaleM"):
            summary["scaling"][p["point_id"]] = {
                "N": p["N"], "M": p["num_mutants"], "ms_dm": p["ms_dm"],
                "peak_rss_mb": p["peak_rss_mb"],
                "speedups": {mn: mv["speedup"] for mn, mv in p["methods"].items()},
                "medians_s": {mn: mv["median_s"] for mn, mv in p["methods"].items()},
            }

    json.dump(summary, open(OUT_PATH, "w"), indent=2)
    print(f"\n[SAVED] {OUT_PATH} | Exactness: {exact_pass}/{total_method_evals} passed!")


if __name__ == "__main__":
    main()
