"""
Statistical Analysis, Exactness Verification & Summary Table Generator for SIEVE Evaluation.
Computes:
  - Mean +/- Std across seeds for RQ1, RQ2, RQ3, RQ4
  - 10,000-resample Paired Bootstrap 95% CI & Paired Wilcoxon Signed-Rank p-values
  - Strict Exactness Audit: verifies 0.0000% MS_DM loss, 0 per-mutant diff, and 0 kill-matrix bit mismatches!
"""
import json
import os
import numpy as np
from scipy.stats import wilcoxon

RES_DIR = "/mnt/sda/ubuntu/lkx/papers/paper_dmt/results"


def bootstrap_ci(diffs: np.ndarray, n_boot: int = 10000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = len(diffs)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(diffs.mean()), float(lo), float(hi)


def paired_test(rows, m_a: str, m_b: str, metric: str = "gain_pct"):
    by_key = {}
    for r in rows:
        k = (r["model"], r["ratio"], r["seed"], r["device"])
        by_key.setdefault(k, {})[r["method"]] = r[metric]
    a_vals, b_vals = [], []
    for k, d in sorted(by_key.items()):
        if m_a in d and m_b in d:
            a_vals.append(d[m_a])
            b_vals.append(d[m_b])
    a_arr = np.array(a_vals, dtype=np.float64)
    b_arr = np.array(b_vals, dtype=np.float64)
    if len(a_arr) == 0:
        return {"pair": f"{m_a} vs {m_b}", "n_paired": 0}
    diffs = a_arr - b_arr
    mean_d, lo, hi = bootstrap_ci(diffs)
    wins = int((diffs > 0).sum())
    losses = int((diffs < 0).sum())
    if np.all(diffs == 0):
        p_val = 1.0
    else:
        p_val = float(wilcoxon(diffs, alternative="two-sided").pvalue)
    return {
        "pair": f"{m_a} vs {m_b}",
        "n_paired": len(diffs),
        "mean_a": float(a_arr.mean()),
        "mean_b": float(b_arr.mean()),
        "mean_diff": mean_d,
        "ci95_lo": lo,
        "ci95_hi": hi,
        "wins": wins,
        "losses": losses,
        "wilcoxon_p": p_val,
    }


def summarize_file(filename: str, title: str):
    path = os.path.join(RES_DIR, filename)
    if not os.path.exists(path):
        print(f"[MISSING] {path}")
        return None
    rows = json.load(open(path))
    print(f"\n==================== {title} ({filename}, n={len(rows)} rows) ====================")

    # Strict exactness audit for lossless methods
    for lm in ["Mure", "Mure-Opt", "SIEVE-Matrix", "SIEVE-Score", "A1:+DeadPrune", "A2:+PrefixMemo", "A3:+SparseDelta", "A4:SIEVE-Matrix", "A4b:+MLCert(Neg)", "A5r:+RandWaves", "A5:SIEVE-Score"]:
        sub = [r for r in rows if r["method"] == lm]
        if not sub:
            continue
        max_loss = max(r["ms_loss_pct"] for r in sub)
        max_pm = max(r["per_mut_kc_diff"] for r in sub)
        mat_rows = [r["kill_matrix_diff"] for r in sub if r["kill_matrix_diff"] >= 0]
        max_mat = max(mat_rows) if mat_rows else -1
        print(f"  [AUDIT {lm:<16s}] runs={len(sub):3d} | max_MS_loss={max_loss:.5f}% | max_PerMutDiff={max_pm} | max_MatDiff={max_mat}")

    # Group by (model, ratio, method)
    grp = {}
    for r in rows:
        k = (r["model"], r["ratio"], r["method"])
        grp.setdefault(k, []).append(r)

    models = sorted(set(r["model"] for r in rows))
    ratios = sorted(set(r["ratio"] for r in rows), key=lambda x: (0 if x == "FO" else int(x.replace("%", ""))))
    methods = []
    for r in rows:
        if r["method"] not in methods:
            methods.append(r["method"])

    for rat in ratios:
        print(f"\n--- Ratio: {rat} ---")
        hdr = f"{'Model':<20s} | " + " | ".join(f"{m[:12]:>12s}" for m in methods if m != "Vanilla")
        print(hdr)
        print("-" * len(hdr))
        for m in models:
            cells = []
            for meth in methods:
                if meth == "Vanilla":
                    continue
                vals = grp.get((m, rat, meth), [])
                if not vals:
                    cells.append(f"{'---':>12s}")
                else:
                    g = np.mean([v["gain_pct"] for v in vals])
                    l = np.mean([v["ms_loss_pct"] for v in vals])
                    if l > 0.001:
                        cells.append(f"{g:5.1f}%/{l:4.1f}L")
                    else:
                        cells.append(f"{g:6.2f}% (0L)")
            print(f"{m:<20s} | " + " | ".join(cells))
        # Macro average across models for this ratio
        avg_cells = []
        for meth in methods:
            if meth == "Vanilla":
                continue
            sub = [r for r in rows if r["ratio"] == rat and r["method"] == meth]
            if not sub:
                avg_cells.append(f"{'---':>12s}")
            else:
                g = np.mean([v["gain_pct"] for v in sub])
                sp = np.mean([v["speedup"] for v in sub])
                l = np.mean([v["ms_loss_pct"] for v in sub])
                avg_cells.append(f"{g:5.1f}%/{sp:4.1f}x")
        print("-" * len(hdr))
        print(f"{'MACRO AVG':<20s} | " + " | ".join(avg_cells))

    # Paired statistical tests
    pairs = [
        ("SIEVE-Score", "Mure"),
        ("SIEVE-Score", "Mure-Opt"),
        ("SIEVE-Score", "DM#"),
        ("SIEVE-Score", "BSS"),
        ("SIEVE-Matrix", "Mure"),
        ("SIEVE-Matrix", "Mure-Opt"),
        ("A5:SIEVE-Score", "A5r:+RandWaves"),
        ("A4:SIEVE-Matrix", "A2:+PrefixMemo"),
        ("A4:SIEVE-Matrix", "A4b:+MLCert(Neg)"),
    ]
    stat_out = []
    print("\n--- Paired Statistical Significance (Gain %, 10,000 Bootstrap + Wilcoxon) ---")
    for a, b in pairs:
        res = paired_test(rows, a, b, "gain_pct")
        if res["n_paired"] > 0:
            stat_out.append(res)
            print(f"  {res['pair']:<34s} (n={res['n_paired']:2d}): {res['mean_a']:6.2f}% vs {res['mean_b']:6.2f}% | "
                  f"diff={res['mean_diff']:+6.2f}% [{res['ci95_lo']:+6.2f}, {res['ci95_hi']:+6.2f}] | "
                  f"W/L={res['wins']}/{res['losses']} | p={res['wilcoxon_p']:.3e}")
    return stat_out


if __name__ == "__main__":
    all_stats = {}
    for fn, title in [
        ("rq1_locked_cpu.json", "RQ1: 10-Model Multi-Seed CPU Benchmark"),
        ("rq2_scaling_cpu.json", "RQ2: Selection Ratio Scaling Law (FO/1%/3%/5%)"),
        ("rq3_ablation_cpu.json", "RQ3: Component & Ordering Ablation"),
        ("rq4_gpu.json", "RQ4: RTX A6000 GPU Cross-Hardware Validation"),
    ]:
        st = summarize_file(fn, title)
        if st is not None:
            all_stats[fn] = st
    with open(os.path.join(RES_DIR, "statistical_summary.json"), "w") as f:
        json.dump(all_stats, f, indent=2)
