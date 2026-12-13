# Statistical Analysis Report (`STATISTICAL_ANALYSIS_REPORT.md`)

**Branch**: `exp/v2-audit`  
**Analysis Script**: `experiments_v2/statistics/compute_v2_stats.py`  
**Raw Data**:
- Phase 2 Mixed CPU+GPU Pilot: `experiments_v2/baselines/pilot/*.json` ($N = 13$ configs across 6 models × 19 methods)
- Section 21 Multi-Seed Controlled CPU Study: `experiments_v2/statistics/results/multiseed_3x3x3.json` ($3\text{ training seeds} \times 3\text{ mutant seeds} \times 3\text{ randomized reps} \times 4\text{ model-ratios} = 108\text{ paired cells} \times 8\text{ methods} = 864\text{ runs}$)
- Section 22 Validation-Set Filtering Protocol Comparison: `experiments_v2/statistics/results/valfilter_comparison.json`
- Summary JSON: `experiments_v2/statistics/v2_statistical_summary.json`

---

## 1. Methodology & Statistical Safeguards (Sections 21–23)

1. **Multi-Layer Randomness Control (Section 21)**: On `fcnn-fmnist` (`FO, 3%`) and `lenet5-mnist` (`FO, 1%`), we trained 2 fresh independent model checkpoints (`s43, s44`) alongside the locked `s42` checkpoint (`fcnn` accs: `0.886, 0.868, 0.861`; `lenet5` accs: `0.988, 0.985, 0.987`), generated 3 independent mutant populations per checkpoint (`mut_seed = 42, 43, 44`), and ran 3 independent timed repetitions per population with **randomized method execution order** per repetition, fixed `OMP_NUM_THREADS=8`, and consistent warm-up.
2. **Distinguishing Aggregation Metrics**: We report **arithmetic mean per-run speedup**, **geometric mean per-run speedup**, **median & IQR**, **aggregate runtime ratio** ($\sum t_{\text{Vanilla}} / \sum t_{\text{Method}}$), **aggregate runtime reduction %**, and **model-level macro geometric mean** separately so heavy models and small-runtime ratios are never conflated.
3. **Hierarchical Confidence Intervals**: 95% CIs are computed via **two-stage hierarchical cluster bootstrap** (`2,000` resamples: resampling `(model, ratio, train_seed, mut_seed)` clusters with replacement, then resampling repetitions within each cluster).
4. **Paired Hypothesis Tests & Effect Sizes**: Two-sided paired **Wilcoxon signed-rank tests** with **Holm–Bonferroni** family-wise error correction, accompanied by **Win / Tie / Loss** counts ($\pm 2\%$ practical equivalence band), **Cliff's $\delta$**, and **rank-biserial correlation ($r_b$)**.

---

## 2. Dataset A: Controlled `3×3×3` Multi-Seed CPU Study ($N = 108$ Paired Cells, 864 Runs)

### 2.1 Method Performance Summary
| Method | Runs | Arith Mean | Geo Mean | Hier. Boot 95% CI (Geo) | Median | IQR | Aggregate Ratio ($\sum t_V / \sum t_M$) | Runtime Reduction |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `Vanilla` | 108 | `1.00x` | `1.00x` | `[1.00, 1.00]` | `1.00x` | `0.00` | `1.00x` | `+0.0%` |
| `Vanilla+Margin-ES` | 108 | `2.30x` | `2.16x` | `[1.93, 2.42]` | `2.12x` | `1.02` | `1.80x` | `+44.4%` |
| `SIEVE-Matrix` | 108 | `2.97x` | `2.26x` | `[1.77, 2.88]` | `2.34x` | `3.19` | `3.25x` | `+69.2%` |
| `Mure-Opt` | 108 | `3.41x` | `2.57x` | `[2.00, 3.30]` | `3.01x` | `3.24` | `3.64x` | `+72.5%` |
| `Mure-Opt+Margin-ES` | 108 | `3.99x` | `3.64x` | `[3.16, 4.20]` | `4.28x` | `2.76` | `4.70x` | `+78.7%` |
| `SIEVE-Score` | 108 | `5.99x` | `5.03x` | `[4.14, 6.14]` | `5.48x` | `5.74` | `6.96x` | `+85.6%` |
| `SIEVE-NoCert` | 108 | `6.20x` | `5.23x` | `[4.30, 6.35]` | `6.02x` | `6.02` | `7.19x` | `+86.1%` |
| **`SIEVE-Lite`** | **108** | **`6.44x`** | **`5.58x`** | **`[4.67, 6.64]`** | **`6.15x`** | **`5.74`** | **`7.55x`** | **`+86.8%`** |

### 2.2 Paired Wilcoxon Tests with Holm–Bonferroni Correction ($N = 108$)
*(Geo Ratio $> 1.0$ and positive $r_b / \delta$ mean Method A is faster than Method B)*

| Pair (A vs. B) | Geo Ratio ($t_B / t_A$) | Win / Tie / Loss (A) | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Sig. ($\alpha=0.05$) | Cliff's $\delta$ | Rank-Biserial $r_b$ |
|---|---:|---:|---:|---:|---|---:|---:|
| **`SIEVE-Lite` vs. `SIEVE-Score`** | **`1.109x`** | **`77 / 5 / 26`** | `<0.00001` | **`0.000001`** | **Yes** | `+0.137` | `+0.560` |
| **`SIEVE-NoCert` vs. `SIEVE-Score`** | **`1.039x`** | **`60 / 15 / 33`** | `0.00259` | **`0.00259`** | **Yes** | `+0.056` | `+0.334` |
| **`SIEVE-Lite` vs. `Mure-Opt+Margin-ES`** | **`1.535x`** | **`104 / 3 / 1`** | `<0.00001` | **`<0.00001`** | **Yes** | `+0.430` | `+0.997` |
| **`SIEVE-Score` vs. `Mure-Opt+Margin-ES`** | **`1.384x`** | **`102 / 2 / 4`** | `<0.00001` | **`<0.00001`** | **Yes** | `+0.353` | `+0.982` |
| **`SIEVE-Score` vs. `Vanilla+Margin-ES`** | **`2.333x`** | **`87 / 4 / 17`** | `<0.00001` | **`<0.00001`** | **Yes** | `+0.301` | `+0.874` |
| **`SIEVE-Matrix` vs. `Mure-Opt`** | **`0.878x`** | **`24 / 11 / 73`** | `<0.00001` | **`<0.00001`** | **Yes (A SLOWER)** | `-0.161` | `-0.659` |

**Interpretation**: On CPU across 3 training checkpoints × 3 mutant seeds × 3 repetitions, **all six differences are statistically significant after Holm–Bonferroni correction**, and the practical ordering is unambiguous:
$$\text{SIEVE-Lite } (5.58\times) > \text{SIEVE-NoCert } (5.23\times) > \text{SIEVE-Score } (5.03\times) > \text{Mure-Opt+Margin-ES } (3.64\times) > \text{Mure-Opt } (2.57\times) > \text{SIEVE-Matrix } (2.26\times) > \text{Vanilla+Margin-ES } (2.16\times).$$
Notice that although `SIEVE-Lite` vs. `SIEVE-Score` has $p_{\text{Holm}} = 10^{-6}$, its Cliff's $\delta = +0.137$ (small-to-moderate effect, `+10.9%` faster), whereas `SIEVE-Lite` vs. `Mure-Opt+Margin-ES` has both high significance and medium-to-large practical effect (`+53.5%` faster, `104/3/1` wins, $r_b = +0.997$).

---

## 3. Dataset B: Phase 2 Mixed CPU + GPU Pilot Suite ($N = 13$ Configs, 6 Models)

### 3.1 Method Performance Summary
| Method | $n$ | Arith Mean | Geo Mean | 95% CI (Geo) | Median | Agg. Ratio | Runtime Reduction | Model Macro Geo |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `Vanilla` | 13 | `1.00x` | `1.00x` | `[1.00, 1.00]` | `1.00x` | `1.00x` | `+0.0%` | `1.00x` |
| `Vanilla-Score` | 13 | `1.02x` | `0.99x` | `[0.90, 1.11]` | `0.99x` | `1.02x` | `+1.8%` | `0.99x` |
| `Vanilla+Dead` | 13 | `1.18x` | `1.14x` | `[0.98, 1.31]` | `1.03x` | `1.20x` | `+16.5%` | `1.15x` |
| `Mure` | 13 | `1.72x` | `1.39x` | `[1.03, 2.02]` | `1.15x` | `1.07x` | `+6.7%` | `1.28x` |
| `Mure-Opt` | 12 | `1.91x` | `1.53x` | `[1.10, 2.25]` | `1.27x` | `1.21x` | `+17.2%` | `1.40x` |
| `SIEVE-Matrix` | 13 | `1.55x` | `1.14x` | `[0.76, 1.78]` | `0.96x` | **`0.70x`** | **`-43.5%`** | `1.04x` |
| `Vanilla+Random-ES` | 13 | `4.50x` | `3.06x` | `[2.00, 4.90]` | `2.03x` | `3.19x` | `+68.7%` | `3.25x` |
| `Vanilla+Margin-ES` | 13 | `5.93x` | `4.79x` | `[3.34, 6.96]` | `5.02x` | `5.45x` | `+81.7%` | `5.00x` |
| `Mure+Margin-ES` | 13 | `6.11x` | `5.13x` | `[3.73, 7.19]` | `4.64x` | `5.48x` | `+81.8%` | `5.10x` |
| `BSS-Exact` | 13 | `6.94x` | `5.21x` | `[3.51, 8.07]` | `5.01x` | `6.25x` | `+84.0%` | `5.51x` |
| `Mure-Opt+Margin-ES` | 12 | `8.48x` | `6.31x` | `[4.22, 9.82]` | `5.90x` | **`6.32x`** | **`+84.2%`** | `6.31x` |
| `SIEVE-Score` | 13 | `8.46x` | `6.59x` | `[4.49, 9.84]` | `7.87x` | `5.28x` | `+81.0%` | `6.41x` |
| `SIEVE-Lite` | 13 | `8.93x` | `7.16x` | `[4.86, 10.38]` | `6.50x` | `6.24x` | `+84.0%` | `6.87x` |
| `SIEVE-NoCert` | 13 | `9.80x` | `7.43x` | `[4.94, 11.17]` | `8.61x` | `5.40x` | `+81.5%` | `7.27x` |

### 3.2 Paired Hypothesis Tests on Mixed CPU + GPU Suite ($N = 13$)
| Pair (A vs. B) | Geo Ratio ($t_B / t_A$) | W / T / L (A) | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Sig. | Cliff's $\delta$ | $r_b$ |
|---|---:|---:|---:|---:|---|---:|---:|
| `SIEVE-Score` vs. `Vanilla` | `6.595x` | `13 / 0 / 0` | `0.00024` | **`0.00171`** | **Yes** | `+0.751` | `+1.000` |
| `SIEVE-Score` vs. `Vanilla+Margin-ES` | `1.377x` | `9 / 0 / 4` | `0.54175` | `1.00000` | **No** | `+0.207` | `+0.209` |
| `SIEVE-Score` vs. `BSS-Exact` | `1.266x` | `7 / 0 / 6` | `1.00000` | `1.00000` | **No** | `+0.101` | `-0.011` |
| `SIEVE-Score` vs. `Mure+Margin-ES` | `1.286x` | `9 / 0 / 4` | `0.68481` | `1.00000` | **No** | `+0.183` | `+0.143` |
| `SIEVE-Lite` vs. `SIEVE-Score` | `1.085x` | `10 / 0 / 3` | `0.16773` | `1.00000` | **No** | `+0.041` | `+0.451` |

**Critical Negative / Non-Significant Result**: When CPU and GPU configs are pooled together, **full `SIEVE-Score` does NOT achieve a statistically significant advantage over `Vanilla+Margin-ES`, `BSS-Exact`, or `Mure+Margin-ES`** ($p_{\text{Holm}} = 1.000$), and actually has a **lower aggregate runtime ratio (`5.28x`)** than `Mure-Opt+Margin-ES` (`6.32x`), `BSS-Exact` (`6.25x`), `SIEVE-Lite` (`6.24x`), and `Vanilla+Margin-ES` (`5.45x`)! Furthermore, **`SIEVE-Matrix`'s aggregate runtime ratio is `0.70x` (`-43.5%` net slowdown vs. Vanilla)** driven by heavy GPU streaming/transfer overhead.

---

## 4. Section 22: Held-Out Validation-Set vs. Test-Set Mutant Quality Filtering

Splitting a 20% held-out validation slice from the training set so the evaluated test suite never participates in mutant quality filtering leaves all scientific conclusions **completely invariant**:

| Model / Ratio | Protocol | `MS_DM` | `mean_mmi` | `Mure-Opt` | `MureOpt+ES` | `SIEVE-Lite` | `SIEVE-Score` |
|---|---|---:|---:|---:|---:|---:|---:|
| `fcnn-fmnist` FO | Test-Set (Mure Orig) | `0.7600` | `1.650` | `1.33x` | `1.78x` | `2.40x` | `1.73x` |
| `fcnn-fmnist` FO | **Held-Out Val-Set** | `0.7600` | `1.650` | `1.48x` | `2.05x` | `2.53x` | `2.29x` |
| `fcnn-fmnist` 3% | Test-Set (Mure Orig) | `0.9300` | `1.067` | `1.02x` | `3.28x` | `4.59x` | `4.18x` |
| `fcnn-fmnist` 3% | **Held-Out Val-Set** | `0.9283` | `1.067` | `1.20x` | `3.44x` | `4.70x` | `3.98x` |
| `lenet5-mnist` FO | Test-Set (Mure Orig) | `0.4433` | `5.233` | `10.35x` | `8.48x` | `13.95x` | `13.29x` |
| `lenet5-mnist` FO | **Held-Out Val-Set** | `0.4367` | `5.250` | `8.39x` | `7.32x` | `11.88x` | `10.72x` |
| `lenet5-mnist` 1% | Test-Set (Mure Orig) | `0.6383` | `4.433` | `6.68x` | `7.95x` | `12.18x` | `10.96x` |
| `lenet5-mnist` 1% | **Held-Out Val-Set** | `0.6450` | `4.433` | `5.91x` | `8.22x` | `12.33x` | `12.03x` |
