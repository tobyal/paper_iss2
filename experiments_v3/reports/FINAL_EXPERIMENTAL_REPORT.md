# Final Experimental Report (v3 Core Verification & Convergence Study)

- **Branch**: `exp/v3-core-verify` (built cleanly atop `exp/v2-audit`; historical `main`, `results/`, and `experiments_v2/` remain 100% unmodified)
- **Deliverable Reports**:
  - `experiments_v3/reports/P0_RELIABILITY_REPORT.md`
  - `experiments_v3/reports/P1_FAIR_BASELINE_REPORT.md`
  - `experiments_v3/reports/P2_PHASEB_BOTTLENECK_REPORT.md`
  - `experiments_v3/reports/P3_SURVIVAL_METHODS_REPORT.md`
  - `experiments_v3/reports/P4_ADAPTIVE_POLICY_REPORT.md`
  - `experiments_v3/reports/P5_COMPREHENSIVE_REPORT.md`
  - `experiments_v3/reports/FINAL_EXPERIMENTAL_REPORT.md` *(this document)*

---

## Executive Summary of Verified Empirical Findings

Across **148 comprehensive P5 benchmarks (888/888 exact, `D_diff = 0`)**, **14 fair-baseline + 8-factor P1 control benchmarks**, **26 P2 bottleneck profiles**, **19 P3 surviving-class experiments**, **16 P4 generalization runs**, and **4 P0 reliability/correctness audits**, we rigorously verified every core hypothesis without presupposition, retaining all negative results and edge cases transparently.

---

## Direct, Evidence-Based Answers to the 10 Mandatory Core Questions

### Q1. Does `SIEVE-Lite` still hold a clear advantage under the strictest fair baseline?
**No — once `Mure-Opt+Margin-ES` shares the same universal engineering optimizations (`Mure-Opt+Margin-ES-Optimized`), they are algorithmically identical (`~1.00×` parity).**
- In P1, giving `Mure-Opt+Margin-ES-Optimized` identical Single-Pass Global Prefix Caching (`<=300 MB`), Single-Patch-Per-Mutant execution, margin ordering, wave schedule `(2,6,20)`, and batch size collapsed the v2 `1.55×` gap to a geometric mean ratio of **`1.048×` across 8 CPU configs** (`0.944×–1.139×`) and **`1.061×` across 6 GPU configs** (`0.711×–1.312×`), with the ~5% residual attributable strictly to fine-grained per-batch `perf_counter()` instrumentation hooks inside the control engine.
- **On GPU**, CPU-cached `SIEVE-Lite` (`4.60×` P5 GPU main geomean) is actually **beaten** by direct recomputation `Vanilla+Margin-ES` (`5.44×`), GPU-resident `Mure-GPU+Margin-ES(1GB)` (`6.16×`), and our v3 `SIEVE-Adapt` (`6.47×`, `p_holm < 1e-6`, `29/1/5`).

### Q2. What genuine technical contributions does our work have independent of Mure?
Three verified, independent, lossless technical contributions stand up under the strictest fair audit:
1. **Boundary-First Margin-Ordered Class-Wise Exact Early Stopping + Fast Wave Scheduling `(2,6,20)` (P1 `F2+F3+F7`)**: Completely independent of Mure's prefix memoization. Cuts evaluated inputs `2×–185×`, yielding **`4.92×` CPU / `5.44×` GPU** standalone (`Vanilla+Margin-ES`) and **`4.22×` CPU / `4.55×` GPU** multiplicative speedup on top of `Mure-Opt` (`69/0/0` CPU, `35/0/0` GPU, `p_holm < 1e-6`), including **`27×–33×`** on `rnn-imdb` where Mure achieves only `1.16×`. Fast wave scheduling `(2,6,20)` independently adds `1.4×–11.8×` over batch-first early stopping.
2. **Selective GPU-Resident Prefix Memoization (P3.3 / `SIEVE-Adapt` GPU)**: Micro-calibrates per-layer suffix savings (`~10ms`) online to eliminate PCIe transfers (`55%–67%` of GPU runtime!) by keeping deep compact cuts strictly GPU-resident within VRAM budget while directly recomputing early/cheap layers. Beats CPU-cached `SIEVE-Lite` by **`1.41×` on GPU main (`29/1/5`, `p_holm < 1e-6`)** and **`1.77×` on GPU hard-to-kill (`5/0/0`)**, and beats `Mure-GPU+Margin-ES(1GB)` by **`1.18×` (`+12.7%` agg, `5/0/0`) on GPU hard-to-kill** and **`1.05×` (`+8.0%` agg, `21/1/13`) on GPU main**.
3. **On-Demand Column-Restricted Subspace Certification (P3.2) & Cross-Mutant Shared-Suffix Batching (`CMSB+Grouped`, P3.1)**: Tightens Lipschitz bounds by **`2.78×–4.06×`** (`FN=0, FP=0`), skipping up to **`98.8%`** of Phase B surviving inputs on hard-to-kill CPU models for **`1.20×–2.27×` net Phase B speedup** (incl. oracle build); `CMSB+Grouped` cuts Phase B forward calls `5.9×–18.9×` for **`1.22×–1.51×` CPU Phase B speedup** (`5/5`, `exact_diffs=0`).

### Q3. Are Margin Ordering and Class-Wise Early Termination alone sufficient as the core method?
**Partially — they form the indispensable core (`4.92×` CPU / `5.44×` GPU alone), but they are NOT sufficient on low-MS / hard-to-kill suites or Conv-heavy CPU models:**
- On **CPU Hard-to-Kill (`n=9`)**, `Vanilla+Margin-ES` drops to **`1.42×`** whereas combining it with Single-Pass Prefix Memoization (`SIEVE-Lite` `8.04×`) and Lazy Subspace Cert (`SIEVE-Adapt` `8.30×`) delivers a **`5.84×`** additional speedup (`9/0/0`, `p_holm = 0.039`).
- On **CPU Main Conv models**, `Vanilla+Margin-ES` gets only `4.28×` (`lenet5-mnist`) and `11.61×` (`lenet5-emnist`) vs **`21.33×` and `38.19×`** when combined with Single-Pass In-RAM Prefix Memoization.
- On **GPU Hard-to-Kill (`n=5`)**, `Vanilla+Margin-ES` gets `3.12×` vs **`4.77×`** (`1.53×` faster, `5/0/0`) with Selective GPU-Resident Prefix Memoization.
- Therefore, the true optimal core is **Margin-Ordered Wave Early Stopping + Hardware-Matched Prefix Caching** (In-RAM Single-Pass/Single-Patch on CPU; Budgeted GPU-Resident Selective Prefix on GPU).

### Q4. Is Phase B truly the primary remaining computational bottleneck?
**It depends strictly on hardware (P2):**
- **Yes on CPU**: On `fcnn-fmnist` and `lenet5-mnist` (`FO` and hard suites), **`PhB-Surviving` accounts for `54.2%–78.1%` of total wall-clock time** (`94.2%–98.8%` of Phase B entrants are genuinely unkillable, `PhB-Killed <= 2.1%`), with oracle certification ceiling `LB(Cert) = 2.18×–4.57×` vs near-saturated ordering `LB(Order) = 1.04×–1.33×`. *(Exception: `rnn-imdb` has `MS = 1.000`, so `Orig Eval = 87.7%` is the Amdahl floor.)*
- **No on CPU-Cached GPU (`SIEVE-Lite`), Yes after GPU-Resident Caching**: Under v2's CPU-cached GPU `SIEVE-Lite`, **`Preproc+Cache` + PCIe transfers account for `54.6%–67.1%`** on `resnet10` (larger than `PhB-Surviving = 13.1%–30.8%`). Once GPU-resident prefix eliminates PCIe transfers, `PhB-Surviving` (`19%–46%`) becomes the primary bottleneck on FO and hard-to-kill GPU suites.

### Q5. Can surviving-class verification achieve substantial speedup via new lossless mechanisms?
**Moderate, architecture-dependent gains (`1.18×–2.27×` on Phase B), NOT order-of-magnitude gains across all models (P3):**
- **`Subspace-Col` Certification (P3.2)**: Real net Phase B win of **`1.17×–2.22×`** (incl. `11–25ms` oracle) on shallow/medium CPU models (`FCNN`, `LeNet-5`), rescuing `SIEVE-Lite` on CPU hard-to-kill suites (`8.30×` vs `8.04×` / `Mure-Opt 8.11×`). **Negative on deep GPU CNNs** (`0.35×–0.67×` due to `4.8–5.0s` 2D-DFT oracle cost).
- **`CMSB+Grouped` Multi-Mutant Batching (P3.1)**: Consistent **`1.22×–1.51×` Phase B speedup** on CPU (`5/5` wins, `exact_diffs=0`), modest `1.06×–1.17×` on `resnet10`/`vit` GPU, negative `0.87×` on `mobilenetv2`.
- **`torch.vmap` (P3.1)** and **`ReLU-Active Lookahead` (P3.2)**: **Negative / dominated results** (`0.22×–0.69×` for `vmap` across 10/10 runs) — discarded cleanly.
- **Selective GPU-Resident Prefix (P3.3)**: Largest practical GPU Phase B gain — **`2.0×–7.9×`** over CPU-cached Phase B by eliminating PCIe transfers and early-layer over-caching.

### Q6. Are Lipschitz Certification, Sparse Delta, and Zero Delta worth keeping?
**Not in the default unconditional pipeline (as in v1/v2 `SIEVE-Score`), where they actively degrade performance (`10.58×` vs `SIEVE-Lite 11.32×` on CPU; `3.19×` vs `6.47×` on GPU) AND introduce cuDNN sparse-conv floating-point divergence (`K_diff = 1/300,000` on `resnet10 FO`, eliminated only via `+0.020%` online fallback in P0.2):**
- **Sparse-Delta Conv2d**: **Drop by default.** Causes `3.46e-5` cuDNN Winograd vs Direct kernel divergence without net speedup on modern BLAS/cuDNN.
- **Upfront Global Lipschitz Certification**: **Drop by default.** Too loose (`L_suf > 1000` on deep CNNs) and too expensive (`4.8s` oracle build on `resnet10`).
- **On-Demand Column-Restricted Subspace Certification + Zero-Delta**: **Keep ONLY as an optional, lazily triggered CPU module** gated strictly to shallow/medium CPU models (`num_nodes <= 12`, `N >= 2000`) when observed Phase A survival is high (`pb_surv_frac >= 0.45`, hard-to-kill regime), where it adds `+1.17×–2.22×` Phase B speedup with zero cost on standard/high-MS/GPU runs.

### Q7. Do CPU and GPU require fundamentally different execution strategies?
**YES — decisively proven across P0.3, P1, P2, P3, P4, and P5:**
- **CPU**: Memory bandwidth is local RAM, while Conv/MLP compute is expensive; **Single-Pass In-RAM Prefix Caching (`<=300 MB`) + Single-Patch-Per-Mutant** delivers **`11.32×–11.35×` geomean** (`21×–38×` on `LeNet-5`), beating direct recompute `Vanilla+Margin-ES` (`4.92×`) by `2.31×`.
- **GPU**: GPU compute is fast while **CPU↔GPU PCIe transfers (`6.2s–23.9s`) and repeated CPU→GPU weight patching (`20.7s–23.0s`) dominate**. Any CPU-cached prefix (`Mure-Opt 0.22×–0.38×`, `SIEVE-Lite 4.60×`) is severely penalized! GPU **MUST** keep prefix caches **strictly GPU-resident within VRAM budget** (`Mure-GPU+Margin-ES(1GB)` `6.16×`, `SIEVE-Adapt` `6.47×`, `4.77×` on GPU hard-to-kill) and disable certification completely.

### Q8. Does the adaptive strategy (`SIEVE-Adapt`) stably outperform the best fixed strategy?
**Nuanced, honest verdict — YES on GPU Hard-to-Kill and across cross-hardware workloads, MARGINAL/MIXED against the best single-device fixed strategy:**
- **Across combined CPU + GPU workloads**: YES — no single fixed strategy wins both CPU and GPU (`SIEVE-Lite` wins CPU `11.32×` but drops to `4.60×` on GPU; `Mure-GPU+Margin-ES(1GB)` is strong on GPU `6.16×` but GPU-only), whereas `SIEVE-Adapt` achieves **`11.35×` CPU Main, `8.30×` CPU Hard, `6.47×` GPU Main, and `4.77×` GPU Hard** in one unified zero-leakage system (`888/888` exact!).
- **Within CPU alone**: `SIEVE-Adapt` (`11.35×`) is statistically indistinguishable from `SIEVE-Lite` (`11.32×`, ratio `1.00×`, `p_holm = 0.053` NS) on main suites and slightly ahead on CPU hard-to-kill (`8.30×` vs `8.04×` / `Mure-Opt 8.11×`, NS). Raising the CPU lazy-cert survival gate from `0.15` to `0.45` eliminates the tiny `2%` overhead on moderate-MS suites (`fcnn`/`lenet5-emnist`) while retaining the hard-to-kill win!
- **Within GPU alone**: On the full 35-config P5 GPU Main suite (`5` architectures), `SIEVE-Adapt` (`6.47×`, `+84.05%` agg) edges out `Mure-GPU+Margin-ES(1GB)` (`6.16×`, `+82.66%` agg, ratio `1.05×`, `21/1/13`, `p_holm = 0.090` NS) and cleanly sweeps **5/5 GPU Hard-to-Kill architectures (`4.77×` vs `4.04×`, `1.18×`)**; however, in the smaller 7-config P4 GPU suite (`p4_adaptive_gpu.json`), `Mure-GPU+Margin-ES(1GB)` (`7.60×`) beat `SIEVE-Adapt` (`6.66×`) due to one single-mutant `mmi=4` edge case (`resnet10 r1 s43`). Thus `SIEVE-Adapt` does **not** achieve statistically significant dominance over `Mure-GPU+Margin-ES(1GB)` on every GPU workload (`p_holm = 0.090`), though it is consistently competitive and strongest on hard-to-kill and early-layer GPU workloads.

### Q9. Under what conditions does our method outperform Mure, and where does it still fall short?
- **Strong Wins over `Mure` / `Mure-Opt` / `Mure-Opt-GPU`**:
  - **All standard moderate-to-high-MS suites (`N >= 2,500`)**: **`4.22×` faster than `Mure-Opt` on CPU (`69/0/0`, `p_holm < 1e-6`)** and **`4.55×` faster than `Mure-Opt-GPU-Res(2GB)` on GPU (`35/0/0`, `p_holm < 1e-6`)**, while using **3×–17× less GPU VRAM** (`188–1297 MB` vs `2626–3846 MB`).
  - **Early-layer / high-mutation-ratio / RNN workloads** (`rnn-imdb`, `3%`, `5%`, `MobileNetV2`, `ResNet-18`): Prefix reuse collapses for Mure (`1.12×–1.58×`), while Margin-ES maintains **`4.8×–38×`** speedups.
  - **GPU Hard-to-Kill suites (`n=5`)**: **`2.17×` faster** than `Mure-Opt-GPU-Res(2GB)` (`4.77×` vs `2.19×`, `5/0/0`).
- **Remaining Limitations / Regimes Where Mure Still Wins or Matches**:
  1. **Small test suites (`N <= 1,000`) with low MS (`MS <= 0.46`)**: `Mure-Opt` beats `SIEVE-Lite`/`Adapt` by **`1.7×–2.5×`** (`lenet5 N=500/1000`: `9.53×/10.12×` vs `3.82×/5.92×`; `mobilenetv2 N=1000`: `2.52×` vs `1.03×`) because wave/sorting/calibration overhead exceeds the few inputs saved!
  2. **Very low-MS CPU hard-to-kill suites (`MS ≈ 0.24–0.55`)**: `SIEVE-Lite` (`8.04×`) matches/trails `Mure-Opt` (`8.11×`, `0.99×`), and `SIEVE-Adapt` offers only a modest `1.02×` edge (`8.30×`, NS).
  3. **Single-shot test-set filtering workflows (P0.4 Scenario 3)**: When mutants are quality-filtered directly on the single target test suite, reusing filter-time predictions costs `0.002–0.021s`, making post-hoc acceleration unnecessary.
  4. **Full Kill-Matrix (`K`) downstream tasks**: Early stopping applies strictly to class-level exact mutation score (`D`, `MS_DM`, `MS_classic`), NOT full `[M, N]` kill matrix reconstruction.

### Q10. Final Method Convergence Verdict: Retain, Simplify, or Develop New?
**SIMPLIFY AND CONVERGE around a clean, hardware-aware two-mode core — drop the v1/v2 dead weight!**

Specifically, based on all v3 empirical evidence, we recommend **retiring** the bloated v1/v2 `SIEVE-Score` stack (unconditional upfront global Lipschitz oracle, progressive non-cut cert, sparse-delta conv2d, and CPU-cached GPU streaming) and **converging on a lean, 100%-exact, mechanistically transparent design (`SIEVE-v3 / SIEVE-Adapt`)** with just **three clean pillars**:
1. **Universal Core**: Dead-Input Pruning + Ascending Original-Margin Ordering + Fast Wave Schedule `(2, 6, 20)` + Exact Class-Wise Retirement + Coverage Invariant (`D_diff = 0`).
2. **Hardware-Matched Prefix Organization**:
   - **CPU**: Single-Pass In-RAM Prefix Cache (`<=300 MB`) + Single-Patch-Per-Mutant Execution (`= SIEVE-Lite / Mure-Opt+Margin-ES-Optimized`), with a direct `Mure-Opt` dense fallback when `N <= 1,000`.
   - **GPU**: VRAM-Budgeted **GPU-Resident Selective Prefix Memoization** (zero CPU-RAM PCIe bounce, zero certification).
3. **Optional Hard-to-Kill CPU Survival Accelerator**: Lazily activated **only** when `device == cpu`, `num_nodes <= 12`, `N >= 2000`, and observed post-Phase-A survival `pb_surv_frac >= 0.45`: **Column-Restricted Subspace Certification (`L_sub <= 25`)** (and optionally `CMSB+Grouped` batching for `G >= 8`).

This converged method is **simpler, cleaner, 100% element-wise exact (`888/888`, `D_diff = 0`, zero sparse-conv FP32 risk), 3×–17× more VRAM-efficient than GPU Mure-Opt, and delivers `11.35×` CPU Main / `8.30×` CPU Hard / `6.47×` GPU Main / `4.77×` GPU Hard geomean speedups across 9 diverse architectures**.
