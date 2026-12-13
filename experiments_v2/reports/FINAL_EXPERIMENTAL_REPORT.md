# SIEVE DNN Mutation Testing: Final Experimental Synthesis & Technical Audit Report (`FINAL_EXPERIMENTAL_REPORT.md`)

**Branch**: `exp/v2-audit` (historical v1 `main` @ `0a4a3f0` and `results/` preserved untouched)  
**Companion Reports**:
1. [`CODE_AUDIT_REPORT.md`](./CODE_AUDIT_REPORT.md)
2. [`EXPERIMENT_PLAN.md`](./EXPERIMENT_PLAN.md)
3. [`BASELINE_IMPLEMENTATION_REPORT.md`](./BASELINE_IMPLEMENTATION_REPORT.md)
4. [`EXACTNESS_AUDIT_REPORT.md`](./EXACTNESS_AUDIT_REPORT.md)
5. [`MECHANISM_ANALYSIS_REPORT.md`](./MECHANISM_ANALYSIS_REPORT.md)
6. [`ABLATION_REPORT.md`](./ABLATION_REPORT.md)
7. [`SCALABILITY_REPORT.md`](./SCALABILITY_REPORT.md)
8. [`STATISTICAL_ANALYSIS_REPORT.md`](./STATISTICAL_ANALYSIS_REPORT.md)

---

## 1. Objective Answers to the Six Mandatory Acceptance Questions

### Q1: Does SIEVE truly preserve full target decision consistency ($D \in \{0,1\}^{|M| \times C}$ and $K \in \{0,1\}^{|M| \times N}$)?
- **In v1 code: NO.** Our audit deterministically reproduced two genuine soundness/completeness bugs: (a) GPU Streaming Phase B capped wave sizes to `batch_size`, dropping tail inputs past `28 + 96 + 3*batch_size` (`MS_DM = 0.000` vs. `0.500` on `N = 700, bs = 128` counterexample); (b) DAG progressive Lipschitz certification enabled 5 non-cut nodes on `ResNet-10`, producing `10/10` False Negatives on a natural 6-node residual DAG counterexample.
- **After v2 repairs under strict IEEE-754 FP32 (`allow_tf32 = False, cudnn.deterministic = True`): YES for $D$ (`100%`), and `99.9997%–100%` for $K$ with one documented ULP-level caveat.** Across **`1,774 / 1,774`** saved lossless runs (including all 44 re-verified stdout-reconstructed points, all 13 pilot configs, all 864 multi-seed runs, and `ResNet-18`/`VGG-11-BN`), **`class_matrix_diff = 0 (FP = 0, FN = 0)`** and **`kill_matrix_diff = 0`**. However, forensic testing on `resnet10-cifar10 FO` under `3_+SparseDelta` caught **1 single-cell Kill-Matrix discrepancy (`1 / 300,000`, `D_diff = 0`)** where manual BatchNorm vs. cuDNN `F.batch_norm` flipped a **2-ULP tie (`margin = 9.54 × 10⁻⁷`)**. Under default GPU TF32, 10-bit Conv2d drift caused `23 / 2,748,000` cell flips (eliminated completely either by disabling TF32 at `0–8%` cost on `SIEVE-Score` or by a `tau = 0.01` margin fallback at `<= 0.091%` fallback rate).

### Q2: Does SIEVE outperform simple combinations of Mure / Mure-Opt + exact class-wise early stopping?
- **Hardware- and Variant-Dependent — NO for full `SIEVE-Score` vs. simpler `SIEVE-Lite` or GPU-resident `Mure+Margin-ES`; YES for `SIEVE-Lite` on CPU.**
  - **On CPU (`3×3×3` multi-seed, $N = 108$ cells, 864 runs)**:
    - **`SIEVE-Lite`** (dead pruning + margin ordering + class retirement + unified single-pass In-RAM prefix cache, **NO sparse delta, NO certification**) achieves **`5.58x` geo mean (`7.55x` aggregate)**, significantly outperforming **`Mure-Opt+Margin-ES`** (`3.64x` geo, `104/3/1` wins, $p_{\text{Holm}} < 10^{-6}, r_b = +0.997$) AND significantly outperforming **full `SIEVE-Score`** (`5.03x` geo, `77/5/26` wins, $p_{\text{Holm}} = 10^{-6}, r_b = +0.560$)!
  - **On GPU (standard CNNs & ViT)**:
    - Full `SIEVE-Score` (CPU-cached) gets **`2.22x–4.43x`**, which **LOSES** to simple **`Vanilla+Margin-ES`** (`5.02x–7.93x` on `mobilenetv2 FO`, `resnet10 FO`, `vit FO`, `ResNet-18 1%`, `VGG-11-BN FO/1%`) and **LOSES BY 2.2×–6.6×** to **`Mure-GPU+Margin-ES` / `SIEVE-Hybrid-GPU`** (`7.63x–20.32x` using only `152–1,707 MB` VRAM)!
  - **In Mixed CPU+GPU Pilot ($N = 13$ configs)**: Full `SIEVE-Score` shows **no statistically significant advantage** over `Vanilla+Margin-ES` ($p_{\text{Holm}} = 1.00$), `BSS-Exact` ($p_{\text{Holm}} = 1.00$), or `Mure+Margin-ES` ($p_{\text{Holm}} = 1.00$).
  - **Full Kill-Matrix Mode (`SIEVE-Matrix` vs. `Mure-Opt`)**: `SIEVE-Matrix` is **significantly SLOWER** than `Mure-Opt` (`0.878x`, `24/11/73` W/T/L, $p_{\text{Holm}} < 10^{-6}$ on CPU; `0.18x–0.78x` vs Vanilla on GPU CNNs including `ResNet-18` and `VGG-11-BN`!).

### Q3: Which exact mechanisms drive SIEVE's speedup, and what is each component's independent & interactive contribution?
Leave-One-Out (LOO) ablations across 7 CPU & GPU configs establish a sharp hierarchy:
1. **Three True Pillars**:
   - **Class-wise Early Retirement** (`LOO_-ClassRetirement`: `+163%` to `+575%` slower).
   - **Margin Ordering** (`LOO_-MarginOrdering`: `+68%` to `+228%` slower) — achieves near-Oracle witness discovery (`median rank = 1.0–2.0`, `Disc@28 = 97.6%–100%`, within `0.001–0.003` of Oracle across all 13 configs!).
   - **Dead-Input Pruning** (`LOO_-DeadPruning`: `+107%` to `+395%` slower on models with `11%–21%` error!) — exhibits a **massive positive interaction** with Margin Ordering because misclassified inputs have the smallest margins and clog Wave 0 if not pruned first.
2. **Hardware-Conditional Pillar**:
   - **Prefix Memoization** (`+183%` to `+532%` speedup contribution on CPU `lenet5`), **ONLY helps on GPU if kept GPU-resident** (`Mure-GPU+Margin-ES` / `SIEVE-Hybrid-GPU` cuts memcpy by `22×–316×`); CPU-resident prefix caching on GPU actually **slows down** `mobilenetv2 FO` (`-16.7%`) and `resnet10 1%` (`-38.0%`)!
   - **Memory-Aware Streaming**: essential for heavy CNNs (`8.0×–15.4×` real OS RSS reduction: `25.2 GB → 2.4 GB` on `resnet10`; `+194%` speedup over ForceRAM on `mobilenetv2 FO`).
3. **Neutral or Net-Negative Components in Default Mode**:
   - **Lipschitz Certification**: `0%` certified inputs on `MobileNetV2`, `ResNet-10`, `ResNet-18`, `ViT`, `RNN`; slows `resnet10 1%` by **`2.48×`** (`2.35s` wasted SVD preprocessing!) and slows `fcnn`/`lenet5` normal workloads by `6%–30%`. Positive **ONLY** on hard-to-kill/surviving shallow CNN mutants (`+18%–50%` over `SIEVE-NoCert`).
   - **Sparse-Delta & Zero-Delta Propagation**: slows `resnet10 1%` by **`2.18×`** (`-54.2%` when removed) and slows `SIEVE-Matrix` below `Mure-Opt` on small FCNN/LeNet and GPU CNNs.
   - **Adaptive Multi-Wave `(2, 6, 20)`**: outperformed by simple **fixed waves of `16–32`** (`11.23x` vs `8.85x` on `lenet5 FO`; `13.71x` vs `10.86x` on `lenet5 1%`).

### Q4: Is high-mutation-rate acceleration mainly driven by mutation score saturation?
- **YES — BOTH prefix reuse collapse AND mutation score saturation act together, with MS saturation driving the majority of high-ratio ES gains.**
  - **Section 9 Proof**: Latency-weighted prefix reuse collapses following the exact hypergeometric distribution (`40%–66%` at `FO` $\to$ `0.0%–1.3%` at `2%–5%` on CNNs/FCNN/RNN). Meanwhile, quality filtering silently wipes out `GF` & `NAI` (`0%` acceptance at $\ge 1\%$ on `mobilenetv2`/`resnet10`) and fails completely (`0%` acceptance) at `5%` on `mobilenetv2`.
  - **Section 11 Exp B Proof**: Holding mutation location **strictly fixed** (zero change in prefix reuse!) and sweeping `GF std_dev` (`0.02 → 1.00`, raising `MS_DM` from `0.181 → 0.838`) drives `SIEVE-Score` monotonically from **`5.49x → 10.57x`** while `Mure-Opt` stays flat (`~8–9x`).
  - **Section 10 Proof**: Under margin ordering, `96%–100%` of remaining evaluations on non-saturated configs go to surviving classes (`EvalAll ≈ 1 - MS_DM`), proving that ES speedup scales inversely with $(1 - MS_{DM})$ — hence skyrockets as $MS_{DM} \to 1$.

### Q5: Does SIEVE remain effective on hard-to-kill mutants, low mutation scores, and low early-stopping opportunity?
- **NO vs. `Mure-Opt`, YES (partially) vs. `Mure-Opt+Margin-ES` on shallow CNNs where certification activates.**
  - On **100%-surviving (`MS = 0.000`) and low-MS (`0.06–0.18`) mutants (Exp E)**: **`Mure-Opt` beats ALL early-stopping methods** (`10.39x` vs. `8.12x` on `lenet5 MS=0`; `1.36x–1.77x` vs. `0.71x–1.34x` on `fcnn`).
  - On **purely late-layer mutants (Exp A)** and **small test suites ($N \le 1,000$, Sec. 15)** or **high-margin test suites (Exp F, `MS = 0.006`)**: `Mure-Opt` (`4.23x–21.70x`) beats ES methods, and on `fcnn HighMargin_2500` (`N=2500, MS=0.006`), `SIEVE-Score` is **slower than Vanilla (`0.60x`)**.
  - **Sole Positive Niche for Certification**: On hard-to-kill / surviving mutants of shallow CNNs (`fcnn`, `lenet5`), Lipschitz certification genuinely adds **`+18%` to `+50%`** speedup over `SIEVE-NoCert` (`8.12x` vs `6.80x` on `lenet5 MS=0`; `1.34x` vs `0.89x` on `fcnn LowMS`) and beats `Mure-Opt+Margin-ES` (`3.70x` / `0.82x`) by `1.6x–2.2x`. On deep CNNs (`ResNet-10/18`, `MobileNetV2`), certification never fires (`0%`), so hard-to-kill mutants offer zero escape from exhaustive verification.

### Q6: Is SIEVE competitive against well-optimized GPU baselines under real VRAM budgets and real peak memory measurements?
- **Current CPU-cached SIEVE: NO.** `torch.profiler` proves `40%–48%` of `SIEVE-Score-CPU-Cache` and `54%–74%` of `Mure-CPU-Cache` CUDA time is PCIe memcpy. Moving Phase A/B caching onto GPU VRAM (`Mure-GPU+Margin-ES` and `SIEVE-Hybrid-GPU`, strictly bounded to `512 MB–2 GB` VRAM) cuts memcpy up to **316×** and beats CPU-cached `SIEVE-Score` by **2.2×–6.6×** (`7.63x–20.32x` vs. `2.22x–4.43x`).
- **Real Peak OS Memory (Section 19)**: Streaming genuinely reduces real incremental RSS by **`8.0×–15.4×`** (`25.2 GB → 2.40 GB` on `resnet10`; `5.81 GB → 0.38 GB` on `mobilenetv2`). **However**, v1's claimed strict `<= 512 MB` / `<= 300 MB` bounds **do NOT hold in actual OS `VmRSS`** (`SIEVE-Matrix-512MB` hits `1.29–1.50 GB`, `SIEVE-Score-300MB` hits `2.40 GB` on `resnet10` and `428 MB` on `lenet5-emnist`) due to dual activation+preactivation set-union under-counting, `torch.cat` 2× transient copies, and unchunked Phase B class tails. `Mure-Opt+Margin-ES` (no preactivations!) uses **less real RAM (`1.40 GB` vs `2.40 GB` on `resnet10`)** and runs **2.17× faster**.

---

## 2. Classification of Conclusions

### A. Strictly Verified Conclusions (High Confidence, Multi-Seed / Cross-Hardware Confirmed)
1. **Boundary-First Witness Concentration is Universal and Near-Oracle**: Across 5 architecture families (13 configs), ascending `RawLogitMargin` / `SoftmaxMargin` discovers witnesses at median rank `1.0–2.0` (`Disc@28 = 97.6%–100%`), achieving within `0.001–0.003` of the theoretical Oracle evaluated fraction.
2. **Dead-Input Pruning $\times$ Margin Ordering Synergy**: Removing Dead Pruning degrades Margin-ES by `+107%` to `+395%` on models with `11%–21%` error because misclassified inputs cluster at the boundary (Wave 0).
3. **Hypergeometric Prefix Collapse & Operator Skew**: Prefix reuse collapses to `< 1.5%` at `2%–5%` mutation ratios exactly as predicted by the hypergeometric law, while quality filtering silently eliminates `95%–100%` of `GF`/`NAI` at $\ge 1\%$ on modern CNNs.
4. **Simpler `SIEVE-Lite` Beats Full `SIEVE-Score` on Standard Workloads**: Confirmed statistically on CPU (`3×3×3` multi-seed, $N=108$: `5.58x` vs `5.03x`, `77/5/26`, $p_{\text{Holm}} = 10^{-6}$) and empirically on GPU (`mobilenetv2`, `resnet10`, `ResNet-18`, `VGG-11-BN`).
5. **GPU-Resident Prefix + Margin-ES Dominates GPU Execution**: Keeping the tiny Phase A boundary cache (`28/class`) in GPU VRAM (`SIEVE-Hybrid-GPU` / `Mure-GPU+Margin-ES`) eliminates `90%–99.7%` of PCIe memcpy and reaches `7.6x–20.3x` under a `512 MB–1 GB` VRAM budget.
6. **Lossless Score Methods Preserve Downstream Ranking Perfectly ($\tau = 1.000, 0/45$ inversions)** whereas lossy `DM#`, `BSS`, `RMS` introduce `1–4/45` ranking inversions.
7. **Held-Out Validation-Set Filtering Invariance**: Replacing test-set quality filtering with a held-out 20% validation set leaves `MS_DM`, `mean_mmi`, and method rankings invariant.

### B. Partially Supported Conclusions (Regime-Conditional)
1. **Lipschitz Survival Certification**: Mathematically sound once restricted to exact DAG vertex cuts / frontiers, and delivers **`+18%–50%` net gain on hard-to-kill / surviving shallow CNN mutants** (`MS_DM <= 0.2`), but yields **`0%` coverage and net slowdown** on deep CNNs (`ResNet-10/18`, `MobileNetV2`), Transformers (`ViT`), RNNs, and normal high-MS suites.
2. **Prefix Memoization Advantage**: Strongly multiplicative with Margin-ES on CPU (`10.1x–13.5x` on `lenet5`, beating `Vanilla+Margin-ES` by `4×–6×`), and strong on GPU *when GPU-resident* on mid-sized models (`mobilenetv2`, `resnet10`, `vit`), but overtaken by simple `Vanilla+Margin-ES` on 10M-param `ResNet-18 (1%)` and `VGG-11-BN` where activation volume (`7–33 GB`) exceeds cheap full-model recomputation.

### C. Refuted Original Hypotheses from v1
1. *"Full SIEVE-Score's 6 combined optimizations all contribute positively by default"* — **Refuted**: Sparse-delta, zero-delta, adaptive `(2,6,20)` waves, and Lipschitz certification are neutral or net-negative on standard workloads; `SIEVE-Lite` (with fixed waves `16–32`) is strictly faster and simpler.
2. *"SIEVE-Matrix beats Mure-Opt"* — **Refuted**: `SIEVE-Matrix` is significantly slower than `Mure-Opt` on CPU (`0.878x`, `24/11/73`, $p_{\text{Holm}} < 10^{-6}$) and up to `5.5×` slower than Vanilla on GPU CNNs (`0.18x–0.78x`).
3. *"SIEVE-Score strictly caps process memory below `300 MB` / `512 MB`"* — **Refuted**: Actual OS `VmRSS` peaks at `1.29–1.50 GB` (`SIEVE-Matrix-512MB`) and `2.40 GB` (`SIEVE-Score-300MB` on `resnet10`) due to dual act+preact storage, `torch.cat` copies, and unchunked Phase B tails.
4. *"SIEVE's high-ratio advantage over Mure is independent of mutation score saturation"* — **Refuted**: Controlled Exp B proves MS saturation directly drives ES speedup scaling (`5.49x → 10.57x` at fixed layer).
5. *"CPU-cached SIEVE-Score is strong on GPU"* — **Refuted**: Outperformed by `Vanilla+Margin-ES` on 4/6 GPU pilot configs & 3/4 `ResNet-18`/`VGG-11` configs, and outperformed `2.2×–6.6×` by GPU-resident `Mure-GPU+Margin-ES` / `SIEVE-Hybrid-GPU`.

---

## 3. Recommended Redesign & Future Research Directions

Based on these rigorous empirical findings, a **clean, principled v2 architecture ("SIEVE-v2 / Hybrid-Lite")** should:
1. **Make `SIEVE-Lite` the default Score engine**: Dead-Input Pruning + Margin Ordering + Class-wise Retirement + **Fixed Wave (`16–32`)** + **Single-Pass Prefix Memoization (In-RAM on CPU, GPU-Resident Phase A + Chunked GPU/Hybrid Phase B on CUDA)**, with **zero preactivation caching** (cutting real peak RSS by `1.7×–9×` and eliminating the 2-ULP manual-BN FP32 discrepancy!).
2. **Add an automatic cost-model selector**: Fall back to `Vanilla+Margin-ES` when earliest mutated layer is layer 0 (`mmi == 0`) or activation-to-compute ratio is high (e.g., `ResNet-18 1%`, `VGG-11-BN`), and fall back to `Mure-Opt` when test suite size $N < 2,500$ or estimated `MS_DM < 0.25`.
3. **Make Sparse-Delta + Sound DAG-Cut/Frontier Certification an explicit opt-in mode** triggered ONLY when `L_suf < 25` is verified cheaply (e.g., shallow CNNs) AND Phase A indicates a hard-to-kill surviving population (`phase_a_killed < 20%`).
4. **Open Research Problems**: Tighter input-dependent certified bounds (e.g., CROWN/IBP or local Jacobian bounds) that remain non-vacuous on 10–50 layer ResNets/ViTs; batched multi-mutant kernel fusion (`torch.vmap` / grouped conv) on GPU to accelerate surviving-class verification when early stopping cannot fire; and principled mutation-testing benchmarks that avoid high-ratio operator collapse (`GF`/`NAI` 0% acceptance) and `MS_DM` saturation.
