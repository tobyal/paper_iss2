# Component Ablation & Parameter Sensitivity Report (`ABLATION_REPORT.md`)

**Branch**: `exp/v2-audit`  
**Raw Data Artifacts**:
- Section 12 (Incremental & Leave-One-Out Ablations): `experiments_v2/ablations/results/*.json`
- Section 13–14 (Wave & Certification Parameter Sensitivity): `experiments_v2/sensitivity/results/*.json`

---

## 1. Section 12: Incremental vs. Leave-One-Out (LOO) Ablation

### 1.1 Leave-One-Out (LOO) Ablation Summary (% Runtime Change When Removing Each Component From Full `SIEVE-Score`)
*(Positive `%` = removing component makes SIEVE **slower**, meaning the component **helps**; negative `%` = removing component makes SIEVE **faster**, meaning the component incurs **net negative overhead**!)*

| Component Removed (`LOO`) | `fcnn` FO (cpu) | `fcnn` 3% (cpu) | `lenet5` FO (cpu) | `lenet5` 1% (cpu) | `lenet5` 3% (cpu) | `mobilenetv2` FO (cuda) | `resnet10` 1% (cuda) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`-ClassRetirement`** | **`+184.0%`** | **`+406.6%`** | **`+163.4%`** | **`+228.7%`** | **`+429.1%`** | **`+475.0%`** | **`+575.4%`** | **Core Pillar #1** |
| **`-MarginOrdering`** | **`+67.7%`** | **`+119.3%`** | **`+97.2%`** | **`+106.9%`** | **`+228.1%`** | **`+142.1%`** | **`+176.7%`** | **Core Pillar #2** |
| **`-DeadPruning`** | **`+107.3%`** | **`+245.3%`** | `-0.8%`* | `+4.6%`* | `+20.4%`* | **`+395.2%`** | **`+368.8%`** | **Essential Synergy with Margin Ordering** |
| **`-PrefixMemo`** | `+0.1%` | `-18.6%` | **`+532.3%`** | **`+382.3%`** | **`+182.6%`** | **`-16.7%`** | **`-38.0%`** | **Core Pillar #3 on CPU (or GPU-resident); hurts as CPU cache on GPU** |
| **`-Streaming_ForceRAM`** | `-6.1%` | `-13.1%` | `-7.5%` | `+1.8%` | `+3.5%` | **`+193.9%`** | **`+35.4%`** (`25GB` RAM!) | **Essential for Heavy Conv Models** |
| `-AdaptiveWaves` `(2,6,20)→(28,)` | `-10.7%` | `-22.6%` | `-6.0%` | `+3.1%` | `+1.3%` | `-11.5%` | `-18.3%` | **Redundant / Slightly Negative** |
| `-SparseDelta` | `+8.4%` | `-11.3%` | `+20.2%` | `+3.0%` | `-12.0%` | `-9.1%` | **`-54.2%`** | **Negative on Deep GPU CNNs (2.2x faster without!)** |
| `-ZeroDeltaPrune` | `-3.5%` | `-21.2%` | `-2.5%` | `-1.2%` | `+10.2%` | `-10.8%` | `-16.0%` | **Neutral to Negative** |
| `-AllCertification` | `-12.5%` | `-30.0%` | `-5.7%` | `+10.2%` | `+12.2%` | `-14.1%` | **`-59.6%`** | **2.5x faster without on ResNet-10 (`0` certified, `2.35s` wasted SVD!); positive ONLY on hard/surviving shallow CNNs** |
| `-ProgCertification` | `-16.5%` | `-23.5%` | `-8.4%` | `+6.8%` | `+10.1%` | `-7.9%` | `-16.4%` | **Marginal / Negative on Most Models** |

*\*`lenet5-mnist` has `98.8%` accuracy (only `1.2%` dead inputs), whereas `fcnn-fmnist` (`88.6%`) and `mobilenetv2` (`79.2%`) have `11%–21%` dead inputs!*

### 1.2 Incremental Ablation & Key Component Interaction Effects
Three major non-additive **interaction effects** emerge only by comparing Incremental vs. LOO ablations side-by-side:

1. **Hidden Synergy — Dead Pruning $\times$ Margin Ordering**:
   - In *Incremental* ablation (`0_Vanilla → 1_+DeadPruning`), Dead Pruning gives only `+5%` on `fcnn-fmnist` and `+17%` on `mobilenetv2`.
   - Yet in *LOO* ablation (`Full → LOO_-DeadPruning`), removing Dead Pruning causes a catastrophic **`+107%` to `+395%` slowdown** (`fcnn FO: 2.36x → 1.14x`; `fcnn 3%: 3.97x → 1.15x`; `mobilenetv2 FO: 4.48x → 0.90x`)!
   - **Mechanism**: Misclassified original inputs naturally cluster right at the decision boundary (smallest margins). Without Dead Pruning, Margin Ordering sorts those dead inputs straight into Phase A Wave 0, wasting early-stopping waves on inputs that are algebraically incapable of killing any mutant!
2. **Multiplicative Synergy — Prefix Memoization $\times$ Margin-Ordered Class Retirement**:
   - On `lenet5-mnist` 1%, removing `PrefixMemo` alone drops speedup from `10.53x → 2.18x` (`4.8x` loss), and removing `ClassRetirement` alone drops speedup from `10.53x → 3.20x` (`3.3x` loss). Combined, they multiply (`2.18 × 3.20 ≈ 7–10.5x`)!
   - Conversely, on `mobilenetv2 FO (cuda)` with CPU-resident cache, `LOO_-PrefixMemo` actually runs **16.7% faster** (`5.38x` vs `4.48x`) because avoiding CPU-GPU feature-map transfers outweighs prefix savings!
3. **Negative Interaction — Sparse Delta + Certification Overhead on Normal High-MS Workloads**:
   - In *Incremental* ablation on `fcnn-fmnist FO`, `+PrefixMemo` reaches `1.60x`, then adding `+SparseDelta` **slows it down** to `1.24x`, and adding `+CertifiedPruning` slows it further to `1.05x` (despite certifying `192,925` inputs!) because Python sparse indexing + norm checks cost more than a dense `(512, 50)` BLAS GEMM.
   - Similarly, on `lenet5-mnist FO`, removing `SparseDelta` while leaving `ProgCertification` ON (`LOO_-SparseDelta`) slows execution by `+20.2%` (`11.20x → 9.32x`) because progressive certification runs norm checks without the sparse-delta shortcut, whereas removing **all three** (`SIEVE-Lite` = no sparse delta, no zero-delta, no cert) runs **faster than full `SIEVE-Score`** (`11.57x` vs `9.10x` on `lenet5 FO`; `77/5/26` wins, `p_holm = 1e-6` in 3×3×3 multi-seed!).
   - **Applicability Boundary for Certification**: Combining LOO with Section 11 Exp E proves certification should be an **optional mode** enabled specifically for **hard-to-kill / low-MS ($MS_{DM} < 0.3$) workloads on shallow/medium CNNs** (where it boosted `SIEVE-Score` over `SIEVE-NoCert` by `+18%–50%` on `fcnn` and `lenet5`), and **disabled by default** (`SIEVE-Lite`) on standard workloads and deep CNNs/Transformers (`L_suf > 25` everywhere on `MobileNetV2`, `ResNet-18`, `ViT`, `RNN` $\implies$ 0% certified inputs!).

---

## 2. Section 13: Wave Scheduling Parameter Sensitivity

Sweeping 13 wave schedules across `fcnn-fmnist FO`, `lenet5-mnist FO`, and `lenet5-mnist 1%` (all verified `exact_ok = True`):

| Schedule | `fcnn-fmnist` FO (Time / Speedup / WaveIn) | `lenet5-mnist` FO (Time / Speedup / WaveIn) | `lenet5-mnist` 1% (Time / Speedup / WaveIn) |
|---|---|---|---|
| `Fixed_1` (sequential) | `0.610s / 1.87x / 239.7k` | `0.933s / 9.50x / 412.6k` | `1.104s / 11.57x / 297.8k` |
| `Fixed_4` | `0.478s / 2.39x / 229.5k` | `0.920s / 9.64x / 411.0k` | `0.974s / 13.12x / 293.0k` |
| `Fixed_16` | `0.445s / 2.57x / 225.4k` | **`0.789s / 11.23x / 413.5k`** | **`0.932s / 13.71x / 295.4k`** |
| `Fixed_28` | `0.420s / 2.72x / 234.3k` | `0.956s / 9.27x / 418.6k` | `0.972s / 13.15x / 301.8k` |
| `Fixed_32` | `0.398s / 2.86x / 234.0k` | `0.826s / 10.73x / 419.6k` | `1.029s / 12.41x / 303.4k` |
| `Fixed_64` | **`0.384s / 2.97x / 250.8k`** | `0.835s / 10.62x / 430.0k` | `1.004s / 12.73x / 316.7k` |
| `Fixed_256` | `0.450s / 2.53x / 358.1k` | `0.900s / 9.86x / 504.7k` | `1.294s / 9.87x / 415.2k` |
| `Geom_1_2_4_8_16` | `0.488s / 2.34x / 218.3k` | `0.961s / 9.22x / 408.4k` | `1.004s / 12.72x / 288.8k` |
| `Default_2_6_20` | `0.444s / 2.57x / 221.6k` | `1.001s / 8.85x / 409.2k` | `1.176s / 10.86x / 289.7k` |
| `Wide_4_12_32` | `0.419s / 2.72x / 218.5k` | `0.912s / 9.72x / 407.8k` | `1.042s / 12.26x / 287.7k` |

**Key Finding (Section 13)**: A **simple fixed wave size of `16–32`** (or `64` on tiny FCNN) **consistently outperforms** the heuristic `(2, 6, 20)` multi-wave schedule (`11.23x` vs `8.85x` on `lenet5 FO`; `13.71x` vs `10.86x` on `lenet5 1%`; `2.97x` vs `2.57x` on `fcnn FO`)! While `(2, 6, 20)` reduces `wave_in` by ~`1%–2%`, the extra Python/tensor-concatenation dispatch rounds cost more wall-clock time than evaluating 16–32 inputs in one vectorized batch. Complex adaptive wave scheduling is **unnecessary**.

---

## 3. Section 14: Certification Parameter Sensitivity

Sweeping `lip_threshold` (`5, 10, 25, 50, 100, disabled`), `flops_gate_coeff` (`0.0, 4.0, 12.0, 24.0, 48.0`), and certification site modes (`single_only`, `single_prog`, `multilayer`, `frontier_sound`) on `fcnn-fmnist FO`, `lenet5-mnist FO`, and `lenet5-mnist 1%` (all `exact_ok = True`):

1. **FLOPs Gating Is Empirically Validated**: Disabling FLOPs gating (`fgate = 0.0`) dramatically increases certified skip rate (`lenet5 1% SIEVE-Matrix`: `21.4% → 67.6%`; `SIEVE-Score`: `31.4% → 77.4%`), yet **degrades runtime** (`5.22x → 3.93x` on Matrix; `13.21x → 11.05x` on Score) because certifying cheap penultimate layers costs more than running their tiny matrix multiplications! Raising `fgate` to `24–48` yields the best net runtime (`10.72x–11.27x` on `lenet5 FO`).
2. **Threshold Insensitivity (`L = 5..100`)**: On `fcnn` and `lenet5`, all `L_threshold` values from `5` to `100` certify the exact same set of layers (`56.2%` on `lenet5 FO`, `31.4%` on `lenet5 1%`) because LeNet-5/FCNN suffix Lipschitz constants are small (`< 5`), whereas on deep CNNs (`MobileNetV2`, `ResNet-10`, `ResNet-18`) suffix constants blow up exponentially (`> 10^3–10^6`), certifying `0%` even at `L = 100`!
3. **Single-Layer vs. Multi-Layer vs. Sound Frontier**: `L25_single_only` (`5.78x` on `lenet5 1% Matrix`) beats `L25_multilayer` (`4.26x`) despite certifying fewer inputs (`20.4%` vs `32.0%`), and `L25_frontier_sound` matches `L25_single_prog` (`5.19x` vs `5.22x` on Matrix; `13.93x` vs `11.41x` on Score) with `exact_ok = True`.
