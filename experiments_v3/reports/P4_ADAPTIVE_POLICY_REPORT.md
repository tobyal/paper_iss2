# P4 Zero-Leakage Adaptive Execution Strategy (`SIEVE-Adapt`) Report

- **Branch**: `exp/v3-core-verify`
- **Artifacts**: `experiments_v3/p4_adaptive/p4_adaptive_cpu.json`, `experiments_v3/p4_adaptive/p4_adaptive_gpu.json`
- **Script**: `experiments_v3/p4_adaptive/p4_adaptive_policy.py`

---

## 1. Interpretable Zero-Leakage Cost Model

`SIEVE-Adapt` uses strictly **zero** ground-truth MS or future-witness information. All decision features are observed online inside the timed call:
1. **Pre-execution**: hardware device (`cpu` vs `cuda`), `N`, `M`, `model.num_nodes`, global prefix cache footprint vs memory budget (`300 MB` CPU / `1 GB` GPU), and on GPU a ~10ms single-batch micro-calibration of `prefix_saved_frac(mmi) = 1 - t_suf(mmi) / t_full`.
2. **Online Post-Phase-A**: after executing Phase A waves `(2, 6, 20)`, observes the exact unresolved pair fraction `pb_surv_frac`.
   - **CPU**: Runs Single-Pass In-RAM Prefix (`<=300 MB`, else Streaming). Only if `pb_surv_frac >= 0.15` AND `model.num_nodes <= 12` AND `N >= 2000`, lazily builds `SuffixLipschitzOracle` + **Column-Restricted Subspace Bound (`L_sub <= 25`)** for surviving Phase B single-layer mutants (`0.2ms` selector overhead when skipped, `15–27ms` when triggered).
   - **GPU**: Disables certification completely and runs **Selective GPU-Resident Prefix Memoization** (`prefix_saved_frac(mmi) >= 0.25` → VRAM-budgeted GPU prefix; otherwise direct GPU recompute).

---

## 2. Generalization Validation (Unseen Seeds `s43`, Hard-to-Kill Suites, 26-Class & RNN Models)

### 2.1 CPU Generalization Suite (9 Configs, 5 Randomized Reps Each, 100% `exact = True`)

| Benchmark (CPU) | `MS_DM` | `Mure-Opt` | `Vanilla+Margin-ES` | `SIEVE-Lite` | `SIEVE-Score` | **`SIEVE-Adapt`** | Selected Policy (Ovh) | Oracle Best Fixed | `Adapt/Oracle` |
|---|---:|---:|---:|---:|---:|---:|---|---|---:|
| `fcnn-fmnist FO s42` | `0.715` | `1.57×` | `2.29×` | `2.70×` | `2.60×` | `2.46×` | `InRAM+LazySubCert` | `SIEVE-Lite` | `1.097×` |
| `fcnn-fmnist r3 s43` *(unseen)* | `0.909` | `1.09×` | `3.86×` | `3.80×` | `3.27×` | `3.79×` | `InRAM-Lite` (`0.22ms`) | `Vanilla+Margin-ES` | `1.018×` |
| **`fcnn-fmnist hard (0.03)`** | `0.528` | `1.84×` | `1.17×` | `1.79×` | `1.78×` | **`2.05×`** | `InRAM+LazySubCert` (`15ms`) | `Mure-Opt` | **`0.896×` (WIN!)** |
| `lenet5-mnist FO s42` | `0.486` | `13.08×` | `1.84×` | `23.01×` | `20.41×` | `21.57×` | `InRAM+LazySubCert` (`26ms`) | `SIEVE-Lite` | `1.067×` |
| `lenet5-mnist r1 s43` *(unseen)* | `0.638` | `8.81×` | `2.45×` | `22.76×` | `20.90×` | `22.33×` | `InRAM+LazySubCert` (`22ms`) | `SIEVE-Lite` | `1.020×` |
| **`lenet5-mnist hard (0.03)`** | `0.275` | `21.12×` | `1.26×` | `18.53×` | `18.41×` | **`21.13×`** | `InRAM+LazySubCert` (`24ms`) | `Mure-Opt` | **`1.000×` (TIE #1!)** |
| `lenet5-emnist FO s42` | `0.704` | `16.73×` | `2.94×` | `29.87×` | `28.08×` | `26.16×` | `InRAM+LazySubCert` (`27ms`) | `SIEVE-Lite` | `1.142×` |
| `lenet5-emnist r1 s43` *(unseen)* | `0.822` | `8.34×` | `4.73×` | `34.75×` | `30.49×` | `33.11×` | `InRAM+LazySubCert` (`27ms`) | `SIEVE-Lite` | `1.050×` |
| `rnn-imdb FO s42` | `1.000` | `0.96×` | `26.37×` | `22.10×` | `25.02×` | `25.06×` | `CPU-Streaming-Lite` | `Vanilla+Margin-ES` | `1.052×` |
| **Geometric Mean (9 CPU)** | — | **`4.66×`** | **`3.03×`** | **`11.69×`** | **`11.09×`** | **`11.73×`** | **96.5% of Oracle (`12.15×`)** | — | — |

### 2.2 GPU Generalization Suite (7 Configs, 5 Randomized Reps Each, 100% `exact = True`)

| Benchmark (GPU) | `MS_DM` | `Mure-Opt` | `Vanilla+Margin-ES` | `SIEVE-Lite` | `SIEVE-Score` | `Mure-GPU+ES(1GB)` | **`SIEVE-Adapt`** | Oracle Best Fixed | `Adapt/Oracle` |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `resnet10 FO s42` | `0.803` | `0.43×` | `3.67×` | `1.93×` | `1.02×` | **`7.62×`** | `5.74×` | `Mure-GPU+ES(1GB)` | `1.327×` |
| `resnet10 r1 s43` *(unseen)* | `0.987` | `1.00×` | **`26.80×`** | `8.91×` | `4.38×` | `14.10×` | `8.61×` | `Vanilla+Margin-ES` | `3.114×` *(edge)* |
| **`resnet10 hard (0.03)`** | `0.710` | `1.03×` | `3.20×` | `2.01×` | `1.28×` | `5.31×` | **`6.79×`** | `Mure-GPU+ES(1GB)` | **`0.782×` (WIN!)** |
| `mobilenetv2 FO s42` | `0.908` | `0.54×` | `4.68×` | `3.44×` | `3.26×` | **`6.03×`** | `5.00×` | `Mure-GPU+ES(1GB)` | `1.205×` |
| `mobilenetv2 r1 s43` *(unseen)* | `1.000` | `0.60×` | **`4.72×`** | `4.21×` | `3.67×` | `4.63×` | `4.43×` | `Vanilla+Margin-ES` | `1.065×` |
| **`vit FO s42`** | `0.865` | `1.18×` | `6.37×` | `4.63×` | `4.80×` | `7.91×` | **`8.96×`** | `Mure-GPU+ES(1GB)` | **`0.883×` (WIN!)** |
| `vit r1 s43` *(unseen)* | `1.000` | `1.21×` | `7.79×` | `8.71×` | `10.33×` | **`11.59×`** | `8.71×` | `Mure-GPU+ES(1GB)` | `1.330×` |
| **Geometric Mean (7 GPU)** | — | **`0.80×`** | **`6.18×`** | **`4.12×`** | **`3.19×`** | **`7.60×`** | **`6.66×`** | **Oracle = `8.35×`** | — |

---

## 3. Honest Assessment of Adaptive vs Best Fixed Strategy (Question #8)

1. **On CPU**: `SIEVE-Adapt` achieves **`11.73×` geometric mean** (vs `11.69×` for `SIEVE-Lite`, `11.09×` for `SIEVE-Score`, `4.66×` for `Mure-Opt`, and `12.15×` Oracle Upper Bound — **96.5% of Oracle!**). Specifically, on **hard-to-kill / high-survival suites** where `Mure-Opt` beats `SIEVE-Lite`, `SIEVE-Adapt` automatically activates Lazy Subspace Certification and **matches or beats `Mure-Opt`** (`2.05×` vs `1.84×` on `fcnn hard`; `21.13×` vs `21.12×` on `lenet5 hard`), while on low-survival/high-MS suites (`r3`, `rnn-imdb`) it skips certification cleanly (`0.22ms` overhead). However, on standard moderate-MS CPU suites (`lenet5-emnist FO`), lazy cert overhead makes `SIEVE-Adapt` marginally slower (`1.05×–1.14×`) than plain `SIEVE-Lite`.
2. **On GPU**: `SIEVE-Adapt` delivers **`6.66×` geometric mean** — **`+61.5%` faster than `SIEVE-Lite` (`4.12×`) and `+108.6%` faster than `SIEVE-Score` (`3.19×`)**, beating every fixed strategy on `resnet10 hard` (`6.79×`) and `vit FO` (`8.96×`). **Crucially, however, `SIEVE-Adapt` (`6.66×`) does NOT consistently beat the strongest fixed GPU baseline `Mure-GPU+Margin-ES(1GB)` (`7.60×`, 91.0% of Oracle)**! Why? Because on high-MS GPU suites (`resnet10 r1 s43`, `vit r1 s43`), `Mure-GPU+Margin-ES(1GB)` avoids calibration overhead and runs a tighter Phase B wave loop, whereas `SIEVE-Adapt`'s per-`mmi` selective threshold can mis-cache a single-mutant Phase B layer.
3. **Bottom Line**: **No single complex adaptive policy universally dominates a clean, hardware-matched fixed strategy!** The optimal, simplest converged architecture is **hardware-aware fixed dispatch**:
   - **CPU**: `SIEVE-Lite` (`= Mure-Opt+Margin-ES-Optimized`, Single-Pass In-RAM Prefix + Single-Patch + Margin-ES), optionally augmented with Lazy Subspace Certification only when `pb_surv_frac >= 0.45` (hard-to-kill regime!).
   - **GPU**: **`Mure-GPU+Margin-ES(1GB)`** (VRAM-budgeted GPU-Resident Prefix + Margin-ES, zero certification, zero CPU-RAM PCIe bounce!) — or `SIEVE-Adapt` selective prefix when early-layer `mmi==0` mutations dominate.
