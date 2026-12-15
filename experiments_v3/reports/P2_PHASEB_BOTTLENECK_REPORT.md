# P2 Phase B Survival Bottleneck & Theoretical Lower-Bound Report

- **Branch**: `exp/v3-core-verify`
- **Artifacts**: `experiments_v3/p2_phaseb_bottleneck/p2_phaseb_cpu.json`, `experiments_v3/p2_phaseb_bottleneck/p2_phaseb_gpu.json`
- **Script**: `experiments_v3/p2_phaseb_bottleneck/p2_phaseb_profiler.py`

---

## 1. Five-Stage Execution Decomposition (CPU vs GPU)

Decomposing exact Margin-ES + Prefix Memoization (`SIEVE-Lite` / `Mure-Opt+Margin-ES-Optimized`) into five disjoint stages reveals a **fundamental hardware bifurcation** between CPU and GPU bottlenecks:

### 1.1 CPU Benchmarks (In-RAM Single-Pass Prefix Cache, 2-Thread Deterministic Timing)

| Config (CPU) | `MS_DM` | Total (s) | Orig Eval | Preproc+Cache | Phase A | PhB-Killed | **PhB-Surviving** | Surv% of PhB | `LB(Order)` | **`LB(Cert)`** | Avg `G` (same `mmi,c`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fcnn-fmnist FO` | `0.715` | `1.261` | `3.0%` | `2.7%` | `21.1%` | `1.7%` | **`71.5%`** | `94.2%` | `1.27×` | **`3.51×`** | `6.4` (max 18) |
| `fcnn-fmnist r1` *(k=1 = FO)* | `0.715` | `1.275` | `3.7%` | `2.6%` | `25.1%` | `1.2%` | **`67.4%`** | `94.2%` | `1.33×` | **`3.07×`** | `6.4` |
| `fcnn-fmnist r3` | `0.927` | `0.804` | `5.2%` | `1.3%` | `45.1%` | `5.2%` | **`43.2%`** | — | `1.76×` | `1.76×` | `3.9` |
| `lenet5-mnist FO` | `0.486` | `2.980` | `21.8%` | `3.7%` | `6.4%` | `1.1%` | **`67.1%`** | **`98.8%`** | `1.08×` | **`3.04×`** | **`12.2`** (max 36) |
| `lenet5-mnist r1` | `0.641` | `2.960` | `20.9%` | `8.6%` | `7.8%` | `2.1%` | **`60.6%`** | — | `1.11×` | **`2.54×`** | `9.8` |
| `lenet5-emnist FO` | `0.704` | `2.744` | `44.2%` | `9.7%` | `6.9%` | `1.9%` | **`37.3%`** | — | `1.09×` | `1.59×` | `6.1` |
| `lenet5-emnist r1` | `0.865` | `2.423` | `49.4%` | `10.8%` | `7.6%` | `2.8%` | `29.4%` | — | `1.11×` | `1.42×` | `5.5` |
| `rnn-imdb FO` | `1.000` | `7.483` | **`87.7%`** | `5.9%` | `4.2%` | `2.2%` | `0.0%` | — | `1.06×` | `1.00×` | `1.0` |
| `rnn-imdb r1` | `1.000` | `6.090` | **`87.1%`** | `5.8%` | `4.8%` | `2.4%` | `0.0%` | — | `1.06×` | `1.00×` | `1.0` |
| `fcnn hard (std=0.005)` | `0.525` | `0.341` | — | — | — | — | **`78.1%`** | — | `1.15×` | **`4.57×`** | `5.0` |
| `fcnn hard (std=0.03)` | `0.588` | `0.322` | — | — | — | — | **`76.2%`** | — | `1.15×` | **`4.20×`** | `4.4` |
| `lenet5 hard (std=0.005)` | `0.237` | `1.633` | — | — | — | — | **`64.4%`** | — | `1.04×` | **`2.81×`** | **`15.2`** |
| `lenet5 hard (std=0.03)` | `0.258` | `1.241` | — | — | — | — | **`54.2%`** | — | `1.05×` | **`2.18×`** | **`14.8`** |

### 1.2 GPU Benchmarks (CPU-Cached Streaming `SIEVE-Lite` Baseline)

| Config (GPU) | `MS_DM` | Total (s) | Orig Eval | **Preproc+Cache** | Phase A | PhB-Killed | **PhB-Surviving** | `LB(Order)` | `LB(Cert)` | Avg `G` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `resnet10-cifar10 FO` | `0.803` | `16.070` | `4.7%` | **`54.6%`** | `9.7%` | `0.3%` | **`30.8%`** | `1.10×` | `1.44×` | `2.1` (max 7) |
| `resnet10-cifar10 r1` | `0.990` | `6.805` | `9.4%` | **`67.1%`** | `9.4%` | `1.0%` | `13.1%` | `1.09×` | `1.15×` | `1.0` |
| `resnet10-cifar10 r3` | `1.000` | `4.082` | `19.5%` | **`63.4%`** | `9.2%` | `7.8%` | `0.0%` | `1.18×` | `1.00×` | `1.7` |
| `mobilenetv2 FO` | `0.907` | `3.251` | `12.0%` | **`38.5%`** | `29.8%` | `0.4%` | **`19.4%`** | `1.35×` | `1.24×` | `2.8` |
| `mobilenetv2 r1` | `1.000` | `1.105` | `21.7%` | `3.1%` | **`75.2%`** | `0.0%` | `0.0%` | `2.17×` | `1.00×` | `0.0` |
| `vit-cifar10 FO` | `0.865` | `3.016` | `17.5%` | **`28.5%`** | `16.8%` | `0.0%` | **`37.3%`** | `1.18×` | `1.59×` | `2.2` |
| `vit-cifar10 r1` | `0.998` | `1.309` | `40.0%` | `4.2%` | **`54.2%`** | `0.0%` | `1.6%` | `1.67×` | `1.02×` | `1.0` |
| `resnet10 hard (0.01)` | `0.650` | `20.177` | — | — | — | — | **`45.9%`** | `1.12×` | `1.85×` | `2.3` |
| `vit hard (0.01)` | `0.720` | `7.212` | — | — | — | — | **`34.8%`** | `1.32×` | `1.53×` | `2.4` |

---

## 2. Scaling & Per-Operator Drivers of Phase B Survival

- **Mutant Population Scaling (`fcnn-fmnist FO`, `N=10,000`)**: As `M` grows `10 → 30 → 80`, `Orig Eval` amortizes from `22.3% → 9.6% → 3.7%`, while **`PhB-Surviving` rises monotonically from `53.9% → 66.0% → 75.7%`**, `LB(Cert)` grows `2.17× → 2.94× → 4.11×`, and cross-mutant batchable group size `G_avg` grows `3.0 → 3.6 → 6.4` (max `18`).
- **Test Suite Size Scaling (`fcnn-fmnist FO`, `M=40`)**: `N = 1k → 5k → 10k` shows `PhB-Surviving` remains dominant throughout (`75.4%`, `61.3%`, `79.4%`), with `93.4%–100.0%` of all pairs entering Phase B never getting killed.
- **Per-Operator Survival Asymmetry**: On `fcnn-fmnist FO` (`lenet5-mnist FO`), `NEB` (`93` / `122` surviving pairs) and `WS` (`63` / `129` surviving pairs) generate **2×–3.7× more Phase B surviving work** than `NAI` (`25` / `82`) and `GF` (`47` / `78`), because blocking/shuffling inactive or redundant weights leaves more classes intact.

---

## 3. Theoretical Lower Bounds & Actionable Optimization Targets

1. **Ordering Is Near-Saturated (`LB(Order) = 1.04×–1.35×` on FO/Hard Suites)**: Across every single FO and hard-to-kill suite on both CPU and GPU, `PhB-Killed` is only **`0.0%–2.1%`** of total runtime (`94.2%–98.8%` of Phase B entrants are genuinely unkillable!). Further improving witness ordering beyond Margin Ordering cannot meaningfully accelerate non-saturated suites.
2. **Primary CPU Bottleneck = Phase B Surviving Verification (`37%–78%` of runtime)**: Theoretical ceiling from perfect survival certification is **`2.18×–4.57×`** on `FCNN` / `LeNet-5` FO & hard suites, AND cross-mutant batchable group sizes reach **`G_avg = 6.1–15.2` (max `36`)** — directly motivating **P3.2 (Tighter Sound Subspace Certification)** and **P3.1 (Multi-Mutant Shared-Suffix Batching)** on CPU!
3. **Primary GPU Bottleneck = CPU-RAM Cache Construction & PCIe Transfers (`28.5%–67.1%` of runtime)**: On deep GPU models (`ResNet-10`, `MobileNetV2`, `ViT`), eliminating CPU-RAM cache transfers via **Selective GPU-Resident Prefix Memoization (P3.3)** attacks a larger wall-clock share (`54.6%–67.1%`) than even an oracle certifier (`LB(Cert) = 1.15×–1.44×`)!
4. **Amdahl Ceiling on High-MS Heavy-Orig Models (`rnn-imdb`)**: When `MS = 1.000` and `Orig Eval = 87.7%`, NO post-original acceleration can exceed `1.14×` over current `SIEVE-Lite`.
