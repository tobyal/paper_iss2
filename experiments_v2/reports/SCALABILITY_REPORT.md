# Scalability, GPU-Resident Strong Baselines & Real Peak Memory Report (`SCALABILITY_REPORT.md`)

**Branch**: `exp/v2-audit`  
**Raw Data Artifacts**:
- Section 15–16 (Test Suite $N$ & Mutant Population $M$ Scaling): `experiments_v2/scalability/results/*.json`
- Section 17 (Standard Large Models `ResNet-18`, `VGG-11-BN`): `experiments_v2/scalability/large_models/*.json`
- Section 18 (GPU-Resident Strong Baselines & `torch.profiler`): `experiments_v2/gpu_profiling/results/*.json`
- Section 19 (Isolated-Subprocess Real Peak `VmRSS` & CUDA Memory): `experiments_v2/memory_profiling/actual_memory_{cpu,cuda}.json`

---

## 1. Section 18: GPU-Resident Strong Baselines & Hardware Profiling (Acceptance Question #6)

### 1.1 Diagnosing the v1 GPU Bottleneck via `torch.profiler`
In v1 GPU benchmarks, `Mure`, `Mure-Opt`, and `SIEVE` cached intermediate 4D Conv feature maps in **CPU host RAM**, triggering massive PCIe D2H/H2D transfers on every batch. Direct `torch.profiler` (`CPU + CUDA`) profiling on 10 mutants proves that **data transfer dominated execution**:

| Model / Ratio | `Vanilla` (CUDA / Memcpy ms) | `Mure-CPU-Cache` (CUDA / Memcpy ms, % Memcpy) | `Mure-Opt-GPU-Res` (CUDA / Memcpy ms) | `SIEVE-Score-CPU` (CUDA / Memcpy ms, % Memcpy) | `Mure-GPU+Margin-ES` (CUDA / Memcpy ms, % Memcpy) |
|---|---:|---:|---:|---:|---:|
| `mobilenetv2` FO | `4,810 / 285` (`5.9%`) | `3,560 / 2,626` (**`73.8%`**) | `1,322 / 120` (`9.1%`) | `894 / 428` (**`47.8%`**) | **`551 / 42.4` (`7.7%`)** |
| `resnet10` FO | `24,520 / 327` (`1.3%`) | `23,952 / 12,882` (**`53.8%`**) | `13,836 / 75.6` (`0.5%`) | `7,983 / 3,189` (**`39.9%`**) | **`5,292 / 40.8` (`0.8%`)** |
| `resnet10` 1% | `26,561 / 321` (`1.2%`) | `36,873 / 14,732` (**`40.0%`**) | `22,367 / 108` (`0.5%`) | `3,608 / 835` (**`23.1%`**) | **`2,822 / 52.5` (`1.9%`)** |
| `vit-cifar10` FO | `9,936 / 267` (`2.7%`) | `5,183 / 878` (`16.9%`) | `5,323 / 74.3` (`1.4%`) | `1,354 / 111` (`8.2%`) | **`1,283 / 33.4` (`2.6%`)** |

Moving the prefix cache into GPU VRAM cuts memcpy time by **22×–316×** (`12,882 ms → 40.8 ms` on `resnet10 FO`).

### 1.2 End-to-End GPU Comparison Across Explicit VRAM Budgets (`512 MB` – `2 GB`)
Every method verified `exact_ok = True` (`D_diff = 0`, `K_diff = 0` for Matrix modes) under strict IEEE-754 FP32 with CUDA event synchronization:

| Model / Ratio (`MS_DM`, Van) | `Mure-CPU` | `Mure-GPU-Res (512MB / 2GB)` | `Mure-Opt-GPU-Res (2GB)` | `SIEVE-Score-CPU` | `SIEVE-Lite-CPU` | `Mure-GPU+Margin-ES (512MB / 1GB / 2GB)` | `SIEVE-Hybrid-GPU (512MB / 1GB)` | Peak VRAM (`GPU+ES`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mobilenetv2` FO (`0.908`, `12.9s`) | `1.02x` | `1.74x / 1.57x` | `1.38x` | `2.50x` | `5.48x` | `10.20x` / **`11.86x`** / `4.22x` | `6.04x / 8.85x` | `295 MB` |
| `mobilenetv2` 1% (`1.000`, `18.6s`) | `1.11x` | `1.17x / —` | — | `2.22x` | `3.53x` | **`14.65x`** | — | `152 MB` |
| `resnet10` FO (`0.803`, `41.9s`) | `1.18x` | `1.79x / 1.97x` | `2.25x` | `2.74x` | `4.17x` | `— /` **`7.63x`** `/ 5.09x` | `— / 4.07x` | `1,707 MB` |
| `resnet10` 1% (`0.990`, `43.8s`) | `0.77x` | `0.74x / 0.89x` | `0.81x` | `3.41x` | `11.31x` | `4.26x / 5.38x / 4.35x` | **`14.59x`** `/ 11.17x` | `952 MB` |
| `vit-cifar10` FO (`0.865`, `22.8s`) | `1.23x` | `1.72x / 1.69x` | `1.52x` | `4.43x` | `3.80x` | `6.16x / 3.85x /` **`9.85x`** | `5.56x / 3.38x` | `252 MB` |
| `vit-cifar10` 1% (`0.998`, `26.2s`) | `1.20x` | `1.22x / 1.21x` | `1.37x` | `4.25x` | `4.17x` | `13.61x / 8.41x / 4.31x` | `20.29x /` **`20.32x`** | `169 MB` |

**Answer to Q6 (GPU Competitiveness)**:
- Current CPU-cached `SIEVE-Score` (`2.22x–4.43x`) is **NOT competitive** on GPU against properly GPU-resident ES baselines (`Mure-GPU+Margin-ES` & `SIEVE-Hybrid-GPU`), which reach **`7.63x–20.32x`** (**2.2×–6.6× faster than `SIEVE-Score-CPU-Cache`**) while using only `152–1,707 MB` VRAM!
- Crucially, pinning ONLY the tiny Phase A boundary cache (`28/class`) in GPU VRAM (`SIEVE-Hybrid-GPU(512MB)`) requires virtually **zero additional VRAM over Vanilla** (`168.6 MB` on `vit`, `951.7 MB` on `resnet10`) while delivering `14.59x` (`resnet10 1%`) and `20.32x` (`vit 1%`)!

---

## 2. Section 19: Isolated-Subprocess Real Peak OS RSS & CUDA Memory Audit

Each `(model, method)` ran in a **fresh Python subprocess** with a 20 ms `/proc/self/status VmRSS` sampler strictly during method execution (excluding dataset loading HWM), directly comparing theoretical activation-only footprint (`theo`) against actual incremental RSS (`delta_RSS`):

| Model (`r`, dev, `theo_pfx`) | `Vanilla` (ΔRSS / VRAM) | `Mure` (ΔRSS) | `Mure-Opt` (ΔRSS / VRAM) | `MureOpt+ES` (ΔRSS) | `SIEVE-Mat 512MB` (ΔRSS, `chunk`) | `SIEVE-Score 300MB` (ΔRSS, `in_ram`) | `SIEVE-Score ForceRAM` (ΔRSS) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lenet5-mnist` (`1%`, cpu, `77 MB`) | `51 MB` | `117 MB` | `164 MB` (`2.1x`) | **`63 MB`** | `224 MB` (`10000`) | `152 MB` (`1`) | `153 MB` |
| `lenet5-emnist` (`FO`, cpu, `105 MB`) | `42 MB` | `166 MB` | `222 MB` (`2.1x`) | **`47 MB`** | **`570 MB`** (`20800`) | **`428 MB`** (`1`) | `429 MB` |
| `mobilenetv2` (`1%`, cuda, `1,680 MB`) | `206 MB / 153 MB` | `1,532 MB` | `3,430 MB / 292 MB` (`2.0x`) | **`291 MB`** | **`1,495 MB`** (`1820`) | `378 MB` (`0`) | `5,812 MB` (`15.4x`!) |
| `resnet10` (`1%`, cuda, `7,617 MB`) | `228 MB / 951 MB` | `10,137 MB` | `15,311 MB / 1,626 MB` (`2.0x`) | **`1,397 MB`** | **`1,432 MB`** (`409`) | **`2,399 MB`** (`0`) | `25,226 MB` (`10.5x`!) |
| `vit-cifar10` (`1%`, cuda, `952 MB`) | `193 MB / 169 MB` | `2,391 MB` | `2,079 MB / 311 MB` (`2.2x`) | `287 MB` | **`1,287 MB`** (`5375`) | **`261 MB`** (`0`) | `2,088 MB` (`8.0x`!) |

### Critical Memory Audit Conclusions
1. **Streaming Delivers Massive Real RAM Savings (`8.0×–15.4×`)**: On `resnet10`, streaming reduces real incremental RSS from **`25.23 GB`** (`ForceRAM`) and **`15.31 GB`** (`Mure-Opt`) down to **`2.40 GB`** (`SIEVE-Score-300MB`) and **`1.40 GB`** (`Mure-Opt+Margin-ES`), while simultaneously running **faster** (`24.3s` vs `30.7s` on `resnet10`; `12.7s` vs `16.2s` on `mobilenetv2`).
2. **Nominal `300 MB` / `512 MB` Caps Do NOT Strictly Hold in Real OS RSS**:
   - `SIEVE-Matrix-512MB` peaked at **`570 MB` – `1,495 MB`** (`1.1x–2.9x` above nominal `512 MB`) across 4/5 models.
   - `SIEVE-Score-300MB` peaked at **`428 MB`** on `lenet5-emnist` (`in_ram=1`) and **`2,399 MB`** on `resnet10` (`in_ram=0`).
   - **Three Root Causes**: (i) `_estimate_bytes_per_sample()` takes the set union `needed_acts | needed_preacts`, under-counting layers requiring BOTH activation and preactivation by `2x`; (ii) `torch.cat()` transiently doubles allocation while concatenating batch lists; (iii) Phase B caches an entire surviving class tail (`~900` samples on CIFAR-10) without sub-chunking.
   - Because `Mure-Opt+Margin-ES` does not cache preactivations and sub-chunks Phase B, it uses **less real RSS** (`1.40 GB` vs `2.40 GB` on `resnet10`, `47 MB` vs `428 MB` on `lenet5-emnist`) while running **2.17× faster** on `resnet10` (`11.2s` vs `24.3s`).

---

## 3. Section 17: Standard Larger Model Architectures (`ResNet-18` & `VGG-11-BN`, CIFAR-10, CUDA)

Both standard architectures were trained natively as `MutationDAGModel` on CIFAR-10 (`ResNet-18`: **11.18M params**, 555.4M FLOPs, 30 DAG nodes, 4,810 mutable units, `87.54%` acc, `32.95 GB` total activations; `VGG-11-BN`: **9.49M params**, 153.0M FLOPs, 16 nodes, 3,274 units, `86.85%` acc, `7.13 GB` total activations). All 10 methods passed `exact_ok = True`:

| Model / Ratio (`MS_DM`, Van) | `Mure-Opt` | `Mure-Opt-GPU(2GB)` | `Van+Margin-ES` | `MureOpt+M-ES` | `Mure-GPU+M-ES(2GB)` | `SIEVE-Lite` | `SIEVE-NoCert` | `SIEVE-Score` | `SIEVE-Matrix` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ResNet-18` FO (`0.746`, `61.6s`) | `1.79x` | `1.97x` | `3.18x` | `3.36x` | **`3.76x`** | `3.64x` | `2.51x` | `2.15x` | `0.78x` |
| `ResNet-18` 1% (`0.983`, `77.9s`) | `0.94x` | `0.66x` | **`5.26x`** | `3.84x` | `3.45x` | `4.18x` | `3.86x` | `3.53x` | `0.26x` |
| `VGG-11-BN` FO (`0.638`, `21.9s`) | `1.76x` | `1.79x` | **`2.45x`** | `1.48x` | `1.62x` | `2.12x` | `1.07x` | `0.86x` | `0.18x` |
| `VGG-11-BN` 1% (`0.988`, `26.7s`) | `1.12x` | `1.13x` | **`3.41x`** | `2.54x` | `2.60x` | `2.75x` | `2.70x` | `2.41x` | `0.32x` |

**Key Scaling Finding**: On standard 10M-param CNNs on GPU, **`Vanilla+Margin-ES` (`2.45x–5.26x`) is #1 on 3/4 configs** and **`Mure-GPU+Margin-ES(2GB)` (`3.76x`) is #1 on `ResNet-18 FO`**! Meanwhile, **`SIEVE-Matrix` degrades to `0.18x–0.78x`** (up to **5.5× slower than Vanilla** due to 32.95 GB activation streaming & sparse conv overhead), and full `SIEVE-Score` (`0.86x–3.53x`) trails `SIEVE-Lite` (`2.12x–4.18x`) and `Vanilla+Margin-ES` on **every single large-model configuration** (and note `ResNet-18` has **0 enabled sound progressive cert cuts** because `L_suf > 25` everywhere!).

---

## 4. Sections 15 & 16: Nested Test-Suite ($N$) & Mutant-Population ($M$) Scaling (CPU)

### 4.1 Test Suite Size Scaling ($N = 500 \to 20,800$, exact nested subsets)
- **`lenet5-mnist` 1%** (`M = 80`):
  - $N = 500$ (`MS = 0.191`): `SIEVE-Mat = 3.83x`, `Mure-Opt = 3.29x` beat `SIEVE-Lite = 1.41x`, `SIEVE-Score = 1.22x`, `MureOpt+ES = 0.90x`.
  - **Crossover at $N \approx 2,500$** (`MS = 0.404`): `Mure-Opt = 5.53x` $\approx$ `SIEVE-Lite = 5.44x`.
  - $N = 10,000$ (`MS = 0.641`): **`SIEVE-Lite = 14.10x`**, `SIEVE-Score = 11.44x`, `MureOpt+ES = 8.68x` vs. `Mure-Opt = 3.89x`.
- **`lenet5-emnist` FO** (`M = 60`, 26 classes):
  - $N = 500$ (`MS = 0.171`): `Mure-Opt = 9.56x` beats `SIEVE-Lite = 4.58x`, `SIEVE-Score = 2.59x`.
  - **Crossover at $N \approx 5,000$** (`MS = 0.499`): `Mure-Opt = 9.47x` $\approx$ `SIEVE-Lite = 9.49x`.
  - $N = 20,800$ (`MS = 0.704`): **`SIEVE-Lite = 12.83x`**, `SIEVE-Score = 12.54x`, `MureOpt+ES = 7.75x` vs. `Mure-Opt = 6.89x`, `SIEVE-Mat = 4.61x`.

### 4.2 Mutant Population Scaling ($M = 10 \to 500$, exact nested pool)
- **`fcnn-fmnist` FO**: Preprocessing share of `SIEVE-Score` amortizes from `30.1%` ($M=10$, `1.06x`) $\to$ `7.0%` ($M=100$, `2.34x`) $\to$ `2.5%` ($M=500$, `2.95x`). Even at $M=500$, `SIEVE-Lite` (`3.74x`) leads `SIEVE-Score` (`2.95x`), `MureOpt+ES` (`2.88x`), and `Mure-Opt` (`1.88x`).
- **`lenet5-mnist` 1%**: Preprocessing share amortizes from `70.4%` ($M=10$, `5.72x`) $\to$ `16.9%` ($M=100$, `11.43x`) $\to$ `4.7%` ($M=500$, `11.05x`, `SIEVE-Lite = 11.28x`, `MureOpt+ES = 7.82x`, `Mure-Opt = 5.35x`).
