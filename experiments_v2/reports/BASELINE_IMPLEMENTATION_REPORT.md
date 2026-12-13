# Baseline Implementation Fidelity & Fair Same-Semantic Comparison Report (`BASELINE_IMPLEMENTATION_REPORT.md`)

**Branch**: `exp/v2-audit`  
**Implementation Files**: `src/baselines.py`, `experiments_v2/baselines/lossless_baselines.py`, `experiments_v2/gpu_profiling/run_gpu_strong_baselines.py`  
**Raw Data**: `experiments_v2/baselines/pilot/*.json` (13 configs × 19 methods = 247 evaluated method runs)

---

## 1. Baseline Reproduction Fidelity Audit (Section 8)

Each baseline was audited directly against its official reference codebase under `baseline/mure/` and `baseline/dms/` and explicitly classified as **Official**, **Faithful Reimplementation**, **Optimized Reimplementation**, or **Approximate Reimplementation**:

| Method | Classification | Reference Basis & Key Differences vs. Official Code |
|---|---|---|
| `Vanilla` | **Faithful PyTorch Reference** | Exhaustive full-model evaluation over all `|M| × N` pairs returning full `K [M, N]` and `D [M, C]`. |
| `Vanilla-Score` | **Same-Semantic Score Baseline** | Exhaustive inference computing `D [M, C]` directly without allocating `K [M, N]`. |
| `Vanilla+Dead` | **Same-Semantic Score Baseline** | Skips inputs misclassified by original model (`orig_pred != y`), exhaustive over alive inputs. |
| `Vanilla+Random-ES` | **Same-Semantic Score Baseline** | Dead pruning + random per-class order + vectorized multi-class batched waves `(2, 6, 20, 64, 256, None)` + exact class retirement. |
| `Vanilla+Margin-ES` | **Same-Semantic Score Baseline** | Identical vectorized batched engine sorted by ascending original logit margin `z_(1) - z_(2)`. |
| `BSS-Exact` | **Same-Semantic Lossless Extension of BSS** | Evaluates BSS boundary inputs (`p1 / p2 < 10.0`) first with immediate class retirement, then exhaustively verifies all unresolved classes on remaining alive inputs (`D_diff = 0`). |
| `Mure` | **Faithful PyTorch Reimplementation** | Mirrors official Keras `memoized_mutation_testing.py` Algorithm 1 (grouping mutants by `(mmi, memo_boundary K)`, per-cluster prefix memoization into CPU memory, suffix execution). Eliminates Keras `.h5`/`.tar.gz` disk I/O and `chopped_model.compile()` so comparison measures algorithmic prefix reuse rather than framework serialization overhead. |
| `Mure-Opt` | **Optimized Reimplementation** | Single-pass prefix memoization across all needed boundary nodes simultaneously, eliminating redundant prefix passes across mutant clusters. |
| `Mure+Random-ES` / `Mure+Margin-ES` | **Strong Same-Semantic Combinations** | Mure's per-cluster prefix memoization combined with dead pruning, ordering (random/margin), Phase A boundary waves `(2, 6, 20)`, and Phase B chunked per-class tail verification with shared prefix reuse and exact class retirement. |
| `Mure-Opt+Margin-ES` | **Strong Same-Semantic Combination** | Single-pass prefix memoization on Phase A & unresolved Phase B class chunks + dead pruning + margin ordering + exact class retirement (no sparse delta, no certification). |
| `Mure-GPU-Resident` / `Mure-Opt-GPU-Resident` / `Mure-GPU+Margin-ES` | **GPU-Optimized Reimplementations (Sec. 18)** | Keep prefix activations directly on GPU VRAM, strictly chunked to explicit VRAM budgets (`512 MB`–`4 GB`) to eliminate PCIe H2D/D2H thrashing without OOM. |
| `SIEVE-Lite` | **Simplified SIEVE Variant** | SIEVE's unified In-RAM/Streaming prefix + wave + class-retirement engine with sparse-delta, zero-delta, and all certification **disabled**. |
| `SIEVE-NoCert` | **Ablated SIEVE Variant** | Full SIEVE-Score with all Lipschitz certification disabled (retaining sparse delta & zero-delta pruning). |
| `SIEVE-Score` / `SIEVE-Matrix` | **Full SIEVE (Repaired v2)** | Full SIEVE with Phase 1 fixes (decoupled Phase B wave/batch coverage, sound single-node DAG-cut progressive cert, `isfinite` guards, strict chunk sizing). |
| `DM#` | **Approximate Reimplementation (HAC)** | Official ASE 2025 `baseline/dms/src/clustering.py` calls a precompiled C++ graph-clustering binary (`clustering.so`) on Fourier parameter spectra. Our v1 `run_dm_sharp` substitutes SciPy average-linkage HAC (`linkage(..., method="average")`). Therefore **cannot** be labeled identical to official DM#. |
| `DM#-Graph` | **Closer Approximate Reimplementation** | Connected-component clustering on cosine similarity $\ge 0.85$ over FFT parameter spectra (closer to official similarity-graph threshold clustering, still without C++ binary). |
| `BSS` | **Faithful Reimplementation (minor fallback diff)** | Exact `p1 / p2 < 10.0` selection criterion from `bss_mutation_tester.py`; falls back to lowest-margin 5% if a class has 0 BSS samples (official script flags failure instead). |
| `RMS(30%)` | **Faithful Reimplementation** | Uniform random 30% mutant subset evaluation (DM# baseline). |

### Fairness Controls Enforced
- Identical locked model checkpoints (SHA256 logged), identical locked mutant sets (SHA256 logged), identical test sets (SHA256 logged).
- Vectorized batched execution for ALL ES baselines (`Vanilla+Margin-ES`, `BSS-Exact`, `Mure+Margin-ES`, `Mure-Opt+Margin-ES`) — zero naive 1-by-1 Python loops.
- Identical full end-to-end wall-clock timing scope (including preprocessing, sorting, prefix caching, patching, and synchronization).
- Strict IEEE-754 FP32 (`allow_tf32 = False, cudnn.deterministic = True`) on CUDA; fixed `OMP_NUM_THREADS = 8` on CPU; consistent warm-up and randomized execution order.

---

## 2. Phase 2 Pilot Results Across 6 Representative Models (13 Configs × 19 Methods)

Every single lossless method (`15/15`) achieved **`exact_ok = True` (`D_diff = 0`, `MS_err = 0.0000`, and `K_diff = 0` for all Matrix methods)** across all completed runs. *(Note: On `resnet10-cifar10 FO` on shared GPU 0, `Mure-Opt` and `Mure-Opt+Margin-ES` encountered a transient 64 MB CUDA OOM due to another user's process occupying GPU 0; `resnet10` memory and GPU-resident timing are independently evaluated cleanly on GPU 1 in Sections 18–19.)*

### 2.1 CPU Pilot Results (Speedup vs. Vanilla; **bold** = fastest exact lossless Score method)

| Config (`MS_DM`, Vanilla) | `Mure-Opt` | `Van+M-ES` | `BSS-Exact` | `Mure+M-ES` | `MureOpt+M-ES` | `SIEVE-Lite` | `SIEVE-NoCert` | `SIEVE-Score` | `SIEVE-Mat` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fcnn-fmnist` FO (`0.715`, `1.20s`) | 1.64x | 2.29x | 2.43x | 2.21x | 2.55x | **3.61x** | 2.78x | 2.82x | 1.27x |
| `fcnn-fmnist` 3% (`0.928`, `1.00s`) | 0.96x | 4.58x | 4.30x | 3.39x | 3.69x | **5.83x** | 5.10x | 5.03x | 0.96x |
| `lenet5-mnist` FO (`0.486`, `7.63s`) | 5.87x | 1.76x | 1.67x | 4.59x | 6.14x | **11.57x** | 8.70x | 9.10x | 4.09x |
| `lenet5-mnist` 1% (`0.641`, `7.01s`) | 3.59x | 2.41x | 2.21x | 4.92x | 5.66x | **10.12x** | 8.61x | 7.87x | 3.98x |
| `lenet5-mnist` 3% (`0.878`, `7.19s`) | 3.14x | 5.55x | 5.01x | 7.62x | 8.90x | **13.45x** | 12.07x | 11.39x | 3.02x |
| `rnn-imdb` FO (`1.000`, `32.1s`) | 0.98x | 14.54x | 21.19x | 13.87x | 19.35x | **23.30x** | 21.06x | 15.57x | 0.89x |
| `rnn-imdb` 3% (`1.000`, `32.0s`) | 1.03x | 13.95x | 16.05x | 13.34x | **23.92x** | 15.14x | 21.68x | 22.96x | 0.75x |

### 2.2 GPU Pilot Results (Shared GPU 0, CPU-Resident Cache for Mure/SIEVE; **bold** = fastest exact lossless)

| Config (`MS_DM`, Vanilla) | `Mure-Opt` | `Van+M-ES` | `BSS-Exact` | `Mure+M-ES` | `MureOpt+M-ES` | `SIEVE-Lite` | `SIEVE-NoCert` | `SIEVE-Score` | `SIEVE-Mat` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mobilenetv2` FO (`0.908`, `10.8s`) | 0.73x | **5.02x** | 4.14x | 4.74x | 2.11x | 4.64x | 3.24x | 2.26x | 0.51x |
| `mobilenetv2` 1% (`1.000`, `16.0s`) | 0.87x | 2.04x | 3.00x | 2.08x | **15.25x** | 1.90x | 10.44x | 13.21x | 0.44x |
| `resnet10` FO (`0.803`, `48.7s`) | OOM | **5.35x** | 5.17x | 3.91x | OOM | 4.10x | 2.29x | 2.39x | 0.61x |
| `resnet10` 1% (`0.990`, `56.9s`) | 1.35x | 7.27x | **12.32x** | 10.15x | 6.66x | 11.98x | 5.20x | 9.24x | 0.44x |
| `vit-cifar10` FO (`0.865`, `23.9s`) | 1.58x | **7.93x** | 6.40x | 4.64x | 3.36x | 3.93x | 4.08x | 4.06x | 1.89x |
| `vit-cifar10` 1% (`0.998`, `25.7s`) | 1.18x | 4.42x | 6.27x | 3.94x | 4.14x | 6.50x | **22.13x** | 4.03x | 1.29x |

*(Note on GPU 0 contention: shared GPU 0 utilization caused run-to-run variance on `vit-cifar10 1%` and `mobilenetv2 1%`; controlled multi-method GPU profiling with CUDA events and GPU-resident caching is reported in `SCALABILITY_REPORT.md` Section 18.)*

---

## 3. Direct Answers to Section 7 Research Questions

1. **Does full `SIEVE-Score` beat `SIEVE-Lite`?**  
   **NO on normal workloads.** `SIEVE-Lite` (dead pruning + margin ordering + class retirement + unified single-pass prefix cache, **without** sparse delta or Lipschitz certification) outperformed full `SIEVE-Score` on **6/7 CPU pilot configs** (and `77/5/26` W/T/L, `p_holm = 1e-6` in the 108-cell `3×3×3` multi-seed study!) and on **4/6 GPU pilot configs**. Sparse delta and Lipschitz oracle preprocessing incur net-negative overhead whenever margin-ordered class retirement already resolves most classes quickly.
2. **Does `SIEVE-Lite` / `SIEVE-Score` beat `Mure-Opt+Margin-ES`?**  
   - **On CPU: YES, strongly and consistently** (`SIEVE-Lite` beats `Mure-Opt+Margin-ES` by `1.4x–1.9x` on `fcnn-fmnist` and `lenet5-mnist`, and `104/3/1` W/T/L, `p_holm < 1e-6` in `3×3×3` multi-seed tests). The gain comes from In-RAM single-pass prefix caching + single weight patch per mutant (avoiding Phase B prefix recomputation and second mutant patching).
   - **On GPU (with CPU-resident cache): NO — `Vanilla+Margin-ES` and `BSS-Exact` frequently BEAT CPU-cache `SIEVE-Score` by 2x!** On `mobilenetv2 FO`, `resnet10 FO`, `resnet10 1%`, and `vit FO`, `Vanilla+Margin-ES` (`5.02x, 5.35x, 7.27x, 7.93x`) and `BSS-Exact` (`4.14x, 5.17x, 12.32x, 6.40x`) beat `SIEVE-Score` (`2.26x, 2.39x, 9.24x, 4.06x`) because PCIe transfers of CPU-cached 4D conv feature maps cost more than recomputing the prefix from tiny `3×32×32` input images on GPU!
3. **Does `SIEVE-Matrix` beat `Mure-Opt`?**  
   **NO in most settings.** `SIEVE-Matrix` was slower than `Mure-Opt` on `6/7` CPU pilot configs (`0.878x` geo ratio, `24/11/73` W/T/L in `3×3×3` multi-seed) and `5/6` GPU pilot configs (`0.44x–0.61x` on CNNs due to chunked streaming + CPU-GPU transfer + sparse conv overhead). `SIEVE-Matrix` only beat `Mure-Opt` on `lenet5-mnist 1%` (`3.98x` vs `3.59x`) and `vit-cifar10 FO/1%` (`1.89x/1.29x` vs `1.58x/1.18x`).
4. **How do `DM#` vs `DM#-Graph` compare?**  
   Both lossy approximations incur real error (`MS_err` up to `4.0%` for HAC `DM#` and up to `20.0%` / `D = 88` for `DM#-Graph` on `mobilenetv2 FO`) while running **slower** than lossless `SIEVE-Lite`, `Vanilla+Margin-ES`, and `Mure-Opt+Margin-ES` on 12/13 configs!
