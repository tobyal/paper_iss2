# P0 Reliability, Correctness & Timing Audit Report

- **Branch**: `exp/v3-core-verify`
- **Artifacts**:
  - `experiments_v3/p0_reliability/p0_1_historical_audit.json` + `p0_1_repaired_points/*.json`
  - `experiments_v3/p0_reliability/p0_2_correctness_results.json`
  - `experiments_v3/p0_reliability/p0_3_gpu_timing_audit.json`
  - `experiments_v3/p0_reliability/p0_4_filtering_protocols.json`
- **Scripts**: `experiments_v3/p0_reliability/p0_{1,2,3,4}_*.py`

---

## P0.1 Historical Record & `verbatim_log` Audit

Automated scanning across all `results/*.json` (v1) and `experiments_v2/` (v2) revealed:

| Audit Metric | Verified Count | Details |
|---|---|---|
| Unique v1 `verbatim_log` configs | **44** | 8 in `rq1_locked_cpu.json` + 36 in `rq2_scaling_cpu.json` |
| Matched in `experiments_v2/reverify/` | **43 / 44** | 100% element-wise `D_diff = 0` on matched points |
| **Missed in v2 (seed mismatch)** | **1** | `resnet10-cifar10 FO s42` (historical seeds were `42, 43`; v2 ran `43, 44`) |
| Extra non-verbatim config in v2 | **1** | `resnet10-cifar10 FO s44` |
| CPU-original vs GPU-reverified mismatches | **31** | Heavy models were re-verified on CUDA rather than CPU (explicitly separated; never mixed for CPU timing claims) |
| Recorded errors in `experiments_v2/` | **2** | `phase2_pilot/resnet10-cifar10_FO_s42_cuda.json`: `Mure-Opt` and `Mure-Opt+Margin-ES` OOM under shared-GPU contention |

### Repaired & Verified Missing Points (`p0_1_repaired_points/`)
All 4 repaired/missing `resnet10-cifar10` points (`FO s42`, `1% s42/43/44` on CUDA, strict FP32) completed with full `D` and `K` verification against Vanilla:
- **`FO s42`**: `Vanilla 19.09s`, `Mure-Opt 0.37× (D=0, K=0)`, `Vanilla+Margin-ES 2.54× (D=0)`, `Mure-Opt+Margin-ES 2.81× (D=0)`, `SIEVE-Lite 2.81× (D=0)`, `SIEVE-Score 1.56× (D=0)`, `SIEVE-Matrix 0.42× (D=0, K=1)` — reproducing the exact 1-cell strict-FP32 sparse-conv diff investigated in P0.2.
- **`1% s42 / s43 / s44`**: ALL 7 methods achieved **`D_diff = 0, K_diff = 0`** across all 3 seeds (`Vanilla+Margin-ES = 8.42×–12.92×`, beating CPU-cached `SIEVE-Lite = 4.49×–6.76×` and `Mure-Opt = 0.32×–0.41×`).

---

## P0.2 Adversarial Synthetic Correctness Suite & Live FP32 Reference Fallback

### Part A: Fixed Orthogonal-Trigger 9-Scenario Suite (`D_diff = 0, K_diff = 0`)
Fixed the v2 synthetic regression test defect where placing trigger spikes on `in_c0` caused the original model to misclassify intended Class 1/2 witnesses as Class 0. The v3 synthetic model uses 6 dedicated orthogonal trigger channels (`in_c4..in_c9`, original weight `= 0.0`) with explicit assertions verifying 100% original-model accuracy on all alive witnesses and 100% misclassification on all 50 dead inputs.

All **13 lossless methods** (`Mure`, `Mure-Opt`, `SIEVE-Matrix`, `Vanilla+Dead`, `Vanilla+Random-ES`, `Vanilla+Margin-ES`, `BSS-Exact`, `Mure+Margin-ES`, `Mure-Opt+Margin-ES`, `SIEVE-Lite`, `SIEVE-NoCert`, `SIEVE-Score(stream=True/False)`) passed across **3 batch sizes (`32, 128, 256`) × 2 devices (`cpu, cuda`) = 78/78 runs (`D_diff = 0, K_diff = 0`)** covering:
1. Sole witness at very last input (`idx = 1499` of 1,500-sample tail),
2. Exact wave/phase boundaries (`idx = 2, 28, 124, 380`),
3. All-surviving mutant (`MS = 0`, trigger exclusively on dead inputs → `0 FP`),
4. Empty class (`0` samples) and extreme imbalance (`1500 / 400 / 0 / 3`),
5. Originally misclassified inputs with strong triggers (`0 FP`),
6. Extra-long class tail (`1,500 > 10 × bs`),
7. Multi-branch diamond residual DAG (both single-cut and frontier certification exact, `FN = 0, FP = 0`),
8. Numerical edge cases: `1e-7` margin, exact `0.0` tie, `1e-38` subnormal, `NaN`, and `Inf` (`cpu` and `cuda`, `D_diff = 0, K_diff = 0`).

### Part B: Exact Root Cause & Live Online Fallback for Strict-FP32 Sparse-Conv Diff (`resnet10-cifar10 FO`, `m=17, x=5071`)
Dissecting Node 12 Channel 43 against CPU FP64 ground truth isolated the **exact numerical cause**:

| Path at Node 12 (Ch 43) | Max Abs Diff vs FP64 | Final Margin (`logit[9] - logit[1]`) | Predicted Class |
|---|---|---|---|
| Full 64-ch `conv2d` + cuDNN `F.batch_norm` (Vanilla) | `3.504e-05` | `+9.537e-07` (`+2 ULPs`) | `9` |
| Full 64-ch `conv2d` + Manual BN | `3.504e-05` (`BN diff = 2.384e-07`) | `+4.768e-07` | `9` |
| 1-ch Sparse `conv2d` + cuDNN `F.batch_norm` | **`2.721e-06`** (12.9× closer to FP64!) | `-4.768e-07` | `1` |
| 1-ch Sparse `conv2d` + Manual BN (`src/sieve.py`) | **`2.721e-06`** | `-9.537e-07` | `1` |

- **Root cause**: NOT manual BN (`diff = 2.38e-7`, same prediction), but **cuDNN convolution algorithm selection** between 64-channel `conv2d` (Winograd / implicit GEMM, `3.50e-5` error vs FP64) and 1-channel sparse `conv2d` (direct kernel, `2.72e-6` error vs FP64). Because sample `5071` sits at a `9.54e-7` (2-ULP) margin, this `3.46e-5` kernel difference flips 1 cell out of 300,000 (`D_diff = 0`, `K_diff = 1`).
- **Live Online Reference-Execution Fallback** (computing margins directly from sparse-path logits online and re-running actual batch-aligned Vanilla forward on flagged cells):

| Guard Threshold `tau` | Flagged Cells (`/ 300,000`) | Trigger Rate | Ref Batches Run | Actual Fallback Time | Overhead vs `SIEVE-Matrix` (`74.13s`) | `K_diff` | `D_diff` |
|---|---|---|---|---|---|---|---|
| None (no fallback) | 0 | 0.0000% | 0 | `0.0000s` | `0.000%` | `1` | `0` |
| `1e-5` | 1 | `0.0003%` | 1 | `0.0155s` | **`+0.021%`** | **`0`** | **`0`** |
| `1e-4` | 1 | `0.0003%` | 1 | `0.0148s` | **`+0.020%`** | **`0`** | **`0`** |
| `1e-3` | 7 | `0.0023%` | 7 | `0.1142s` | **`+0.154%`** | **`0`** | **`0`** |

*(Note: `SIEVE-Lite` disables sparse-delta conv2d completely and therefore achieves `K_diff = 0, D_diff = 0` without needing fallback.)*

---

## P0.3 GPU Timing Reliability & Anomaly Resolution (11 Randomized Repetitions)

Re-ran all 6 GPU benchmarks (`mobilenetv2`, `resnet10`, `vit` × `FO, 1%`) with warmup, CUDA sync, per-run `nvidia-smi` telemetry, randomized method order, and auto-escalation from 7 → 11 reps whenever CV > 5% (all 100% exact, `D_diff = 0`):

| Benchmark (11 rand reps) | `Vanilla` Med (s) | `Vanilla+Margin-ES` | `Mure-Opt-GPU(2G)` | `Mure-GPU+ES(1G)` | `SIEVE-Hybrid(1G)` | `SIEVE-Lite(CPU-Cache)` | Ratio `Hybrid/Mure-GPU+ES` (@1G / @2G) |
|---|---|---|---|---|---|---|---|
| **`mobilenetv2 r1`** (PhB empty!) | `6.330` (CV 4.6%) | `0.811s` (`7.81×`) | `4.738s` (`1.34×`) | **`0.641s` (`9.88×`)** | **`0.672s` (`9.41×`)** | `0.739s` (`8.57×`) | **`1.050×` / `1.105×`** |
| **`vit r1`** (PhB ~empty) | `11.650` (CV 10.4%) | `0.891s` (`13.08×`) | `8.046s` (`1.45×`) | **`0.870s` (`13.39×`)** | **`0.850s` (`13.70×`)** | `0.927s` (`12.57×`) | **`0.977×` / `1.007×`** |
| **`mobilenetv2 FO`** (PhB active) | `6.204` (CV 23.9%) | `1.403s` (`4.42×`) | `2.772s` (`2.24×`) | **`0.803s` (`7.73×`)** | `1.375s` (`4.51×`) | `1.957s` (`3.17×`) | **`1.713×` / `1.883×`** |
| **`resnet10 FO`** (PhB active) | `21.424` (CV 28.3%) | `5.920s` (`3.62×`) | `9.461s` (`2.26×`) | **`3.025s` (`7.08×`)** | `8.270s` (`2.59×`) | `11.724s` (`1.83×`) | **`2.734×` / `3.136×`** |
| **`resnet10 r1`** (PhB active) | `22.018` (CV 26.4%) | **`1.770s` (`12.44×`)** | `21.609s` (`1.02×`) | **`1.796s` (`12.26×`)** | `3.363s` (`6.55×`) | `5.515s` (`3.99×`) | **`1.873×` / `1.844×`** |
| **`vit FO`** (PhB active) | `11.558` (CV 26.6%) | `2.271s` (`5.09×`) | `5.679s` (`2.04×`) | **`1.213s` (`9.53×`)** | `2.229s` (`5.19×`) | `2.374s` (`4.87×`) | **`1.838×` / `1.696×`** |

**Conclusions from P0.3**:
1. **v2 6.4× Anomaly Resolved**: When Phase B is empty (`mobilenetv2 1%`, `vit 1%`), `Mure-GPU+Margin-ES` and `SIEVE-Hybrid-GPU` execute the exact same code path, allocate identical VRAM (`157.1 MB` / `172.5 MB`), and achieve **`1.05×` / `0.98×` parity** over 11 randomized reps. The v2 single-shot `6.4×` spike was transient shared-GPU contention (explicitly confirmed by `nvidia-smi` telemetry showing 19%–99% external tenant GPU spikes during shared-host runs).
2. **Real Algorithmic Gap in Phase B**: Whenever Phase B is non-empty (`FO` suites and `resnet10 1%`), keeping Phase B prefix caches on GPU (`Mure-GPU+Margin-ES`) genuinely beats CPU-cached Phase B (`SIEVE-Hybrid-GPU`) by **`1.70×–3.14×`** and beats `SIEVE-Lite-CPU-Cache` by **`1.96×–3.88×`**.

---

## P0.4 Mutant Filtering Protocol Comparison (3 Scenarios)

Models were freshly trained strictly on 80% of training data (`48k` FMNIST/MNIST, `40k` CIFAR-10), holding out 20% (`12k` / `10k`) **100% unseen during training** (`fcnn-fmnist`: val `88.13%` / test `86.82%`; `lenet5-mnist`: val `98.08%` / test `98.15%`; `resnet10-cifar10`: val `84.91%` / test `84.15%`).

| Config | S1 Locked Eval Speedup (`Mure-Opt` / `SIEVE-Lite`) | S2 Unseen-Val Filter Time (Acc%) | S2 Single-Shot E2E Speedup (`SIEVE-Lite`) | S3 Test-Filter Time + Reuse Postproc | S3 Reuse Exactness (`K` / `D`) | `MS_DM` (S2 Val-Filt vs S3 Test-Filt) |
|---|---|---|---|---|---|---|
| `fcnn-fmnist FO` (CPU) | `1.16×` / **`1.58×`** | `0.777s` (93.0%) | `1.17×` | `0.661s` + **`0.0022s`** | `0 / 0` | `0.7000` vs `0.7000` |
| `fcnn-fmnist 1%` (CPU) | `1.41×` / **`2.56×`** | `0.685s` (93.0%) | `1.34×` | `0.687s` + **`0.0019s`** | `0 / 0` | `0.7000` vs `0.7000` |
| `lenet5-mnist FO` (CPU) | `5.77×` / **`14.87×`** | `28.350s` (100.0%) | `1.56×` | `9.493s` + **`0.0062s`** | `0 / 0` | `0.4675` vs `0.4675` |
| `lenet5-mnist 1%` (CPU) | `5.91×` / **`10.61×`** | `8.748s` (93.0%) | `1.66×` | `10.884s` + **`0.0028s`** | `0 / 0` | `0.6275` vs `0.6225` |
| `resnet10 FO` (GPU) | `0.33×` / **`1.62×`** | `23.657s` (83.3%) | `1.21×` | `45.792s` + **`0.0206s`** | `0 / 0` | `0.8200` vs `0.8200` |
| `resnet10 1%` (GPU) | `0.31×` / **`2.21×`** | `73.092s` (48.4%) | `1.14×` | `46.338s` + **`0.0078s`** | `0 / 0` | `0.9800` vs `0.9767` |

**Scientific Implications**:
1. **Unseen-Validation Filtering Preserves MS Fidelity**: Filtering on a truly unseen 20% holdout validation set produces virtually identical `MS_DM` (`|ΔMS| <= 0.005`) while eliminating test-set leakage.
2. **Scope Boundary of Evaluation Acceleration**: In Scenario 3 (when mutants are filtered directly on the single target test set), reusing filter-time predictions produces exact `K` and `D` in `0.002–0.021s`, rendering post-hoc re-evaluation redundant. In Scenario 2 (single-shot evaluation after unseen-val filtering), unaccelerated candidate filtering dominates (`48%–100%` acceptance), capping single-shot E2E speedup at `1.14×–1.66×`. Mutation evaluation acceleration provides its primary value in **Scenario 1 / multi-suite evaluation** (evaluating a locked/validated mutant bank across multiple candidate test suites, regression tests, or adequacy optimization loops).
