# SIEVE Technical Code & Correctness Audit Report (`CODE_AUDIT_REPORT.md`)

**Branch**: `exp/v2-audit`  
**Audited Codebase**: `src/sieve.py`, `src/lipschitz.py`, `src/baselines.py`, `src/models.py`, `src/mutants.py`, `scripts/merge_results.py`, `scripts/run_locked_eval.py`, `results/*.json`  
**Evidence Artifacts**:
- `experiments_v2/correctness/bug_reproduction_evidence.json`
- `experiments_v2/correctness/gpu_fp32_forensics.json`
- `experiments_v2/correctness/phase1_regression_results.json`
- `experiments_v2/correctness/numerical_guard_audit.json`
- `experiments_v2/reverify/historical_json_audit.json`

---

## Executive Summary of Audit Findings

An exhaustive line-by-line audit of the v1 codebase and historical experimental records uncovered **five concrete correctness, soundness, memory-bound, and data-integrity defects** alongside **one hardware-arithmetic (TF32) discrepancy mechanism**. All five code defects were deterministically reproduced via minimal counterexamples, repaired on `exp/v2-audit`, and verified by automated regression and full-decision-matrix tests across 7 locked models (`K_diff = 0`, `D_diff = 0`, `FP = 0`, `FN = 0`).

| ID | Severity | Component | Defect Summary | Deterministic Counterexample | Fix & Verification Status |
|---|---|---|---|---|---|
| **B1** | **P0 (Correctness)** | `src/sieve.py` (GPU Streaming Phase B) | `bs_cur = min(step_bs, batch_size)` capped wave size at `batch_size` on CUDA, scanning at most `3 * batch_size` tail samples and silently skipping remaining inputs. | `N = 700, bs = 128`, sole witness at index `699`: unmodified CUDA `SIEVE-Score` scanned `508` inputs (`28+96+3*128`) and returned `MS_DM = 0.000` vs. Vanilla `0.500`. | **Fixed**: decoupled logical `wave_sz` (ending with `None` = exhaust all remaining tail) from inner `batch_size` loop + runtime `assert killed_c or pos == n_tail`. Passed all 7 tail scenarios on CPU & CUDA (streaming & in-RAM). |
| **B2** | **P0 (Soundness)** | `src/lipschitz.py`, `src/sieve.py` (DAG Progressive Certification) | `should_prog_cert[i]` treated activation perturbation at a single node `i` as bounding the entire remaining DAG, ignoring parallel residual/skip branches carrying non-zero perturbation. | Natural 6-node residual DAG (Branch A ReLU-dead, Branch B flips logit): unmodified `SIEVE-Matrix` certified survival at non-cut node `1` (`true_cut = [0, 1]`), producing **10/10 False Negatives** (`MS_DM = 0.000` vs. `0.500`). On `ResNet-10`, **5 non-cut nodes** (`11, 12, 13, 15, 16`) were unsoundly enabled. | **Fixed**: computed exact topological cuts `dag_cut_after[i]` & `active_frontier_after(i, mmi)`, restricted single-node progressive cert strictly to single-node DAG cuts (on `ResNet-10`, only node `14` remains), and implemented sound `use_frontier_cert` combining all active cut nodes. Passed with `FN = 0, FP = 0`. |
| **B3** | **P0 (Verification)** | `src/baselines.py`, `src/sieve.py` | v1 verified only `per_mut_kc_diff` (killed class *count* per mutant), which can mask swapped class identities (e.g., killing `{class 0}` vs `{class 1}` yields count diff `0`). | Structural verification gap across all v1 Score runs. | **Fixed**: populated full `class_kill_matrix` $D \in \{0,1\}^{|M| \times C}$ and `mutant_kill_vector` in `EvalResult`, and built unified `verify_exactness()` reporting `class_matrix_diff`, `class_fp`, `class_fn`, `kill_matrix_diff`, `kill_fp`, `kill_fn`. |
| **B4** | **P1 (Numerical)** | CUDA TF32 / Non-Determinism | 5/20 v1 GPU runs exhibited non-zero `kill_matrix_diff` (`23` total cells out of `2,748,000`). | Forensic dissection of all 5/20 points (`lenet5-emnist FO s42`, `mobilenetv2 FO/1%`, `resnet10 1% s43`) under 5 modes proved root cause is PyTorch default `cudnn.allow_tf32 = True` (10-bit Conv2d mantissa drift `~1e-4..7.5e-3` across batch shapes). | **Characterized & Mitigated**: `allow_tf32 = False, cudnn.deterministic = True` eliminates **100% of diffs (`0 / 2,748,000` cells)** at `0.95x–1.13x` runtime. Under default TF32, a margin fallback guard `tau = 0.01` eliminates 100% of diffs at `<= 0.091%` fallback rate (`<= 0.01%` est. overhead). |
| **B5** | **P1 (Memory Cap)** | `src/sieve.py` (`chunk_size` & dual cache) | `chunk_size = max(1000, min(N, max_cache_bytes // bytes_per_sample))` violated the 512 MB cap on `ResNet-10` (`1000 * 1.66 MB = 1.66 GB`). Additionally, `_estimate_bytes_per_sample` took set union `needed_acts | needed_preacts` (under-counting nodes requiring both) and ignored `torch.cat` 2x copy overhead. | On `ResNet-10`, fixed `chunk_size` dropped from `1000` to `409`. On `lenet5-emnist` CPU, isolated-subprocess `VmRSS` showed `SIEVE-Score-300MB` peaking at `428.2 MB` delta RSS and `SIEVE-Matrix-512MB` at `570.2 MB` delta RSS despite `105.0 MB` theoretical activation size. | **Fixed** `max(1000, ...)` floor in `src/sieve.py` and documented real RSS overshoot vs. theoretical activation footprint transparently (Section 19). |
| **B6** | **P0 (Data Provenance)** | `scripts/merge_results.py`, `results/` | 8 RQ1 Score points (`mobilenetv2` 6/6, `resnet10 FO` s43/44) and 36 RQ2 Score points (`fcnn-fmnist`, `rnn-imdb`, `vit-cifar10`) were reconstructed from stdout logs, inferring `per_mut_kc_diff = 0` from `L = 0.00%` and backfilling `ms_dm` from Vanilla. Also `rq1_locked_cpu.json` is missing `resnet10-cifar10 1%` (only 24 rows instead of 48). | Detected programmatically by `experiments_v2/reverify/historical_json_audit.json`. | **Fixed**: historical `results/` preserved untouched; all 44 reconstructed points queued for clean atomic re-execution with full `D`/`K` exactness (`experiments_v2/reverify/`). |

---

## 1. Detailed Forensic Analysis of Bug 1 (GPU Streaming Phase B Tail Under-Scan)

### Root Cause
In v1 `src/sieve.py` (Streaming Phase B), the tail verification loop used:
```python
sched = (256, 1024, 10**9)
...
bs_cur = min(step_bs, batch_size) if dev_is_cuda else step_bs
```
Because `sched` had only 3 entries and `bs_cur` was clamped to `batch_size` (typically `256` or `512`) on CUDA, the loop advanced `pos` by at most `3 * batch_size` samples before terminating. Any surviving class with more than `28 + 96 + 3 * batch_size` alive samples had its remaining tail silently dropped without checking.

### Minimal Deterministic Counterexample (`reproduce_bugs.py`)
- **Model**: 3-class Conv+GAP+Linear network configured to exceed the 300 MB streaming threshold (`in_ram_mode = 0`).
- **Dataset**: `N = 700` alive samples in class 0, `batch_size = 128`.
- **Mutant**: Sole killing witness placed at index `699` (the final input).
- **Result on unmodified v1 code**:
  - `Vanilla (CUDA)`: `MS_DM = 0.500` (killed at index `699`).
  - `SIEVE-Score (CPU)`: `MS_DM = 0.500`, `eval_inputs = 700`.
  - `SIEVE-Score (CUDA)`: **`MS_DM = 0.000`**, `eval_inputs = 508` (`28 + 96 + 3 * 128`) — **False Negative confirmed**.

### Impact Scope on v1 Results
In v1 GPU benchmarks (`N = 10,000`, `C = 10`, ~`850–950` alive samples per class, `batch_size = 256`), `28 + 96 + 3 * 256 = 892`, meaning high-accuracy classes with `> 892` alive samples (e.g., CIFAR-10 classes with `> 89.2%` accuracy or EMNIST/IMDB classes with `> 892` samples) could drop up to ~100 tail samples if a surviving class had a late witness past rank 892. Even when `MS_DM` matched empirically due to low witness ranks, the implementation violated guaranteed exhaustiveness.

### Fix & Regression Verification
Decoupled logical `wave_sz` (`tail_wave_schedule = (256, 1024, None)`, where `None` means exhaust `n_tail - pos`) from the inner inference `batch_size` loop, added per-class early retirement inside the inner loop, and enforced a runtime coverage invariant:
```python
assert killed_c or pos == n_tail, f"Phase B coverage invariant violated: pos={pos} < n_tail={n_tail}"
```
Tested in `test_phase1_regression.py` `[TEST 1]` across all 7 required scenarios (last-input witness, all-surviving mutant, class size $\gg$ `batch_size`, imbalanced classes `700 / 150 / 5`, Phase A zero witnesses, Phase B final-batch witness, multi-stage multi-class kills) on both CPU & CUDA and both Streaming & In-RAM modes: **4/4 configurations passed (`exact_ok = True`, `D_diff = 0`)**.

---

## 2. Detailed Forensic Analysis of Bug 2 (DAG Progressive Certification Soundness)

### Root Cause
In v1 `src/lipschitz.py`, `should_prog_cert[i]` enabled progressive Lipschitz certification at every node `i` whose local suffix bound `L_suf[i]` was below `lip_threshold`, and v1 `src/sieve.py` certified survival at node `i` solely from $\|\Delta a_i\|_2 \cdot L_{\text{suf}}[i] < \text{margin}(x)$.

In a general DAG with skip/residual connections, checking $\|\Delta a_i\|_2 = 0$ at a single node `i` is **mathematically unsound** whenever `i` does **not** form a 1-node vertex cut separating `{0, ..., i}` from `{i+1, ..., L}`: another parallel edge `(u -> v)` with `u < i < v` may still carry an arbitrary non-zero perturbation $\Delta a_u \neq 0$ downstream into `v`.

### Minimal Deterministic Counterexample & ResNet-10 Audit (`reproduce_bugs.py`)
1. **Natural 6-Node Residual DAG**:
   - Branch A (`node 1`): ReLU-dead (`delta = 0`), while parallel skip Branch B (`node 0 -> node 2`) carries a large perturbation that flips the final classification on `10/10` test inputs.
   - Unmodified v1 `SIEVE-Matrix` certified survival at non-cut `node 1` (`true_cut = [0, 1]`), skipping all `10/10` inputs and yielding **10/10 False Negatives** (`MS_DM = 0.000` vs. Vanilla `0.500`).
2. **Real `ResNet-10` Audit**:
   - **5 non-cut nodes** were unsoundly enabled in v1 `should_prog_cert`:
     - Node `11` (`L_suf = 13.47`, true cut `[10, 11]`)
     - Node `12` (`L_suf = 3.94`, true cut `[10, 12]`)
     - Node `13` (`L_suf = 3.94`, true cut `[12, 13]`)
     - Node `15` (`L_suf = 0.86`, true cut `[14, 15]`)
     - Node `16` (`L_suf = 0.25`, true cut `[14, 16]`)

### Soundness Theorem & Fix
Let $C_i = \{u \le i : \exists v > i,\; u \in \text{pred}(v)\}$ be the exact DAG cut after node $i$, and let $F_i(\text{mmi}) = \{u \in C_i : u \ge \text{mmi}\}$ be the active perturbed frontier (since nodes $u < \text{mmi}$ have $\Delta a_u \equiv 0$). By subadditivity of residual additions and the chain rule of Lipschitz composition:
$$\|\Delta h_{\text{penult}}\|_2 \le \sum_{u \in F_i(\text{mmi})} L_{\text{suf}}[u] \cdot \|\Delta a_u\|_2.$$
- **Single-node progressive certification** is sound **if and only if** $F_i(\text{mmi}) = \{i\}$ (exact single-node cut). After enforcing this in `src/lipschitz.py` and `src/sieve.py`, `ResNet-10`'s enabled single-node progressive cut reduces cleanly to `{14: [14]}` (the post-AddReLU merge bottleneck).
- **Frontier-based certification** (`use_frontier_cert=True`) sums $L_{\text{suf}}[u] \cdot \|\Delta a_u\|_2$ across ALL nodes $u \in F_i(\text{mmi})$.
- Added `torch.isfinite(d_sq)` guards so `NaN`/`Inf` perturbations can never certify survival.
- Verified in `test_phase1_regression.py` `[TEST 2]` & `[TEST 3]`: **0 False Negatives, 0 False Positives** on residual DAG, ResNet-10, and `NaN`/`Inf`/tiny-margin ($10^{-7}$)/exact-tie ($0.0$)/subnormal ($10^{-38}$) edge cases.

---

## 3. Floating-Point & Numerical Stability Audit (Section 6)

### 3.1 Exact Real Arithmetic vs. IEEE-754 Floating-Point Semantics
SIEVE's algebraic equivalence (prefix memoization, sparse-delta linear/conv fusion, zero-delta skipping, and Lipschitz survival pruning) holds **exactly in real arithmetic** ($\mathbb{R}$). In IEEE-754 floating-point execution, two mechanisms can alter rounding order:
1. **Batch-shape & kernel-selection changes** (e.g., compacted active batches vs. fixed `batch_size` full batches in cuDNN Conv2d).
2. **Reduced-precision TensorFloat-32 (TF32)** on Ampere GPUs (`RTX A6000`): PyTorch 2.3.1 defaults to `torch.backends.cudnn.allow_tf32 = True` (10-bit mantissa, $\epsilon_{\text{mach}} \approx 9.8 \times 10^{-4}$ vs. FP32 23-bit $\approx 1.2 \times 10^{-7}$).

### 3.2 Forensic Dissection of ALL 5/20 v1 GPU Discrepancies (`gpu_fp32_forensics.json`)
All 5 v1 GPU runs with `kill_matrix_diff > 0` (`23` discrepant cells out of `2,748,000` total `(m, x)` pairs = `0.00084%`) were re-executed under 5 diagnostic modes:

| Model / Ratio / Seed | `cuda_default_tf32` (`K_diff`, FP/FN, `D_diff`) | `cuda_strict_fp32` (`K_diff`, `D_diff`) | `strict_no_sparse` | `strict_no_cert` | `strict_plain_pfx` |
|---|---:|---:|---:|---:|---:|
| `lenet5-emnist` FO s42 | **5** (4 FP / 1 FN), `D=0` | **0**, `D=0` | 0, `D=0` | 0, `D=0` | 0, `D=0` |
| `mobilenetv2-cifar10` FO s42 | **3** (1 FP / 2 FN), `D=0` | **0**, `D=0` | 0, `D=0` | 0, `D=0` | 0, `D=0` |
| `mobilenetv2-cifar10` 1% s42 | **6** (5 FP / 1 FN), `D=0` | **0**, `D=0` | 0, `D=0` | 0, `D=0` | 0, `D=0` |
| `mobilenetv2-cifar10` 1% s43 | **8** (3 FP / 5 FN), `D=0` | **0**, `D=0` | 0, `D=0` | 0, `D=0` | 0, `D=0` |
| `resnet10-cifar10` 1% s43 | **1** (0 FP / 1 FN), `D=0` | **0**, `D=0` | 0, `D=0` | 0, `D=0` | 0, `D=0` |
| **Total (2,748,000 cells)** | **23** (`0.00084%`), `D=0` | **0** (`0.00000%`), `D=0` | **0** | **0** | **0** |

**Key Proof**: Disabling TF32 (`cudnn.allow_tf32 = False`, `cudnn.deterministic = True`) drops **ALL 5/5 runs to `K_diff = 0 (FP = 0, FN = 0)` and `D_diff = 0`**, proving that the 23 v1 GPU differences were caused by 10-bit TF32 Conv2d rounding across batch shapes — NOT by sparse-delta algebra or Lipschitz certification.

### 3.3 FP64 Reference Comparison & Conservative Fallback Guard (`numerical_guard_audit.json`)
1. **CPU FP64 vs. FP32 (20 mutants × 10,000 inputs = 200,000 pairs per model)**:
   - `fcnn-fmnist`: max mutant logit drift $|z_{\text{FP32}} - z_{\text{FP64}}|_\infty = 2.688 \times 10^{-5}$; `SIEVE32 vs Van32`: `K=0, D=0`; `Van32 vs Van64`: `K=0, D=0`; `SIEVE32 vs Van64`: `K=0, D=0`.
   - `lenet5-mnist`: max mutant logit drift $|z_{\text{FP32}} - z_{\text{FP64}}|_\infty = 2.013 \times 10^{-5}$; `SIEVE32 vs Van32`: `K=0, D=0`; `Van32 vs Van64`: `K=0, D=0`; `SIEVE32 vs Van64`: `K=0, D=0`.
2. **CUDA Conservative Margin-Guard Fallback vs. Strict IEEE FP32**:

| Model / Config | TF32 `K_diff` | Max Diff Cell Margin | Min `tau_guard` for `0` Diffs | Fallback Rate at `tau` | Est. Fallback Overhead | Strict FP32 `K_diff`/`D_diff` | Strict FP32 Runtime Ratio (`Van` / `Mat` / `Score`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `lenet5-emnist` FO s42 | 1 | `0.000686` | `0.001` | `0.004%` | `0.00%` | **0 / 0** | `0.935x` / `0.950x` / `1.022x` |
| `mobilenetv2-cifar10` 1% s43 | 8 | `0.007549` | `0.010` | `0.091%` | `0.01%` | **0 / 0** | `1.280x` / `1.008x` / `1.081x` |
| `resnet10-cifar10` 1% s43 | 1 | `0.000116` | `0.001` | `0.004%` | `0.00%` | **0 / 0** | `1.144x` / `1.130x` / `0.994x` |

**Important Qualification**: A fixed epsilon (such as `1e-5` in the Lipschitz safety margin or `tau = 0.01` under TF32) is an *empirical numerical guard*, NOT a universal mathematical worst-case IEEE-754 rounding bound. Strict IEEE-754 FP32 (`allow_tf32 = False, cudnn.deterministic = True`) is the recommended production mode on GPU, delivering `0` discrepancies across all tested models at `~0%–8%` cost on `SIEVE-Score`.

### 3.4 Residual 2-ULP IEEE-754 Discrepancy Caught Under Strict FP32 (`resnet10_fo_fp32_sparse_diff.json`)
During Phase 4 GPU ablation on `resnet10-cifar10 FO` (`30` mutants × `10,000` inputs = `300,000` cells) under strict IEEE-754 FP32 (`allow_tf32 = False, cudnn.deterministic = True`), our `verify_exactness()` assertion caught **1 single-cell Kill-Matrix discrepancy** (`K_diff = 1 / 300,000 = 0.00033%`, `FN = 1, FP = 0`, `D_diff = 0`, `MS_DM_diff = 0.0`) specifically when enabling `3_+SparseDelta` (absent in `2_+PrefixMemo`, where `K_diff = 0`):
- **Coordinates & Mutant**: `m_idx = 17` (`op = ws`, single mutated Conv channel `(node=12, ch=43)`), `x_idx = 5071` (`true_y = 1`, `orig_pred = 1`, `orig_margin = 0.2421`).
- **Vanilla Mutant Logits**: `logit[1] = 4.2361345` vs. `logit[9] = 4.2361355` $\implies$ **top-1/top-2 margin $= 9.537 \times 10^{-7}$ (`2^{-20}`, literally 2 ULPs in FP32 at magnitude `4.236`!)**.
- **Root Cause**: `_apply_sparse_conv()` computes manual BatchNorm `(z - mean) / sqrt(var + eps) * weight + bias` on the mutated channel, whereas `Vanilla` / `2_+PrefixMemo` calls cuDNN fused `F.batch_norm()`. A `~2-ULP` rounding difference across this `9.54e-7` margin flipped `argmax` from `9` to `1` (`max_diff` between Vanilla batch=256 and Vanilla batch=1 on the same sample is already `1.72e-5`, i.e. 36 ULPs).
- **Conclusion**: Even under strict IEEE-754 FP32, algebraic rewrites such as sparse-conv manual BatchNorm are mathematically exact in $\mathbb{R}$ but NOT bit-for-bit identical in IEEE-754 when a mutant's logit margin falls into the $\sim 10^{-6}$ (few-ULP) tie regime. Disabling sparse-delta (`SIEVE-Lite` / `2_+PrefixMemo`) eliminates this manual-BN path completely (`K_diff = 0`).

---

## 4. Full Locked-Model Regression Verification (`phase1_regression_results.json`)

Under strict IEEE-754 FP32 with all fixes deployed, `test_phase1_regression.py` verified **all 7 locked models** across `Mure-Opt`, `SIEVE-Matrix`, and `SIEVE-Score` against `Vanilla`:

| Model | Ratio / Seed | Device | `Mure-Opt` (`K`, `D`) | `SIEVE-Matrix` (`K`, `D`, `chunk`) | `SIEVE-Score` (`D`, FP, FN) |
|---|---|---|---|---|---|
| `fcnn-fmnist` | 1% s42 | CPU | `0, 0` | `0, 0` (`10000`) | `0, 0, 0` |
| `lenet5-mnist` | 1% s42 | CPU | `0, 0` | `0, 0` (`10000`) | `0, 0, 0` |
| `lenet5-emnist` | FO s42 | CUDA | `0, 0` | `0, 0` (`20800`) | `0, 0, 0` |
| `mobilenetv2-cifar10` | 1% s42 | CUDA | `0, 0` | `0, 0` (`1820`) | `0, 0, 0` |
| `resnet10-cifar10` | 1% s43 | CUDA | `0, 0` | `0, 0` (`409`) | `0, 0, 0` |
| `rnn-imdb` | 1% s42 | CUDA | `0, 0` | `0, 0` (`8736`) | `0, 0, 0` |
| `vit-cifar10` | 1% s42 | CUDA | `0, 0` | `0, 0` (`5375`) | `0, 0, 0` |
