# SIEVE DNN Mutation Testing: Comprehensive v2 Experimental Plan (`EXPERIMENT_PLAN.md`)

**Branch**: `exp/v2-audit` (historical v1 `main` @ `0a4a3f0` and `results/` preserved untouched)  
**Anchor Papers**: Mure (*ISSTA 2026*), DM# (*ASE 2025*), BSS, DeepMutation / DeepMutation++  
**Objective**: Rigorous, reviewer-grade technical audit, correctness repair, fair same-semantic baseline comparison, causal mechanism disentanglement, component ablation, hardware/memory profiling, and statistical verification — preserving all positive, negative, null, and anomalous findings.

---

## 1. Six Core Acceptance Questions

All experiments are explicitly organized to answer six falsifiable scientific questions:

1. **Q1 (Decision Exactness)**: Does SIEVE truly preserve full target decision consistency — full class-level kill matrix $D \in \{0,1\}^{|M| \times C}$ for `SIEVE-Score` and full per-input kill matrix $K \in \{0,1\}^{|M| \times N}$ for `SIEVE-Matrix` — under exact arithmetic and real IEEE-754 floating-point execution?
2. **Q2 (Same-Semantic Baselines)**: Does SIEVE outperform simple combinations of `Mure` / `Mure-Opt` + exact class-wise early stopping (`Vanilla+Margin-ES`, `BSS-Exact`, `Mure+Margin-ES`, `Mure-Opt+Margin-ES`, `SIEVE-Lite`, `SIEVE-NoCert`)?
3. **Q3 (Mechanism Attribution & Interaction)**: Which mechanisms drive SIEVE's speedup, what is each component's independent (LOO) and incremental contribution, and which components exhibit neutral or negative net returns?
4. **Q4 (Saturation vs. Prefix Collapse)**: Is SIEVE's high-mutation-rate advantage primarily driven by mutation score saturation ($MS_{DM} \to 1$), prefix reuse collapse, or genuine multi-layer acceleration?
5. **Q5 (Hard-to-Kill & Low-ES Regimes)**: Does SIEVE remain effective on hard-to-kill mutants, 100%-surviving mutants ($MS_{DM} = 0$), late-witness distributions, and high-margin test suites where early stopping has low or zero opportunity?
6. **Q6 (GPU-Resident Baselines & Real Memory)**: Is SIEVE competitive against well-optimized GPU-resident and VRAM-bounded baselines (`Mure-GPU-Resident`, `Mure-Opt-GPU-Resident`, `Mure-GPU+Margin-ES`, `SIEVE-Hybrid-GPU`), and do its memory bounds hold under isolated-subprocess real peak RSS / CUDA memory measurement?

---

## 2. Independent Variables, Control Variables, and Metrics

| Dimension | Levels / Values |
|---|---|
| **Models (10 locked + 2 standard large)** | Locked v1: `fcnn-{mnist,fmnist,kmnist}`, `lenet5-{mnist,fmnist,emnist}`, `mobilenetv2-cifar10`, `resnet10-cifar10`, `rnn-imdb`, `vit-cifar10`. New standard large (Sec. 17): `ResNet-18` (11.17M params, 8 residual blocks), `VGG-11-BN` (9.75M params) on CIFAR-10. |
| **Mutation Ratios** | `FO` ($k=1$ unit), `0.5%`, `1%`, `2%`, `3%`, `5%` (reporting exact unit counts $k$, acceptance rates, and `FO`/`1%` collapse where $\lfloor 0.01 U \rfloor < 1$). |
| **Mutation Operators** | `GF` (Gaussian Fuzzing), `WS` (Weight Shuffling), `NAI` (Neuron Activation Inverse), `NEB` (Neuron Effect Blocking) — analyzed both combined and per-operator. |
| **Lossless Matrix Methods (4)** | `Vanilla`, `Mure`, `Mure-Opt`, `SIEVE-Matrix`. |
| **Lossless Score Methods (11)** | `Vanilla-Score`, `Vanilla+Dead`, `Vanilla+Random-ES`, `Vanilla+Margin-ES`, `BSS-Exact`, `Mure+Random-ES`, `Mure+Margin-ES`, `Mure-Opt+Margin-ES`, `SIEVE-Lite`, `SIEVE-NoCert`, `SIEVE-Score`. |
| **Lossy Reference Methods (4)** | `DM#` (HAC), `DM#-Graph` (similarity-graph threshold), `BSS`, `RMS(30%)`. |
| **GPU Cache Strategies (Sec. 18)** | `Vanilla-GPU`, `Mure-CPU-Cache`, `Mure-Opt-CPU-Cache`, `Mure-GPU-Resident`, `Mure-Opt-GPU-Resident`, `Mure-GPU+Margin-ES`, `SIEVE-Score-CPU-Cache`, `SIEVE-Lite-CPU-Cache`, `SIEVE-Hybrid-GPU` across VRAM budgets `512MB, 1GB, 2GB, 4GB`. |
| **Control Variables** | Identical locked checkpoints (SHA256 logged), identical locked mutant sets (SHA256 logged), identical test datasets (SHA256 logged), identical PyTorch DAG runtime, fixed `OMP_NUM_THREADS=8` (`OMP_WAIT_POLICY=PASSIVE`), strict IEEE-754 FP32 (`allow_tf32=False, cudnn.deterministic=True`) for bit-exact GPU validation (with explicit comparison to default TF32), consistent warm-up, randomized method execution order per repetition. |
| **Correctness Metrics** | `ms_dm_diff`, `ms_classic_diff`, `per_mutant_count_diff`, `mutant_kill_vector_diff`, `class_matrix_diff`, `class_fp`, `class_fn`, `kill_matrix_diff`, `kill_fp`, `kill_fn`. Missing fields recorded as `null`, NEVER backfilled with `0`. |
| **Performance & Resource Metrics** | End-to-end `time_s`, `preprocess_s`, CUDA event elapsed time, `torch.profiler` CPU/CUDA/memcpy breakdown, evaluated input count, certified/zero-delta skipped counts, isolated-subprocess OS `VmHWM`/`ru_maxrss` peak RSS, `torch.cuda.max_memory_allocated/reserved`. |
| **Statistical Metrics** | Mean, Median, Std, IQR, two-stage hierarchical bootstrap 95% CI, geometric & arithmetic mean speedup, aggregate runtime ratio vs. mean per-run ratio, model-level macro vs. run-level micro average, Win/Tie/Loss ($\pm 2\%$ band), Cliff's $\delta$, rank-biserial correlation, paired Wilcoxon signed-rank test with Holm–Bonferroni correction. |

---

## 3. Staged Execution Schedule & Hypotheses Tested

### Phase 1 (P0): Correctness, Soundness & Floating-Point Audit
- **Scripts**:
  - `experiments_v2/correctness/exactness.py` — Unified `verify_exactness()` verifier.
  - `experiments_v2/correctness/reproduce_bugs.py` — Minimal deterministic counterexamples for Bug 1 (GPU Phase B tail under-scan) and Bug 2 (non-cut residual DAG progressive certification).
  - `experiments_v2/correctness/audit_gpu_fp32_diffs.py` — Forensic dissection of all 5/20 v1 GPU `kill_matrix_diff > 0` runs under 5 precision/path modes.
  - `experiments_v2/correctness/test_phase1_regression.py` — 7 tail scenarios (CPU/CUDA $\times$ Streaming/In-RAM), residual DAG single-cut & frontier cert tests, numerical edge cases ($10^{-7}$ margin, exact tie, $10^{-38}$ subnormal, `NaN`/`Inf`), and full `D`/`K` exactness on 7 locked models.
  - `experiments_v2/correctness/audit_numerical_guard.py` — FP64 vs. FP32 exactness & conservative margin-guard fallback sweep under TF32 vs. strict FP32 overhead.
- **Hypothesis Tested**: Every claimed lossless mode achieves `D_diff = 0` (and `K_diff = 0` for Matrix mode) once Bug 1, Bug 2, and TF32 non-determinism are fixed.

### Phase 2 (P0): Same-Semantic Lossless Baselines & Pilot Benchmark
- **Scripts**: `experiments_v2/baselines/lossless_baselines.py`, `experiments_v2/baselines/run_phase2_pilot.py`.
- **Configs**: 6 representative models (`fcnn-fmnist`, `lenet5-mnist`, `rnn-imdb`, `mobilenetv2-cifar10`, `resnet10-cifar10`, `vit-cifar10`) at `FO`, `1%`, and `3%` (13 total pilot configs $\times$ 19 methods).
- **Hypothesis Tested**: Whether full `SIEVE-Score` outperforms `Vanilla+Margin-ES`, `BSS-Exact`, `Mure+Margin-ES`, `Mure-Opt+Margin-ES`, `SIEVE-Lite`, and `SIEVE-NoCert`.

### Phase 3 (P0): Core Mechanism Audit & Controlled Studies A–F
- **Scripts**:
  - `experiments_v2/mechanism_audit/audit_prefix_reuse.py` (Sec. 9: hypergeometric theory vs. pre-/post-filter `mmi`, acceptance rates, node/FLOPs/latency reuse, cache size, H2D/D2H across `FO, 0.5%, 1%, 2%, 3%, 5%`).
  - `experiments_v2/mechanism_audit/audit_witness_distribution.py` (Sec. 10: 9 input orderings including Oracle across $K \in \{1..128\}$, killed-conditioned & all-pairs surviving costs).
  - `experiments_v2/mechanism_audit/run_controlled_studies.py` (Sec. 11: Exp A location, Exp B perturbation magnitude, Exp C matched MS bands, Exp D per-operator, Exp E hard-to-kill/MS=0 mutants, Exp F pre-defined test-suite quality regimes).
- **Hypotheses Tested**: Disentangles prefix collapse from MS saturation, quantifies near-oracle witness concentration, and evaluates SIEVE when early stopping fails (Exp E & F).

### Phase 4 (P1): Incremental + Leave-One-Out Ablations & Sensitivity
- **Scripts**: `experiments_v2/ablations/run_phase4_ablations.py` (Sec. 12: 8-step Incremental + 12-variant LOO), `experiments_v2/sensitivity/run_phase4_sensitivity.py` (Sec. 13: 13 wave schedules `1..256`, geometric, `(2,6,20)`; Sec. 14: `lip_threshold` $5..100$/disabled, `flops_gate_coeff`, single/multi-layer/prog-cut/frontier cert).
- **Hypothesis Tested**: Identifies positive synergies (e.g. Dead Pruning $\times$ Margin Ordering), redundant complexity (adaptive vs. fixed waves), and net-negative components (sparse-delta/cert overhead on high-MS regimes).

### Phase 5 (P1): GPU-Resident Strong Baselines, Real Peak Memory & Scaling
- **Scripts**:
  - `experiments_v2/gpu_profiling/run_gpu_strong_baselines.py` (Sec. 18: 8 GPU strategies across VRAM budgets + `torch.profiler` kernel vs. memcpy breakdown).
  - `experiments_v2/memory_profiling/run_actual_memory_audit.py` (Sec. 19: isolated-subprocess OS `VmHWM` + CUDA peak memory vs. theoretical cache caps).
  - `experiments_v2/scalability/run_scaling_experiments.py` (Sec. 15: nested $N \in [500..20800]$; Sec. 16: nested $M \in [10..500]$).
  - `experiments_v2/scalability/run_large_models.py` (Sec. 17: standard `ResNet-18` 11.2M & `VGG-11-BN` 9.7M on CIFAR-10).

### Phase 6 (P0/P1): Data Re-Verification, Multi-Seed Control & Statistical Inference
- **Scripts**:
  - `experiments_v2/reverify/run_reverify_v1.py` (Sec. 20: historical JSON audit + clean re-execution of all 8 RQ1 + 36 RQ2 stdout-reconstructed points).
  - `experiments_v2/statistics/run_multiseed_and_valfilter.py` (Sec. 21: 3 training seeds $\times$ 3 mutant seeds $\times$ 3 randomized reps; Sec. 22: held-out validation-set vs. test-set mutant quality filtering).
  - `experiments_v2/statistics/compute_v2_stats.py` (Sec. 23: full paired & hierarchical statistical analysis).

### Phase 7 (P2): Downstream Applications
- **Scripts**: `experiments_v2/downstream/run_downstream_eval.py` (Sec. 24.1: 10-suite Adequacy Ranking via Kendall's $\tau$, Spearman $\rho$, inversions; Sec. 24.2: full Kill-Matrix greedy test prioritization; Sec. 24.3: hard-to-kill certification applicability boundary).

---

## 4. Infrastructure & Reproducibility Guarantees (Section 26)
Every experiment uses `experiments_v2/common/runner.py`:
- Atomic `.tmp` $\to$ `os.replace` per-config JSON persistence with checkpoint resume.
- Recorded SHA256 hashes of checkpoint weights, locked mutant pickle, and test dataset tensors.
- Recorded Git commit hash, branch, dirty flag, Python/PyTorch/CUDA/cuDNN versions, CPU thread count & affinity, TF32/determinism flags, and GPU hardware specs.
- Automatic `verify_exactness()` assertion on every lossless run.
