# SIEVE: Provably Lossless Acceleration of DNN Mutation Testing via Boundary–Interior Duality

This repository contains the complete source code, evaluation harness, locked multi-seed results, and full research report for **SIEVE** (*Sparse-delta, Interval-certified, and Early-stopping Verification Engine*), a 100% provably lossless (`0.00000%` mutation score error) acceleration framework for Deep Neural Network (DNN) mutation testing built on a first-principles bottleneck audit of **Mure** (ACM ISSTA 2026) and **DM#** (IEEE/ACM ASE 2025).

> **Full Research Report**: See [SIEVE_DMT_RESEARCH_REPORT.md](./SIEVE_DMT_RESEARCH_REPORT.md) for the complete empirical bottleneck audit (B1–B4), formal proofs of Theorems 1–4, and full multi-seed RQ1–RQ5 tables & statistical tests.

## Headline Results (182/182 Locked Lossless Runs, `0.00000%` MS Loss)
- **Strict Exactness**: `0.00000%` mutation score error and `0` per-mutant killed-class differences across all 182 locked CPU & GPU runs (`max_MatDiff = 0` across all 162 deterministic CPU `SIEVE-Matrix` runs).
- **RQ1 (10 Models × 5 Architecture Families, Multi-Seed CPU, `n = 57`)**: `SIEVE-Score` achieves **`84.4% (15.0×)` (`FO`)** and **`84.0% (15.2×)` (`1%`)** macro-average runtime reduction, outperforming **Mure** by **`+40.15 pts`** (57/0 wins, Wilcoxon $p = 5.14 \times 10^{-11}$), **Mure-Opt** by **`+36.15 pts`** (55/2 wins, $p = 3.37 \times 10^{-10}$), **DM#** by **`+62.09 pts`**, and exceeding even lossy **BSS** in average speedup (`15.1×` vs `10.1×`) at zero error. On **Vision Transformer (`vit-cifar10`, 1%)**, `SIEVE-Score` reaches **`+96.5% (31.7×)`** vs `Mure`'s `+11.1%`.
- **RQ2 (Anti-Collapse Selection Ratio Scaling `FO → 1% → 3% → 5%`, `n = 72`)**: As selection ratio increases to `5%`, `Mure` collapses from `41.8% → 8.5%` and `Mure-Opt` collapses from `44.9% → 4.4%`, while **`SIEVE-Score` climbs from `84.3% (10.4×)` to `90.1% (23.4×)`** (`+58.39 pts` over Mure, 71/1 wins, $p = 4.16 \times 10^{-13}$).
- **RQ3 (Component & Ordering Ablations, `n = 33`)**: Margin-sorted boundary waves contribute **`+18.52 pts`** over identical random-order waves (`89.98%` vs `71.46%`, 31/2 wins, $p = 1.16 \times 10^{-9}$); multi-layer triangle certification (`ML-Cert`) is honestly verified as sound (`md=0`) but net-negative on deep multi-layer mutants (`-25.5 pts` at `3%`).
- **RQ4 & RQ5 (RTX A6000 GPU & Memory Audit)**: `SIEVE-Score` compresses activation cache memory by **`11.3×–407.2×`** (`ResNet-10`: `16,582 MB → 473.5 MB`; `RNN-IMDB`: `1,471 MB → 3.61 MB`) and achieves **`+61.41%`** lossless GPU speedup (`1%` avg `+68.8% / 6.3×`; `ViT` `+91.1% / 14.5×`), whereas `Mure` (`-62.36%`) and `Mure-Opt` (`-61.61%`) slow down by ~2× on GPU (`+123.77 pts`, $p = 1.34 \times 10^{-5}$).

## Repository Layout
```text
.
├── SIEVE_DMT_RESEARCH_REPORT.md   # Complete research report (audit, theorems, RQ1–RQ5, stats)
├── src/
│   ├── datasets.py                # 6 datasets (MNIST, FMNIST, KMNIST, EMNIST, CIFAR-10, IMDB)
│   ├── models.py                  # 10 DAG models across 5 families (FCNN, LeNet-5, MobileNetV2, ResNet-10, LSTM, Mini-ViT)
│   ├── mutants.py                 # DeepMutation++ FO & high-order (1%/3%/5%) locked mutant generator
│   ├── lipschitz.py               # Exact layer-wise l2 spectral bounds & suffix Lipschitz oracle
│   ├── baselines.py               # Vanilla, Mure (ISSTA 2026), Mure-Opt, DM# (ASE 2025), BSS, RMS
│   └── sieve.py                   # SIEVE-Score & SIEVE-Matrix unified provably lossless engine
├── scripts/
│   ├── train_models.py            # Train all 10 benchmark models
│   ├── audit_bottlenecks.py       # First-principles B1–B4 bottleneck audit
│   ├── run_locked_eval.py         # Locked RQ1–RQ4 multi-seed evaluation suite
│   ├── run_memory_audit.py        # RQ5 activation memory & Lipschitz preprocessing audit
│   ├── merge_results.py           # Canonical result aggregation
│   └── compute_stats.py           # Exactness verification, 10,000-bootstrap CI & Wilcoxon tests
└── results/
    ├── bottleneck_audit_all.json  # Locked B1–B4 audit across 8 models & 5 families
    ├── rq1_locked_cpu.json        # 456 rows: 10-model multi-seed CPU benchmark
    ├── rq2_scaling_cpu.json       # 432 rows: FO/1%/3%/5% scaling law across 6 models
    ├── rq3_ablation_cpu.json      # 264 rows: component, ordering & ML-Cert ablations
    ├── rq4_gpu.json               # 160 rows: NVIDIA RTX A6000 cross-hardware validation
    ├── rq5_memory_audit.json      # 10-model activation memory & spectral preprocessing audit
    └── statistical_summary.json   # Paired Wilcoxon p-values & 95% bootstrap CIs
```
