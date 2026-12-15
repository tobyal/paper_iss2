# P5 Final Comprehensive Convergence Benchmark & Statistical Report

- **Branch**: `exp/v3-core-verify`
- **Artifacts**:
  - `experiments_v3/p5_comprehensive/points/*.json` (**148 atomic points** across **9 architectures**)
  - `experiments_v3/p5_comprehensive/p5_statistics_summary.json`
- **Scripts**: `experiments_v3/p5_comprehensive/p5_comprehensive_eval.py`, `experiments_v3/p5_comprehensive/p5_compute_statistics.py`

---

## 1. Protocol, Exactness, and True Mutated Unit Count (`k_units`) Audit

- **Coverage**: All **9 repository models** — 4 CPU (`fcnn-fmnist`, `lenet5-mnist`, `lenet5-emnist`, `rnn-imdb`) and 5 GPU (`resnet10-cifar10`, `mobilenetv2-cifar10`, `vit-cifar10`, `resnet18` [11.2M params], `vgg11_bn` [9.2M params]).
- **Multi-Level Randomness**: 3 consistent training seeds (`s42, s43, s44`) on `fcnn-fmnist` & `lenet5-mnist`, 3 mutant seeds (`s42, s43, s44`) across main models, 3–5 randomized repetitions **aggregated within each config (median)** before hierarchical paired statistical tests (grouped bootstrap at `(model, train_seed)` level, $B=5000$, paired Wilcoxon signed-rank with Holm–Bonferroni correction, rank-biserial $r_{\text{rb}}$).
- **Duplicate `k_units` Collapse Prevention**: Explicitly tracked `k_units / total_mutable_units` on every point. Because `1%` collapses to `k = 1` (identical to `FO`) on `fcnn-fmnist` (`160` units), `lenet5-mnist` (`236`), `lenet5-emnist` (`252`), and `rnn-imdb` (`130`), we evaluated distinct ratios (`FO, 3%, 5%`) on MLP/LeNet and **automatically excluded the 3 collapsed `rnn-imdb r1` (`k=1/130`) points** from distinct-`k` paired inference (`fo_collapse_excluded_count = 3`).
- **Complete Element-Wise Exactness**: **`888 / 888` method evaluations passed (`100.00%`, `D_diff = 0`, `FP = 0`, `FN = 0`)** against `Vanilla-Score` under strict IEEE-754 FP32.

---

## 2. Hierarchical Paired Statistical Results

### 2.1 CPU Main Benchmark (`n = 69` Distinct-`k` Configs, 4 Models, Multi-Train × Multi-Mutant Seeds)

| Comparison | Geomean Speedup | 95% Grouped CI | Median | Agg. Runtime Red. | W / T / L | $p_{\text{Holm}}$ | $r_{\text{rb}}$ |
|---|---:|---|---:|---:|---:|---:|---:|
| `Mure-Opt` vs `Vanilla-Score` | `2.69×` | `[1.56, 4.55]` | `2.38×` | `+55.72%` | `64/1/4` | `<1e-6` | `+0.979` |
| `Vanilla+Margin-ES` vs `Vanilla-Score` | `4.92×` | `[3.30, 8.15]` | `4.75×` | `+82.19%` | `69/0/0` | `<1e-6` | `+1.000` |
| `SIEVE-Score` (v1/v2 full) vs `Vanilla-Score` | `10.58×` | `[5.20, 20.90]` | `18.07×` | `+94.83%` | `69/0/0` | `<1e-6` | `+1.000` |
| **`SIEVE-Lite`** (`= Mure-Opt+Margin-ES-Opt`) vs `Vanilla` | **`11.32×`** | `[5.65, 22.28]` | `19.20×` | `+95.02%` | `69/0/0` | `<1e-6` | `+1.000` |
| **`SIEVE-Adapt`** vs `Vanilla-Score` | **`11.35×`** | `[5.59, 22.40]` | **`19.78×`** | **`+95.13%`** | `69/0/0` | `<1e-6` | `+1.000` |
| `SIEVE-Lite` vs `Mure-Opt` | **`4.22×`** | `[3.03, 6.43]` | `4.41×` | `+88.75%` | `69/0/0` | `<1e-6` | `+1.000` |
| `SIEVE-Adapt` vs `Mure-Opt` | **`4.22×`** | `[3.01, 6.54]` | `4.10×` | `+89.01%` | `69/0/0` | `<1e-6` | `+1.000` |
| `SIEVE-Adapt` vs `Vanilla+Margin-ES` | **`2.31×`** | `[1.37, 3.81]` | `1.94×` | `+72.67%` | `51/3/15` | `<1e-6` | `+0.833` |
| `SIEVE-Adapt` vs `SIEVE-Score` | **`1.07×`** | `[1.04, 1.12]` | `1.05×` | `+5.92%` | `51/6/12` | `<1e-6` | `+0.756` |
| `SIEVE-Adapt` vs `SIEVE-Lite` | `1.00×` | `[0.97, 1.05]` | `0.98×` | `+2.29%` | `25/6/38` | `0.053` *(NS)* | `-0.268` |

### 2.2 GPU Main Benchmark (`n = 35` Distinct-`k` Configs, All 5 GPU Architectures incl. `ResNet-18` & `VGG-11-BN`)

| Comparison | Geomean Speedup | 95% Grouped CI | Median | Agg. Runtime Red. | W / T / L | $p_{\text{Holm}}$ | $r_{\text{rb}}$ |
|---|---:|---|---:|---:|---:|---:|---:|
| `Mure-Opt-GPU-Res(2GB)` vs `Vanilla-Score` | `1.42×` | `[1.22, 1.65]` | `1.42×` | `+16.57%` | `30/0/5` | `1.5e-5` | `+0.816` |
| `SIEVE-Lite` (v2 CPU-cache) vs `Vanilla-Score` | `4.60×` | `[3.62, 6.14]` | `4.42×` | `+77.46%` | `35/0/0` | `<1e-6` | `+1.000` |
| `Vanilla+Margin-ES` vs `Vanilla-Score` | `5.44×` | `[4.15, 7.09]` | `5.22×` | `+80.73%` | `35/0/0` | `<1e-6` | `+1.000` |
| `Mure-GPU+Margin-ES(1GB)` vs `Vanilla-Score` | `6.16×` | `[4.78, 7.83]` | `5.75×` | `+82.66%` | `35/0/0` | `<1e-6` | `+1.000` |
| **`SIEVE-Adapt`** vs `Vanilla-Score` | **`6.47×`** | **`[5.20, 7.92]`** | **`5.99×`** | **`+84.05%`** | `35/0/0` | `<1e-6` | `+1.000` |
| `SIEVE-Adapt` vs `Mure-Opt-GPU-Res(2GB)` | **`4.55×`** | `[3.67, 5.63]` | `4.25×` | `+80.88%` | `35/0/0` | `<1e-6` | `+1.000` |
| `SIEVE-Adapt` vs `SIEVE-Lite` | **`1.41×`** | `[1.18, 1.76]` | `1.25×` | `+29.23%` | `29/1/5` | `<1e-6` | `+0.876` |
| `SIEVE-Adapt` vs `Vanilla+Margin-ES` | `1.19×` | `[1.05, 1.38]` | `1.07×` | `+17.24%` | `20/2/13` | `0.074` *(NS)* | `+0.403` |
| `SIEVE-Adapt` vs `Mure-GPU+Margin-ES(1GB)` | `1.05×` | `[0.98, 1.13]` | `1.07×` | `+8.03%` | `21/1/13` | `0.090` *(NS)* | `+0.330` |

### 2.3 Hard-to-Kill / Surviving Mutant Suites (`CPU n=9`, `GPU n=5` across ALL 5 GPU Architectures)

| Suite | `Mure-Opt` / `Mure-Opt-GPU` | `Vanilla+Margin-ES` | `SIEVE-Lite` | `SIEVE-Score` / `Mure-GPU+ES(1G)` | **`SIEVE-Adapt`** | `Adapt` vs Best Baseline |
|---|---:|---:|---:|---:|---:|---|
| **CPU Hard (`n=9`)** | `8.11×` (`+93.15%`) | `1.42×` (`+35.8%`) | `8.04×` (`+93.03%`) | `7.78×` (`+93.09%`) | **`8.30×` (`+93.40%`)** | `1.02×` vs `Mure-Opt` (`6/0/3`, NS), `1.03×` vs `SIEVE-Lite` (`+5.34%` agg) |
| **GPU Hard (`n=5`)** | `2.19×` (`+59.20%`) | `3.12×` (`+63.56%`) | `2.69×` (`+59.61%`) | `4.04×` (`+77.11%`) | **`4.77×` (`+80.02%`)** | **`1.18×` (`+12.71%` agg, `5/0/0` clean sweep)** vs `Mure-GPU+ES(1G)` |

---

## 3. Per-Model Architecture & Real Peak VRAM Summary (All 9 Models)

| Model (`Device`) | `n` | Mean `MS_DM` | `Mure-Opt` (`GPU-2G`) | `Vanilla+Margin-ES` | `SIEVE-Lite` | `Mure-GPU+ES` / `SIEVE-Score` | **`SIEVE-Adapt`** | Peak VRAM (`Mure-Opt-GPU` / `Adapt`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `fcnn-fmnist` (CPU) | 27 | `0.827` | `1.27×` | `3.02×` | **`3.43×`** | `3.13×` | `3.37×` | CPU |
| `lenet5-mnist` (CPU) | 27 | `0.746` | `4.91×` | `4.28×` | `21.15×` | `19.99×` | **`21.33×`** | CPU |
| `lenet5-emnist` (CPU) | 9 | `0.895` | `7.16×` | `11.61×` | **`38.19×`** | `33.77×` | `37.82×` | CPU |
| `rnn-imdb` (CPU) | 6 | `0.983` | `1.18×` | `22.95×` | `23.84×` | `25.30×` | **`25.75×`** | CPU |
| `resnet10-cifar10` (GPU) | 9 | `0.894` | `1.32×` | `5.38×` | `3.81×` | `6.64×` | **`6.99×`** | `3786 MB` / `1297 MB` |
| `mobilenetv2` (GPU) | 9 | `0.966` | `1.31×` | `4.14×` | `3.77×` | `4.53×` | **`4.86×`** | `3294 MB` / `188 MB` |
| `vit-cifar10` (GPU) | 9 | `0.961` | `1.58×` | `7.34×` | `6.76×` | `7.99×` | **`8.04×`** | `647 MB` / `205 MB` |
| **`resnet18` (11.2M, GPU)** | 4 | `0.859` | `1.58×` | `6.90×` | `5.16×` | **`7.90×`** | **`7.88×`** | `3846 MB` / `1224 MB` |
| **`vgg11_bn` (9.2M, GPU)** | 4 | `0.782` | `1.45×` | `4.16×` | `4.16×` | `4.54×` | **`5.25×`** | `2626 MB` / `327 MB` |

---

## 4. Per-Operator, Test-Suite Size (`N`), and Mutant-Population (`M`) Scaling

- **Per-Operator (`GF, WS, NAI, NEB`)**: On `resnet10` GPU, `SIEVE-Adapt` beats all baselines across all 4 operators (`GF 7.38×`, `WS 5.98×`, `NAI 5.78×`, `NEB 6.07×` vs `SIEVE-Lite 2.03×–2.82×` and `Mure-GPU+ES 4.62×–6.75×`). On CPU (`fcnn-fmnist`, `lenet5-mnist`), `NEB` and `WS` have lower MS (`0.39–0.68`) and lower early-stopping gain (`1.81×–13.16×`) than `GF`/`NAI` (`2.38×–17.66×`), with `SIEVE-Score`/`SIEVE-Adapt` gaining on `lenet5 NEB` (`11.85×–21.31×` vs `SIEVE-Lite 9.30×`) via zero-delta/subspace certification.
- **Test-Suite Size Scaling (`N`) — Clear Crossover Where `Mure-Opt` Wins at Small `N`!**:
  - `lenet5-mnist` (CPU, `M=40`, RSS `1558 MB`): At **`N=500` (`MS=0.10`)** and **`N=1000` (`MS=0.15`)**, **`Mure-Opt` (`9.53×` / `10.12×`) beats `SIEVE-Lite` (`3.83×` / `5.69×`) and `SIEVE-Adapt` (`3.82×` / `5.92×`)** by `1.7×–2.5×`! Crossover occurs at `N ≈ 2,500` (`9.36×` vs `8.90×`), and by `N=5,000` and `N=10,000`, `SIEVE-Lite`/`Adapt` surge to **`14.04×–24.27×`** vs `Mure-Opt 10.80×`.
  - `mobilenetv2` (GPU, `M=30`, RSS `3096–3674 MB`): Same crossover! At **`N=1000` (`MS=0.46`)**, **`Mure-Opt-GPU-Res` (`2.52×`) beats `SIEVE-Adapt` (`1.03×`) and `SIEVE-Lite` (`0.49×`)**; by `N=5,000` (`6.44×` vs `3.14×`) and `N=10,000` (`8.20×` vs `2.16×`), `SIEVE-Adapt` pulls far ahead.
- **Mutant-Population Scaling (`M`)**: Speedup grows monotonically as fixed original-forward/prefix costs amortize:
  - `lenet5-mnist` (CPU): `M=10 → 30 → 80 → 200` scales `SIEVE-Lite` `8.13× → 14.49× → 18.78× → 24.09×` and `SIEVE-Adapt` `7.27× → 13.50× → 21.22× → 22.05×` (vs `Mure-Opt` saturating at `12.75×`).
  - `mobilenetv2` (GPU): `M=10 → 30 → 80` scales `SIEVE-Adapt` `4.91× → 7.59× → 11.83×` (vs `Mure-GPU+ES` `4.46× → 6.93× → 6.35×` and `Mure-Opt-GPU` `2.06×`).
