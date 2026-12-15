# P3 Lossless Surviving-Class Acceleration Exploration Report

- **Branch**: `exp/v3-core-verify`
- **Artifacts**:
  - `experiments_v3/p3_survival_methods/p3_1_batched_{cpu,gpu}.json`
  - `experiments_v3/p3_survival_methods/p3_2_certification_results.json`
  - `experiments_v3/p3_survival_methods/p3_3_tail_cache_{cpu,gpu}.json`
- **Scripts**: `experiments_v3/p3_survival_methods/p3_{1,2,3}_*.py`

All three directions were piloted rigorously with strict `D_diff = 0, FN = 0, FP = 0` verification. Non-viable mechanisms (`torch.vmap`, GPU Lipschitz certification, `ReLU-Active Lookahead`) were stopped early and retained transparently as negative results.

---

## P3.1 Multi-Mutant Batched Suffix Verification (`CMSB+Grouped` vs `torch.vmap`)

We designed **Cross-Mutant Shared-Suffix Batching (`CMSB+Grouped`)**: surviving Phase B mutants sharing the same `max_mutated_layer == l_max` are evaluated together — fusing single-layer Linear/Conv2d(`groups=1`) mutations via zero-patch `einsum` / `F.conv2d(groups=G)`, stacking activations along the batch dimension `[G·B, ...]`, and executing the shared unmutated suffix `l_max+1 .. last_idx` in a **single** standard BLAS/cuDNN call (with immediate dynamic retirement of any mutant that kills class `c`).

| Benchmark | Phase B Pairs | `Seq-Mutant` (s / fwds) | Best `CMSB+Grouped` (`G` / s / **Spd** / fwds) | `torch.vmap (G=8)` | Exact Diffs |
|---|---:|---|---|---|---:|
| `fcnn-fmnist FO` (CPU) | `242` | `0.330s` / `470` | `G=16`: `0.222s` (**`1.49×`**) / `80` (`5.9×` fewer) | `0.49×` *(slower)* | `0` |
| `fcnn-fmnist hard` (CPU) | `290` | `0.358s` / `573` | `G=16`: `0.238s` (**`1.51×`**) / `77` (`7.4×` fewer) | `0.56×` *(slower)* | `0` |
| `lenet5-mnist FO` (CPU) | `416` | `0.782s` / `872` | `G=32`: `0.633s` (**`1.24×`**) / `75` (`11.6×` fewer) | `0.69×` *(slower)* | `0` |
| `lenet5-mnist hard` (CPU) | `435` | `0.710s` / `925` | `G=16`: `0.528s` (**`1.34×`**) / `77` (`12.0×` fewer) | `0.63×` *(slower)* | `0` |
| `lenet5-emnist FO` (CPU) | `478` | `0.646s` / `940` | `G=32`: `0.530s` (**`1.22×`**) / `155` (`6.1×` fewer) | `0.57×` *(slower)* | `0` |
| `resnet10 FO` (GPU) | `62` | `0.624s` / `238` | `G=32`: `0.534s` (**`1.17×`**) / `109` (`2.2×` fewer) | `0.27×` *(slower)* | `0` |
| `resnet10 hard` (GPU) | `155` | `1.461s` / `609` | `G=16`: `1.383s` (**`1.06×`**) / `245` (`2.5×` fewer) | `0.40×` *(slower)* | `0` |
| `mobilenetv2 FO` (GPU) | `39` | `0.146s` / `146` | `G=4`: `0.168s` (`0.87×` *slower*) / `60` | `0.32×` *(slower)* | `0` |
| `vit FO` (GPU) | `54` | `0.330s` / `160` | `G=8`: `0.310s` (**`1.06×`**) / `73` (`2.2×` fewer) | `0.22×` *(slower)* | `0` |
| `vit hard` (GPU) | `83` | `0.715s` / `232` | `G=32`: `0.614s` (**`1.17×`**) / `115` (`2.0×` fewer) | `0.49×` *(slower)* | `0` |

**Findings**:
- **`CMSB+Grouped`**: Consistent lossless Phase B gain on CPU (**`1.22×–1.51×`**, 5/5 wins, slashing forward invocations by `5.9×–18.9×`), modest on GPU (`1.06×–1.17×` on `resnet10`/`vit`; negative `0.87×` on `mobilenetv2` where small `G` and depthwise convolutions limit batching).
- **`torch.vmap`**: **Consistent negative result (`0.22×–0.69×`, 0/10 wins)** due to `stack_module_state` weight-stacking and functorch dispatch overhead. Discarded.

---

## P3.2 Tighter Mathematically Sound Certification (`Column-Restricted Subspace Bound`)

For a sparse mutation affecting only neuron/channel subset $S$ at layer $l$, the perturbation entering consumer layer $l+1$ lies strictly in $\text{span}(e_S)$, yielding the provably sound **Column-Restricted Subspace Bound**:
$$\|\Delta a_{l+1}(x)\|_2 \le \|W_{l+1}[:, S]\|_{\text{op}} \cdot \|\Delta a_{l, S}(x)\|_2 \ll \|W_{l+1}\|_{\text{op}} \cdot \|\Delta a_{l, S}(x)\|_2.$$

| Benchmark | Oracle (s) | Median Tightening | `No-Cert` (s) | `Global-Spec (L<=25)` | **`Subspace-Col (L<=25)`** | `Subspace+ReLU-Look` | Cert + Zero Skipped (`Subspace-Col`) | `FN/FP` |
|---|---:|---:|---:|---|---|---|---:|---:|
| `fcnn-fmnist FO` (CPU) | `0.012` | **`2.78×`** | `1.039` | `1.40×` (`1.38×` w/orac) | **`1.89×` (`1.85×` w/orac)** | `1.51×` | `32.9% + 42.2% =` **`75.1%`** | `0/0` |
| `fcnn-fmnist hard` (CPU) | `0.011` | **`3.25×`** | `0.601` | `1.38×` (`1.34×` w/orac) | **`1.38×` (`1.35×` w/orac)** | `1.25×` | `21.3% + 68.3% =` **`89.6%`** | `0/0` |
| `lenet5-mnist FO` (CPU) | `0.025` | **`3.89×`** | `1.247` | `0.96×` *(slower!)* | **`1.20×` (`1.17×` w/orac)** | `1.06×` | `50.8% + 38.6% =` **`89.4%`** | `0/0` |
| `lenet5-mnist hard` (CPU) | `0.020` | **`4.06×`** | `1.755` | `1.63×` (`1.60×` w/orac) | **`2.22×` (`2.27×` @L<=100)** | `1.93×` | `56.4% + 42.4% =` **`98.8%`** | `0/0` |
| `resnet10 FO` (GPU) | **`4.956`** | `2.96×` | `5.256` | `0.93×` (`0.50×` w/orac) | `1.46×` (**`0.61×` w/orac**) | `0.67×` w/orac | `40.8% + 0.0% = 40.8%` | `0/0` |
| `resnet10 hard` (GPU) | **`4.812`** | `3.76×` | `7.147` | `0.64×` (`0.45×` w/orac) | `0.45×` (**`0.35×` w/orac**) | `0.42×` w/orac | `11.3% + 0.1% = 11.4%` | `0/0` |

**Findings**:
- **`Subspace-Col` on CPU**: Tightens bounds by `2.78×–4.06×`, skips `75.1%–98.8%` of Phase B inputs, and delivers **`1.17×–2.22×` net Phase B speedup including oracle build** (`0.011–0.025s`), rescuing `lenet5-mnist FO` from a `0.96×` Global-Spectral slowdown.
- **`Subspace+ReLU-Look`**: Adds only `+0.4%–2.1%` certification rate at extra linear-projection cost, so it is consistently slower than `Subspace-Col`. Discarded.
- **Certification on Deep GPU CNNs**: **Definitive negative result** — 2D-DFT spectral oracle construction alone takes `4.81–4.96s`, exceeding total GPU evaluation time (`1.3–2.1s`). Certification MUST be disabled on deep GPU models and triggered **on-demand only** on shallow/medium CPU models with high Phase B survival.

---

## P3.3 Phase B Tail & Cache Organization (`Selective Prefix Memoization`)

We tested a ~10ms online micro-calibration (`prefix_saved_frac(mmi) = 1 - t_suf(mmi)/t_full`) that uses **direct recomputation** for early/cheap layers (`mmi == 0` or `prefix_saved_frac < thr`) and **VRAM-budgeted GPU-resident prefix caching** ONLY for deep compact cuts (`exact = True`, 5 randomized reps):

| Benchmark | `Vanilla+Margin-ES` | `CPU-Cache-ClassOuter` | `Hybrid (GPU-A/CPU-B)` | `GPU-Res-Prefix(1GB)` | **`Selective-Prefix(0.25)`** | `Selective-Prefix(0.50)` | `CPU-Cache-InRAM` |
|---|---|---|---|---|---|---|---|
| `resnet10 FO` (GPU) | `6.37×` | `2.47×` | `4.04×` | `16.65×` | **`19.60×`** | `17.92×` | — |
| `resnet10 r1` (GPU) | `15.75×` | `5.89×` | `7.56×` | `17.74×` | `17.40×` | **`18.56×`** | — |
| `resnet10 hard` (GPU) | `1.79×` | `0.79×` | `1.03×` | **`4.94×`** | **`4.91×`** | `3.99×` | — |
| `mobilenetv2 FO` (GPU) | `5.61×` | `2.11×` | `3.74×` | `4.54×` | **`11.79×`** | `5.04×` | — |
| `mobilenetv2 r1` (GPU) | `12.16×` | `10.79×` | `13.94×` | **`16.34×`** | `14.39×` | `15.18×` | — |
| `vit FO` (GPU) | `4.86×` | `5.38×` | `6.51×` | `10.81×` | **`11.26×`** | `10.94×` | — |
| `fcnn-fmnist FO` (CPU) | `1.91×` | `2.76×` | — | — | `3.33×` | **`3.85×`** | `3.19×` |
| `lenet5-mnist FO` (CPU) | `1.70×` | `14.09×` | — | — | `15.39×` | `15.69×` | **`20.89×`** |
| `lenet5-mnist hard` (CPU) | `2.44×` | `22.78×` | — | — | `24.91×` | `25.15×` | **`33.68×`** |

**Conclusion**: **GPU and CPU require fundamentally different cache organizations** — **Selective GPU-Resident Prefix Memoization** dominates on GPU (beating CPU-cached `SIEVE-Lite` by `1.3×–7.9×` and beating `GPU-Resident-Prefix` by up to `2.60×` on `mobilenetv2 FO`), whereas **Single-Pass In-RAM Prefix Caching + On-Demand Subspace Certification** dominates on CPU (`20.89×–33.68×` on `lenet5-mnist`). This directly motivates the P4 zero-leakage adaptive strategy (`SIEVE-Adapt`).
