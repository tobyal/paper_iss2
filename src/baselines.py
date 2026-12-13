"""
Exact, fair implementations of all DNN Mutation Testing Baselines:
  1. VanillaTester     : Exhaustive full-model evaluation (ground truth).
  2. MureTester        : ISSTA 2026 Mure exact Algorithm 1 (per-cluster prefix memoization).
  3. MureOptTester     : Strongest fair prefix-memoization baseline (single-pass prefix cache + zero-rebuild suffix).
  4. DMSharpTester     : ASE 2025 DM# (Fourier FFT spectrum + HAC clustering + representative testing).
  5. BSSTester         : Boundary Sample Selection (Shen et al. / Mure RQ1 baseline, ratio < 10).
  6. RSSTester         : Random Sample Selection (DM# baseline).
  7. RMSTester         : Random Mutant Selection (DM# baseline).
All methods share identical PyTorch inference runtime, identical deterministic settings,
and measure FULL end-to-end wall-clock time including all preprocessing & bookkeeping!
"""
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

from models import MutationDAGModel
from mutants import MutantSpec, apply_patch_inplace, restore_patch_inplace


@dataclass
class EvalResult:
    method: str
    ms_dm: float
    ms_classic: float
    time_s: float
    preprocess_s: float
    # Exact per-mutant killed classes count (for verifying per-mutant fidelity)
    per_mutant_killed_classes: Optional[np.ndarray] = None
    # Exact full class-level kill matrix D in {0, 1}^{|M| x C}
    class_kill_matrix: Optional[np.ndarray] = None
    # Exact per-mutant killed boolean vector v in {0, 1}^{|M|}
    mutant_kill_vector: Optional[np.ndarray] = None
    # Exact full kill matrix K in {0, 1}^{|M| x N} (only populated for full-matrix methods)
    kill_matrix: Optional[np.ndarray] = None
    extra: Optional[Dict] = None


def _sync(device: str):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


@torch.no_grad()
def _predict_full(model: MutationDAGModel, x: torch.Tensor, batch_size: int, device: str) -> torch.Tensor:
    outs = []
    n = x.size(0)
    for s in range(0, n, batch_size):
        outs.append(model(x[s:s + batch_size].to(device)).cpu())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def _predict_prefix_indices(
    model: MutationDAGModel,
    x: torch.Tensor,
    needed_indices: Tuple[int, ...],
    batch_size: int,
    device: str,
) -> Dict[int, torch.Tensor]:
    """Computes original activations for all requested boundary node indices in a single pass."""
    max_idx = max(needed_indices) if len(needed_indices) > 0 else -1
    if max_idx == -1:
        return {-1: x}
    needed_set = set(needed_indices)
    store: Dict[int, List[torch.Tensor]] = {k: [] for k in needed_indices}
    n = x.size(0)
    for s in range(0, n, batch_size):
        xb = x[s:s + batch_size].to(device)
        acts = model.forward_prefix(xb, max_idx)
        for k in needed_indices:
            if k == -1:
                store[k].append(x[s:s + batch_size])
            else:
                store[k].append(acts[k].cpu())
    return {k: torch.cat(v, dim=0) for k, v in store.items()}


@torch.no_grad()
def _predict_suffix(
    model: MutationDAGModel,
    start_idx: int,
    boundary_acts: Dict[int, torch.Tensor],
    n_samples: int,
    batch_size: int,
    device: str,
) -> torch.Tensor:
    outs = []
    keys = list(boundary_acts.keys())
    for s in range(0, n_samples, batch_size):
        b_acts = {k: boundary_acts[k][s:s + batch_size].to(device) for k in keys}
        outs.append(model.forward_suffix(start_idx, b_acts).cpu())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def run_vanilla(
    model: MutationDAGModel,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    mutants: List[MutantSpec],
    num_classes: int,
    batch_size: int = 512,
    device: str = "cpu",
    return_kill_matrix: bool = True,
) -> EvalResult:
    model.eval().to(device)
    _sync(device)
    t0 = time.perf_counter()

    orig_logits = _predict_full(model, x_test, batch_size, device)
    orig_preds = orig_logits.argmax(dim=1)
    correct_o = (orig_preds == y_test)
    _sync(device)
    t_pre = time.perf_counter() - t0

    N = x_test.size(0)
    M = len(mutants)
    kill_mat = np.zeros((M, N), dtype=np.bool_) if return_kill_matrix else None
    class_kill_mat = np.zeros((M, num_classes), dtype=np.bool_)
    per_mut_kc = np.zeros(M, dtype=np.int32)
    killed_muts = 0
    killed_classes_sum = 0
    y_np = y_test.numpy()
    correct_np = correct_o.numpy()

    for idx, m in enumerate(mutants):
        backup = apply_patch_inplace(model, m.patches, device=device)
        m_logits = _predict_full(model, x_test, batch_size, device)
        restore_patch_inplace(model, backup)
        m_preds = m_logits.argmax(dim=1).numpy()
        mask = correct_np & (m_preds != y_np)
        if return_kill_matrix:
            kill_mat[idx] = mask
        kcls = np.unique(y_np[mask])
        if len(kcls) > 0:
            class_kill_mat[idx, kcls] = True
        kc = len(kcls)
        per_mut_kc[idx] = kc
        killed_classes_sum += kc
        if kc > 0:
            killed_muts += 1

    _sync(device)
    dt = time.perf_counter() - t0
    return EvalResult(
        method="Vanilla",
        ms_dm=killed_classes_sum / (M * num_classes),
        ms_classic=killed_muts / M,
        time_s=dt,
        preprocess_s=t_pre,
        per_mutant_killed_classes=per_mut_kc,
        class_kill_matrix=class_kill_mat,
        mutant_kill_vector=(per_mut_kc > 0),
        kill_matrix=kill_mat,
    )


@torch.no_grad()
def run_mure(
    model: MutationDAGModel,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    mutants: List[MutantSpec],
    num_classes: int,
    batch_size: int = 512,
    device: str = "cpu",
    single_pass_cache: bool = False,
    return_kill_matrix: bool = True,
) -> EvalResult:
    """
    single_pass_cache=False -> Exact Mure (ISSTA 2026) Algorithm 1 (per-cluster prefix eval).
    single_pass_cache=True  -> Mure-Opt (single-pass prefix cache, strongest fair prefix baseline).
    """
    model.eval().to(device)
    _sync(device)
    t0 = time.perf_counter()

    N = x_test.size(0)
    M = len(mutants)

    # Group mutants by (mmi, memo_boundary K)
    clusters: Dict[Tuple[int, Tuple[int, ...]], List[Tuple[int, MutantSpec]]] = {}
    all_needed_nodes = set()
    for idx, m in enumerate(mutants):
        mmi = m.mmi
        K = model.memo_boundary(mmi)
        clusters.setdefault((mmi, K), []).append((idx, m))
        all_needed_nodes.update(K)

    if single_pass_cache:
        # Compute original logits AND all needed boundary activations in ONE single pass!
        max_node = model.num_nodes - 1
        req_nodes = sorted(all_needed_nodes | {max_node})
        cached_all = _predict_prefix_indices(model, x_test, tuple(req_nodes), batch_size, device)
        orig_logits = cached_all[max_node]
    else:
        orig_logits = _predict_full(model, x_test, batch_size, device)
        cached_all = None

    orig_preds = orig_logits.argmax(dim=1)
    correct_np = (orig_preds == y_test).numpy()
    y_np = y_test.numpy()
    _sync(device)
    t_pre = time.perf_counter() - t0

    kill_mat = np.zeros((M, N), dtype=np.bool_) if return_kill_matrix else None
    class_kill_mat = np.zeros((M, num_classes), dtype=np.bool_)
    per_mut_kc = np.zeros(M, dtype=np.int32)
    killed_muts = 0
    killed_classes_sum = 0

    for (mmi, K), group in clusters.items():
        if single_pass_cache:
            memo_table = {k: cached_all[k] for k in K}
        else:
            memo_table = _predict_prefix_indices(model, x_test, K, batch_size, device)

        for idx, m in group:
            backup = apply_patch_inplace(model, m.patches, device=device)
            m_logits = _predict_suffix(model, mmi, memo_table, N, batch_size, device)
            restore_patch_inplace(model, backup)
            m_preds = m_logits.argmax(dim=1).numpy()
            mask = correct_np & (m_preds != y_np)
            if return_kill_matrix:
                kill_mat[idx] = mask
            kcls = np.unique(y_np[mask])
            if len(kcls) > 0:
                class_kill_mat[idx, kcls] = True
            kc = len(kcls)
            per_mut_kc[idx] = kc
            killed_classes_sum += kc
            if kc > 0:
                killed_muts += 1

    _sync(device)
    dt = time.perf_counter() - t0
    return EvalResult(
        method="Mure-Opt" if single_pass_cache else "Mure",
        ms_dm=killed_classes_sum / (M * num_classes),
        ms_classic=killed_muts / M,
        time_s=dt,
        preprocess_s=t_pre,
        per_mutant_killed_classes=per_mut_kc,
        class_kill_matrix=class_kill_mat,
        mutant_kill_vector=(per_mut_kc > 0),
        kill_matrix=kill_mat,
        extra={"num_clusters": len(clusters)},
    )


@torch.no_grad()
def run_bss(
    model: MutationDAGModel,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    mutants: List[MutantSpec],
    num_classes: int,
    bss_threshold: float = 10.0,
    batch_size: int = 512,
    device: str = "cpu",
) -> EvalResult:
    """Exact BSS (Boundary Sample Selection) from Shen et al. / Mure RQ1 / DM#."""
    model.eval().to(device)
    _sync(device)
    t0 = time.perf_counter()

    orig_logits = _predict_full(model, x_test, batch_size, device)
    orig_probs = F.softmax(orig_logits, dim=1)
    orig_preds = orig_probs.argmax(dim=1)
    correct_idx = torch.where(orig_preds == y_test)[0]

    probs_c = orig_probs[correct_idx]
    top2 = torch.topk(probs_c, k=2, dim=1).values
    ratio = top2[:, 0] / top2[:, 1].clamp(min=1e-12)
    bss_mask = ratio < bss_threshold
    sel_idx = correct_idx[bss_mask]
    if len(sel_idx) == 0:
        # Fallback to lowest-margin 5% if threshold yields empty set
        k_fb = max(num_classes, int(0.05 * len(correct_idx)))
        sel_idx = correct_idx[torch.argsort(ratio)[:k_fb]]

    x_sel = x_test[sel_idx]
    y_sel_np = y_test[sel_idx].numpy()
    _sync(device)
    t_pre = time.perf_counter() - t0

    M = len(mutants)
    class_kill_mat = np.zeros((M, num_classes), dtype=np.bool_)
    per_mut_kc = np.zeros(M, dtype=np.int32)
    killed_muts = 0
    killed_classes_sum = 0

    for idx, m in enumerate(mutants):
        backup = apply_patch_inplace(model, m.patches, device=device)
        m_logits = _predict_full(model, x_sel, batch_size, device)
        restore_patch_inplace(model, backup)
        m_preds = m_logits.argmax(dim=1).numpy()
        mask = (m_preds != y_sel_np)
        kcls = np.unique(y_sel_np[mask])
        if len(kcls) > 0:
            class_kill_mat[idx, kcls] = True
        kc = len(kcls)
        per_mut_kc[idx] = kc
        killed_classes_sum += kc
        if kc > 0:
            killed_muts += 1

    _sync(device)
    dt = time.perf_counter() - t0
    return EvalResult(
        method="BSS",
        ms_dm=killed_classes_sum / (M * num_classes),
        ms_classic=killed_muts / M,
        time_s=dt,
        preprocess_s=t_pre,
        per_mutant_killed_classes=per_mut_kc,
        class_kill_matrix=class_kill_mat,
        mutant_kill_vector=(per_mut_kc > 0),
        extra={"num_selected_samples": int(len(sel_idx)), "sample_frac": float(len(sel_idx) / len(x_test))},
    )


@torch.no_grad()
def run_dm_sharp(
    model: MutationDAGModel,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    mutants: List[MutantSpec],
    num_classes: int,
    samples_per_class: int = 10,
    reduction_constraint: Tuple[float, float] = (0.3, 0.7),
    batch_size: int = 512,
    device: str = "cpu",
) -> EvalResult:
    """
    Exact faithful implementation of DM# (ASE 2025):
    Fourier FFT behavioral signature on small class-balanced subset ->
    HAC similarity clustering with binary-searched threshold in [red_lo, red_hi] ->
    test 1 representative per cluster on full x_test & propagate killed classes.
    """
    model.eval().to(device)
    _sync(device)
    t0 = time.perf_counter()

    orig_logits = _predict_full(model, x_test, batch_size, device)
    orig_preds = orig_logits.argmax(dim=1)
    correct_np = (orig_preds == y_test).numpy()
    y_np = y_test.numpy()

    # Select samples_per_class per class (exact DM# logic)
    sel_list = []
    for c in range(num_classes):
        ci = np.where(y_np == c)[0][:samples_per_class]
        sel_list.append(ci)
    sel_idx = np.concatenate(sel_list)
    x_probe = x_test[sel_idx]

    M = len(mutants)
    fft_sigs = []
    for m in mutants:
        backup = apply_patch_inplace(model, m.patches, device=device)
        probs = F.softmax(_predict_full(model, x_probe, batch_size, device), dim=1).numpy()
        restore_patch_inplace(model, backup)
        probs[~np.isfinite(probs)] = 0.0
        spec = np.abs(np.fft.fft(probs, axis=0))
        spec = spec[:int(spec.shape[0] // 2 + 1), :]
        spec *= 2.0
        spec[0, :] /= 2.0
        fft_sigs.append(spec)

    # Exact pairwise distance matrix: d(i, j) = max_c ||fft_i[:, c] - fft_j[:, c]||_2
    # Similarity weight w = exp(-d), distance = 1 - w
    fft_arr = np.stack(fft_sigs, axis=0)  # (M, F, C)
    dist_mat = np.zeros((M, M), dtype=np.float64)
    for i in range(M):
        diff = fft_arr[i + 1:] - fft_arr[i]  # (M-i-1, F, C)
        l2_per_c = np.sqrt(np.sum(diff * diff, axis=1))  # (M-i-1, C)
        max_d = np.max(l2_per_c, axis=1)
        d_ij = 1.0 - np.exp(-max_d)
        dist_mat[i, i + 1:] = d_ij
        dist_mat[i + 1:, i] = d_ij

    # Binary search HAC threshold to hit reduction_constraint=(0.3, 0.7)
    Z = linkage(squareform(dist_mat, checks=False), method="average")
    th_lo, th_hi = 0.0, 1.0
    red_lo, red_hi = reduction_constraint
    best_labels = np.arange(1, M + 1)
    best_err = 1e9
    for _ in range(25):
        th_mid = 0.5 * (th_lo + th_hi)
        labels = fcluster(Z, t=1.0 - th_mid, criterion="distance")
        n_cl = int(labels.max())
        red = (M - n_cl) / float(M)
        mid_target = 0.5 * (red_lo + red_hi)
        if abs(red - mid_target) < best_err:
            best_err = abs(red - mid_target)
            best_labels = labels
        if red < red_lo:
            th_hi = th_mid
        elif red > red_hi:
            th_lo = th_mid
        else:
            best_labels = labels
            break

    clusters: Dict[int, List[int]] = {}
    for m_idx, cl_id in enumerate(best_labels):
        clusters.setdefault(int(cl_id), []).append(m_idx)

    _sync(device)
    t_pre = time.perf_counter() - t0

    per_mut_kc = np.zeros(M, dtype=np.int32)
    killed_muts = 0
    killed_classes_sum = 0

    for cl_id, members in clusters.items():
        rep = mutants[members[0]]
        backup = apply_patch_inplace(model, rep.patches, device=device)
        m_logits = _predict_full(model, x_test, batch_size, device)
        restore_patch_inplace(model, backup)
        m_preds = m_logits.argmax(dim=1).numpy()
        mask = correct_np & (m_preds != y_np)
        kc = len(np.unique(y_np[mask]))
        for mem in members:
            per_mut_kc[mem] = kc
        killed_classes_sum += kc * len(members)
        if kc > 0:
            killed_muts += len(members)

    _sync(device)
    dt = time.perf_counter() - t0
    return EvalResult(
        method="DM#",
        ms_dm=killed_classes_sum / (M * num_classes),
        ms_classic=killed_muts / M,
        time_s=dt,
        preprocess_s=t_pre,
        per_mutant_killed_classes=per_mut_kc,
        extra={"num_clusters": len(clusters), "reduction_ratio": 1.0 - len(clusters) / M},
    )


@torch.no_grad()
def run_rms(
    model: MutationDAGModel,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    mutants: List[MutantSpec],
    num_classes: int,
    fraction: float = 0.3,
    seed: int = 42,
    batch_size: int = 512,
    device: str = "cpu",
) -> EvalResult:
    """Random Mutant Selection baseline."""
    model.eval().to(device)
    _sync(device)
    t0 = time.perf_counter()
    orig_logits = _predict_full(model, x_test, batch_size, device)
    correct_np = (orig_logits.argmax(dim=1) == y_test).numpy()
    y_np = y_test.numpy()
    rng = np.random.default_rng(seed)
    M = len(mutants)
    k = max(1, int(round(M * fraction)))
    chosen = rng.choice(M, size=k, replace=False)
    _sync(device)
    t_pre = time.perf_counter() - t0

    killed_muts = 0
    killed_classes_sum = 0
    for idx in chosen:
        backup = apply_patch_inplace(model, mutants[idx].patches, device=device)
        m_logits = _predict_full(model, x_test, batch_size, device)
        restore_patch_inplace(model, backup)
        m_preds = m_logits.argmax(dim=1).numpy()
        mask = correct_np & (m_preds != y_np)
        kc = len(np.unique(y_np[mask]))
        killed_classes_sum += kc
        if kc > 0:
            killed_muts += 1
    _sync(device)
    dt = time.perf_counter() - t0
    return EvalResult(
        method=f"RMS({int(fraction*100)}%)",
        ms_dm=killed_classes_sum / (k * num_classes),
        ms_classic=killed_muts / k,
        time_s=dt,
        preprocess_s=t_pre,
    )
