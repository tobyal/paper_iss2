"""
experiments_v2/baselines/lossless_baselines.py
Section 7: Fair Same-Semantic Lossless & Early-Stopping Baselines under the Unified PyTorch DAG Engine.

Implemented methods:
  1.  Vanilla              : Exhaustive full-model evaluation returning K [M, N] and D [M, C].
  2.  Vanilla-Score        : Exhaustive full-model evaluation returning only D [M, C] (no K allocation).
  3.  Vanilla+Dead         : Exhaustive evaluation restricted to originally-correct (alive) inputs.
  4.  Vanilla+Random-ES    : Dead pruning + random per-class order + batched exact class-wise early stopping.
  5.  Vanilla+Margin-ES    : Dead pruning + ascending original margin order + batched exact class-wise early stopping.
  6.  BSS-Exact            : BSS boundary samples (p1/p2 < 10) first with retirement, then exhaustive verification of unresolved classes.
  7.  Mure                 : Faithful PyTorch reimplementation of Mure (ISSTA 2026) per-group prefix memoization.
  8.  Mure-Opt             : Single-pass prefix memoization across all clusters.
  9.  Mure+Random-ES       : Per-group prefix memoization + dead pruning + random order + exact class-wise early stopping.
  10. Mure+Margin-ES       : Per-group prefix memoization + dead pruning + ascending margin order + exact class-wise early stopping.
  11. Mure-Opt+Margin-ES   : Single-pass prefix memoization + dead pruning + ascending margin order + exact class-wise early stopping.
  12. SIEVE-Lite           : SIEVE wave/prefix engine without sparse-delta, zero-delta, or certification.
  13. SIEVE-NoCert         : Full SIEVE-Score with all certification disabled.
  14. SIEVE-Score          : Full SIEVE-Score (sound single-node DAG-cut certification).
  15. SIEVE-Matrix         : Full SIEVE-Matrix (exact full K [M, N]).

Plus lossy reference baselines:
  - DM# (HAC reimplementation)
  - DM#-Graph (exact similarity-graph threshold clustering closer to official C++ clustering.so)
  - BSS (lossy boundary sample selection)
  - RMS (random mutant selection, 30%)
"""
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F

from models import MutationDAGModel
from mutants import MutantSpec, apply_patch_inplace, restore_patch_inplace
from baselines import (
    EvalResult,
    _sync,
    _predict_full,
    _predict_prefix_indices,
    _predict_suffix,
    run_vanilla,
    run_mure,
    run_dm_sharp,
    run_bss,
    run_rms,
)
from sieve import run_sieve_score, run_sieve_matrix


def _prepare_alive_class_order(
    orig_logits: torch.Tensor,
    y_test: torch.Tensor,
    num_classes: int,
    ordering: str = "margin",
    seed: int = 42,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    Returns per-class ordered global indices of originally-correct (alive) inputs.
    ordering in {"margin", "random", "bss_then_rest", "original"}.
    """
    orig_preds = orig_logits.argmax(dim=1)
    y_np = y_test.numpy()
    correct_np = (orig_preds == y_test).numpy()

    top2 = torch.topk(orig_logits, k=2, dim=1).values
    margins = (top2[:, 0] - top2[:, 1]).numpy()

    rng = np.random.default_rng(seed)
    class_orders: List[np.ndarray] = []

    if ordering == "bss_then_rest":
        probs = F.softmax(orig_logits, dim=1)
        ptop2 = torch.topk(probs, k=2, dim=1).values
        ratio = (ptop2[:, 0] / torch.clamp(ptop2[:, 1], min=1e-12)).numpy()
        is_bss = ratio < 10.0

    for c in range(num_classes):
        idx = np.where(correct_np & (y_np == c))[0]
        if len(idx) == 0:
            class_orders.append(idx)
            continue
        if ordering == "margin":
            order = np.argsort(margins[idx], kind="mergesort")
            class_orders.append(idx[order])
        elif ordering == "random":
            perm = rng.permutation(len(idx))
            class_orders.append(idx[perm])
        elif ordering == "original":
            class_orders.append(idx)
        elif ordering == "bss_then_rest":
            b_idx = idx[is_bss[idx]]
            r_idx = idx[~is_bss[idx]]
            # Sort BSS samples by ascending margin, and tail samples by ascending margin (or original)
            if len(b_idx) > 1:
                b_idx = b_idx[np.argsort(margins[b_idx], kind="mergesort")]
            if len(r_idx) > 1:
                r_idx = r_idx[np.argsort(margins[r_idx], kind="mergesort")]
            class_orders.append(np.concatenate([b_idx, r_idx]))
        else:
            raise ValueError(f"Unknown ordering: {ordering}")
    return class_orders, margins


@torch.no_grad()
def run_vanilla_dead(
    model: MutationDAGModel,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    mutants: List[MutantSpec],
    num_classes: int,
    batch_size: int = 512,
    device: str = "cpu",
    return_kill_matrix: bool = False,
) -> EvalResult:
    """Vanilla exhaustive evaluation restricted strictly to originally-correct (alive) inputs."""
    model.eval().to(device)
    _sync(device)
    t0 = time.perf_counter()

    orig_logits = _predict_full(model, x_test, batch_size, device)
    orig_preds = orig_logits.argmax(dim=1)
    y_np = y_test.numpy()
    correct_np = (orig_preds == y_test).numpy()
    alive_idx = np.where(correct_np)[0]
    x_alive = x_test[alive_idx]
    y_alive = y_np[alive_idx]
    N_alive = len(alive_idx)
    _sync(device)
    t_pre = time.perf_counter() - t0

    N = x_test.size(0)
    M = len(mutants)
    kill_mat = np.zeros((M, N), dtype=np.bool_) if return_kill_matrix else None
    class_kill_mat = np.zeros((M, num_classes), dtype=np.bool_)
    per_mut_kc = np.zeros(M, dtype=np.int32)
    killed_muts = 0
    killed_classes_sum = 0

    for idx, m in enumerate(mutants):
        backup = apply_patch_inplace(model, m.patches, device=device)
        m_logits = _predict_full(model, x_alive, batch_size, device)
        restore_patch_inplace(model, backup)
        m_preds = m_logits.argmax(dim=1).numpy()
        killed_alive = (m_preds != y_alive)
        if return_kill_matrix:
            kill_mat[idx, alive_idx] = killed_alive
        kcls = np.unique(y_alive[killed_alive])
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
        method="Vanilla+Dead",
        ms_dm=killed_classes_sum / (M * num_classes),
        ms_classic=killed_muts / M,
        time_s=dt,
        preprocess_s=t_pre,
        per_mutant_killed_classes=per_mut_kc,
        class_kill_matrix=class_kill_mat,
        mutant_kill_vector=(per_mut_kc > 0),
        kill_matrix=kill_mat,
        extra={"eval_inputs": int(M * N_alive), "alive_inputs": int(N_alive)},
    )


@torch.no_grad()
def run_vanilla_es(
    model: MutationDAGModel,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    mutants: List[MutantSpec],
    num_classes: int,
    ordering: str = "margin",
    method_name: Optional[str] = None,
    batch_size: int = 512,
    device: str = "cpu",
    wave_schedule: Tuple[Optional[int], ...] = (2, 6, 20, 64, 256, None),
    seed: int = 42,
) -> EvalResult:
    """
    Strong, vectorized full-model exact class-wise early stopping baseline:
      - Dead-input pruning
      - Per-class ordering ('random', 'margin', or 'bss_then_rest')
      - Batched multi-class waves (concatenates active classes per wave into one batched forward pass!)
      - Exact class retirement as soon as any witness kills class c
      - Guaranteed coverage invariant: every surviving class checks 100% of its alive inputs.
    """
    model.eval().to(device)
    _sync(device)
    t0 = time.perf_counter()

    orig_logits = _predict_full(model, x_test, batch_size, device)
    class_orders, _ = _prepare_alive_class_order(orig_logits, y_test, num_classes, ordering=ordering, seed=seed)
    # Pre-materialize contiguous per-class x tensors on CPU for fast zero-gather slicing
    class_x = [x_test[idx] if len(idx) > 0 else None for idx in class_orders]
    class_lens = [len(idx) for idx in class_orders]
    _sync(device)
    t_pre = time.perf_counter() - t0

    M = len(mutants)
    class_kill_mat = np.zeros((M, num_classes), dtype=np.bool_)
    per_mut_kc = np.zeros(M, dtype=np.int32)
    killed_muts = 0
    killed_classes_sum = 0
    total_eval_inputs = 0
    total_fwd_calls = 0

    for mi, m in enumerate(mutants):
        backup = apply_patch_inplace(model, m.patches, device=device)
        active = [c for c in range(num_classes) if class_lens[c] > 0]
        pos = {c: 0 for c in active}

        for w_sz in wave_schedule:
            if not active:
                break
            # Build one combined batch across all active classes for this wave
            chunks_x = []
            chunks_c = []
            for c in active:
                rem = class_lens[c] - pos[c]
                if rem <= 0:
                    continue
                take = rem if w_sz is None else min(w_sz, rem)
                chunks_x.append(class_x[c][pos[c]: pos[c] + take])
                chunks_c.append((c, take))
                pos[c] += take
            if not chunks_x:
                break
            x_wave = torch.cat(chunks_x, dim=0)
            n_w = x_wave.size(0)
            total_eval_inputs += n_w

            # Run batched inference (sub-chunked by batch_size)
            preds_list = []
            for s in range(0, n_w, batch_size):
                preds_list.append(model(x_wave[s: s + batch_size].to(device)).argmax(dim=1).cpu())
                total_fwd_calls += 1
            preds = torch.cat(preds_list, dim=0).numpy()

            # Check witnesses per class and retire killed classes immediately
            offset = 0
            next_active = []
            for c, take in chunks_c:
                p_c = preds[offset: offset + take]
                offset += take
                if np.any(p_c != c):
                    class_kill_mat[mi, c] = True
                elif pos[c] < class_lens[c]:
                    next_active.append(c)
            active = next_active

        # Coverage invariant: every non-killed class must have exhausted all alive samples
        for c in range(num_classes):
            if class_lens[c] > 0 and not class_kill_mat[mi, c]:
                assert pos[c] == class_lens[c], f"Coverage bug: m={mi} c={c} pos={pos[c]}/{class_lens[c]}"

        restore_patch_inplace(model, backup)
        kc = int(class_kill_mat[mi].sum())
        per_mut_kc[mi] = kc
        killed_classes_sum += kc
        if kc > 0:
            killed_muts += 1

    _sync(device)
    dt = time.perf_counter() - t0
    name = method_name or f"Vanilla+{ordering}-ES"
    return EvalResult(
        method=name,
        ms_dm=killed_classes_sum / (M * num_classes),
        ms_classic=killed_muts / M,
        time_s=dt,
        preprocess_s=t_pre,
        per_mutant_killed_classes=per_mut_kc,
        class_kill_matrix=class_kill_mat,
        mutant_kill_vector=(per_mut_kc > 0),
        kill_matrix=None,
        extra={"eval_inputs": int(total_eval_inputs), "fwd_calls": int(total_fwd_calls)},
    )


@torch.no_grad()
def run_mure_es(
    model: MutationDAGModel,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    mutants: List[MutantSpec],
    num_classes: int,
    ordering: str = "margin",
    single_pass_cache: bool = False,
    method_name: Optional[str] = None,
    batch_size: int = 512,
    device: str = "cpu",
    phase_a_k: int = 28,
    phase_a_waves: Tuple[int, ...] = (2, 6, 20),
    phase_b_waves: Tuple[Optional[int], ...] = (64, 256, None),
    seed: int = 42,
) -> EvalResult:
    """
    Strong, fair combination of Mure / Mure-Opt prefix memoization + exact class-wise early stopping:
      - Dead-input pruning + per-class ordering ('random' or 'margin')
      - Phase A (top `phase_a_k` inputs per class):
          * single_pass_cache=True  (Mure-Opt+Margin-ES): computes ALL needed prefix boundaries on
            Phase A inputs in ONE single forward pass (shared across all mutant groups!).
          * single_pass_cache=False (Mure+Random-ES / Mure+Margin-ES): computes prefix boundary K
            once per mutant cluster `(mmi, K)` on Phase A inputs (faithful to Mure Algorithm 1).
          * Evaluates Phase A waves `(2, 6, 20)` via `forward_suffix`, retiring killed classes immediately.
      - Phase B (tail inputs beyond `phase_a_k` ONLY for classes still unresolved by >=1 mutant):
          * Iterates over unresolved classes `c` (and wave chunks `phase_b_waves`), computing prefix
            activations ONCE per chunk (single-pass across all needed cut nodes if `single_pass_cache=True`,
            or per-cluster if `single_pass_cache=False`) and sharing them across all mutants that still
            need class `c`!
      - NO sparse-delta propagation, NO zero-delta pruning, NO Lipschitz certification.
      - Guaranteed coverage invariant: every surviving (m, c) exhausts 100% of alive class-c inputs.
    """
    model.eval().to(device)
    _sync(device)
    t0 = time.perf_counter()

    M = len(mutants)
    # Group mutants by (mmi, memo_boundary K)
    clusters: Dict[Tuple[int, Tuple[int, ...]], List[Tuple[int, MutantSpec]]] = {}
    all_needed_nodes = set()
    for idx, m in enumerate(mutants):
        mmi = m.mmi
        K = model.memo_boundary(mmi)
        clusters.setdefault((mmi, K), []).append((idx, m))
        all_needed_nodes.update(K)

    # Full-dataset original forward pass to obtain exact alive set and ordering
    orig_logits = _predict_full(model, x_test, batch_size, device)
    class_orders, _ = _prepare_alive_class_order(orig_logits, y_test, num_classes, ordering=ordering, seed=seed)
    class_lens = [len(idx) for idx in class_orders]

    # Build Phase A packed tensor (first phase_a_k inputs per class)
    pa_slices: Dict[int, Tuple[int, int]] = {}  # c -> (start_in_pa, count_in_pa)
    pa_chunks = []
    cur = 0
    for c in range(num_classes):
        cnt = min(phase_a_k, class_lens[c])
        pa_slices[c] = (cur, cnt)
        if cnt > 0:
            pa_chunks.append(x_test[class_orders[c][:cnt]])
            cur += cnt
    x_pa = torch.cat(pa_chunks, dim=0) if pa_chunks else x_test[:0]
    n_pa = x_pa.size(0)

    # Precompute single-pass Phase A prefix cache if Mure-Opt+ES
    pa_cache_all: Optional[Dict[int, torch.Tensor]] = None
    if single_pass_cache and n_pa > 0 and len(all_needed_nodes) > 0:
        pa_cache_all = _predict_prefix_indices(model, x_pa, tuple(sorted(all_needed_nodes)), batch_size, device)

    _sync(device)
    t_pre = time.perf_counter() - t0

    class_kill_mat = np.zeros((M, num_classes), dtype=np.bool_)
    # Track per-(m, c) how many inputs have been verified (for coverage invariant)
    verified_cnt = np.zeros((M, num_classes), dtype=np.int64)
    # Track which mutants still need Phase B for each class c
    unresolved_by_class: Dict[int, List[Tuple[int, MutantSpec, int, Tuple[int, ...]]]] = {
        c: [] for c in range(num_classes)
    }

    total_eval_inputs = 0
    total_suffix_calls = 0

    # --- Phase A: evaluate boundary waves per cluster ---
    for (mmi, K), group in clusters.items():
        if n_pa == 0:
            continue
        if single_pass_cache:
            memo_pa = {k: pa_cache_all[k] for k in K}
        else:
            memo_pa = _predict_prefix_indices(model, x_pa, K, batch_size, device)

        for mi, m in group:
            backup = apply_patch_inplace(model, m.patches, device=device)
            active = [c for c in range(num_classes) if pa_slices[c][1] > 0]
            pos = {c: 0 for c in active}

            for w_sz in phase_a_waves:
                if not active:
                    break
                sel_indices = []
                spans = []
                for c in active:
                    s0, cnt = pa_slices[c]
                    rem = cnt - pos[c]
                    if rem <= 0:
                        continue
                    take = min(w_sz, rem)
                    sel_indices.append(np.arange(s0 + pos[c], s0 + pos[c] + take, dtype=np.int64))
                    spans.append((c, take))
                    pos[c] += take
                if not sel_indices:
                    break
                sel = np.concatenate(sel_indices)
                n_w = len(sel)
                total_eval_inputs += n_w

                # Batched suffix forward pass
                preds_list = []
                for s in range(0, n_w, batch_size):
                    sub = sel[s: s + batch_size]
                    b_acts = {k: memo_pa[k][sub].to(device) for k in K}
                    preds_list.append(model.forward_suffix(mmi, b_acts).argmax(dim=1).cpu())
                    total_suffix_calls += 1
                preds = torch.cat(preds_list, dim=0).numpy()

                offset = 0
                next_active = []
                for c, take in spans:
                    p_c = preds[offset: offset + take]
                    offset += take
                    verified_cnt[mi, c] = pos[c]
                    if np.any(p_c != c):
                        class_kill_mat[mi, c] = True
                    elif pos[c] < pa_slices[c][1]:
                        next_active.append(c)
                active = next_active

            restore_patch_inplace(model, backup)
            # Register classes that survived Phase A and still have tail inputs
            for c in range(num_classes):
                if not class_kill_mat[mi, c] and pa_slices[c][1] < class_lens[c]:
                    unresolved_by_class[c].append((mi, m, mmi, K))

    # --- Phase B: tail verification per unresolved class (shared prefix per wave!) ---
    for c in range(num_classes):
        pending = unresolved_by_class[c]
        if not pending:
            continue
        tail_idx = class_orders[c][pa_slices[c][1]:]
        n_tail = len(tail_idx)
        if n_tail == 0:
            continue
        x_tail = x_test[tail_idx]

        # Track remaining unresolved mutants for class c
        rem_muts = list(pending)
        t_pos = 0
        for w_sz in phase_b_waves:
            if not rem_muts or t_pos >= n_tail:
                break
            take = (n_tail - t_pos) if w_sz is None else min(w_sz, n_tail - t_pos)
            # Sub-chunk large waves (e.g. w_sz=None) into bounded memory chunks (e.g. max(batch_size*4, 1024))
            chunk_lim = max(batch_size * 4, 1024)
            w_end = t_pos + take
            while t_pos < w_end and rem_muts:
                sub_take = min(chunk_lim, w_end - t_pos)
                x_chunk = x_tail[t_pos: t_pos + sub_take]
                t_pos += sub_take

                # Group remaining mutants for class c by (mmi, K)
                sub_clusters: Dict[Tuple[int, Tuple[int, ...]], List[Tuple[int, MutantSpec]]] = {}
                needed_k = set()
                for mi, m, mmi, K in rem_muts:
                    sub_clusters.setdefault((mmi, K), []).append((mi, m))
                    needed_k.update(K)

                chunk_cache_all = None
                if single_pass_cache:
                    chunk_cache_all = _predict_prefix_indices(
                        model, x_chunk, tuple(sorted(needed_k)), batch_size, device
                    )

                next_rem = []
                for (mmi, K), grp in sub_clusters.items():
                    if single_pass_cache:
                        memo_c = {k: chunk_cache_all[k] for k in K}
                    else:
                        memo_c = _predict_prefix_indices(model, x_chunk, K, batch_size, device)

                    for mi, m in grp:
                        backup = apply_patch_inplace(model, m.patches, device=device)
                        killed = False
                        # Iterate inner batch_size so we can early-stop mid-chunk on kill!
                        for s in range(0, sub_take, batch_size):
                            b_len = min(batch_size, sub_take - s)
                            b_acts = {k: memo_c[k][s: s + b_len].to(device) for k in K}
                            preds = model.forward_suffix(mmi, b_acts).argmax(dim=1).cpu().numpy()
                            total_eval_inputs += b_len
                            total_suffix_calls += 1
                            verified_cnt[mi, c] += b_len
                            if np.any(preds != c):
                                class_kill_mat[mi, c] = True
                                killed = True
                                break
                        restore_patch_inplace(model, backup)
                        if not killed:
                            next_rem.append((mi, m, mmi, K))
                rem_muts = next_rem

    # Coverage invariant check
    for mi in range(M):
        for c in range(num_classes):
            if class_lens[c] > 0 and not class_kill_mat[mi, c]:
                assert verified_cnt[mi, c] == class_lens[c], (
                    f"Mure-ES coverage bug: m={mi} c={c} verified={verified_cnt[mi, c]}/{class_lens[c]}"
                )

    per_mut_kc = class_kill_mat.sum(axis=1).astype(np.int32)
    killed_classes_sum = int(per_mut_kc.sum())
    killed_muts = int((per_mut_kc > 0).sum())
    _sync(device)
    dt = time.perf_counter() - t0
    default_name = ("Mure-Opt+" if single_pass_cache else "Mure+") + f"{ordering}-ES"
    return EvalResult(
        method=method_name or default_name,
        ms_dm=killed_classes_sum / (M * num_classes),
        ms_classic=killed_muts / M,
        time_s=dt,
        preprocess_s=t_pre,
        per_mutant_killed_classes=per_mut_kc,
        class_kill_matrix=class_kill_mat,
        mutant_kill_vector=(per_mut_kc > 0),
        kill_matrix=None,
        extra={"eval_inputs": int(total_eval_inputs), "suffix_calls": int(total_suffix_calls)},
    )


@torch.no_grad()
def run_dm_sharp_graph(
    model: MutationDAGModel,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    mutants: List[MutantSpec],
    num_classes: int,
    batch_size: int = 512,
    device: str = "cpu",
    similarity_threshold: float = 0.85,
) -> EvalResult:
    """
    Section 8 Fidelity Check: Closer reimplementation of DM#'s thresholded similarity-graph clustering
    (connected components on cosine-similarity > threshold over Fourier parameter spectra),
    contrasted with our v1 SciPy average-linkage HAC reimplementation.
    """
    model.eval().to(device)
    _sync(device)
    t0 = time.perf_counter()

    orig_logits = _predict_full(model, x_test, batch_size, device)
    orig_preds = orig_logits.argmax(dim=1)
    y_np = y_test.numpy()
    correct_np = (orig_preds == y_test).numpy()

    M = len(mutants)
    # Build Fourier signatures (same FFT representation as DM#)
    sigs = []
    max_len = 0
    for m in mutants:
        chunks = []
        for _, pd in sorted(m.patches.items()):
            for _, (_, vals) in sorted(pd.items()):
                v = np.asarray(vals, dtype=np.float32).ravel()
                spec = np.abs(np.fft.rfft(v))
                chunks.append(spec)
        s = np.concatenate(chunks) if chunks else np.zeros(1, dtype=np.float32)
        if len(s) > 256:
            s = s[:256]
        sigs.append(s)
        max_len = max(max_len, len(s))
    mat = np.zeros((M, max_len), dtype=np.float32)
    for i, s in enumerate(sigs):
        mat[i, :len(s)] = s
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    unit = mat / norms
    sim = unit @ unit.T

    # Connected components at similarity >= threshold (approximating official DM# graph clustering)
    visited = np.zeros(M, dtype=bool)
    clusters = []
    for i in range(M):
        if visited[i]:
            continue
        comp = []
        stack = [i]
        visited[i] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            nbrs = np.where((sim[u] >= similarity_threshold) & (~visited))[0]
            for v in nbrs:
                visited[v] = True
                stack.append(int(v))
        clusters.append(comp)

    _sync(device)
    t_pre = time.perf_counter() - t0

    class_kill_mat = np.zeros((M, num_classes), dtype=np.bool_)
    per_mut_kc = np.zeros(M, dtype=np.int32)
    for comp in clusters:
        rep_idx = comp[0]
        m = mutants[rep_idx]
        backup = apply_patch_inplace(model, m.patches, device=device)
        m_logits = _predict_full(model, x_test, batch_size, device)
        restore_patch_inplace(model, backup)
        m_preds = m_logits.argmax(dim=1).numpy()
        mask = correct_np & (m_preds != y_np)
        kcls = np.unique(y_np[mask])
        for idx in comp:
            if len(kcls) > 0:
                class_kill_mat[idx, kcls] = True
            per_mut_kc[idx] = len(kcls)

    killed_classes_sum = int(per_mut_kc.sum())
    killed_muts = int((per_mut_kc > 0).sum())
    _sync(device)
    dt = time.perf_counter() - t0
    return EvalResult(
        method=f"DM#-Graph({similarity_threshold})",
        ms_dm=killed_classes_sum / (M * num_classes),
        ms_classic=killed_muts / M,
        time_s=dt,
        preprocess_s=t_pre,
        per_mutant_killed_classes=per_mut_kc,
        class_kill_matrix=class_kill_mat,
        mutant_kill_vector=(per_mut_kc > 0),
        kill_matrix=None,
        extra={"num_clusters": len(clusters), "reduction_ratio": round(1.0 - len(clusters) / max(1, M), 4)},
    )


def run_method_by_name(
    method_name: str,
    model: MutationDAGModel,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    mutants: List[MutantSpec],
    num_classes: int,
    batch_size: int = 512,
    device: str = "cpu",
    seed: int = 42,
) -> EvalResult:
    """Unified dispatcher for all 15 lossless/score methods + 4 lossy baselines."""
    if method_name == "Vanilla":
        return run_vanilla(model, x_test, y_test, mutants, num_classes, batch_size=batch_size, device=device, return_kill_matrix=True)
    if method_name == "Vanilla-Score":
        r = run_vanilla(model, x_test, y_test, mutants, num_classes, batch_size=batch_size, device=device, return_kill_matrix=False)
        r.method = "Vanilla-Score"
        return r
    if method_name == "Vanilla+Dead":
        return run_vanilla_dead(model, x_test, y_test, mutants, num_classes, batch_size=batch_size, device=device)
    if method_name == "Vanilla+Random-ES":
        return run_vanilla_es(model, x_test, y_test, mutants, num_classes, ordering="random", method_name="Vanilla+Random-ES", batch_size=batch_size, device=device, seed=seed)
    if method_name == "Vanilla+Margin-ES":
        return run_vanilla_es(model, x_test, y_test, mutants, num_classes, ordering="margin", method_name="Vanilla+Margin-ES", batch_size=batch_size, device=device, seed=seed)
    if method_name == "BSS-Exact":
        return run_vanilla_es(model, x_test, y_test, mutants, num_classes, ordering="bss_then_rest", method_name="BSS-Exact", batch_size=batch_size, device=device, seed=seed)
    if method_name == "Mure":
        return run_mure(model, x_test, y_test, mutants, num_classes, batch_size=batch_size, device=device, single_pass_cache=False, return_kill_matrix=True)
    if method_name == "Mure-Opt":
        return run_mure(model, x_test, y_test, mutants, num_classes, batch_size=batch_size, device=device, single_pass_cache=True, return_kill_matrix=True)
    if method_name == "Mure+Random-ES":
        return run_mure_es(model, x_test, y_test, mutants, num_classes, ordering="random", single_pass_cache=False, method_name="Mure+Random-ES", batch_size=batch_size, device=device, seed=seed)
    if method_name == "Mure+Margin-ES":
        return run_mure_es(model, x_test, y_test, mutants, num_classes, ordering="margin", single_pass_cache=False, method_name="Mure+Margin-ES", batch_size=batch_size, device=device, seed=seed)
    if method_name == "Mure-Opt+Margin-ES":
        return run_mure_es(model, x_test, y_test, mutants, num_classes, ordering="margin", single_pass_cache=True, method_name="Mure-Opt+Margin-ES", batch_size=batch_size, device=device, seed=seed)
    if method_name == "SIEVE-Lite":
        r = run_sieve_score(
            model, x_test, y_test, mutants, num_classes,
            batch_size=batch_size, device=device,
            use_sparse_delta=False, use_zero_delta_prune=False, use_certified_prune=False, use_prog_cert=False,
            collect_stats=True,
        )
        r.method = "SIEVE-Lite"
        return r
    if method_name == "SIEVE-NoCert":
        r = run_sieve_score(
            model, x_test, y_test, mutants, num_classes,
            batch_size=batch_size, device=device,
            use_certified_prune=False, use_prog_cert=False,
            collect_stats=True,
        )
        r.method = "SIEVE-NoCert"
        return r
    if method_name == "SIEVE-Score":
        return run_sieve_score(model, x_test, y_test, mutants, num_classes, batch_size=batch_size, device=device, collect_stats=True)
    if method_name == "SIEVE-Matrix":
        return run_sieve_matrix(model, x_test, y_test, mutants, num_classes, batch_size=batch_size, device=device, collect_stats=True)
    if method_name == "DM#":
        return run_dm_sharp(model, x_test, y_test, mutants, num_classes, batch_size=batch_size, device=device)
    if method_name == "DM#-Graph":
        return run_dm_sharp_graph(model, x_test, y_test, mutants, num_classes, batch_size=batch_size, device=device)
    if method_name == "BSS":
        return run_bss(model, x_test, y_test, mutants, num_classes, batch_size=batch_size, device=device)
    if method_name == "RMS":
        return run_rms(model, x_test, y_test, mutants, num_classes, fraction=0.3, batch_size=batch_size, device=device, seed=seed)
    raise ValueError(f"Unknown method: {method_name}")
