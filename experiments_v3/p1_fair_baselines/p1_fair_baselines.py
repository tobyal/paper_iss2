"""
experiments_v3/p1_fair_baselines/p1_fair_baselines.py
P1: Strongest Fair Baselines & 8-Factor Stepwise Control Study

Part 1 (11-Method Fair Benchmark):
  Compares all 11 required methods under identical output semantics (D [M, C]),
  identical locked mutants, identical models, identical batch size, identical
  300 MB memory budget, and identical timing scope (with 5 randomized repetitions):
    1. Vanilla-Score
    2. Mure
    3. Mure-Opt
    4. Vanilla+Random-ES
    5. Vanilla+Margin-ES
    6. Mure+Margin-ES
    7. Mure-Opt+Margin-ES            (v2 two-pass streaming baseline)
    8. Mure-Opt+Margin-ES-Optimized  (single-pass global cache + single-patch/mutant + identical wave/tail/budget)
    9. SIEVE-Lite                    (SIEVE with cert/sparse/zero-delta disabled)
   10. SIEVE-NoCert                  (SIEVE with cert disabled, sparse+zero-delta enabled)
   11. SIEVE-Score                   (full SIEVE-Score)

Part 2 (8-Factor Stepwise Control & Fine-Grained Instrumented Breakdown):
  Runs a single unified instrumented engine measuring exact independent & interactive
  contributions of all 8 factors:
    (1) Dead-input pruning
    (2) Class-wise early stopping
    (3) Margin ordering
    (4) Prefix memoization (per-group)
    (5) Single-pass global cache
    (6) Single-patch-per-mutant execution
    (7) Wave scheduling (No-Wave vs (2,6,20) vs (1,3,12,32))
    (8) Tail verification strategy (Mutant-Outer In-RAM vs Class-Outer Streaming (96+rest) vs Dense Tail)
  Records for EVERY factor:
    total_s, preproc_s, prefix_s, suffix_s, patch_count, patch_s, cache_build_s,
    cache_access_s, h2d_d2h_s, eval_inputs, fwd_calls, peak_rss_mb, peak_vram_mb, exact_ok.
"""
import argparse
import os
import random
import resource
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

ROOT = Path("/mnt/sda/ubuntu/lkx/papers/paper_dmt")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "common"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "correctness"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "baselines"))

import run_locked_eval as rle
from models import MutationDAGModel
from mutants import MutantSpec, apply_patch_inplace, restore_patch_inplace
from baselines import EvalResult, _sync, _predict_full, _predict_prefix_indices, run_vanilla, run_mure
from sieve import run_sieve_score, _forward_prefix_and_preacts
from lossless_baselines import (
    run_vanilla_es,
    run_mure_es,
    run_method_by_name,
)
from exactness import verify_exactness
from runner import (
    atomic_save_json,
    configure_precision,
    get_env_provenance,
    get_git_provenance,
    sha256_tensors,
    warmup_model,
)

OUT_DIR = ROOT / "experiments_v3" / "p1_fair_baselines"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def get_rss_mb() -> float:
    # On Linux ru_maxrss is in KiB
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


@torch.no_grad()
def _estimate_cache_bytes_per_sample(model: MutationDAGModel, x_sample: torch.Tensor, needed_nodes: set, device: str) -> int:
    if not needed_nodes:
        return 1
    acts = model.forward_all(x_sample[:1].to(device))
    total = 0
    for k in needed_nodes:
        t = x_sample[:1] if k == -1 else acts[k]
        total += int(t.numel() * t.element_size())
    return max(1, total)


@torch.no_grad()
def run_instrumented_engine(
    model: MutationDAGModel,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    mutants: List[MutantSpec],
    num_classes: int,
    batch_size: int = 512,
    device: str = "cpu",
    # 8 controllable factors:
    use_dead_prune: bool = True,
    use_class_es: bool = True,
    ordering: str = "margin",                 # "original" | "random" | "margin"
    use_prefix_memo: bool = True,
    use_single_pass_cache: bool = True,       # single-pass global cache when <= mem_budget
    use_single_patch: bool = True,            # single patch/restore per mutant across Phase A + B
    fast_waves: Tuple[int, ...] = (2, 6, 20), # () => no fast wave split
    tail_strategy: str = "adaptive_ram",      # "adaptive_ram" | "class_outer_stream" | "dense_tail"
    mem_budget_bytes: int = 300 * 1024 * 1024,
    seed: int = 42,
    method_name: str = "Mure-Opt+Margin-ES-Optimized",
) -> EvalResult:
    """
    Unified, zero-fat, finely instrumented fair execution engine implementing BOTH:
      - `Mure-Opt+Margin-ES-Optimized` (when all optimizations enabled), AND
      - Every stepwise factor configuration F0..F8 for P1's 8-factor control study!

    NOTE ON EQUIVALENCE:
      When configured with (use_dead_prune=True, use_class_es=True, ordering='margin',
      use_prefix_memo=True, use_single_pass_cache=True, use_single_patch=True,
      fast_waves=(2,6,20), tail_strategy='adaptive_ram', mem_budget_bytes=300MB),
      this baseline executes the EXACT SAME algorithm as SIEVE-Lite:
        * In-RAM (cache <= 300MB): 1 single-pass forward capturing orig_logits + global prefix cache,
          margin sort, 1 patch/restore per mutant sweeping waves (2,6,20) + per-class tail chunks.
        * Streaming (cache > 300MB): orig_logits pass, Phase A (28/cls) single-pass prefix cache,
          Phase B class-outer (96 mid-wave + rest) single-pass prefix cache per surviving class.
      NO sparse-delta, NO zero-delta, NO Lipschitz certification.
    """
    model.eval().to(device)
    dev_is_cuda = str(device).startswith("cuda")
    nodes_list = list(model.nodes)
    deps_list = [model.dep_graph[i] for i in range(model.num_nodes)]
    last_idx = model.num_nodes - 1

    if dev_is_cuda:
        torch.cuda.reset_peak_memory_stats()
    _sync(device)
    t_all0 = time.perf_counter()

    N = x_test.size(0)
    M = len(mutants)

    # Instrumentation accumulators
    t_prefix = 0.0
    t_suffix = 0.0
    t_patch = 0.0
    t_cache_build = 0.0
    t_cache_access = 0.0
    t_transfer = 0.0
    patch_count = 0
    eval_inputs = 0
    fwd_calls = 0

    # Group mutants by (mmi, memo_boundary K)
    clusters: Dict[Tuple[int, Tuple[int, ...]], List[Tuple[int, MutantSpec]]] = {}
    all_needed = set()
    for mi, m in enumerate(mutants):
        K = model.memo_boundary(m.mmi) if use_prefix_memo else (-1,)
        clusters.setdefault((m.mmi, K), []).append((mi, m))
        all_needed.update(K)

    # Determine whether global prefix cache fits in memory budget
    bytes_per_sample = _estimate_cache_bytes_per_sample(model, x_test, all_needed, device) if use_prefix_memo else 1
    can_fit_global_ram = (bytes_per_sample * N <= mem_budget_bytes)
    in_ram_global = use_prefix_memo and use_single_pass_cache and can_fit_global_ram and (tail_strategy != "class_outer_stream")

    # Helper: timed forward_prefix returning CPU (or input) dict
    def _run_prefix_capture(x_in: torch.Tensor, req_nodes: set, include_logits: bool):
        nonlocal t_prefix, t_cache_build, t_transfer, fwd_calls
        req = set(req_nodes)
        if include_logits:
            req.add(last_idx)
        max_n = max(req) if req else -1
        if max_n == -1:
            return {-1: x_in}
        store: Dict[int, List[torch.Tensor]] = {k: [] for k in req}
        n_in = x_in.size(0)
        for s in range(0, n_in, batch_size):
            t_tr0 = time.perf_counter()
            xb = x_in[s: s + batch_size].to(device) if dev_is_cuda else x_in[s: s + batch_size]
            _sync(device)
            t_transfer += time.perf_counter() - t_tr0

            t_p0 = time.perf_counter()
            acts = model.forward_prefix(xb, max_n)
            _sync(device)
            t_prefix += time.perf_counter() - t_p0
            fwd_calls += 1

            t_tr1 = time.perf_counter()
            for k in req:
                if k == -1:
                    store[k].append(x_in[s: s + batch_size])
                else:
                    store[k].append(acts[k].cpu() if dev_is_cuda else acts[k])
            _sync(device)
            t_transfer += time.perf_counter() - t_tr1

        t_cb0 = time.perf_counter()
        out = {k: (v[0] if len(v) == 1 else torch.cat(v, dim=0)) for k, v in store.items()}
        t_cache_build += time.perf_counter() - t_cb0
        return out

    def _run_suffix_batch(mmi: int, K: Tuple[int, ...], cache_dict: Dict[int, torch.Tensor], idx_sel, start: int = 0, end: int = 0) -> torch.Tensor:
        nonlocal t_cache_access, t_transfer, t_suffix, fwd_calls
        t_ca0 = time.perf_counter()
        if idx_sel is not None:
            sub = {k: cache_dict[k][idx_sel] for k in K}
        else:
            sub = {k: cache_dict[k][start:end] for k in K}
        t_cache_access += time.perf_counter() - t_ca0

        if dev_is_cuda:
            t_tr0 = time.perf_counter()
            sub = {k: v.to(device) for k, v in sub.items()}
            _sync(device)
            t_transfer += time.perf_counter() - t_tr0

        t_s0 = time.perf_counter()
        logits = model.forward_suffix(mmi, sub) if use_prefix_memo else model(sub[-1])
        preds = logits.argmax(dim=1)
        _sync(device)
        t_suffix += time.perf_counter() - t_s0
        fwd_calls += 1

        if dev_is_cuda:
            t_tr1 = time.perf_counter()
            preds = preds.cpu()
            _sync(device)
            t_transfer += time.perf_counter() - t_tr1
        return preds

    # --- Preprocessing: original forward (+ single-pass global cache if in_ram_global!) ---
    if in_ram_global:
        global_cache = _run_prefix_capture(x_test, all_needed, include_logits=True)
        orig_logits = global_cache.pop(last_idx)
    else:
        global_cache = None
        orig_dict = _run_prefix_capture(x_test, set(), include_logits=True)
        orig_logits = orig_dict[last_idx]

    orig_preds = orig_logits.argmax(dim=1)
    correct_mask = (orig_preds == y_test)
    active_pool = torch.where(correct_mask)[0] if use_dead_prune else torch.arange(N)

    # Margin computation
    z_y = orig_logits[torch.arange(N), y_test]
    z_tmp = orig_logits.clone()
    z_tmp[torch.arange(N), y_test] = -1e9
    raw_margins = z_y - z_tmp.max(dim=1).values

    # Build per-class ordered index lists
    class_orders: Dict[int, torch.Tensor] = {}
    for c in range(num_classes):
        ci = active_pool[y_test[active_pool] == c]
        if len(ci) > 1 and use_class_es:
            if ordering == "margin":
                ci = ci[torch.argsort(raw_margins[ci])]
            elif ordering == "random":
                g = torch.Generator().manual_seed(seed + c)
                ci = ci[torch.randperm(len(ci), generator=g)]
            elif ordering == "original":
                pass
            else:
                raise ValueError(f"Unknown ordering: {ordering}")
        class_orders[c] = ci

    class_has_pos = np.array([len(class_orders[c]) > 0 for c in range(num_classes)], dtype=np.bool_)
    _sync(device)
    t_pre = time.perf_counter() - t_all0

    killed_classes_mask = np.zeros((M, num_classes), dtype=np.bool_)
    fast_total = sum(fast_waves) if (use_class_es and len(fast_waves) > 0) else 0

    # --- EXECUTION MODE A: In-RAM Global Cache (Single-Pass) ---
    if in_ram_global:
        if use_single_patch:
            # 1 patch/restore per mutant across Phase A + Phase B (identical to SIEVE-Lite In-RAM!)
            fast_idx_by_wc: Dict[Tuple[int, int], torch.Tensor] = {}
            tail_idx_by_c: Dict[int, torch.Tensor] = {}
            for c in range(num_classes):
                ci = class_orders[c]
                if fast_total > 0:
                    off = 0
                    for w, ws in enumerate(fast_waves):
                        sl = ci[off: off + ws]
                        if len(sl) > 0:
                            fast_idx_by_wc[(w, c)] = sl
                        off += ws
                    tail_idx_by_c[c] = ci[fast_total:]
                else:
                    tail_idx_by_c[c] = ci

            for mi, m in enumerate(mutants):
                mmi = m.mmi
                K = model.memo_boundary(mmi)
                active_c = [c for c in range(num_classes) if class_has_pos[c]]
                if not active_c:
                    continue
                t_pa0 = time.perf_counter()
                bk = apply_patch_inplace(model, m.patches, device=device)
                _sync(device)
                t_patch += time.perf_counter() - t_pa0
                patch_count += 1

                # Phase A fast waves
                for w in range(len(fast_waves) if fast_total > 0 else 0):
                    if not active_c:
                        break
                    parts = [fast_idx_by_wc[(w, c)] for c in active_c if (w, c) in fast_idx_by_wc]
                    if not parts:
                        continue
                    bi = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
                    eval_inputs += int(bi.numel())
                    preds = _run_suffix_batch(mmi, K, global_cache, bi)
                    sub_y = y_test[bi]
                    killed = (preds != sub_y) if use_dead_prune else (correct_mask[bi] & (preds != sub_y))
                    if killed.any():
                        kset = set(torch.unique(sub_y[killed]).tolist())
                        for kc in kset:
                            killed_classes_mask[mi, kc] = True
                        if use_class_es:
                            active_c = [c for c in active_c if c not in kset]

                # Phase B tail
                if active_c:
                    if tail_strategy == "dense_tail":
                        # Evaluate all remaining active-class tail samples concatenated (no per-class early break)
                        parts = [tail_idx_by_c[c] for c in active_c if len(tail_idx_by_c[c]) > 0]
                        if parts:
                            bi_all = torch.cat(parts, dim=0)
                            nt = int(bi_all.numel())
                            for s in range(0, nt, batch_size):
                                bi_b = bi_all[s: s + batch_size]
                                eval_inputs += int(bi_b.numel())
                                preds = _run_suffix_batch(mmi, K, global_cache, bi_b)
                                sub_y = y_test[bi_b]
                                killed = (preds != sub_y) if use_dead_prune else (correct_mask[bi_b] & (preds != sub_y))
                                if killed.any():
                                    for kc in torch.unique(sub_y[killed]).tolist():
                                        killed_classes_mask[mi, kc] = True
                    else:
                        for c in active_c:
                            ti_c = tail_idx_by_c[c]
                            nt = int(ti_c.numel())
                            pos = 0
                            killed_c = False
                            while pos < nt:
                                e = min(nt, pos + batch_size)
                                bi_b = ti_c[pos:e]
                                eval_inputs += int(bi_b.numel())
                                preds = _run_suffix_batch(mmi, K, global_cache, bi_b)
                                killed = (preds != c) if use_dead_prune else (correct_mask[bi_b] & (preds != c))
                                pos = e
                                if killed.any():
                                    killed_c = True
                                    killed_classes_mask[mi, c] = True
                                    if use_class_es:
                                        break
                            assert killed_c or pos == nt

                t_pr0 = time.perf_counter()
                restore_patch_inplace(model, bk)
                _sync(device)
                t_patch += time.perf_counter() - t_pr0
        else:
            # Multi-patch variant (isolates Factor 6: patching separately in Phase A and per Phase B class!)
            active_mask = np.broadcast_to(class_has_pos[None, :], (M, num_classes)).copy()
            if fast_total > 0:
                for mi, m in enumerate(mutants):
                    mmi = m.mmi; K = model.memo_boundary(mmi)
                    t_pa0 = time.perf_counter(); bk = apply_patch_inplace(model, m.patches, device=device); _sync(device); t_patch += time.perf_counter() - t_pa0; patch_count += 1
                    for w, ws in enumerate(fast_waves):
                        off = sum(fast_waves[:w])
                        parts = [class_orders[c][off: off + ws] for c in range(num_classes) if active_mask[mi, c] and len(class_orders[c]) > off]
                        if not parts: continue
                        bi = torch.cat(parts, dim=0)
                        eval_inputs += int(bi.numel())
                        preds = _run_suffix_batch(mmi, K, global_cache, bi)
                        sub_y = y_test[bi]
                        killed = (preds != sub_y) if use_dead_prune else (correct_mask[bi] & (preds != sub_y))
                        if killed.any():
                            for kc in torch.unique(sub_y[killed]).tolist():
                                killed_classes_mask[mi, kc] = True
                                if use_class_es: active_mask[mi, kc] = False
                        if not active_mask[mi].any(): break
                    t_pr0 = time.perf_counter(); restore_patch_inplace(model, bk); _sync(device); t_patch += time.perf_counter() - t_pr0
            for c in range(num_classes):
                ti_c = class_orders[c][fast_total:]
                nt = int(ti_c.numel())
                if nt == 0: continue
                for mi in np.where(active_mask[:, c])[0]:
                    m = mutants[mi]; mmi = m.mmi; K = model.memo_boundary(mmi)
                    t_pa0 = time.perf_counter(); bk = apply_patch_inplace(model, m.patches, device=device); _sync(device); t_patch += time.perf_counter() - t_pa0; patch_count += 1
                    pos = 0; killed_c = False
                    while pos < nt:
                        e = min(nt, pos + batch_size)
                        bi_b = ti_c[pos:e]
                        eval_inputs += int(bi_b.numel())
                        preds = _run_suffix_batch(mmi, K, global_cache, bi_b)
                        killed = (preds != c) if use_dead_prune else (correct_mask[bi_b] & (preds != c))
                        pos = e
                        if killed.any():
                            killed_c = True; killed_classes_mask[mi, c] = True; active_mask[mi, c] = False
                            if use_class_es: break
                    assert killed_c or pos == nt
                    t_pr0 = time.perf_counter(); restore_patch_inplace(model, bk); _sync(device); t_patch += time.perf_counter() - t_pr0
        del global_cache

    # --- EXECUTION MODE B: Streaming / Per-Group / No-Prefix Mode ---
    else:
        active_mask = np.broadcast_to(class_has_pos[None, :], (M, num_classes)).copy()

        # Phase A
        if fast_total > 0:
            fa_chunks = []
            fa_idx: Dict[Tuple[int, int], torch.Tensor] = {}
            cur = 0
            for w, ws in enumerate(fast_waves):
                off = sum(fast_waves[:w])
                for c in range(num_classes):
                    sl = class_orders[c][off: off + ws]
                    if len(sl) > 0:
                        fa_chunks.append(sl)
                        fa_idx[(w, c)] = torch.arange(cur, cur + len(sl), dtype=torch.long)
                        cur += len(sl)
            if cur > 0:
                fgi = torch.cat(fa_chunks, dim=0)
                fx, fy, fcorr = x_test[fgi], y_test[fgi], correct_mask[fgi]
                pa_global = _run_prefix_capture(fx, all_needed, False) if (use_prefix_memo and use_single_pass_cache) else None

                for (mmi, K), group in clusters.items():
                    if not use_prefix_memo:
                        pa_c = {-1: fx}
                    elif use_single_pass_cache:
                        pa_c = {k: pa_global[k] for k in K}
                    else:
                        pa_c = _run_prefix_capture(fx, set(K), False)

                    for mi, m in group:
                        if not active_mask[mi].any(): continue
                        t_pa0 = time.perf_counter(); bk = apply_patch_inplace(model, m.patches, device=device); _sync(device); t_patch += time.perf_counter() - t_pa0; patch_count += 1
                        for w in range(len(fast_waves)):
                            parts = [fa_idx[(w, c)] for c in range(num_classes) if active_mask[mi, c] and (w, c) in fa_idx]
                            if not parts: continue
                            bi = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
                            eval_inputs += int(bi.numel())
                            preds = _run_suffix_batch(mmi, K, pa_c, bi)
                            sub_y = fy[bi]
                            killed = (preds != sub_y) if use_dead_prune else (fcorr[bi] & (preds != sub_y))
                            if killed.any():
                                for kc in torch.unique(sub_y[killed]).tolist():
                                    killed_classes_mask[mi, kc] = True
                                    if use_class_es: active_mask[mi, kc] = False
                            if not active_mask[mi].any(): break
                        t_pr0 = time.perf_counter(); restore_patch_inplace(model, bk); _sync(device); t_patch += time.perf_counter() - t_pr0
                del pa_global

        # Phase B (Class-Outer Streaming — identical to SIEVE-Lite Streaming when mid-wave=96!)
        if not use_prefix_memo:
            # No prefix memo: Mutant-outer directly over x_test (avoids redundant patching!)
            for mi, m in enumerate(mutants):
                rem_cs = [c for c in range(num_classes) if active_mask[mi, c] and len(class_orders[c]) > fast_total]
                if not rem_cs: continue
                t_pa0 = time.perf_counter(); bk = apply_patch_inplace(model, m.patches, device=device); _sync(device); t_patch += time.perf_counter() - t_pa0; patch_count += 1
                for c in rem_cs:
                    ti_c = class_orders[c][fast_total:]
                    nt = int(ti_c.numel())
                    pos = 0; killed_c = False
                    while pos < nt:
                        e = min(nt, pos + batch_size)
                        bi_b = ti_c[pos:e]
                        eval_inputs += int(bi_b.numel())
                        preds = _run_suffix_batch(0, (-1,), {-1: x_test}, bi_b)
                        killed = (preds != c) if use_dead_prune else (correct_mask[bi_b] & (preds != c))
                        pos = e
                        if killed.any():
                            killed_c = True; killed_classes_mask[mi, c] = True; active_mask[mi, c] = False
                            if use_class_es: break
                    assert killed_c or pos == nt
                t_pr0 = time.perf_counter(); restore_patch_inplace(model, bk); _sync(device); t_patch += time.perf_counter() - t_pr0
        else:
            tail_mid = 96 if (use_class_es and tail_strategy != "dense_tail") else 0
            for c in range(num_classes):
                tail_all_c = class_orders[c][fast_total:]
                if len(tail_all_c) == 0: continue
                segs = [tail_all_c[:tail_mid], tail_all_c[tail_mid:]] if (tail_mid > 0 and len(tail_all_c) > 2 * tail_mid) else [tail_all_c]
                for seg_idx, tail_idx in enumerate(segs):
                    surv = np.where(active_mask[:, c])[0]
                    if len(surv) == 0: break
                    tx = x_test[tail_idx]
                    tcorr = correct_mask[tail_idx]
                    n_tail = len(tail_idx)

                    # Group surviving mutants by (mmi, K)
                    s_clusters: Dict[Tuple[int, Tuple[int, ...]], List[int]] = {}
                    s_needed = set()
                    for mi in surv:
                        K = model.memo_boundary(mutants[mi].mmi)
                        s_clusters.setdefault((mutants[mi].mmi, K), []).append(int(mi))
                        s_needed.update(K)

                    ta_global = _run_prefix_capture(tx, s_needed, False) if use_single_pass_cache else None
                    for (mmi, K), m_list in s_clusters.items():
                        ta_c = {k: ta_global[k] for k in K} if use_single_pass_cache else _run_prefix_capture(tx, set(K), False)
                        for mi in m_list:
                            m = mutants[mi]
                            t_pa0 = time.perf_counter(); bk = apply_patch_inplace(model, m.patches, device=device); _sync(device); t_patch += time.perf_counter() - t_pa0; patch_count += 1
                            pos = 0; killed_c = False
                            while pos < n_tail:
                                e = min(n_tail, pos + batch_size)
                                eval_inputs += (e - pos)
                                preds = _run_suffix_batch(mmi, K, ta_c, None, start=pos, end=e)
                                killed = (preds != c) if use_dead_prune else (tcorr[pos:e] & (preds != c))
                                pos = e
                                if killed.any():
                                    killed_c = True; killed_classes_mask[mi, c] = True; active_mask[mi, c] = False
                                    if use_class_es: break
                            assert killed_c or pos == n_tail
                            t_pr0 = time.perf_counter(); restore_patch_inplace(model, bk); _sync(device); t_patch += time.perf_counter() - t_pr0
                    del ta_global

    _sync(device)
    dt = time.perf_counter() - t_all0
    per_mut_kc = killed_classes_mask.sum(axis=1).astype(np.int32)
    mut_kill_vec = killed_classes_mask.any(axis=1)
    pk_vram_a = (torch.cuda.max_memory_allocated() / (1024 * 1024)) if dev_is_cuda else 0.0
    pk_vram_r = (torch.cuda.max_memory_reserved() / (1024 * 1024)) if dev_is_cuda else 0.0

    return EvalResult(
        method=method_name,
        ms_dm=float(per_mut_kc.sum()) / (M * num_classes),
        ms_classic=float(mut_kill_vec.sum()) / M,
        time_s=dt,
        preprocess_s=t_pre,
        per_mutant_killed_classes=per_mut_kc,
        class_kill_matrix=killed_classes_mask,
        mutant_kill_vector=mut_kill_vec,
        extra={
            "in_ram_global": bool(in_ram_global),
            "bytes_per_sample": int(bytes_per_sample),
            "est_global_cache_mb": round(bytes_per_sample * N / (1024 * 1024), 2),
            "total_s": round(dt, 5),
            "preproc_s": round(t_pre, 5),
            "prefix_s": round(t_prefix, 5),
            "suffix_s": round(t_suffix, 5),
            "patch_count": int(patch_count),
            "patch_s": round(t_patch, 5),
            "cache_build_s": round(t_cache_build, 5),
            "cache_access_s": round(t_cache_access, 5),
            "h2d_d2h_s": round(t_transfer, 5),
            "python_other_s": round(max(0.0, dt - (t_prefix + t_suffix + t_patch + t_cache_build + t_cache_access + t_transfer)), 5),
            "eval_inputs": int(eval_inputs),
            "fwd_calls": int(fwd_calls),
            "peak_rss_mb": round(get_rss_mb(), 2),
            "peak_vram_alloc_mb": round(pk_vram_a, 2),
            "peak_vram_res_mb": round(pk_vram_r, 2),
        },
    )


def summarize(vals: List[float]) -> Dict:
    a = np.array(vals, dtype=np.float64)
    med = float(np.median(a))
    mean = float(np.mean(a))
    std = float(np.std(a, ddof=1)) if len(a) > 1 else 0.0
    iqr = float(np.percentile(a, 75) - np.percentile(a, 25))
    return {"median_s": round(med, 5), "mean_s": round(mean, 5), "std_s": round(std, 5), "iqr_s": round(iqr, 5), "cv_pct": round(100.0 * std / max(1e-9, mean), 2), "raw_s": [round(float(x), 5) for x in vals]}


def run_benchmark_point(m_name: str, ratio: float, seed: int, device_str: str, reps: int = 5):
    r_tag = "FO" if ratio == 0.0 else f"r{int(round(ratio * 100))}"
    key = f"{m_name}_{r_tag}_s{seed}_{device_str}"
    print(f"\n================ [P1] {key} (reps={reps}) ================")
    dev = torch.device(device_str)
    configure_precision(dev, strict_fp32=True)

    model, x_te, y_te, nc, _ = rle.load_model_and_data(m_name)
    muts, _ = rle.get_locked_mutants(model, m_name, x_te, y_te, ratio, seed, gen_device=device_str)
    bs = rle.MODEL_BATCH_SIZES[m_name]
    y_np = y_te.numpy()
    warmup_model(model, x_te, dev, n=min(bs, 128))

    # Reference Vanilla-Score (also get full Vanilla for K verification where needed)
    ref = run_vanilla(model, x_te, y_te, muts, nc, batch_size=bs, device=device_str, return_kill_matrix=True)

    # --- PART 1: All 11 Required Baselines ---
    baselines_11 = {
        "Vanilla-Score": lambda: run_vanilla(model, x_te, y_te, muts, nc, batch_size=bs, device=device_str, return_kill_matrix=False),
        "Mure": lambda: run_mure(model, x_te, y_te, muts, nc, batch_size=bs, device=device_str, single_pass_cache=False, return_kill_matrix=True),
        "Mure-Opt": lambda: run_mure(model, x_te, y_te, muts, nc, batch_size=bs, device=device_str, single_pass_cache=True, return_kill_matrix=True),
        "Vanilla+Random-ES": lambda: run_vanilla_es(model, x_te, y_te, muts, nc, ordering="random", batch_size=bs, device=device_str, seed=seed),
        "Vanilla+Margin-ES": lambda: run_vanilla_es(model, x_te, y_te, muts, nc, ordering="margin", batch_size=bs, device=device_str, seed=seed),
        "Mure+Margin-ES": lambda: run_mure_es(model, x_te, y_te, muts, nc, ordering="margin", single_pass_cache=False, batch_size=bs, device=device_str, seed=seed),
        "Mure-Opt+Margin-ES": lambda: run_mure_es(model, x_te, y_te, muts, nc, ordering="margin", single_pass_cache=True, batch_size=bs, device=device_str, seed=seed),
        "Mure-Opt+Margin-ES-Optimized": lambda: run_instrumented_engine(model, x_te, y_te, muts, nc, batch_size=bs, device=device_str, seed=seed, method_name="Mure-Opt+Margin-ES-Optimized"),
        "SIEVE-Lite": lambda: run_sieve_score(model, x_te, y_te, muts, nc, batch_size=bs, device=device_str, use_certified_prune=False, use_prog_cert=False, use_sparse_delta=False, use_zero_delta_prune=False, collect_stats=True, method_name="SIEVE-Lite"),
        "SIEVE-NoCert": lambda: run_sieve_score(model, x_te, y_te, muts, nc, batch_size=bs, device=device_str, use_certified_prune=False, use_prog_cert=False, use_sparse_delta=True, use_zero_delta_prune=True, collect_stats=True, method_name="SIEVE-NoCert"),
        "SIEVE-Score": lambda: run_sieve_score(model, x_te, y_te, muts, nc, batch_size=bs, device=device_str, use_certified_prune=True, use_prog_cert=True, use_sparse_delta=True, use_zero_delta_prune=True, collect_stats=True, method_name="SIEVE-Score"),
    }
    b_names = list(baselines_11.keys())
    b_times = {k: [] for k in b_names}
    b_pre = {k: [] for k in b_names}
    b_meta = {}

    for rep in range(reps):
        order = b_names.copy()
        random.Random(500 + rep * 19 + seed).shuffle(order)
        for mn in order:
            if device_str.startswith("cuda"):
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            r = baselines_11[mn]()
            b_times[mn].append(float(r.time_s))
            b_pre[mn].append(float(r.preprocess_s))
            if mn not in b_meta:
                req_k = mn in ("Mure", "Mure-Opt")
                ex = verify_exactness(ref, r, y_np, nc, require_kill_matrix=req_k)
                assert ex["exact_ok"], f"EXACTNESS FAIL on {key} {mn}: {ex}"
                b_meta[mn] = {"exact_ok": ex["exact_ok"], "D_diff": ex["class_matrix_diff"], "K_diff": ex["kill_matrix_diff"], "ms_dm": float(r.ms_dm), "extra": r.extra}

    van_med = summarize(b_times["Vanilla-Score"])["median_s"]
    b_summary = {}
    print(f"  [Part 1: 11 Baselines] (Vanilla-Score med={van_med:.4f}s)")
    print(f"  {'Method':<30s} | {'Med(s)':>7s} | {'CV%':>5s} | {'Spd':>6s} | {'Pre(s)':>6s} | {'D_diff':>6s}")
    for mn in b_names:
        st = summarize(b_times[mn])
        sp = van_med / max(1e-9, st["median_s"])
        b_summary[mn] = {**st, "preproc_med_s": round(float(np.median(b_pre[mn])), 5), "speedup_vs_vanilla_score": round(sp, 4), **b_meta[mn]}
        print(f"  {mn:<30s} | {st['median_s']:7.4f} | {st['cv_pct']:5.1f} | {sp:5.2f}x | {b_summary[mn]['preproc_med_s']:6.3f} | {b_meta[mn]['D_diff']:6d}")

    ratio_sieve_vs_opt = b_summary["Mure-Opt+Margin-ES-Optimized"]["median_s"] / max(1e-9, b_summary["SIEVE-Lite"]["median_s"])
    print(f"  >>> CRITICAL RATIO (Mure-Opt+Margin-ES-Optimized / SIEVE-Lite): {ratio_sieve_vs_opt:.4f}x (1.00x = identical!)")

    # --- PART 2: 8-Factor Stepwise Control Study (3 randomized reps each with full instrumentation!) ---
    factors = [
        ("F0_Vanilla_NoDead_NoES",          dict(use_dead_prune=False, use_class_es=False, ordering="original", use_prefix_memo=False, use_single_pass_cache=False, use_single_patch=True,  fast_waves=(),            tail_strategy="adaptive_ram")),
        ("F1_+DeadPrune",                   dict(use_dead_prune=True,  use_class_es=False, ordering="original", use_prefix_memo=False, use_single_pass_cache=False, use_single_patch=True,  fast_waves=(),            tail_strategy="adaptive_ram")),
        ("F2_+ClassES_RandomOrder",         dict(use_dead_prune=True,  use_class_es=True,  ordering="random",   use_prefix_memo=False, use_single_pass_cache=False, use_single_patch=True,  fast_waves=(2, 6, 20),    tail_strategy="adaptive_ram")),
        ("F3_+MarginOrder",                 dict(use_dead_prune=True,  use_class_es=True,  ordering="margin",   use_prefix_memo=False, use_single_pass_cache=False, use_single_patch=True,  fast_waves=(2, 6, 20),    tail_strategy="adaptive_ram")),
        ("F4_+PrefixMemo_PerGroup",         dict(use_dead_prune=True,  use_class_es=True,  ordering="margin",   use_prefix_memo=True,  use_single_pass_cache=False, use_single_patch=False, fast_waves=(2, 6, 20),    tail_strategy="class_outer_stream")),
        ("F5_+SinglePassCache_MultiPatch",  dict(use_dead_prune=True,  use_class_es=True,  ordering="margin",   use_prefix_memo=True,  use_single_pass_cache=True,  use_single_patch=False, fast_waves=(2, 6, 20),    tail_strategy="adaptive_ram")),
        ("F6_+SinglePatch_FullOpt",         dict(use_dead_prune=True,  use_class_es=True,  ordering="margin",   use_prefix_memo=True,  use_single_pass_cache=True,  use_single_patch=True,  fast_waves=(2, 6, 20),    tail_strategy="adaptive_ram")),
        ("F7a_NoFastWave_BatchFirst",       dict(use_dead_prune=True,  use_class_es=True,  ordering="margin",   use_prefix_memo=True,  use_single_pass_cache=True,  use_single_patch=True,  fast_waves=(),            tail_strategy="adaptive_ram")),
        ("F7b_FineWave_1_3_12_32",          dict(use_dead_prune=True,  use_class_es=True,  ordering="margin",   use_prefix_memo=True,  use_single_pass_cache=True,  use_single_patch=True,  fast_waves=(1, 3, 12, 32),tail_strategy="adaptive_ram")),
        ("F8a_Tail_ClassOuterStream",       dict(use_dead_prune=True,  use_class_es=True,  ordering="margin",   use_prefix_memo=True,  use_single_pass_cache=True,  use_single_patch=True,  fast_waves=(2, 6, 20),    tail_strategy="class_outer_stream")),
        ("F8b_Tail_DenseNoClassBreak",      dict(use_dead_prune=True,  use_class_es=True,  ordering="margin",   use_prefix_memo=True,  use_single_pass_cache=True,  use_single_patch=True,  fast_waves=(2, 6, 20),    tail_strategy="dense_tail")),
        ("Int_PrefixOnly_NoES",             dict(use_dead_prune=True,  use_class_es=False, ordering="original", use_prefix_memo=True,  use_single_pass_cache=True,  use_single_patch=True,  fast_waves=(),            tail_strategy="adaptive_ram")),
    ]
    f_reps = max(3, reps - 2)
    f_runs = {fn: [] for fn, _ in factors}
    f_extras = {}

    for rep in range(f_reps):
        order = list(factors)
        random.Random(900 + rep * 29 + seed).shuffle(order)
        for fn, kw in order:
            r = run_instrumented_engine(model, x_te, y_te, muts, nc, batch_size=bs, device=device_str, seed=seed, method_name=fn, **kw)
            f_runs[fn].append(r.extra)
            if fn not in f_extras:
                ex = verify_exactness(ref, r, y_np, nc, require_kill_matrix=False)
                assert ex["exact_ok"], f"FACTOR FAIL {key} {fn}: {ex}"
                f_extras[fn] = {"exact_ok": True, "D_diff": 0}

    f0_med = float(np.median([d["total_s"] for d in f_runs["F0_Vanilla_NoDead_NoES"]]))
    f_summary = {}
    print(f"\n  [Part 2: 8-Factor Stepwise Control Breakdown] (F0 med={f0_med:.4f}s)")
    print(f"  {'Factor':<30s} | {'Tot(s)':>6s} | {'Spd':>5s} | {'Pref':>5s} | {'Suff':>5s} | {'Pat':>4s} | {'Trns':>5s} | {'EvalIn':>8s} | {'Fwds':>5s} | {'#Pat':>4s}")
    for fn, _ in factors:
        recs = f_runs[fn]
        med_tot = float(np.median([d["total_s"] for d in recs]))
        med_idx = int(np.argsort([d["total_s"] for d in recs])[len(recs) // 2])
        rep_d = recs[med_idx]
        f_summary[fn] = {
            **summarize([d["total_s"] for d in recs]),
            "speedup_vs_f0": round(f0_med / max(1e-9, med_tot), 4),
            "median_breakdown": rep_d,
            **f_extras[fn],
        }
        print(f"  {fn:<30s} | {med_tot:6.3f} | {f_summary[fn]['speedup_vs_f0']:4.2f}x | "
              f"{rep_d['prefix_s']:5.3f} | {rep_d['suffix_s']:5.3f} | {rep_d['patch_s']:4.3f} | {rep_d['h2d_d2h_s']:5.3f} | "
              f"{rep_d['eval_inputs']:8d} | {rep_d['fwd_calls']:5d} | {rep_d['patch_count']:4d}")

    payload = {
        "model": m_name, "ratio": ratio, "ratio_tag": r_tag, "seed": seed, "device": device_str,
        "num_mutants": len(muts), "batch_size": bs, "reps_baselines": reps, "reps_factors": f_reps,
        "ratio_opt_vs_sieve_lite": round(ratio_sieve_vs_opt, 4),
        "baselines_11": b_summary,
        "factor_control_8": f_summary,
        "provenance": {"git": get_git_provenance(ROOT), "env": get_env_provenance(dev), "dataset_sha256": sha256_tensors(x_te, y_te)},
    }
    atomic_save_json(OUT_DIR / f"p1_{key}.json", payload)
    print(f"  [SAVED] {OUT_DIR / f'p1_{key}.json'}")
    return payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["cpu", "gpu"], required=True)
    ap.add_argument("--reps", type=int, default=5)
    args = ap.parse_args()

    if args.suite == "cpu":
        torch.set_num_threads(2)
        cfgs = [
            ("fcnn-fmnist", 0.0, 42), ("fcnn-fmnist", 0.01, 42), ("fcnn-fmnist", 0.03, 42),
            ("lenet5-mnist", 0.0, 42), ("lenet5-mnist", 0.01, 42),
            ("lenet5-emnist", 0.0, 42), ("lenet5-emnist", 0.01, 42),
            ("rnn-imdb", 0.0, 42), ("rnn-imdb", 0.01, 42),
        ]
        dev = "cpu"
    else:
        cfgs = [
            ("resnet10-cifar10", 0.0, 42), ("resnet10-cifar10", 0.01, 42),
            ("mobilenetv2-cifar10", 0.0, 42), ("mobilenetv2-cifar10", 0.01, 42),
            ("vit-cifar10", 0.0, 42), ("vit-cifar10", 0.01, 42),
        ]
        dev = "cuda"

    for m, r, s in cfgs:
        run_benchmark_point(m, r, s, dev, reps=args.reps)


if __name__ == "__main__":
    main()
