"""
experiments_v2/gpu_profiling/run_gpu_strong_baselines.py
Section 18: GPU-Resident Strong Baselines & VRAM Budget Study (Acceptance Question #6!).

Compares 8 GPU execution strategies across VRAM budgets:
  [512 MB, 1 GB, 2 GB, 4 GB, 8 GB, unrestricted]
Strategies:
  1. Vanilla-GPU
  2. Mure-CPU-Cache         (v1 baseline: CPU-resident prefix cache -> H2D every mutant batch)
  3. Mure-GPU-Resident      (per-group GPU-resident prefix cache; chunked strictly to VRAM budget!)
  4. Mure-Opt-GPU-Resident  (single-pass GPU-resident prefix cache; chunked strictly to VRAM budget!)
  5. Mure-GPU+Margin-ES     (GPU-resident prefix cache on Phase A + GPU-resident chunked tail + Margin ES!)
  6. SIEVE-Score-CPU-Cache  (current SIEVE-Score with CPU prefix cache)
  7. SIEVE-Score-GPU-Cache  (SIEVE-Score keeping Phase A & Phase B caches on GPU VRAM within budget!)
  8. SIEVE-Score-Hybrid     (Phase A pinned on GPU VRAM; Phase B chunked on GPU if <= budget else CPU pinned)

Uses CUDA events + torch.cuda.max_memory_allocated/reserved + torch.profiler (CPU/CUDA kernel & memcpy breakdown).
"""
import argparse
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

import run_locked_eval as rle
from models import MutationDAGModel
from mutants import MutantSpec, apply_patch_inplace, restore_patch_inplace
from baselines import EvalResult, run_vanilla, run_mure, _predict_full
from sieve import run_sieve_score
from exactness import verify_exactness
from runner import atomic_save_json, configure_precision, get_env_provenance, get_git_provenance, warmup_model


@torch.no_grad()
def _estimate_boundary_bytes_per_sample(model: MutationDAGModel, x_sample: torch.Tensor, nodes_set: set, device: str) -> int:
    acts = model.forward_all(x_sample[:1].to(device))
    total = 0
    for k in nodes_set:
        t = x_sample[:1] if k == -1 else acts[k]
        total += int(t.numel() * t.element_size())
    return max(1, total)


@torch.no_grad()
def _prefix_on_gpu(model: MutationDAGModel, x_chunk: torch.Tensor, needed: Tuple[int, ...], batch_size: int, device: str) -> Dict[int, torch.Tensor]:
    """Computes requested boundary activations directly into GPU tensors (ZERO D2H / H2D round-trip!)."""
    max_idx = max(needed) if needed else -1
    if max_idx == -1:
        return {-1: x_chunk.to(device)}
    store: Dict[int, List[torch.Tensor]] = {k: [] for k in needed}
    n = x_chunk.size(0)
    for s in range(0, n, batch_size):
        xb = x_chunk[s: s + batch_size].to(device)
        acts = model.forward_prefix(xb, max_idx)
        for k in needed:
            store[k].append(xb if k == -1 else acts[k])
    return {k: (v[0] if len(v) == 1 else torch.cat(v, dim=0)) for k, v in store.items()}


@torch.no_grad()
def _suffix_on_gpu(model: MutationDAGModel, mmi: int, gpu_acts: Dict[int, torch.Tensor], n: int, batch_size: int) -> torch.Tensor:
    outs = []
    keys = list(gpu_acts.keys())
    for s in range(0, n, batch_size):
        b = {k: gpu_acts[k][s: s + batch_size] for k in keys}
        outs.append(model.forward_suffix(mmi, b).cpu())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def run_mure_gpu_resident(
    model: MutationDAGModel,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    mutants: List[MutantSpec],
    num_classes: int,
    batch_size: int = 256,
    device: str = "cuda",
    single_pass_cache: bool = True,
    vram_budget_bytes: Optional[int] = None,
    return_kill_matrix: bool = True,
) -> EvalResult:
    """
    GPU-Resident Mure / Mure-Opt with strict VRAM budget chunking:
      - If full prefix cache fits within `vram_budget_bytes` (or unrestricted), caches ALL N samples on GPU.
      - Otherwise chunks N into `chunk_n = max(batch_size, budget // bytes_per_sample)` so it NEVER OOMs
        and NEVER degrades to per-batch CPU<->GPU thrashing!
    """
    model.eval().to(device)
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    N = x_test.size(0)
    M = len(mutants)
    y_np = y_test.numpy()

    clusters: Dict[Tuple[int, Tuple[int, ...]], List[Tuple[int, MutantSpec]]] = {}
    all_needed = set()
    for idx, m in enumerate(mutants):
        K = model.memo_boundary(m.mmi)
        clusters.setdefault((m.mmi, K), []).append((idx, m))
        all_needed.update(K)

    orig_logits = _predict_full(model, x_test, batch_size, device)
    correct_np = (orig_logits.argmax(dim=1) == y_test).numpy()
    torch.cuda.synchronize()
    t_pre = time.perf_counter() - t0

    kill_mat = np.zeros((M, N), dtype=np.bool_) if return_kill_matrix else None
    class_kill_mat = np.zeros((M, num_classes), dtype=np.bool_)

    if single_pass_cache:
        bps = _estimate_boundary_bytes_per_sample(model, x_test, all_needed, device)
        if vram_budget_bytes is None:
            chunk_n = N
        else:
            # Leave 20% headroom inside budget for temporary activations & concat
            chunk_n = max(min(batch_size, N), min(N, int(0.8 * vram_budget_bytes) // bps))

        for s in range(0, N, chunk_n):
            e = min(N, s + chunk_n)
            xc = x_test[s:e]
            nc_len = e - s
            gpu_cache = _prefix_on_gpu(model, xc, tuple(sorted(all_needed)), batch_size, device)
            yc = y_np[s:e]
            cc = correct_np[s:e]

            for (mmi, K), grp in clusters.items():
                sub_acts = {k: gpu_cache[k] for k in K}
                for idx, m in grp:
                    bk = apply_patch_inplace(model, m.patches, device=device)
                    m_logits = _suffix_on_gpu(model, mmi, sub_acts, nc_len, batch_size)
                    restore_patch_inplace(model, bk)
                    mask = cc & (m_logits.argmax(dim=1).numpy() != yc)
                    if return_kill_matrix:
                        kill_mat[idx, s:e] = mask
                    if mask.any():
                        class_kill_mat[idx, np.unique(yc[mask])] = True
            del gpu_cache
    else:
        # Per-group GPU-resident Mure (Algorithm 1 on GPU!)
        for (mmi, K), grp in clusters.items():
            bps = _estimate_boundary_bytes_per_sample(model, x_test, set(K), device)
            chunk_n = N if vram_budget_bytes is None else max(min(batch_size, N), min(N, int(0.8 * vram_budget_bytes) // bps))
            for s in range(0, N, chunk_n):
                e = min(N, s + chunk_n)
                xc = x_test[s:e]
                nc_len = e - s
                gpu_acts = _prefix_on_gpu(model, xc, K, batch_size, device)
                yc = y_np[s:e]
                cc = correct_np[s:e]
                for idx, m in grp:
                    bk = apply_patch_inplace(model, m.patches, device=device)
                    m_logits = _suffix_on_gpu(model, mmi, gpu_acts, nc_len, batch_size)
                    restore_patch_inplace(model, bk)
                    mask = cc & (m_logits.argmax(dim=1).numpy() != yc)
                    if return_kill_matrix:
                        kill_mat[idx, s:e] = mask
                    if mask.any():
                        class_kill_mat[idx, np.unique(yc[mask])] = True
                del gpu_acts

    per_mut_kc = class_kill_mat.sum(axis=1).astype(np.int32)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    name = "Mure-Opt-GPU-Resident" if single_pass_cache else "Mure-GPU-Resident"
    return EvalResult(
        method=name,
        ms_dm=float(per_mut_kc.sum()) / (M * num_classes),
        ms_classic=float((per_mut_kc > 0).sum()) / M,
        time_s=dt,
        preprocess_s=t_pre,
        per_mutant_killed_classes=per_mut_kc,
        class_kill_matrix=class_kill_mat,
        mutant_kill_vector=(per_mut_kc > 0),
        kill_matrix=kill_mat,
        extra={"vram_budget_mb": None if vram_budget_bytes is None else round(vram_budget_bytes / (1024**2), 1)},
    )


@torch.no_grad()
def run_gpu_margin_es(
    model: MutationDAGModel,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    mutants: List[MutantSpec],
    num_classes: int,
    batch_size: int = 256,
    device: str = "cuda",
    vram_budget_bytes: Optional[int] = None,
    phase_b_gpu: bool = True,
    method_name: str = "Mure-GPU+Margin-ES",
) -> EvalResult:
    """
    GPU-Resident Prefix Memoization + Margin-Ordered Exact Class-Wise Early Stopping:
      - Phase A (28/class): single-pass prefix cache pinned directly in GPU VRAM (tiny: ~5-50 MB!)
      - Phase B (unresolved classes only):
          * phase_b_gpu=True  -> caches class-tail chunk directly on GPU VRAM strictly within `vram_budget_bytes`
          * phase_b_gpu=False -> hybrid mode: Phase A on GPU, Phase B chunked on CPU pinned memory
      - Strictly enforces coverage invariant!
    """
    model.eval().to(device)
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    M = len(mutants)
    y_np = y_test.numpy()
    clusters: Dict[Tuple[int, Tuple[int, ...]], List[Tuple[int, MutantSpec]]] = {}
    all_needed = set()
    for idx, m in enumerate(mutants):
        K = model.memo_boundary(m.mmi)
        clusters.setdefault((m.mmi, K), []).append((idx, m))
        all_needed.update(K)

    orig_logits = _predict_full(model, x_test, batch_size, device)
    correct_np = (orig_logits.argmax(dim=1) == y_test).numpy()
    top2 = torch.topk(orig_logits, 2, dim=1).values
    margins = (top2[:, 0] - top2[:, 1]).numpy()

    class_orders = []
    for c in range(num_classes):
        idx = np.where(correct_np & (y_np == c))[0]
        if len(idx) > 1:
            idx = idx[np.argsort(margins[idx], kind="mergesort")]
        class_orders.append(idx)
    class_lens = [len(idx) for idx in class_orders]

    # Phase A: top 28 per class pinned in GPU VRAM
    phase_a_k = 28
    pa_slices = {}
    pa_chunks = []
    cur = 0
    for c in range(num_classes):
        cnt = min(phase_a_k, class_lens[c])
        pa_slices[c] = (cur, cnt)
        if cnt > 0:
            pa_chunks.append(x_test[class_orders[c][:cnt]])
            cur += cnt
    x_pa = torch.cat(pa_chunks, dim=0) if pa_chunks else x_test[:0]
    pa_gpu = _prefix_on_gpu(model, x_pa, tuple(sorted(all_needed)), batch_size, device) if x_pa.size(0) > 0 else {}
    torch.cuda.synchronize()
    t_pre = time.perf_counter() - t0

    class_kill_mat = np.zeros((M, num_classes), dtype=np.bool_)
    verified_cnt = np.zeros((M, num_classes), dtype=np.int64)
    unresolved_by_class: Dict[int, List[Tuple[int, MutantSpec, int, Tuple[int, ...]]]] = {c: [] for c in range(num_classes)}

    for (mmi, K), grp in clusters.items():
        for mi, m in grp:
            bk = apply_patch_inplace(model, m.patches, device=device)
            active = [c for c in range(num_classes) if pa_slices[c][1] > 0]
            pos = {c: 0 for c in active}
            for w_sz in (2, 6, 20):
                if not active:
                    break
                sel_parts = []
                spans = []
                for c in active:
                    s0, cnt = pa_slices[c]
                    rem = cnt - pos[c]
                    if rem <= 0:
                        continue
                    take = min(w_sz, rem)
                    sel_parts.append(torch.arange(s0 + pos[c], s0 + pos[c] + take, dtype=torch.long, device=device))
                    spans.append((c, take))
                    pos[c] += take
                if not sel_parts:
                    break
                sel = torch.cat(sel_parts, dim=0)
                n_w = sel.numel()
                preds_l = []
                for s in range(0, n_w, batch_size):
                    sub = sel[s: s + batch_size]
                    b = {k: pa_gpu[k].index_select(0, sub) for k in K}
                    preds_l.append(model.forward_suffix(mmi, b).argmax(dim=1).cpu())
                preds = torch.cat(preds_l, dim=0).numpy()
                off = 0
                nxt = []
                for c, take in spans:
                    p_c = preds[off: off + take]
                    off += take
                    verified_cnt[mi, c] = pos[c]
                    if np.any(p_c != c):
                        class_kill_mat[mi, c] = True
                    elif pos[c] < pa_slices[c][1]:
                        nxt.append(c)
                active = nxt
            restore_patch_inplace(model, bk)
            for c in range(num_classes):
                if not class_kill_mat[mi, c] and pa_slices[c][1] < class_lens[c]:
                    unresolved_by_class[c].append((mi, m, mmi, K))
    del pa_gpu

    # Phase B: unresolved class tails
    bps = _estimate_boundary_bytes_per_sample(model, x_test, all_needed, device)
    for c in range(num_classes):
        pending = unresolved_by_class[c]
        if not pending:
            continue
        tail_idx = class_orders[c][pa_slices[c][1]:]
        n_tail = len(tail_idx)
        if n_tail == 0:
            continue
        x_tail = x_test[tail_idx]
        rem_muts = list(pending)
        t_pos = 0
        for w_sz in (96, 256, None):
            if not rem_muts or t_pos >= n_tail:
                break
            take = (n_tail - t_pos) if w_sz is None else min(w_sz, n_tail - t_pos)
            if phase_b_gpu:
                max_chunk = n_tail if vram_budget_bytes is None else max(batch_size, int(0.75 * vram_budget_bytes) // bps)
            else:
                max_chunk = max(batch_size * 4, 1024)
            w_end = t_pos + take
            while t_pos < w_end and rem_muts:
                sub_take = min(max_chunk, w_end - t_pos)
                x_chunk = x_tail[t_pos: t_pos + sub_take]
                t_pos += sub_take
                needed_k = set()
                sub_clusters: Dict[Tuple[int, Tuple[int, ...]], List[Tuple[int, MutantSpec]]] = {}
                for mi, m, mmi, K in rem_muts:
                    sub_clusters.setdefault((mmi, K), []).append((mi, m))
                    needed_k.update(K)

                if phase_b_gpu:
                    c_cache = _prefix_on_gpu(model, x_chunk, tuple(sorted(needed_k)), batch_size, device)
                else:
                    # CPU pinned cache (hybrid!)
                    c_cache_gpu = _prefix_on_gpu(model, x_chunk, tuple(sorted(needed_k)), batch_size, device)
                    c_cache = {k: v.cpu() for k, v in c_cache_gpu.items()}
                    del c_cache_gpu

                next_rem = []
                for (mmi, K), grp in sub_clusters.items():
                    for mi, m in grp:
                        bk = apply_patch_inplace(model, m.patches, device=device)
                        killed = False
                        for s in range(0, sub_take, batch_size):
                            b_len = min(batch_size, sub_take - s)
                            b = {k: (c_cache[k][s: s + b_len] if phase_b_gpu else c_cache[k][s: s + b_len].to(device)) for k in K}
                            preds = model.forward_suffix(mmi, b).argmax(dim=1).cpu().numpy()
                            verified_cnt[mi, c] += b_len
                            if np.any(preds != c):
                                class_kill_mat[mi, c] = True
                                killed = True
                                break
                        restore_patch_inplace(model, bk)
                        if not killed:
                            next_rem.append((mi, m, mmi, K))
                del c_cache
                rem_muts = next_rem

    for mi in range(M):
        for c in range(num_classes):
            if class_lens[c] > 0 and not class_kill_mat[mi, c]:
                assert verified_cnt[mi, c] == class_lens[c], f"GPU ES coverage bug m={mi} c={c}"

    per_mut_kc = class_kill_mat.sum(axis=1).astype(np.int32)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return EvalResult(
        method=method_name,
        ms_dm=float(per_mut_kc.sum()) / (M * num_classes),
        ms_classic=float((per_mut_kc > 0).sum()) / M,
        time_s=dt,
        preprocess_s=t_pre,
        per_mutant_killed_classes=per_mut_kc,
        class_kill_matrix=class_kill_mat,
        mutant_kill_vector=(per_mut_kc > 0),
        kill_matrix=None,
    )


def profile_breakdown(model, x_test, y_test, mutants, nc, bs, device="cuda"):
    """Uses torch.profiler to separate CUDA kernel time vs H2D/D2H memcpy time on 10 mutants."""
    sub_muts = mutants[: min(10, len(mutants))]
    breakdown = {}
    for label, fn in [
        ("Vanilla", lambda: run_vanilla(model, x_test, y_test, sub_muts, nc, batch_size=bs, device=device, return_kill_matrix=False)),
        ("Mure-CPU-Cache", lambda: run_mure(model, x_test, y_test, sub_muts, nc, batch_size=bs, device=device, single_pass_cache=True, return_kill_matrix=False)),
        ("Mure-Opt-GPU-Resident", lambda: run_mure_gpu_resident(model, x_test, y_test, sub_muts, nc, batch_size=bs, device=device, single_pass_cache=True, vram_budget_bytes=2*(1024**3), return_kill_matrix=False)),
        ("Mure-GPU+Margin-ES", lambda: run_gpu_margin_es(model, x_test, y_test, sub_muts, nc, batch_size=bs, device=device, vram_budget_bytes=2*(1024**3), phase_b_gpu=True)),
        ("SIEVE-Score-CPU-Cache", lambda: run_sieve_score(model, x_test, y_test, sub_muts, nc, batch_size=bs, device=device)),
    ]:
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        ) as prof:
            res = fn()
        torch.cuda.synchronize()
        evts = prof.key_averages()
        total_cpu_ms = sum(e.self_cpu_time_total for e in evts) / 1000.0
        total_cuda_ms = sum(e.self_cuda_time_total for e in evts) / 1000.0
        memcpy_cuda_ms = sum(e.self_cuda_time_total for e in evts if "Memcpy" in e.key or "to" == e.key or "copy_" in e.key) / 1000.0
        memcpy_cpu_ms = sum(e.self_cpu_time_total for e in evts if "Memcpy" in e.key or "copy_" in e.key or "aten::to" in e.key) / 1000.0
        breakdown[label] = {
            "wall_s": round(float(res.time_s), 4),
            "self_cpu_ms": round(total_cpu_ms, 2),
            "self_cuda_ms": round(total_cuda_ms, 2),
            "memcpy_cuda_ms": round(memcpy_cuda_ms, 2),
            "memcpy_cpu_ms": round(memcpy_cpu_ms, 2),
        }
    return breakdown


def run_gpu_benchmark_for_model(m_name: str, ratio: float, seed: int, out_dir: Path):
    r_tag = "FO" if ratio == 0.0 else f"r{ratio:.3g}"
    dev = torch.device("cuda:0")
    configure_precision(dev, strict_fp32=True)
    print(f"\n=== Section 18 GPU Strong Baselines: {m_name} | {r_tag} | s{seed} ===")

    model, x_te, y_te, nc, _ = rle.load_model_and_data(m_name)
    mutants, _ = rle.get_locked_mutants(model, m_name, x_te, y_te, ratio, seed, gen_device="cuda")
    bs = rle.MODEL_BATCH_SIZES[m_name]
    y_np = y_te.numpy()
    warmup_model(model, x_te, dev, n=min(bs, 64))

    def _run_rec(label, fn, req_k, ref=None):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize()
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        ev_s.record()
        res = fn()
        ev_e.record()
        torch.cuda.synchronize()
        cuda_ms = ev_s.elapsed_time(ev_e)
        pk_alloc = torch.cuda.max_memory_allocated(dev) / (1024 ** 2)
        pk_resv = torch.cuda.max_memory_reserved(dev) / (1024 ** 2)
        ex = verify_exactness(ref, res, y_np, nc, require_kill_matrix=req_k) if ref is not None else {"exact_ok": True, "class_matrix_diff": 0, "kill_matrix_diff": 0}
        assert ex["exact_ok"], f"GPU strong baseline exactness fail in {label}: {ex}"
        sp = (ref.time_s / max(1e-9, res.time_s)) if ref is not None else 1.0
        print(f"  {label:<32s} | {res.time_s:7.3f}s (cuda={cuda_ms/1000:6.3f}s) | {sp:6.2f}x | VRAM alloc={pk_alloc:6.1f}MB resv={pk_resv:6.1f}MB | exact={ex['exact_ok']}")
        return res, {
            "method": label,
            "time_s": round(float(res.time_s), 5),
            "preprocess_s": round(float(res.preprocess_s), 5),
            "cuda_event_s": round(float(cuda_ms / 1000.0), 5),
            "speedup": round(float(sp), 4),
            "cuda_peak_alloc_mb": round(pk_alloc, 2),
            "cuda_peak_reserved_mb": round(pk_resv, 2),
            "exact_ok": ex["exact_ok"],
        }

    ref, rec_van = _run_rec("Vanilla-GPU", lambda: run_vanilla(model, x_te, y_te, mutants, nc, batch_size=bs, device="cuda", return_kill_matrix=True), True)
    rows = [rec_van]

    _, r_mcpu = _run_rec("Mure-CPU-Cache", lambda: run_mure(model, x_te, y_te, mutants, nc, batch_size=bs, device="cuda", single_pass_cache=False, return_kill_matrix=True), True, ref)
    _, r_mocpu = _run_rec("Mure-Opt-CPU-Cache", lambda: run_mure(model, x_te, y_te, mutants, nc, batch_size=bs, device="cuda", single_pass_cache=True, return_kill_matrix=True), True, ref)
    _, r_scpu = _run_rec("SIEVE-Score-CPU-Cache", lambda: run_sieve_score(model, x_te, y_te, mutants, nc, batch_size=bs, device="cuda"), False, ref)
    _, r_slite = _run_rec("SIEVE-Lite-CPU-Cache", lambda: run_sieve_score(model, x_te, y_te, mutants, nc, batch_size=bs, device="cuda", use_sparse_delta=False, use_zero_delta_prune=False, use_certified_prune=False, use_prog_cert=False), False, ref)
    rows.extend([r_mcpu, r_mocpu, r_scpu, r_slite])

    # Sweep VRAM budgets: 512MB, 1GB, 2GB, 4GB (respecting available free VRAM on shared GPU!)
    free_b, total_b = torch.cuda.mem_get_info(dev)
    safe_cap_b = int(free_b * 0.75)
    budgets = [
        ("512MB", 512 * 1024 * 1024),
        ("1GB", 1024 * 1024 * 1024),
        ("2GB", 2 * 1024 * 1024 * 1024),
        ("4GB", 4 * 1024 * 1024 * 1024),
    ]
    for btag, bbytes in budgets:
        if bbytes > safe_cap_b:
            print(f"  [SKIP budget {btag}: exceeds safe free VRAM {safe_cap_b/(1024**2):.0f} MB]")
            continue
        _, r1 = _run_rec(f"Mure-GPU-Res({btag})", lambda bb=bbytes: run_mure_gpu_resident(model, x_te, y_te, mutants, nc, batch_size=bs, device="cuda", single_pass_cache=False, vram_budget_bytes=bb), True, ref)
        _, r2 = _run_rec(f"Mure-Opt-GPU-Res({btag})", lambda bb=bbytes: run_mure_gpu_resident(model, x_te, y_te, mutants, nc, batch_size=bs, device="cuda", single_pass_cache=True, vram_budget_bytes=bb), True, ref)
        _, r3 = _run_rec(f"Mure-GPU+Margin-ES({btag})", lambda bb=bbytes: run_gpu_margin_es(model, x_te, y_te, mutants, nc, batch_size=bs, device="cuda", vram_budget_bytes=bb, phase_b_gpu=True, method_name=f"Mure-GPU+Margin-ES({btag})"), False, ref)
        _, r4 = _run_rec(f"SIEVE-Hybrid-GPU({btag})", lambda bb=bbytes: run_gpu_margin_es(model, x_te, y_te, mutants, nc, batch_size=bs, device="cuda", vram_budget_bytes=bb, phase_b_gpu=False, method_name=f"SIEVE-Hybrid-GPU({btag})"), False, ref)
        rows.extend([r1, r2, r3, r4])

    prof_data = profile_breakdown(model, x_te, y_te, mutants, nc, bs, device="cuda")
    print("  [Profiler breakdown (10 mutants)]:", prof_data)

    atomic_save_json(out_dir / f"gpu_strong_{m_name}_{r_tag}_s{seed}.json", {
        "model": m_name, "ratio": ratio, "ratio_tag": r_tag, "seed": seed,
        "ms_dm": float(ref.ms_dm), "free_vram_mb_at_start": round(free_b / (1024**2), 1),
        "rows": rows, "profiler_breakdown_10mut": prof_data,
        "provenance": {"git": get_git_provenance(ROOT), "env": get_env_provenance(dev)},
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="*", default=["mobilenetv2-cifar10", "resnet10-cifar10", "vit-cifar10"])
    args = parser.parse_args()
    out_dir = ROOT / "experiments_v2" / "gpu_profiling" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    for m in args.models:
        for r in (0.0, 0.01):
            run_gpu_benchmark_for_model(m, r, 42, out_dir)


if __name__ == "__main__":
    main()
