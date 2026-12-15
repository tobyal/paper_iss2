"""
experiments_v3/p3_survival_methods/p3_3_tail_cache_org.py
P3.3: Phase B Tail & Cache Organization + Selective Prefix Memoization vs Direct Recompute

Directly benchmarks 6 Phase B / Cache organizations end-to-end (exact D_diff == 0!)
across both CPU & GPU and both standard & hard-to-kill regimes:
  1. Vanilla+Margin-ES (Direct Recompute — ZERO prefix cache, ZERO H2D/D2H!)
  2. CPU-Cache-MutantOuter (In-RAM single-pass CPU prefix cache)
  3. CPU-Cache-ClassOuter (Streaming class-outer CPU prefix cache, 96 mid-wave + rest)
  4. GPU-Resident-Prefix (VRAM-budgeted GPU prefix cache — ZERO D2H/H2D round-trip!)
  5. Hybrid-GPU-PhA-CPU-PhB (Phase A on GPU VRAM, Phase B on CPU RAM)
  6. Selective-Prefix-Memo (Cost-model gated per mutant/mmi: ONLY caches & reuses prefix
     when prefix computation savings > cache transfer/build cost — otherwise direct recompute!
     On GPU: keeps selected compact cuts GPU-resident within VRAM budget!)
"""
import argparse
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

ROOT = Path("/mnt/sda/ubuntu/lkx/papers/paper_dmt")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "common"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "correctness"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "baselines"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "gpu_profiling"))

import run_locked_eval as rle
from models import MutationDAGModel
from mutants import MutantSpec, generate_mutants, apply_patch_inplace, restore_patch_inplace
from baselines import EvalResult, _sync, _predict_full, run_vanilla
from sieve import run_sieve_score
from lossless_baselines import run_vanilla_es
from run_gpu_strong_baselines import run_gpu_margin_es
from exactness import verify_exactness
from runner import atomic_save_json, configure_precision, get_env_provenance, get_git_provenance, warmup_model

OUT_DIR = ROOT / "experiments_v3" / "p3_survival_methods"
OUT_DIR.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def run_selective_prefix_margin_es(
    model: MutationDAGModel,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    mutants: List[MutantSpec],
    num_classes: int,
    batch_size: int = 256,
    device: str = "cuda",
    vram_budget_bytes: int = 1024 * 1024 * 1024,
    min_prefix_frac: float = 0.25,
) -> EvalResult:
    """
    Selective Prefix Memoization + Margin-ES:
      - Profiles 1 tiny calibration batch to measure per-layer prefix time vs full model time
        (zero oracle/test leakage; pure architecture micro-benchmark in ~5-15ms!).
      - For each mutant cluster (mmi, K):
          * If mmi == 0 OR prefix_time_ratio(mmi) < min_prefix_frac:
              -> Direct Recompute (`model(x)` directly on GPU/CPU, ZERO cache allocated/copied!)
          * Else:
              -> On GPU: GPU-resident prefix cache within `vram_budget_bytes` (ZERO PCIe round-trip!)
              -> On CPU: In-RAM single-pass prefix cache within `vram_budget_bytes` (300 MB).
    """
    model.eval().to(device)
    dev_is_cuda = str(device).startswith("cuda")
    _sync(device)
    t0 = time.perf_counter()

    M = len(mutants)
    N = x_test.size(0)
    y_np = y_test.numpy()

    # 1. Fast micro-calibration of prefix fraction per unique mmi (1 batch of min(64, bs))
    cal_x = x_test[:min(64, batch_size)].to(device)
    _sync(device)
    tc0 = time.perf_counter()
    acts_cal = model.forward_all(cal_x)
    _sync(device)
    t_full_cal = max(1e-7, time.perf_counter() - tc0)

    unique_mmis = sorted(set(m.mmi for m in mutants))
    use_memo_for_mmi: Dict[int, bool] = {}
    for mmi in unique_mmis:
        if mmi == 0:
            use_memo_for_mmi[mmi] = False
            continue
        K = model.memo_boundary(mmi)
        b_sub = {k: (cal_x if k == -1 else acts_cal[k]) for k in K}
        _sync(device)
        ts0 = time.perf_counter()
        _ = model.forward_suffix(mmi, b_sub)
        _sync(device)
        t_suf = time.perf_counter() - ts0
        prefix_saved_frac = 1.0 - (t_suf / t_full_cal)
        use_memo_for_mmi[mmi] = (prefix_saved_frac >= min_prefix_frac)

    memo_nodes_needed = set()
    for m in mutants:
        if use_memo_for_mmi[m.mmi]:
            memo_nodes_needed.update(model.memo_boundary(m.mmi))

    # 2. Original forward + margin sort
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
    _sync(device)
    t_pre = time.perf_counter() - t0

    # 3. Phase A (28/cls): cache ONLY memo_nodes_needed directly on target device (GPU or CPU)!
    pa_k = 28
    pa_waves = (2, 6, 20)
    pa_slices = {}
    pa_chunks = []
    cur = 0
    for c in range(num_classes):
        cnt = min(pa_k, class_lens[c])
        pa_slices[c] = (cur, cnt)
        if cnt > 0:
            pa_chunks.append(x_test[class_orders[c][:cnt]])
            cur += cnt
    x_pa = torch.cat(pa_chunks, dim=0) if pa_chunks else x_test[:0]
    n_pa = x_pa.size(0)

    def _build_dev_cache(x_in: torch.Tensor, req: set):
        if not req:
            return {-1: x_in.to(device) if dev_is_cuda else x_in}
        max_n = max(req)
        if max_n == -1:
            return {-1: x_in.to(device) if dev_is_cuda else x_in}
        store = {k: [] for k in req}
        for s in range(0, x_in.size(0), batch_size):
            xb = x_in[s: s + batch_size].to(device) if dev_is_cuda else x_in[s: s + batch_size]
            acts = model.forward_prefix(xb, max_n)
            for k in req:
                store[k].append(xb if k == -1 else acts[k])
        return {k: (v[0] if len(v) == 1 else torch.cat(v, dim=0)) for k, v in store.items()}

    pa_cache = _build_dev_cache(x_pa, memo_nodes_needed | {-1}) if n_pa > 0 else {}
    class_kill_mat = np.zeros((M, num_classes), dtype=np.bool_)
    unresolved_by_c = {c: [] for c in range(num_classes)}

    for mi, m in enumerate(mutants):
        if n_pa == 0: continue
        mmi = m.mmi
        use_m = use_memo_for_mmi[mmi]
        K = model.memo_boundary(mmi) if use_m else (-1,)
        bk = apply_patch_inplace(model, m.patches, device=device)
        active = [c for c in range(num_classes) if pa_slices[c][1] > 0]
        pos = {c: 0 for c in active}
        for w_sz in pa_waves:
            if not active: break
            sels, spans = [], []
            for c in active:
                s0, cnt = pa_slices[c]
                rem = cnt - pos[c]
                if rem <= 0: continue
                take = min(w_sz, rem)
                sels.append(np.arange(s0 + pos[c], s0 + pos[c] + take, dtype=np.int64))
                spans.append((c, take))
                pos[c] += take
            if not sels: break
            sel = np.concatenate(sels)
            preds_l = []
            for s in range(0, len(sel), batch_size):
                sub_i = sel[s: s + batch_size]
                if use_m:
                    b_acts = {k: pa_cache[k][sub_i] for k in K}
                    preds_l.append(model.forward_suffix(mmi, b_acts).argmax(dim=1).cpu())
                else:
                    preds_l.append(model(pa_cache[-1][sub_i]).argmax(dim=1).cpu())
            preds = torch.cat(preds_l, dim=0).numpy()
            off = 0
            nxt = []
            for c, take in spans:
                if np.any(preds[off: off + take] != c):
                    class_kill_mat[mi, c] = True
                elif pos[c] < pa_slices[c][1]:
                    nxt.append(c)
                off += take
            active = nxt
        restore_patch_inplace(model, bk)
        for c in range(num_classes):
            if not class_kill_mat[mi, c] and pa_slices[c][1] < class_lens[c]:
                unresolved_by_c[c].append(mi)
    del pa_cache

    # 4. Phase B: Per-class tail with Selective GPU-Resident Prefix vs Direct Recompute!
    for c in range(num_classes):
        pending = unresolved_by_c[c]
        if not pending: continue
        tail_idx = class_orders[c][pa_slices[c][1]:]
        n_tail = len(tail_idx)
        tx = x_test[tail_idx]

        # Split pending into memo-worthy vs direct-recompute
        memo_muts = [mi for mi in pending if use_memo_for_mmi[mutants[mi].mmi]]
        direct_muts = [mi for mi in pending if not use_memo_for_mmi[mutants[mi].mmi]]

        # Direct recompute mutants: ZERO cache built!
        for mi in direct_muts:
            bk = apply_patch_inplace(model, mutants[mi].patches, device=device)
            pos = 0
            while pos < n_tail:
                e = min(n_tail, pos + batch_size)
                xb = tx[pos:e].to(device) if dev_is_cuda else tx[pos:e]
                if (model(xb).argmax(dim=1).cpu().numpy() != c).any():
                    class_kill_mat[mi, c] = True
                    break
                pos = e
            restore_patch_inplace(model, bk)

        # Selective memo mutants: chunk strictly to vram_budget_bytes directly on device!
        if memo_muts:
            c_need = set()
            for mi in memo_muts:
                c_need.update(model.memo_boundary(mutants[mi].mmi))
            bps = max(1, sum(int((cal_x[:1] if k == -1 else acts_cal[k][:1]).numel() * 4) for k in c_need))
            chunk_n = max(batch_size, min(n_tail, vram_budget_bytes // bps))
            alive_m = list(memo_muts)
            for cs in range(0, n_tail, chunk_n):
                if not alive_m: break
                ce = min(n_tail, cs + chunk_n)
                c_cache = _build_dev_cache(tx[cs:ce], c_need)
                nxt_m = []
                for mi in alive_m:
                    m = mutants[mi]; mmi = m.mmi; K = model.memo_boundary(mmi)
                    bk = apply_patch_inplace(model, m.patches, device=device)
                    pos = 0; killed_c = False
                    while pos < (ce - cs):
                        e = min(ce - cs, pos + batch_size)
                        b_acts = {k: c_cache[k][pos:e] for k in K}
                        if (model.forward_suffix(mmi, b_acts).argmax(dim=1).cpu().numpy() != c).any():
                            killed_c = True; class_kill_mat[mi, c] = True; break
                        pos = e
                    restore_patch_inplace(model, bk)
                    if not killed_c:
                        nxt_m.append(mi)
                alive_m = nxt_m
                del c_cache

    _sync(device)
    dt = time.perf_counter() - t0
    per_mut_kc = class_kill_mat.sum(axis=1).astype(np.int32)
    return EvalResult(
        method="Selective-Prefix-Memo",
        ms_dm=float(per_mut_kc.sum()) / (M * num_classes),
        ms_classic=float((per_mut_kc > 0).sum()) / M,
        time_s=dt, preprocess_s=t_pre,
        per_mutant_killed_classes=per_mut_kc,
        class_kill_matrix=class_kill_mat,
        mutant_kill_vector=(per_mut_kc > 0),
        extra={"memo_mmi_map": {str(k): v for k, v in use_memo_for_mmi.items()},
               "mutants_using_memo_pct": round(100.0 * sum(1 for m in mutants if use_memo_for_mmi[m.mmi]) / M, 1)},
    )


def run_p3_3_config(m_name: str, suite_tag: str, std_dev: float, n_mut: int, device_str: str, reps: int = 5):
    print(f"\n=== [P3.3 Tail & Cache Org] {m_name} ({suite_tag}) dev={device_str} ===")
    dev = torch.device(device_str)
    configure_precision(dev, strict_fp32=True)
    if device_str == "cpu":
        torch.set_num_threads(2)

    model, x_te, y_te, nc, _ = rle.load_model_and_data(m_name)
    bs = rle.MODEL_BATCH_SIZES[m_name]
    if suite_tag == "locked_FO":
        muts, _ = rle.get_locked_mutants(model, m_name, x_te, y_te, 0.0, 42, gen_device=device_str)
    elif suite_tag == "locked_r1":
        muts, _ = rle.get_locked_mutants(model, m_name, x_te, y_te, 0.01, 42, gen_device=device_str)
    else:
        muts, _ = generate_mutants(model, x_te, y_te, selection_rate=0.01, num_mutants=n_mut, threshold=0.1, seed=77, device=device_str, first_order=True, std_dev=std_dev)
    warmup_model(model, x_te, dev, n=min(bs, 128))
    y_np = y_te.numpy()
    ref = run_vanilla(model, x_te, y_te, muts, nc, batch_size=bs, device=device_str, return_kill_matrix=False)

    GB = 1024 * 1024 * 1024
    fns = {
        "Vanilla+Margin-ES(Direct)": lambda: run_vanilla_es(model, x_te, y_te, muts, nc, ordering="margin", batch_size=bs, device=device_str),
        "CPU-Cache-ClassOuter": lambda: run_sieve_score(model, x_te, y_te, muts, nc, batch_size=bs, device=device_str, use_certified_prune=False, use_prog_cert=False, use_sparse_delta=False, use_zero_delta_prune=False, use_streaming=True, in_ram_limit_bytes=0),
        "Selective-Prefix(thr=0.25)": lambda: run_selective_prefix_margin_es(model, x_te, y_te, muts, nc, batch_size=bs, device=device_str, vram_budget_bytes=GB, min_prefix_frac=0.25),
        "Selective-Prefix(thr=0.50)": lambda: run_selective_prefix_margin_es(model, x_te, y_te, muts, nc, batch_size=bs, device=device_str, vram_budget_bytes=GB, min_prefix_frac=0.50),
    }
    if device_str == "cpu":
        fns["CPU-Cache-InRAM"] = lambda: run_sieve_score(model, x_te, y_te, muts, nc, batch_size=bs, device=device_str, use_certified_prune=False, use_prog_cert=False, use_sparse_delta=False, use_zero_delta_prune=False, use_streaming=False)
    else:
        fns["GPU-Resident-Prefix(1GB)"] = lambda: run_gpu_margin_es(model, x_te, y_te, muts, nc, batch_size=bs, device=device_str, vram_budget_bytes=GB, phase_b_gpu=True)
        fns["Hybrid-GPU-PhA-CPU-PhB"] = lambda: run_gpu_margin_es(model, x_te, y_te, muts, nc, batch_size=bs, device=device_str, vram_budget_bytes=GB, phase_b_gpu=False)

    names = list(fns.keys())
    times = {k: [] for k in names}
    metas = {}
    for rep in range(reps):
        ord_n = names.copy()
        random.Random(300 + rep * 17).shuffle(ord_n)
        for nm in ord_n:
            if device_str.startswith("cuda"):
                torch.cuda.empty_cache()
            r = fns[nm]()
            times[nm].append(float(r.time_s))
            if nm not in metas:
                ex = verify_exactness(ref, r, y_np, nc, require_kill_matrix=False)
                assert ex["exact_ok"], f"P3.3 EXACT FAIL {nm}: {ex}"
                metas[nm] = {"exact_ok": True, "extra": r.extra}

    out_m = {}
    for nm in names:
        med = float(np.median(times[nm]))
        sp = ref.time_s / max(1e-9, med)
        out_m[nm] = {"median_s": round(med, 5), "speedup_vs_vanilla": round(sp, 4), "raw_s": [round(x, 5) for x in times[nm]], **metas[nm]}
        print(f"  {nm:<28s} | med={med:7.4f}s | {sp:5.2f}x | exact=True")
    return {"model": m_name, "suite": suite_tag, "device": device_str, "vanilla_s": round(float(ref.time_s), 5), "methods": out_m}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["cpu", "gpu"], required=True)
    args = ap.parse_args()
    out = {}
    if args.suite == "cpu":
        cfgs = [("fcnn-fmnist", "locked_FO", 0.5, 80), ("lenet5-mnist", "locked_FO", 0.5, 80), ("lenet5-mnist", "hard_std0.03", 0.03, 60)]
        for m, tag, sd, nm in cfgs:
            out[f"{m}_{tag}_cpu"] = run_p3_3_config(m, tag, sd, nm, "cpu", reps=5)
        atomic_save_json(OUT_DIR / "p3_3_tail_cache_cpu.json", {"results": out})
    else:
        cfgs = [
            ("resnet10-cifar10", "locked_FO", 0.5, 30), ("resnet10-cifar10", "locked_r1", 0.5, 30), ("resnet10-cifar10", "hard_std0.03", 0.03, 30),
            ("mobilenetv2-cifar10", "locked_FO", 0.5, 40), ("mobilenetv2-cifar10", "locked_r1", 0.5, 40),
            ("vit-cifar10", "locked_FO", 0.5, 40),
        ]
        for m, tag, sd, nm in cfgs:
            out[f"{m}_{tag}_gpu"] = run_p3_3_config(m, tag, sd, nm, "cuda", reps=5)
        atomic_save_json(OUT_DIR / "p3_3_tail_cache_gpu.json", {"results": out})
    print(f"[SAVED] P3.3 ({args.suite})")


if __name__ == "__main__":
    main()
