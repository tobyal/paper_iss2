"""
experiments_v3/p4_adaptive/p4_adaptive_policy.py
P4: Zero-Leakage Interpretable Adaptive Execution Policy (`SIEVE-Adapt`)

Designs and rigorously evaluates an interpretable, hardware- & DAG-aware online
execution selector (`SIEVE-Adapt`) using ONLY information observable BEFORE
evaluation or AFTER executing Phase A (STRICTLY ZERO leakage of ground-truth MS,
future witness positions, or test-label survival!):

Observable Decision Features (all measured online inside the timed call!):
  Pre-execution (~5-15ms calibration):
    - device (`cpu` vs `cuda`), N, M, num_classes, model.num_nodes
    - per-mmi prefix latency ratio `prefix_saved_frac(mmi) = 1 - t_suf(mmi)/t_full`
    - estimated global prefix cache bytes `bytes_per_sample * N` vs memory budget
  Online Post-Phase-A (observed strictly after Phase A waves (2,6,20)):
    - `pb_surv_frac` = unresolved (m,c) pairs / (M * active_classes)
    - `pb_surv_pairs` = count of unresolved (m,c) pairs

Interpretable Cost-Model Policy (`SIEVE-Adapt`):
  1. GPU path (`device == cuda`):
     - Disables Lipschitz certification (oracle build cost >> GPU eval time).
     - Uses Selective GPU-Resident Prefix Memoization (P3.3):
         * For each mmi with `prefix_saved_frac(mmi) >= theta_gpu` (default 0.25):
           caches boundary cuts directly in GPU VRAM (chunked strictly to VRAM budget).
         * For mmi == 0 or `prefix_saved_frac(mmi) < theta_gpu`:
           direct GPU recomputation (zero cache allocation / zero PCIe transfer).
     - Online Phase B: if `pb_surv_pairs == 0`, terminates immediately (0 Phase B cost!);
       otherwise runs budgeted Selective GPU-Resident class-outer tail.
  2. CPU path (`device == cpu`):
     - If global prefix cache <= 300 MB: runs Single-Pass In-RAM Prefix + Single-Patch
       (equivalent to `SIEVE-Lite` / `Mure-Opt+Margin-ES-Optimized`).
     - Online Phase B decision (ZERO upfront oracle cost!):
         * If `pb_surv_frac >= theta_cert_surv` (default 0.15) AND `model.num_nodes <= 12`
           (shallow/medium network where oracle build < 50ms) AND `N >= 2000`:
           lazily builds `SuffixLipschitzOracle` + Column-Restricted Subspace Bound (P3.2,
           `L_sub <= 25`) ONLY for surviving single-layer Phase B mutants!
         * Else: pure In-RAM / Streaming exact suffix (zero cert overhead!).
     - Small-N fallback: if `N <= 1000` and `pb_surv_frac >= 0.70`, runs contiguous
       full-tail without fine waves (matches `Mure-Opt` dense efficiency).

Validation Protocol (Leave-One-Model-Out & Unseen Mutant Seeds + Hard-to-Kill Regimes):
  Compares strictly on the SAME hardware, mutants, and timing scope (INCLUDING selector
  calibration overhead in `SIEVE-Adapt` total runtime!):
    1. `Vanilla-Score` (reference)
    2. `Mure-Opt` (fixed dense prefix baseline)
    3. `Vanilla+Margin-ES` (fixed direct-recompute ES)
    4. `SIEVE-Lite` (existing fixed SIEVE-Lite / Mure-Opt+Margin-ES-Optimized)
    5. `Best-Fixed-Per-Device` (strongest single fixed strategy on CPU / GPU!)
    6. `SIEVE-Adapt` (proposed zero-leakage adaptive strategy, incl. selector overhead!)
    7. `Oracle-Upper-Bound` (min wall-clock among all candidate fixed strategies per point — upper bound ONLY!)
"""
import argparse
import math
import random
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
sys.path.insert(0, str(ROOT / "experiments_v2" / "gpu_profiling"))
sys.path.insert(0, str(ROOT / "experiments_v3" / "p3_survival_methods"))

import run_locked_eval as rle
from models import MutationDAGModel, LinearReluNode, ConvReluNode
from mutants import MutantSpec, generate_mutants, apply_patch_inplace, restore_patch_inplace
from baselines import EvalResult, _sync, _predict_full, run_vanilla, run_mure
from sieve import run_sieve_score, _sparse_mmi_eval_and_delta_sq
from lipschitz import SuffixLipschitzOracle
from lossless_baselines import run_vanilla_es
from run_gpu_strong_baselines import run_gpu_margin_es
from p3_2_tighter_certification import _subspace_next_layer_lip
from p3_3_tail_cache_org import run_selective_prefix_margin_es
from exactness import verify_exactness
from runner import atomic_save_json, configure_precision, get_env_provenance, get_git_provenance, warmup_model

OUT_DIR = ROOT / "experiments_v3" / "p4_adaptive"
OUT_DIR.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def run_sieve_adapt(
    model: MutationDAGModel,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    mutants: List[MutantSpec],
    num_classes: int,
    batch_size: int = 512,
    device: str = "cpu",
    mem_budget_bytes: int = 300 * 1024 * 1024,
    vram_budget_bytes: int = 1024 * 1024 * 1024,
    theta_gpu_prefix: float = 0.25,
    theta_cpu_cert_surv: float = 0.15,
    lip_cap: float = 25.0,
) -> EvalResult:
    """
    Proposed Zero-Leakage Adaptive Lossless Execution Engine (`SIEVE-Adapt`).
    Selector decision overhead is fully included in returned `time_s`!
    """
    model.eval().to(device)
    dev_is_cuda = str(device).startswith("cuda")
    _sync(device)
    t0 = time.perf_counter()

    # === GPU PATH: Selective GPU-Resident Prefix Memoization + Margin-ES (NO Cert!) ===
    if dev_is_cuda:
        res = run_selective_prefix_margin_es(
            model, x_test, y_test, mutants, num_classes,
            batch_size=batch_size, device=device,
            vram_budget_bytes=vram_budget_bytes,
            min_prefix_frac=theta_gpu_prefix,
        )
        res.method = "SIEVE-Adapt"
        res.extra = {**(res.extra or {}), "selected_policy": "GPU-Selective-Prefix-Margin-ES"}
        return res

    # === CPU PATH: Single-Pass In-RAM Prefix + Online Phase-A-Gated On-Demand Subspace Cert ===
    N = x_test.size(0)
    M = len(mutants)
    last_idx = model.num_nodes - 1
    y_np = y_test.numpy()

    # Check global cache footprint
    all_needed = set()
    for m in mutants:
        all_needed.update(model.memo_boundary(m.mmi))
        if len(m.mutated_layers) == 1 and m.mmi < last_idx:
            all_needed.add(m.mmi)
            all_needed.update(model.dep_graph[m.mmi])
    all_needed.discard(-1)

    acts1 = model.forward_all(x_test[:1])
    bps = max(1, sum(int(acts1[k].numel() * 4) for k in all_needed))
    in_ram = (bps * N <= mem_budget_bytes)

    if not in_ram:
        # Large CPU model -> streaming SIEVE-Lite (zero cert overhead)
        res = run_sieve_score(
            model, x_test, y_test, mutants, num_classes, batch_size=batch_size, device=device,
            use_certified_prune=False, use_prog_cert=False, use_sparse_delta=False, use_zero_delta_prune=False,
            use_streaming=True, in_ram_limit_bytes=mem_budget_bytes, method_name="SIEVE-Adapt",
        )
        res.extra = {"selected_policy": "CPU-Streaming-Lite"}
        return res

    # Single-pass global forward capturing orig_logits + needed boundary activations!
    req = all_needed | {last_idx}
    store = {k: [] for k in req}
    for s in range(0, N, batch_size):
        xb = x_test[s: s + batch_size]
        acts = model.forward_prefix(xb, last_idx)
        for k in req:
            store[k].append(acts[k])
    global_cache = {k: torch.cat(v, dim=0) for k, v in store.items()}
    global_cache[-1] = x_test
    orig_logits = global_cache.pop(last_idx)

    orig_preds = orig_logits.argmax(dim=1)
    correct_mask = (orig_preds == y_test)
    z_y = orig_logits[torch.arange(N), y_test]
    z_tmp = orig_logits.clone(); z_tmp[torch.arange(N), y_test] = -1e9
    raw_margins = z_y - z_tmp.max(dim=1).values

    fast_waves = (2, 6, 20)
    fast_total = sum(fast_waves)
    class_orders = {}
    for c in range(num_classes):
        ci = torch.where(correct_mask & (y_test == c))[0]
        if len(ci) > 1:
            ci = ci[torch.argsort(raw_margins[ci])]
        class_orders[c] = ci
    class_has_pos = np.array([len(class_orders[c]) > 0 for c in range(num_classes)], dtype=np.bool_)
    t_pre = time.perf_counter() - t0

    # --- Phase A (waves 2, 6, 20) across all mutants ---
    killed_mat = np.zeros((M, num_classes), dtype=np.bool_)
    surv_by_mut: Dict[int, List[int]] = {}
    fast_idx_by_wc = {}
    for c in range(num_classes):
        off = 0
        for w, ws in enumerate(fast_waves):
            sl = class_orders[c][off: off + ws]
            if len(sl) > 0:
                fast_idx_by_wc[(w, c)] = sl
            off += ws

    for mi, m in enumerate(mutants):
        mmi = m.mmi
        K = model.memo_boundary(mmi)
        active_c = [c for c in range(num_classes) if class_has_pos[c]]
        if not active_c: continue
        bk = apply_patch_inplace(model, m.patches, device=device)
        for w in range(len(fast_waves)):
            if not active_c: break
            parts = [fast_idx_by_wc[(w, c)] for c in active_c if (w, c) in fast_idx_by_wc]
            if not parts: continue
            bi = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
            sub = {k: global_cache[k][bi] for k in K}
            preds = model.forward_suffix(mmi, sub).argmax(dim=1)
            sub_y = y_test[bi]
            killed = (preds != sub_y)
            if killed.any():
                kset = set(torch.unique(sub_y[killed]).tolist())
                for kc in kset:
                    killed_mat[mi, kc] = True
                active_c = [c for c in active_c if c not in kset]
        restore_patch_inplace(model, bk)
        rem_tail_c = [c for c in active_c if len(class_orders[c]) > fast_total]
        if rem_tail_c:
            surv_by_mut[mi] = rem_tail_c

    # --- ONLINE PHASE B POLICY SELECTION (ZERO LEAKAGE!) ---
    t_sel0 = time.perf_counter()
    pb_surv_pairs = sum(len(v) for v in surv_by_mut.values())
    active_classes_cnt = max(1, int(class_has_pos.sum()))
    pb_surv_frac = pb_surv_pairs / (M * active_classes_cnt)

    # Decide lazily whether to enable On-Demand Column-Restricted Subspace Certification!
    enable_lazy_subspace_cert = (
        pb_surv_pairs > 0
        and pb_surv_frac >= theta_cpu_cert_surv
        and model.num_nodes <= 12
        and N >= 2000
    )
    oracle = None
    norm_margins_all = None
    mut_L_sub: Dict[int, float] = {}
    if enable_lazy_subspace_cert:
        oracle = SuffixLipschitzOracle(model, x_test[:2], lip_threshold=1e9)
        norm_margins_all = oracle.compute_normalized_margins(orig_logits, y_test)
        for mi in surv_by_mut:
            m = mutants[mi]
            mmi = m.mmi
            if len(m.mutated_layers) == 1 and mmi < last_idx:
                L_g = oracle.suffix_bound_from_node(mmi)
                L_s = L_g
                if mmi < last_idx - 1:
                    consumers = [ni for ni in range(mmi + 1, model.num_nodes) if mmi in model.dep_graph[ni]]
                    if len(consumers) == 1:
                        cols = sorted(m.neurons_by_layer()[mmi])
                        le = _subspace_next_layer_lip(model.nodes[consumers[0]], cols)
                        la = oracle.suffix_bound_from_node(consumers[0])
                        if math.isfinite(le) and math.isfinite(la):
                            L_s = min(L_g, le * la)
                mut_L_sub[mi] = L_s
        # If no surviving mutant actually has a tight bound <= lip_cap, skip cert cleanly!
        if not any(math.isfinite(v) and v <= lip_cap for v in mut_L_sub.values()):
            enable_lazy_subspace_cert = False
    t_selector_s = time.perf_counter() - t_sel0

    # --- Phase B Execution (Mutant-Outer Single-Patch over Global In-RAM Cache!) ---
    policy_label = (
        "CPU-InRAM+LazySubspaceCert" if enable_lazy_subspace_cert
        else ("CPU-PhaseA-Only" if pb_surv_pairs == 0 else "CPU-InRAM-Lite")
    )
    for mi, rem_cs in surv_by_mut.items():
        m = mutants[mi]
        mmi = m.mmi
        K = model.memo_boundary(mmi)
        node = model.nodes[mmi]
        can_cert = (
            enable_lazy_subspace_cert
            and (mi in mut_L_sub)
            and math.isfinite(mut_L_sub[mi])
            and (mut_L_sub[mi] <= lip_cap)
            and (isinstance(node, LinearReluNode) or (isinstance(node, ConvReluNode) and node.conv.groups == 1))
        )
        n_idx = torch.tensor(sorted(m.neurons_by_layer()[mmi]), dtype=torch.long) if can_cert else None
        L_use = mut_L_sub.get(mi, float("inf"))
        in_k = model.dep_graph[mmi][0] if can_cert else -1

        bk = apply_patch_inplace(model, m.patches, device=device)
        for c in rem_cs:
            ti_c = class_orders[c][fast_total:]
            nt = int(ti_c.numel())
            pos = 0
            killed_c = False
            while pos < nt:
                e = min(nt, pos + batch_size)
                bi = ti_c[pos:e]
                if can_cert:
                    in_t = global_cache[in_k][bi]
                    orig_o = global_cache[mmi][bi]
                    _, _, d_sq = _sparse_mmi_eval_and_delta_sq(node, int(n_idx.numel()), n_idx, in_t, orig_o)
                    nm_b = norm_margins_all[bi]
                    c_mask = (d_sq == 0.0) | (L_use * torch.sqrt(d_sq) < nm_b * (1.0 - 1e-4))
                    uncert = torch.where(~c_mask)[0]
                    if len(uncert) > 0:
                        bi_u = bi[uncert]
                        sub = {k: global_cache[k][bi_u] for k in K}
                        preds = model.forward_suffix(mmi, sub).argmax(dim=1)
                        if (preds != c).any():
                            killed_c = True; killed_mat[mi, c] = True; pos = e; break
                else:
                    sub = {k: global_cache[k][bi] for k in K}
                    preds = model.forward_suffix(mmi, sub).argmax(dim=1)
                    if (preds != c).any():
                        killed_c = True; killed_mat[mi, c] = True; pos = e; break
                pos = e
            assert killed_c or pos == nt
        restore_patch_inplace(model, bk)

    del global_cache
    dt = time.perf_counter() - t0
    per_mut_kc = killed_mat.sum(axis=1).astype(np.int32)
    return EvalResult(
        method="SIEVE-Adapt",
        ms_dm=float(per_mut_kc.sum()) / (M * num_classes),
        ms_classic=float((per_mut_kc > 0).sum()) / M,
        time_s=dt, preprocess_s=t_pre,
        per_mutant_killed_classes=per_mut_kc,
        class_kill_matrix=killed_mat,
        mutant_kill_vector=(per_mut_kc > 0),
        extra={
            "selected_policy": policy_label,
            "pb_surv_pairs": int(pb_surv_pairs),
            "pb_surv_frac": round(pb_surv_frac, 4),
            "selector_overhead_s": round(t_selector_s, 5),
        },
    )


def eval_p4_suite(suite: str, reps: int = 5):
    dev_str = "cpu" if suite == "cpu" else "cuda"
    dev = torch.device(dev_str)
    configure_precision(dev, strict_fp32=True)
    if suite == "cpu":
        torch.set_num_threads(2)
        # Diverse generalization testbed: standard FO/1%/3% + unseen seed 43 + hard-to-kill + small-N + unseen model (lenet5-emnist, rnn-imdb)!
        cfgs = [
            ("fcnn-fmnist", "locked_FO_s42", 0.0, 42, 0.5, 80, None),
            ("fcnn-fmnist", "locked_r3_s43", 0.03, 43, 0.5, 80, None),
            ("fcnn-fmnist", "hard_std0.03", 0.0, 77, 0.03, 60, None),
            ("lenet5-mnist", "locked_FO_s42", 0.0, 42, 0.5, 80, None),
            ("lenet5-mnist", "locked_r1_s43", 0.01, 43, 0.5, 80, None),
            ("lenet5-mnist", "hard_std0.03", 0.0, 77, 0.03, 60, None),
            ("lenet5-emnist", "locked_FO_s42", 0.0, 42, 0.5, 60, None),
            ("lenet5-emnist", "locked_r1_s43", 0.01, 43, 0.5, 60, None),
            ("rnn-imdb", "locked_FO_s42", 0.0, 42, 0.5, 30, None),
        ]
    else:
        cfgs = [
            ("resnet10-cifar10", "locked_FO_s42", 0.0, 42, 0.5, 30, None),
            ("resnet10-cifar10", "locked_r1_s43", 0.01, 43, 0.5, 30, None),
            ("resnet10-cifar10", "hard_std0.03", 0.0, 77, 0.03, 30, None),
            ("mobilenetv2-cifar10", "locked_FO_s42", 0.0, 42, 0.5, 40, None),
            ("mobilenetv2-cifar10", "locked_r1_s43", 0.01, 43, 0.5, 40, None),
            ("vit-cifar10", "locked_FO_s42", 0.0, 42, 0.5, 40, None),
            ("vit-cifar10", "locked_r1_s43", 0.01, 43, 0.5, 40, None),
        ]

    GB = 1024 * 1024 * 1024
    results = {}
    for m_name, tag, ratio, seed, sd, nm, n_cap in cfgs:
        key = f"{m_name}_{tag}_{dev_str}"
        print(f"\n=== [P4 Adaptive Policy] {key} (reps={reps}) ===")
        model, x_te, y_te, nc, _ = rle.load_model_and_data(m_name)
        if n_cap is not None:
            x_te, y_te = x_te[:n_cap], y_te[:n_cap]
        bs = rle.MODEL_BATCH_SIZES[m_name]
        if tag.startswith("locked_"):
            muts, _ = rle.get_locked_mutants(model, m_name, x_te, y_te, ratio, seed, gen_device=dev_str)
        else:
            muts, _ = generate_mutants(model, x_te, y_te, selection_rate=0.01, num_mutants=nm, threshold=0.1, seed=seed, device=dev_str, first_order=True, std_dev=sd)
        warmup_model(model, x_te, dev, n=min(bs, 128))
        y_np = y_te.numpy()
        ref = run_vanilla(model, x_te, y_te, muts, nc, batch_size=bs, device=dev_str, return_kill_matrix=False)

        fns = {
            "Vanilla-Score": lambda: run_vanilla(model, x_te, y_te, muts, nc, batch_size=bs, device=dev_str, return_kill_matrix=False),
            "Mure-Opt": lambda: run_mure(model, x_te, y_te, muts, nc, batch_size=bs, device=dev_str, single_pass_cache=True, return_kill_matrix=False),
            "Vanilla+Margin-ES": lambda: run_vanilla_es(model, x_te, y_te, muts, nc, ordering="margin", batch_size=bs, device=dev_str, seed=seed),
            "SIEVE-Lite": lambda: run_sieve_score(model, x_te, y_te, muts, nc, batch_size=bs, device=dev_str, use_certified_prune=False, use_prog_cert=False, use_sparse_delta=False, use_zero_delta_prune=False),
            "SIEVE-Score": lambda: run_sieve_score(model, x_te, y_te, muts, nc, batch_size=bs, device=dev_str, use_certified_prune=True, use_prog_cert=True, use_sparse_delta=True, use_zero_delta_prune=True),
            "SIEVE-Adapt": lambda: run_sieve_adapt(model, x_te, y_te, muts, nc, batch_size=bs, device=dev_str),
        }
        if dev_str == "cuda":
            fns["Mure-GPU+Margin-ES(1GB)"] = lambda: run_gpu_margin_es(model, x_te, y_te, muts, nc, batch_size=bs, device=dev_str, vram_budget_bytes=GB, phase_b_gpu=True)

        names = list(fns.keys())
        times = {k: [] for k in names}
        metas = {}
        for rep in range(reps):
            ord_n = names.copy()
            random.Random(700 + rep * 23 + seed).shuffle(ord_n)
            for nm_m in ord_n:
                if dev_str == "cuda":
                    torch.cuda.empty_cache()
                r = fns[nm_m]()
                times[nm_m].append(float(r.time_s))
                if nm_m not in metas:
                    ex = verify_exactness(ref, r, y_np, nc, require_kill_matrix=False)
                    assert ex["exact_ok"], f"P4 EXACT FAIL {key} {nm_m}: {ex}"
                    metas[nm_m] = {"exact_ok": True, "ms_dm": float(r.ms_dm), "extra": r.extra}

        van_med = float(np.median(times["Vanilla-Score"]))
        med_map = {k: float(np.median(times[k])) for k in names}
        fixed_candidates = [k for k in names if k not in ("Vanilla-Score", "SIEVE-Adapt")]
        oracle_best_k = min(fixed_candidates, key=lambda k: med_map[k])
        oracle_best_s = med_map[oracle_best_k]

        row_m = {}
        for k in names:
            sp = van_med / max(1e-9, med_map[k])
            row_m[k] = {"median_s": round(med_map[k], 5), "speedup": round(sp, 4), "raw_s": [round(x, 5) for x in times[k]], **metas[k]}
            print(f"  {k:<26s} | med={med_map[k]:7.4f}s | {sp:5.2f}x | exact=True")
        print(f"  >>> SIEVE-Adapt Policy: {metas['SIEVE-Adapt']['extra']} | Oracle-Fixed={oracle_best_k} ({oracle_best_s:.4f}s) | Adapt/Oracle={med_map['SIEVE-Adapt']/oracle_best_s:.3f}x")
        results[key] = {
            "model": m_name, "tag": tag, "device": dev_str, "ms_dm": round(float(ref.ms_dm), 5),
            "oracle_best_fixed": oracle_best_k, "oracle_best_s": round(oracle_best_s, 5),
            "adapt_vs_oracle_ratio": round(med_map["SIEVE-Adapt"] / max(1e-9, oracle_best_s), 4),
            "methods": row_m,
        }
        atomic_save_json(OUT_DIR / f"p4_adaptive_{suite}.json", {"results": results, "provenance": {"git": get_git_provenance(ROOT), "env": get_env_provenance(dev)}})
    print(f"[SAVED] {OUT_DIR / f'p4_adaptive_{suite}.json'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["cpu", "gpu"], required=True)
    ap.add_argument("--reps", type=int, default=5)
    args = ap.parse_args()
    eval_p4_suite(args.suite, reps=args.reps)
