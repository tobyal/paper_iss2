"""
experiments_v3/p2_phaseb_bottleneck/p2_phaseb_profiler.py
P2: Deep Phase B Survival Bottleneck & Theoretical Lower-Bound Analysis

Decomposes full SIEVE-Lite / Mure-Opt+Margin-ES-Optimized execution into 5 disjoint stages:
  1. Original Model Evaluation
  2. Preprocessing & Prefix Cache Construction
  3. Phase A: Boundary Witness Discovery (top 28/class)
  4. Phase B: Tail — Eventually Killed Pairs
  5. Phase B: Tail — Surviving Pairs (Never Killed)

Measures across standard locked sets (FO, 1%, 3%), per-operator splits (GF, WS, NAI, NEB),
hard-to-kill / low-MS / 100%-surviving / late-witness synthetic-perturbation suites,
varying N (1k, 5k, 10k), varying M (10, 30, 80), and CPU vs GPU:
  - Wall-clock time & % share per stage
  - Evaluated input counts & forward-call counts per stage
  - Per-layer (`mmi`) suffix FLOPs & wall-clock cost
  - Cross-class sharing opportunity (surviving classes per mutant)
  - Cross-mutant sharing opportunity (surviving mutants sharing same (mmi, K) & class c -> P3.1 potential!)
  - 3 Explicit Theoretical Lower Bounds (distinguishing input counts, FLOPs, and wall time):
      (a) Perfect Witness Ordering (Oracle Order)
      (b) Perfect Survival Certification (Oracle Cert)
      (c) Multi-Mutant Shared Suffix Execution
"""
import argparse
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

ROOT = Path("/mnt/sda/ubuntu/lkx/papers/paper_dmt")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "common"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "correctness"))

import run_locked_eval as rle
from models import MutationDAGModel
from mutants import MutantSpec, generate_mutants, apply_patch_inplace, restore_patch_inplace
from baselines import _sync, _predict_full, run_vanilla
from lipschitz import SuffixLipschitzOracle
from runner import atomic_save_json, configure_precision, get_env_provenance, get_git_provenance, warmup_model

OUT_DIR = ROOT / "experiments_v3" / "p2_phaseb_bottleneck"
OUT_DIR.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def profile_phase_breakdown(
    model: MutationDAGModel,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    mutants: List[MutantSpec],
    num_classes: int,
    batch_size: int = 512,
    device: str = "cpu",
    fast_waves: Tuple[int, ...] = (2, 6, 20),
    mem_budget_bytes: int = 300 * 1024 * 1024,
) -> Dict:
    """
    Runs exact Margin-ES + Prefix-Memoization while recording exact per-pair (m, c)
    timings, input evaluations, forward calls, and FLOPs for all 5 stages + lower bounds.
    """
    model.eval().to(device)
    dev_is_cuda = str(device).startswith("cuda")
    N = x_test.size(0)
    M = len(mutants)
    y_np = y_test.numpy()
    last_idx = model.num_nodes - 1

    # Estimate per-node FLOPs using SuffixLipschitzOracle's FLOP profiler
    oracle = SuffixLipschitzOracle(model, x_test[:2].to(device))
    node_flops = [float(oracle.node_flops[i]) for i in range(model.num_nodes)]
    total_model_flops = max(1.0, sum(node_flops))
    suffix_flops_from = {i: sum(node_flops[i:]) for i in range(model.num_nodes)}

    # Check global cache size
    all_needed = set()
    for m in mutants:
        all_needed.update(model.memo_boundary(m.mmi))
    acts1 = model.forward_all(x_test[:1].to(device))
    bps = max(1, sum(int((x_test[:1] if k == -1 else acts1[k]).numel() * 4) for k in all_needed))
    in_ram = (bps * N <= mem_budget_bytes)

    _sync(device)
    t_all0 = time.perf_counter()

    # Stage 1 & 2: Original Eval + Prefix Cache Construction
    t_orig_s = 0.0
    t_cache_s = 0.0
    if in_ram:
        # Measure pure orig eval separately first (for clean attribution) vs single-pass cache overhead
        t0 = time.perf_counter()
        _ = _predict_full(model, x_test, batch_size, device)
        _sync(device)
        t_orig_pure = time.perf_counter() - t0

        t0 = time.perf_counter()
        req = all_needed | {last_idx}
        store = {k: [] for k in req}
        for s in range(0, N, batch_size):
            xb = x_test[s: s + batch_size].to(device) if dev_is_cuda else x_test[s: s + batch_size]
            acts = model.forward_prefix(xb, last_idx)
            for k in req:
                store[k].append(x_test[s: s + batch_size] if k == -1 else (acts[k].cpu() if dev_is_cuda else acts[k]))
        global_cache = {k: torch.cat(v, dim=0) for k, v in store.items()}
        orig_logits = global_cache.pop(last_idx)
        _sync(device)
        t_single_pass = time.perf_counter() - t0
        t_orig_s = min(t_orig_pure, t_single_pass)
        t_cache_s = max(0.0, t_single_pass - t_orig_s)
    else:
        t0 = time.perf_counter()
        orig_logits = _predict_full(model, x_test, batch_size, device)
        _sync(device)
        t_orig_s = time.perf_counter() - t0
        global_cache = None

    # Sort alive indices by ascending margin
    t_sort0 = time.perf_counter()
    orig_preds = orig_logits.argmax(dim=1)
    correct_mask = (orig_preds == y_test)
    active_pool = torch.where(correct_mask)[0]
    z_y = orig_logits[torch.arange(N), y_test]
    z_tmp = orig_logits.clone()
    z_tmp[torch.arange(N), y_test] = -1e9
    raw_margins = z_y - z_tmp.max(dim=1).values

    class_orders: Dict[int, torch.Tensor] = {}
    for c in range(num_classes):
        ci = active_pool[y_test[active_pool] == c]
        if len(ci) > 1:
            ci = ci[torch.argsort(raw_margins[ci])]
        class_orders[c] = ci
    class_lens = [len(class_orders[c]) for c in range(num_classes)]
    t_cache_s += (time.perf_counter() - t_sort0)

    fast_total = sum(fast_waves)
    killed_mat = np.zeros((M, num_classes), dtype=np.bool_)
    phase_a_killed_mat = np.zeros((M, num_classes), dtype=np.bool_)
    phase_b_entered_mat = np.zeros((M, num_classes), dtype=np.bool_)
    phase_b_killed_mat = np.zeros((M, num_classes), dtype=np.bool_)
    phase_b_surv_mat = np.zeros((M, num_classes), dtype=np.bool_)

    # Per-stage counters
    st = {
        "phase_a":       {"time_s": 0.0, "eval_inputs": 0, "fwd_calls": 0, "flops": 0.0, "pairs": 0},
        "phase_b_killed":{"time_s": 0.0, "eval_inputs": 0, "fwd_calls": 0, "flops": 0.0, "pairs": 0},
        "phase_b_surv":  {"time_s": 0.0, "eval_inputs": 0, "fwd_calls": 0, "flops": 0.0, "pairs": 0},
    }
    by_mmi = defaultdict(lambda: {"mutants": 0, "pa_time_s": 0.0, "pb_killed_s": 0.0, "pb_surv_s": 0.0, "pb_surv_pairs": 0, "pb_surv_inputs": 0, "suffix_flops_ratio": 0.0})
    by_op = defaultdict(lambda: {"mutants": 0, "pa_killed": 0, "pb_killed": 0, "pb_surv": 0, "pb_surv_s": 0.0, "pb_surv_inputs": 0})
    for m in mutants:
        by_mmi[m.mmi]["mutants"] += 1
        by_mmi[m.mmi]["suffix_flops_ratio"] = round(suffix_flops_from[m.mmi] / total_model_flops, 4)
        by_op[m.op]["mutants"] += 1

    # Helper to build streaming prefix cache for a subset
    def _build_sub_cache(x_sub: torch.Tensor, req_nodes: set):
        nonlocal t_cache_s
        if not req_nodes:
            return {-1: x_sub}
        max_n = max(req_nodes)
        if max_n == -1:
            return {-1: x_sub}
        t0 = time.perf_counter()
        store = {k: [] for k in req_nodes}
        for s in range(0, x_sub.size(0), batch_size):
            xb = x_sub[s: s + batch_size].to(device) if dev_is_cuda else x_sub[s: s + batch_size]
            acts = model.forward_prefix(xb, max_n)
            for k in req_nodes:
                store[k].append(x_sub[s: s + batch_size] if k == -1 else (acts[k].cpu() if dev_is_cuda else acts[k]))
        out = {k: torch.cat(v, dim=0) for k, v in store.items()}
        _sync(device)
        t_cache_s += (time.perf_counter() - t0)
        return out

    # --- Phase A ---
    fa_chunks = []
    fa_idx: Dict[Tuple[int, int], torch.Tensor] = {}
    cur = 0
    for w, ws in enumerate(fast_waves):
        off = sum(fast_waves[:w])
        for c in range(num_classes):
            sl = class_orders[c][off: off + ws]
            if len(sl) > 0:
                fa_chunks.append(sl)
                fa_idx[(w, c)] = torch.arange(cur, cur + len(sl), dtype=torch.long) if not in_ram else sl
                cur += len(sl)

    if not in_ram and cur > 0:
        fgi = torch.cat(fa_chunks, dim=0)
        fx, fy = x_test[fgi], y_test[fgi]
        pa_cache = _build_sub_cache(fx, all_needed)
    else:
        fy = y_test
        pa_cache = global_cache

    for mi, m in enumerate(mutants):
        mmi = m.mmi
        K = model.memo_boundary(mmi)
        s_fl = suffix_flops_from[mmi]
        bk = apply_patch_inplace(model, m.patches, device=device)
        active_c = [c for c in range(num_classes) if class_lens[c] > 0]
        _sync(device)
        t_pa_m0 = time.perf_counter()
        for w in range(len(fast_waves)):
            if not active_c: break
            parts = [fa_idx[(w, c)] for c in active_c if (w, c) in fa_idx]
            if not parts: continue
            bi = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
            n_b = int(bi.numel())
            sub = {k: (pa_cache[k][bi].to(device) if dev_is_cuda else pa_cache[k][bi]) for k in K}
            preds = model.forward_suffix(mmi, sub).argmax(dim=1).cpu()
            st["phase_a"]["eval_inputs"] += n_b
            st["phase_a"]["fwd_calls"] += 1
            st["phase_a"]["flops"] += n_b * s_fl
            sub_y = fy[bi]
            killed = (preds != sub_y)
            if killed.any():
                kset = set(torch.unique(sub_y[killed]).tolist())
                for kc in kset:
                    killed_mat[mi, kc] = True
                    phase_a_killed_mat[mi, kc] = True
                active_c = [c for c in active_c if c not in kset]
        _sync(device)
        dt_pa = time.perf_counter() - t_pa_m0
        st["phase_a"]["time_s"] += dt_pa
        by_mmi[mmi]["pa_time_s"] += dt_pa
        restore_patch_inplace(model, bk)
        for c in active_c:
            if class_lens[c] > fast_total:
                phase_b_entered_mat[mi, c] = True
            else:
                phase_b_surv_mat[mi, c] = True  # class had <= 28 samples and survived all of them

    if not in_ram:
        del pa_cache

    # --- Phase B (separately timing each (m, c) pair so we split Killed-in-Tail vs Surviving 100% accurately!) ---
    for c in range(num_classes):
        surv_muts = np.where(phase_b_entered_mat[:, c])[0]
        if len(surv_muts) == 0:
            continue
        tail_idx = class_orders[c][fast_total:]
        n_tail = len(tail_idx)
        if n_tail == 0:
            continue

        if in_ram:
            pb_cache = global_cache
        else:
            s_need = set()
            for mi in surv_muts:
                s_need.update(model.memo_boundary(mutants[mi].mmi))
            pb_cache = _build_sub_cache(x_test[tail_idx], s_need)

        for mi in surv_muts:
            m = mutants[mi]
            mmi = m.mmi
            K = model.memo_boundary(mmi)
            s_fl = suffix_flops_from[mmi]
            bk = apply_patch_inplace(model, m.patches, device=device)
            _sync(device)
            t_mc0 = time.perf_counter()
            pos = 0
            killed_c = False
            mc_inputs = 0
            mc_fwds = 0
            while pos < n_tail:
                e = min(n_tail, pos + batch_size)
                if in_ram:
                    bi = tail_idx[pos:e]
                    sub = {k: (pb_cache[k][bi].to(device) if dev_is_cuda else pb_cache[k][bi]) for k in K}
                else:
                    sub = {k: (pb_cache[k][pos:e].to(device) if dev_is_cuda else pb_cache[k][pos:e]) for k in K}
                preds = model.forward_suffix(mmi, sub).argmax(dim=1).cpu()
                mc_inputs += (e - pos)
                mc_fwds += 1
                pos = e
                if (preds != c).any():
                    killed_c = True
                    break
            _sync(device)
            dt_mc = time.perf_counter() - t_mc0
            restore_patch_inplace(model, bk)

            if killed_c:
                killed_mat[mi, c] = True
                phase_b_killed_mat[mi, c] = True
                st["phase_b_killed"]["time_s"] += dt_mc
                st["phase_b_killed"]["eval_inputs"] += mc_inputs
                st["phase_b_killed"]["fwd_calls"] += mc_fwds
                st["phase_b_killed"]["flops"] += mc_inputs * s_fl
                by_mmi[mmi]["pb_killed_s"] += dt_mc
                by_op[m.op]["pb_killed"] += 1
            else:
                phase_b_surv_mat[mi, c] = True
                st["phase_b_surv"]["time_s"] += dt_mc
                st["phase_b_surv"]["eval_inputs"] += mc_inputs
                st["phase_b_surv"]["fwd_calls"] += mc_fwds
                st["phase_b_surv"]["flops"] += mc_inputs * s_fl
                by_mmi[mmi]["pb_surv_s"] += dt_mc
                by_mmi[mmi]["pb_surv_pairs"] += 1
                by_mmi[mmi]["pb_surv_inputs"] += mc_inputs
                by_op[m.op]["pb_surv"] += 1
                by_op[m.op]["pb_surv_s"] += dt_mc
                by_op[m.op]["pb_surv_inputs"] += mc_inputs

        if not in_ram:
            del pb_cache

    if in_ram:
        del global_cache

    for mi, m in enumerate(mutants):
        by_op[m.op]["pa_killed"] += int(phase_a_killed_mat[mi].sum())

    st["phase_a"]["pairs"] = int(phase_a_killed_mat.sum())
    st["phase_b_killed"]["pairs"] = int(phase_b_killed_mat.sum())
    st["phase_b_surv"]["pairs"] = int(phase_b_surv_mat.sum())

    total_sum_s = t_orig_s + t_cache_s + st["phase_a"]["time_s"] + st["phase_b_killed"]["time_s"] + st["phase_b_surv"]["time_s"]
    ms_dm = float(killed_mat.sum()) / (M * num_classes)
    ms_classic = float(killed_mat.any(axis=1).sum()) / M

    # --- Sharing Opportunities in Phase B ---
    # 1. Cross-class sharing (how many classes enter Phase B per mutant that enters Phase B)
    pb_classes_per_mut = phase_b_entered_mat.sum(axis=1)
    muts_in_pb = pb_classes_per_mut[pb_classes_per_mut > 0]
    # 2. Cross-mutant sharing (for each class c and each (mmi, K) cluster, how many mutants enter Phase B TOGETHER!)
    group_sizes_mmi_c = []
    group_sizes_any_c = []
    for c in range(num_classes):
        ms_c = np.where(phase_b_entered_mat[:, c])[0]
        if len(ms_c) > 0:
            group_sizes_any_c.append(len(ms_c))
            by_k = defaultdict(int)
            for mi in ms_c:
                by_k[(mutants[mi].mmi, model.memo_boundary(mutants[mi].mmi))] += 1
            group_sizes_mmi_c.extend(by_k.values())

    # --- 3 Explicit Theoretical Lower Bounds ---
    total_eval_inputs = st["phase_a"]["eval_inputs"] + st["phase_b_killed"]["eval_inputs"] + st["phase_b_surv"]["eval_inputs"]
    total_suffix_flops = st["phase_a"]["flops"] + st["phase_b_killed"]["flops"] + st["phase_b_surv"]["flops"]
    total_alive = int(sum(class_lens))
    vanilla_inputs = M * N
    vanilla_flops = M * N * total_model_flops

    # LB 1: Perfect Witness Ordering (1 input per killed (m,c), ALL alive_c inputs for surviving (m,c)!)
    oracle_order_inputs = 0
    oracle_order_flops = 0.0
    for mi, m in enumerate(mutants):
        sf = suffix_flops_from[m.mmi]
        for c in range(num_classes):
            if class_lens[c] == 0: continue
            cnt = 1 if killed_mat[mi, c] else class_lens[c]
            oracle_order_inputs += cnt
            oracle_order_flops += cnt * sf
    # Ideal wall-clock estimate if witness ordering were perfect (Phase A + Phase B-killed shrink to ~1 input/pair, Phase B-surv UNCHANGED!)
    est_oracle_order_s = t_orig_s + t_cache_s + st["phase_b_surv"]["time_s"] + (
        st["phase_a"]["time_s"] * (int(killed_mat.sum()) / max(1, st["phase_a"]["eval_inputs"]))
    )

    # LB 2: Perfect Survival Certification (0 suffix evals for ALL surviving (m,c), keeping actual Phase A + Phase B-killed!)
    oracle_cert_inputs = st["phase_a"]["eval_inputs"] + st["phase_b_killed"]["eval_inputs"]
    oracle_cert_flops = st["phase_a"]["flops"] + st["phase_b_killed"]["flops"]
    est_oracle_cert_s = t_orig_s + t_cache_s + st["phase_a"]["time_s"] + st["phase_b_killed"]["time_s"]

    # LB 3: Multi-Mutant Shared Suffix Execution (assuming G mutants in same (mmi,K,c) share 1 prefix/cache read & launch;
    #   note compute FLOPs stay identical, so potential wall-clock gain comes from memory-bandwidth & kernel-launch amortization!)
    avg_g = float(np.mean(group_sizes_mmi_c)) if group_sizes_mmi_c else 0.0
    max_g = int(max(group_sizes_mmi_c)) if group_sizes_mmi_c else 0
    ge2_frac = float(np.mean([g >= 2 for g in group_sizes_mmi_c])) if group_sizes_mmi_c else 0.0
    muts_in_ge2_groups = sum(g for g in group_sizes_mmi_c if g >= 2)
    tot_pb_entries = int(phase_b_entered_mat.sum())

    return {
        "num_mutants": M, "num_classes": num_classes, "N": N, "total_alive": total_alive,
        "in_ram_mode": in_ram, "ms_dm": round(ms_dm, 5), "ms_classic": round(ms_classic, 5),
        "total_time_s": round(total_sum_s, 5),
        "stages": {
            "orig_eval":      {"time_s": round(t_orig_s, 5), "pct": round(100.0 * t_orig_s / max(1e-9, total_sum_s), 2)},
            "preproc_cache":  {"time_s": round(t_cache_s, 5), "pct": round(100.0 * t_cache_s / max(1e-9, total_sum_s), 2)},
            "phase_a":        {**st["phase_a"], "time_s": round(st["phase_a"]["time_s"], 5), "pct": round(100.0 * st["phase_a"]["time_s"] / max(1e-9, total_sum_s), 2)},
            "phase_b_killed": {**st["phase_b_killed"], "time_s": round(st["phase_b_killed"]["time_s"], 5), "pct": round(100.0 * st["phase_b_killed"]["time_s"] / max(1e-9, total_sum_s), 2)},
            "phase_b_surv":   {**st["phase_b_surv"], "time_s": round(st["phase_b_surv"]["time_s"], 5), "pct": round(100.0 * st["phase_b_surv"]["time_s"] / max(1e-9, total_sum_s), 2)},
        },
        "phase_b_entered_pairs": tot_pb_entries,
        "phase_b_surv_rate_of_entered_pct": round(100.0 * st["phase_b_surv"]["pairs"] / max(1, tot_pb_entries), 2),
        "sharing_opportunities": {
            "mutants_entering_phase_b": int(len(muts_in_pb)),
            "avg_pb_classes_per_pb_mutant": round(float(np.mean(muts_in_pb)), 2) if len(muts_in_pb) else 0.0,
            "cross_mutant_same_mmi_c_avg_G": round(avg_g, 2),
            "cross_mutant_same_mmi_c_max_G": max_g,
            "cross_mutant_same_mmi_c_ge2_group_frac": round(ge2_frac, 3),
            "cross_mutant_same_mmi_c_ge2_pair_pct": round(100.0 * muts_in_ge2_groups / max(1, tot_pb_entries), 2),
            "cross_mutant_same_c_any_mmi_avg_G": round(float(np.mean(group_sizes_any_c)), 2) if group_sizes_any_c else 0.0,
        },
        "lower_bounds": {
            "actual_eval_inputs": int(total_eval_inputs),
            "vanilla_eval_inputs": int(vanilla_inputs),
            "actual_vs_vanilla_input_pct": round(100.0 * total_eval_inputs / max(1, vanilla_inputs), 3),
            "oracle_order_inputs": int(oracle_order_inputs),
            "oracle_order_extra_input_reduction_pct": round(100.0 * (total_eval_inputs - oracle_order_inputs) / max(1, total_eval_inputs), 2),
            "oracle_order_est_wall_s": round(est_oracle_order_s, 5),
            "oracle_order_max_wall_speedup_over_actual": round(total_sum_s / max(1e-9, est_oracle_order_s), 3),
            "oracle_cert_inputs": int(oracle_cert_inputs),
            "oracle_cert_extra_input_reduction_pct": round(100.0 * (total_eval_inputs - oracle_cert_inputs) / max(1, total_eval_inputs), 2),
            "oracle_cert_est_wall_s": round(est_oracle_cert_s, 5),
            "oracle_cert_max_wall_speedup_over_actual": round(total_sum_s / max(1e-9, est_oracle_cert_s), 3),
            "actual_suffix_flops_pct_of_vanilla": round(100.0 * total_suffix_flops / vanilla_flops, 3),
            "oracle_order_flops_pct_of_vanilla": round(100.0 * oracle_order_flops / vanilla_flops, 3),
            "oracle_cert_flops_pct_of_vanilla": round(100.0 * oracle_cert_flops / vanilla_flops, 3),
        },
        "by_mmi": {str(k): {kk: (round(vv, 5) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in sorted(by_mmi.items())},
        "by_op": {k: {kk: (round(vv, 5) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in sorted(by_op.items())},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["cpu", "gpu"], required=True)
    args = ap.parse_args()

    out = {}
    if args.suite == "cpu":
        torch.set_num_threads(2)
        dev = "cpu"
        configure_precision(torch.device("cpu"), strict_fp32=True)
        # 1. Standard locked configs across ratios
        std_cfgs = [
            ("fcnn-fmnist", 0.0, 42), ("fcnn-fmnist", 0.01, 42), ("fcnn-fmnist", 0.03, 42),
            ("lenet5-mnist", 0.0, 42), ("lenet5-mnist", 0.01, 42),
            ("lenet5-emnist", 0.0, 42), ("lenet5-emnist", 0.01, 42),
            ("rnn-imdb", 0.0, 42), ("rnn-imdb", 0.01, 42),
        ]
        for m_name, r, s in std_cfgs:
            r_tag = "FO" if r == 0.0 else f"r{int(round(r*100))}"
            model, x_te, y_te, nc, _ = rle.load_model_and_data(m_name)
            muts, _ = rle.get_locked_mutants(model, m_name, x_te, y_te, r, s, gen_device="cpu")
            bs = rle.MODEL_BATCH_SIZES[m_name]
            warmup_model(model, x_te, torch.device("cpu"), n=64)
            res = profile_phase_breakdown(model, x_te, y_te, muts, nc, bs, "cpu")
            out[f"std_{m_name}_{r_tag}_s{s}"] = res
            s_st = res["stages"]; lb = res["lower_bounds"]; sh = res["sharing_opportunities"]
            print(f"  [P2 CPU] {m_name:14s} {r_tag:2s} | MS={res['ms_dm']:.3f} | Tot={res['total_time_s']:.3f}s | "
                  f"Orig={s_st['orig_eval']['pct']:4.1f}% Cache={s_st['preproc_cache']['pct']:4.1f}% "
                  f"PhA={s_st['phase_a']['pct']:4.1f}% PhB-Kill={s_st['phase_b_killed']['pct']:4.1f}% PhB-Surv={s_st['phase_b_surv']['pct']:4.1f}% | "
                  f"LB(Ord)={lb['oracle_order_max_wall_speedup_over_actual']:.2f}x LB(Cert)={lb['oracle_cert_max_wall_speedup_over_actual']:.2f}x | G_avg={sh['cross_mutant_same_mmi_c_avg_G']:.1f}")

        # 2. Hard-to-Kill / Low-MS / 100%-Surviving Suites on fcnn-fmnist & lenet5-mnist (varying GF std_dev!)
        for m_name in ("fcnn-fmnist", "lenet5-mnist"):
            model, x_te, y_te, nc, _ = rle.load_model_and_data(m_name)
            bs = rle.MODEL_BATCH_SIZES[m_name]
            for tag, sd in [("tiny_std0.005_allsurv", 0.005), ("low_std0.03_hard", 0.03), ("med_std0.12_mixed", 0.12)]:
                h_muts, _ = generate_mutants(model, x_te, y_te, selection_rate=0.01, num_mutants=40, threshold=0.1, seed=77, device="cpu", first_order=True, std_dev=sd)
                res = profile_phase_breakdown(model, x_te, y_te, h_muts, nc, bs, "cpu")
                out[f"hard_{m_name}_{tag}"] = res
                s_st = res["stages"]; lb = res["lower_bounds"]; sh = res["sharing_opportunities"]
                print(f"  [P2 HARD] {m_name:12s} {tag:22s} | MS={res['ms_dm']:.3f} | Tot={res['total_time_s']:.3f}s | "
                      f"PhB-Surv={s_st['phase_b_surv']['pct']:4.1f}% | LB(Ord)={lb['oracle_order_max_wall_speedup_over_actual']:.2f}x "
                      f"LB(Cert)={lb['oracle_cert_max_wall_speedup_over_actual']:.2f}x | G_avg={sh['cross_mutant_same_mmi_c_avg_G']:.1f}")

        # 3. Scaling N (1k, 5k, 10k) and M (10, 30, 80) on fcnn-fmnist FO
        model, x_te, y_te, nc, _ = rle.load_model_and_data("fcnn-fmnist")
        muts, _ = rle.get_locked_mutants(model, "fcnn-fmnist", x_te, y_te, 0.0, 42, gen_device="cpu")
        for n_sub in (1000, 5000, 10000):
            res = profile_phase_breakdown(model, x_te[:n_sub], y_te[:n_sub], muts[:40], nc, 512, "cpu")
            out[f"scaleN_fcnn-fmnist_N{n_sub}_M40"] = res
        for m_sub in (10, 30, 80):
            res = profile_phase_breakdown(model, x_te, y_te, muts[:m_sub], nc, 512, "cpu")
            out[f"scaleM_fcnn-fmnist_N10000_M{m_sub}"] = res

        atomic_save_json(OUT_DIR / "p2_phaseb_cpu.json", {"results": out, "provenance": {"git": get_git_provenance(ROOT), "env": get_env_provenance(torch.device("cpu"))}})
        print(f"[SAVED] {OUT_DIR / 'p2_phaseb_cpu.json'}")

    else:
        dev = "cuda"
        configure_precision(torch.device("cuda:0"), strict_fp32=True)
        std_cfgs = [
            ("resnet10-cifar10", 0.0, 42), ("resnet10-cifar10", 0.01, 42), ("resnet10-cifar10", 0.03, 42),
            ("mobilenetv2-cifar10", 0.0, 42), ("mobilenetv2-cifar10", 0.01, 42),
            ("vit-cifar10", 0.0, 42), ("vit-cifar10", 0.01, 42),
        ]
        for m_name, r, s in std_cfgs:
            r_tag = "FO" if r == 0.0 else f"r{int(round(r*100))}"
            model, x_te, y_te, nc, _ = rle.load_model_and_data(m_name)
            muts, _ = rle.get_locked_mutants(model, m_name, x_te, y_te, r, s, gen_device="cuda")
            bs = rle.MODEL_BATCH_SIZES[m_name]
            warmup_model(model, x_te, torch.device("cuda:0"), n=min(bs, 128))
            res = profile_phase_breakdown(model, x_te, y_te, muts, nc, bs, "cuda")
            out[f"std_{m_name}_{r_tag}_s{s}"] = res
            s_st = res["stages"]; lb = res["lower_bounds"]; sh = res["sharing_opportunities"]
            print(f"  [P2 GPU] {m_name:20s} {r_tag:2s} | MS={res['ms_dm']:.3f} | Tot={res['total_time_s']:.3f}s | "
                  f"Orig={s_st['orig_eval']['pct']:4.1f}% Cache={s_st['preproc_cache']['pct']:4.1f}% "
                  f"PhA={s_st['phase_a']['pct']:4.1f}% PhB-Kill={s_st['phase_b_killed']['pct']:4.1f}% PhB-Surv={s_st['phase_b_surv']['pct']:4.1f}% | "
                  f"LB(Ord)={lb['oracle_order_max_wall_speedup_over_actual']:.2f}x LB(Cert)={lb['oracle_cert_max_wall_speedup_over_actual']:.2f}x | G_avg={sh['cross_mutant_same_mmi_c_avg_G']:.1f}")

        # Hard-to-kill GPU suite on resnet10-cifar10 & vit-cifar10
        for m_name in ("resnet10-cifar10", "vit-cifar10"):
            model, x_te, y_te, nc, _ = rle.load_model_and_data(m_name)
            bs = rle.MODEL_BATCH_SIZES[m_name]
            for tag, sd in [("tiny_std0.01_allsurv", 0.01), ("low_std0.05_hard", 0.05)]:
                h_muts, _ = generate_mutants(model, x_te, y_te, selection_rate=0.01, num_mutants=30, threshold=0.1, seed=77, device="cuda", first_order=True, std_dev=sd)
                res = profile_phase_breakdown(model, x_te, y_te, h_muts, nc, bs, "cuda")
                out[f"hard_{m_name}_{tag}"] = res
                s_st = res["stages"]; lb = res["lower_bounds"]; sh = res["sharing_opportunities"]
                print(f"  [P2 GPU HARD] {m_name:16s} {tag:22s} | MS={res['ms_dm']:.3f} | Tot={res['total_time_s']:.3f}s | "
                      f"PhB-Surv={s_st['phase_b_surv']['pct']:4.1f}% | LB(Ord)={lb['oracle_order_max_wall_speedup_over_actual']:.2f}x "
                      f"LB(Cert)={lb['oracle_cert_max_wall_speedup_over_actual']:.2f}x | G_avg={sh['cross_mutant_same_mmi_c_avg_G']:.1f}")

        atomic_save_json(OUT_DIR / "p2_phaseb_gpu.json", {"results": out, "provenance": {"git": get_git_provenance(ROOT), "env": get_env_provenance(torch.device("cuda:0"))}})
        print(f"[SAVED] {OUT_DIR / 'p2_phaseb_gpu.json'}")


if __name__ == "__main__":
    main()
