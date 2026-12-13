"""
experiments_v2/mechanism_audit/audit_prefix_reuse.py
Section 9: Deep Prefix Reuse Opportunity Audit across mutation rates
  FO (0.0), 0.5%, 1%, 2%, 3%, 5% (+ 10% where acceptance allows).
Measures:
  - Theoretical hypergeometric P(mmi = l_j) under uniform sampling without replacement
  - Empirical pre-quality-filter vs post-quality-filter first mutated layer distribution
  - Mutant acceptance rate (overall & per operator: GF, WS, NAI, NEB)
  - Number of mutated layers & mutated parameters
  - Node-count-weighted, FLOPs-weighted, and directly measured Latency-weighted prefix reuse
  - Prefix activation cache size (bytes/sample & total MB for N=10k)
  - Memoization overhead & CPU-GPU H2D/D2H transfer cost
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

ROOT = Path("/mnt/sda/ubuntu/lkx/papers/paper_dmt")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "common"))

import run_locked_eval as rle
from lipschitz import SuffixLipschitzOracle
from mutants import _apply_op_to_params, apply_patch_inplace, restore_patch_inplace, eval_accuracy, MutantSpec
from runner import atomic_save_json, configure_precision, get_env_provenance, get_git_provenance


def hypergeom_mmi_probs(mutable_nodes: List[tuple], sample_size: int) -> Dict[int, float]:
    """Exact theoretical P(earliest mutated node == node_idx) under uniform without-replacement sampling."""
    U = sum(units for _, _, units in mutable_nodes)
    k = min(sample_size, U)
    denom = math.comb(U, k)
    probs = {}
    cum_before = 0
    for node_idx, _, units in mutable_nodes:
        rem_before = U - cum_before
        rem_after = U - (cum_before + units)
        c_before = math.comb(rem_before, k) if rem_before >= k else 0
        c_after = math.comb(rem_after, k) if rem_after >= k else 0
        probs[int(node_idx)] = float((c_before - c_after) / denom)
        cum_before += units
    return probs


@torch.no_grad()
def measure_layer_latencies_and_cache(model, x_sample: torch.Tensor, device: str, reps: int = 8):
    """Measures cumulative prefix latency, suffix latency, node FLOPs, and cache bytes/sample per node."""
    model.eval().to(device)
    dev_is_cuda = device.startswith("cuda")
    x_dev = x_sample.to(device)
    bs = x_sample.size(0)
    oracle = SuffixLipschitzOracle(model, x_sample[:2].to(device))

    # Warmup
    for _ in range(3):
        _ = model(x_dev)
    if dev_is_cuda:
        torch.cuda.synchronize()

    # Full forward latency
    t0 = time.perf_counter()
    for _ in range(reps):
        _ = model(x_dev)
    if dev_is_cuda:
        torch.cuda.synchronize()
    full_lat = (time.perf_counter() - t0) / reps

    # Per-node prefix latency, suffix latency, and H2D/D2H transfer cost for boundary K = memo_boundary(mmi)
    node_stats = {}
    total_flops = sum(oracle.node_flops.values()) if oracle.node_flops else 1.0
    n_nodes = model.num_nodes
    for mmi in [ni for ni, _, _ in model.mutable_nodes]:
        K = model.memo_boundary(mmi)
        # Prefix FLOPs = sum of FLOPs for nodes strictly before mmi
        pfx_flops = sum(oracle.node_flops[j] for j in range(mmi))
        flops_reuse = float(pfx_flops / max(1e-9, total_flops))
        node_reuse = float(mmi / max(1, n_nodes))

        # Measure boundary cache size & suffix latency
        if mmi == 0:
            b_acts_dev = {-1: x_dev}
            bytes_per_sample = int(x_sample[0].numel() * 4)
            suf_lat = full_lat
            h2d_lat = 0.0
            d2h_lat = 0.0
        else:
            acts_all = model.forward_prefix(x_dev, max(K))
            b_acts_dev = {k: (x_dev if k == -1 else acts_all[k]) for k in K}
            bytes_per_sample = sum(int(t[0].numel() * t.element_size()) for t in b_acts_dev.values())

            # Measure suffix latency (on-device, no transfer)
            if dev_is_cuda:
                torch.cuda.synchronize()
            ts0 = time.perf_counter()
            for _ in range(reps):
                _ = model.forward_suffix(mmi, b_acts_dev)
            if dev_is_cuda:
                torch.cuda.synchronize()
            suf_lat = (time.perf_counter() - ts0) / reps

            # Measure D2H + H2D transfer cost if CUDA
            if dev_is_cuda:
                torch.cuda.synchronize()
                td0 = time.perf_counter()
                for _ in range(reps):
                    b_cpu = {k: v.cpu() for k, v in b_acts_dev.items()}
                torch.cuda.synchronize()
                d2h_lat = (time.perf_counter() - td0) / reps

                th0 = time.perf_counter()
                for _ in range(reps):
                    _ = {k: v.to(device) for k, v in b_cpu.items()}
                torch.cuda.synchronize()
                h2d_lat = (time.perf_counter() - th0) / reps
            else:
                d2h_lat = 0.0
                h2d_lat = 0.0

        lat_reuse = max(0.0, float(1.0 - suf_lat / max(1e-9, full_lat)))
        node_stats[int(mmi)] = {
            "mmi": int(mmi),
            "boundary_K": list(K),
            "node_reuse_frac": round(node_reuse, 4),
            "flops_reuse_frac": round(flops_reuse, 4),
            "latency_reuse_frac": round(lat_reuse, 4),
            "full_lat_ms": round(full_lat * 1000.0, 4),
            "suffix_lat_ms": round(suf_lat * 1000.0, 4),
            "d2h_ms": round(d2h_lat * 1000.0, 4),
            "h2d_ms": round(h2d_lat * 1000.0, 4),
            "cache_bytes_per_sample": int(bytes_per_sample),
            "cache_mb_10k": round(bytes_per_sample * 10000 / (1024 ** 2), 2),
        }
    return node_stats, float(full_lat * 1000.0), float(total_flops)


@torch.no_grad()
def audit_model_prefix(
    m_name: str,
    ratios: List[float],
    device: str,
    n_candidates: int = 120,
    seed: int = 42,
):
    print(f"\n=== Section 9 Prefix Reuse Audit: {m_name} ({device}) ===")
    model, x_te, y_te, nc, ckpt = rle.load_model_and_data(m_name)
    dev = torch.device(device)
    configure_precision(dev, strict_fp32=True)
    model.eval().to(device)
    bs = rle.MODEL_BATCH_SIZES[m_name]

    orig_acc = eval_accuracy(model, x_te, y_te, batch_size=bs, device=device)
    acc_lb = orig_acc * 0.9
    acc_ub = orig_acc * 1.1

    node_stats, full_lat_ms, total_flops = measure_layer_latencies_and_cache(
        model, x_te[:bs], device=device
    )

    pool = []
    for node_idx, _, units in model.mutable_nodes:
        for u in range(units):
            pool.append((node_idx, u))
    U = len(pool)
    first_mutable = model.mutable_nodes[0][0]
    ops = ["gf", "ws", "nai", "neb"]

    ratio_reports = []
    for ratio in ratios:
        fo = (ratio == 0.0)
        sample_size = 1 if fo else max(1, int(ratio * U))
        theo_probs = hypergeom_mmi_probs(model.mutable_nodes, sample_size)

        py_rng = random.Random(seed)
        np_rng = np.random.default_rng(seed)

        pre_mmi = []
        post_mmi = []
        pre_n_layers = []
        post_n_layers = []
        pre_n_params = []
        post_n_params = []
        op_attempts = {op: 0 for op in ops}
        op_accepted = {op: 0 for op in ops}
        op_post_mmi = {op: [] for op in ops}

        # Evaluate n_candidates candidate tuples x 4 ops (capped at 160 evaluations per ratio for speed)
        n_tuples = max(10, n_candidates // 4)
        for _ in range(n_tuples):
            targets = py_rng.sample(pool, min(sample_size, U))
            by_layer: Dict[int, List[int]] = {}
            for ni, u in targets:
                by_layer.setdefault(ni, []).append(u)
            mmi = min(by_layer.keys())
            n_mut_layers = len(by_layer)

            for op in ops:
                patches = {}
                n_params = 0
                for ni, us in by_layer.items():
                    mod, kind = model.get_mutable_module(ni)
                    _, new_p = _apply_op_to_params(mod, kind, us, op, np_rng, std_dev=0.5)
                    patches[ni] = new_p
                    for _, (_, vals) in new_p.items():
                        n_params += int(vals.size)

                op_attempts[op] += 1
                pre_mmi.append(mmi)
                pre_n_layers.append(n_mut_layers)
                pre_n_params.append(n_params)

                backup = apply_patch_inplace(model, patches, device=device)
                m_acc = eval_accuracy(model, x_te, y_te, batch_size=bs, device=device)
                restore_patch_inplace(model, backup)

                if acc_lb <= m_acc <= acc_ub:
                    op_accepted[op] += 1
                    post_mmi.append(mmi)
                    post_n_layers.append(n_mut_layers)
                    post_n_params.append(n_params)
                    op_post_mmi[op].append(mmi)

        def _summarize_mmis(mmi_list):
            if not mmi_list:
                return None
            dist = {}
            for ni, _, _ in model.mutable_nodes:
                dist[str(ni)] = round(sum(1 for x in mmi_list if x == ni) / len(mmi_list), 4)
            return {
                "count": len(mmi_list),
                "first_layer_hit_rate": round(sum(1 for x in mmi_list if x == first_mutable) / len(mmi_list), 4),
                "mean_mmi": round(float(np.mean(mmi_list)), 3),
                "mmi_dist": dist,
                "node_weighted_prefix_reuse": round(float(np.mean([node_stats[x]["node_reuse_frac"] for x in mmi_list])), 4),
                "flops_weighted_prefix_reuse": round(float(np.mean([node_stats[x]["flops_reuse_frac"] for x in mmi_list])), 4),
                "latency_weighted_prefix_reuse": round(float(np.mean([node_stats[x]["latency_reuse_frac"] for x in mmi_list])), 4),
                "mean_cache_mb_10k": round(float(np.mean([node_stats[x]["cache_mb_10k"] for x in mmi_list])), 2),
            }

        tot_att = sum(op_attempts.values())
        tot_acc = sum(op_accepted.values())
        rec = {
            "ratio": ratio,
            "ratio_tag": "FO" if fo else f"{ratio*100:.1f}%",
            "sample_size_units": sample_size,
            "total_mutable_units": U,
            "theoretical_first_layer_hit": round(theo_probs[first_mutable], 4),
            "theoretical_mmi_dist": {str(k): round(v, 4) for k, v in theo_probs.items()},
            "overall_acceptance_rate": round(tot_acc / max(1, tot_att), 4),
            "per_op_acceptance_rate": {op: round(op_accepted[op] / max(1, op_attempts[op]), 4) for op in ops},
            "pre_filter": _summarize_mmis(pre_mmi),
            "post_filter": _summarize_mmis(post_mmi),
            "pre_mean_mut_layers": round(float(np.mean(pre_n_layers)), 3) if pre_n_layers else None,
            "post_mean_mut_layers": round(float(np.mean(post_n_layers)), 3) if post_n_layers else None,
            "pre_mean_mut_params": round(float(np.mean(pre_n_params)), 1) if pre_n_params else None,
            "post_mean_mut_params": round(float(np.mean(post_n_params)), 1) if post_n_params else None,
        }
        ratio_reports.append(rec)
        post_hit = rec["post_filter"]["first_layer_hit_rate"] if rec["post_filter"] else None
        post_flp = rec["post_filter"]["flops_weighted_prefix_reuse"] if rec["post_filter"] else None
        post_lat = rec["post_filter"]["latency_weighted_prefix_reuse"] if rec["post_filter"] else None
        print(
            f"  {rec['ratio_tag']:>5s} (k={sample_size:3d}/{U:4d}) | acc_rate={rec['overall_acceptance_rate']:5.2f} | "
            f"P0(theo={rec['theoretical_first_layer_hit']:.3f}, pre={rec['pre_filter']['first_layer_hit_rate']:.3f}, "
            f"post={post_hit}) | reuse_post(FLOPs={post_flp}, Lat={post_lat})"
        )

    return {
        "model": m_name,
        "device": device,
        "orig_acc": round(orig_acc, 5),
        "total_mutable_units": U,
        "mutable_nodes": [{"node_idx": int(ni), "kind": kind, "units": int(u)} for ni, kind, u in model.mutable_nodes],
        "full_lat_ms": round(full_lat_ms, 4),
        "total_flops": float(total_flops),
        "node_stats": node_stats,
        "ratios": ratio_reports,
        "provenance": {"git": get_git_provenance(ROOT), "env": get_env_provenance(dev)},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="*", default=[
        "fcnn-fmnist", "lenet5-mnist", "rnn-imdb",
        "mobilenetv2-cifar10", "resnet10-cifar10", "vit-cifar10",
    ])
    parser.add_argument("--device-map", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--candidates", type=int, default=120)
    args = parser.parse_args()

    ratios = [0.0, 0.005, 0.01, 0.02, 0.03, 0.05]
    out_dir = ROOT / "experiments_v2" / "mechanism_audit" / "prefix_reuse"
    out_dir.mkdir(parents=True, exist_ok=True)

    for m in args.models:
        if args.device_map == "auto":
            dev = "cuda" if (torch.cuda.is_available() and m in ("mobilenetv2-cifar10", "resnet10-cifar10", "vit-cifar10")) else "cpu"
        else:
            dev = args.device_map
        res = audit_model_prefix(m, ratios, dev, n_candidates=args.candidates)
        atomic_save_json(out_dir / f"{m}_{dev}.json", res)


if __name__ == "__main__":
    main()
