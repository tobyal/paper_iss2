"""
experiments_v2/mechanism_audit/audit_witness_distribution.py
Section 10: Comprehensive First-Witness Distribution & 9-Ordering Comparison.
Computes exact Vanilla Kill Matrix K [M, N] once per (model, ratio), then replays ALL 9 orderings
exactly (zero approximation!) across K = 1, 2, 4, 8, 16, 28, 32, 64, 128:
  1. Original dataset order
  2. Random order (mean over 5 seeds)
  3. Raw logit margin (z_1 - z_2, ascending)
  4. Softmax probability margin (p_1 - p_2, ascending)
  5. Predictive entropy (-sum p log p, descending)
  6. Max softmax confidence (p_1, ascending)
  7. Normalized logit margin ((z_1 - z_2) / ||z||_2, ascending)
  8. Penultimate feature distance to class centroid (L2, descending)
  9. Oracle ordering (theoretical lower bound)

Reports BOTH:
  - Conditioned on killed (m, c) pairs (Median, P90, P95, P99, Mean relative rank, Discovery@K)
  - Unconditional ALL (m, c) pairs INCLUDING full verification cost of surviving classes!
  - Breakdown by mutation operator (GF, WS, NAI, NEB) and mutant strength (killed-class fraction)!
"""
import argparse
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path("/mnt/sda/ubuntu/lkx/papers/paper_dmt")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "common"))

import run_locked_eval as rle
from baselines import run_vanilla
from runner import atomic_save_json, configure_precision, get_env_provenance, get_git_provenance

K_LIST = [1, 2, 4, 8, 16, 28, 32, 64, 128]


@torch.no_grad()
def extract_orig_scores_and_penult(model, x_test: torch.Tensor, y_test: torch.Tensor, num_classes: int, batch_size: int, device: str):
    model.eval().to(device)
    n = x_test.size(0)
    penult_node = model.num_nodes - 2
    logits_list = []
    penult_list = []
    for s in range(0, n, batch_size):
        xb = x_test[s: s + batch_size].to(device)
        if penult_node >= 0:
            acts = model.forward_prefix(xb, model.num_nodes - 1)
            z = acts[model.num_nodes - 1].cpu()
            h = acts[penult_node].cpu()
            if h.ndim > 2:
                h = h.reshape(h.size(0), -1)
            penult_list.append(h)
        else:
            z = model(xb).cpu()
            penult_list.append(xb.cpu().reshape(xb.size(0), -1))
        logits_list.append(z)

    logits = torch.cat(logits_list, dim=0)
    penult = torch.cat(penult_list, dim=0)
    probs = F.softmax(logits, dim=1)

    z_top2 = torch.topk(logits, 2, dim=1).values
    raw_margin = (z_top2[:, 0] - z_top2[:, 1]).numpy()

    p_top2 = torch.topk(probs, 2, dim=1).values
    softmax_margin = (p_top2[:, 0] - p_top2[:, 1]).numpy()
    max_conf = p_top2[:, 0].numpy()

    entropy = -(probs * torch.log(torch.clamp(probs, min=1e-12))).sum(dim=1).numpy()
    z_norm = torch.norm(logits, dim=1).numpy()
    norm_margin = raw_margin / np.maximum(z_norm, 1e-8)

    # Penultimate feature L2 distance from per-class alive centroid
    orig_preds = logits.argmax(dim=1)
    correct_np = (orig_preds == y_test).numpy()
    y_np = y_test.numpy()
    feat_dist = np.zeros(n, dtype=np.float32)
    for c in range(num_classes):
        idx = np.where(correct_np & (y_np == c))[0]
        if len(idx) > 0:
            hc = penult[idx]
            centroid = hc.mean(dim=0, keepdim=True)
            feat_dist[idx] = torch.norm(hc - centroid, dim=1).numpy()

    return {
        "correct_np": correct_np,
        "raw_margin": raw_margin,
        "softmax_margin": softmax_margin,
        "entropy": entropy,
        "max_conf": max_conf,
        "norm_margin": norm_margin,
        "feat_dist": feat_dist,
    }


def evaluate_ordering(
    K_mat: np.ndarray,
    y_np: np.ndarray,
    correct_np: np.ndarray,
    num_classes: int,
    class_orders: List[np.ndarray],
    raw_margin: np.ndarray,
    mut_ops: List[str],
    is_oracle: bool = False,
):
    """Exact evaluation of witness ranks and verification costs for a given per-class ordering."""
    M = K_mat.shape[0]
    killed_ranks = []           # 1-based rank of first witness for killed (m, c)
    killed_rel_ranks = []       # rank / n_alive_c for killed (m, c)
    killed_first_margins = []   # raw margin of first witness
    all_eval_counts = []        # inputs evaluated for EVERY (m, c) (surviving = full n_alive_c!)
    all_class_lens = []
    surviving_eval_counts = []
    killed_eval_counts = []
    kill_fractions = []

    op_killed_ranks: Dict[str, List[int]] = {op: [] for op in set(mut_ops)}
    op_all_eval: Dict[str, List[int]] = {op: [] for op in set(mut_ops)}
    op_all_tot: Dict[str, List[int]] = {op: [] for op in set(mut_ops)}

    # Pre-split per class
    for m in range(M):
        op = mut_ops[m]
        km = K_mat[m]
        for c in range(num_classes):
            ord_idx = class_orders[c]
            nc_alive = len(ord_idx)
            if nc_alive == 0:
                continue
            hits = km[ord_idx]
            all_class_lens.append(nc_alive)
            op_all_tot[op].append(nc_alive)
            n_hits = int(hits.sum())
            kill_fractions.append(n_hits / nc_alive)

            if n_hits > 0:
                if is_oracle:
                    first_pos = 1
                    first_global = ord_idx[np.argmax(hits)]
                else:
                    first_0 = int(np.argmax(hits))
                    first_pos = first_0 + 1
                    first_global = ord_idx[first_0]
                killed_ranks.append(first_pos)
                killed_rel_ranks.append(first_pos / nc_alive)
                killed_first_margins.append(float(raw_margin[first_global]))
                all_eval_counts.append(first_pos)
                killed_eval_counts.append(first_pos)
                op_killed_ranks[op].append(first_pos)
                op_all_eval[op].append(first_pos)
            else:
                # Surviving class MUST verify 100% of alive inputs!
                all_eval_counts.append(nc_alive)
                surviving_eval_counts.append(nc_alive)
                op_all_eval[op].append(nc_alive)

    kr = np.array(killed_ranks, dtype=np.float64)
    krel = np.array(killed_rel_ranks, dtype=np.float64)
    ae = np.array(all_eval_counts, dtype=np.float64)
    al = np.array(all_class_lens, dtype=np.float64)

    n_pairs = len(all_class_lens)
    n_killed = len(killed_ranks)
    n_surv = len(surviving_eval_counts)
    total_possible_evals = float(al.sum())
    total_actual_evals = float(ae.sum())
    surv_cost = float(np.sum(surviving_eval_counts))
    killed_cost = float(np.sum(killed_eval_counts))

    at_k = {}
    for k in K_LIST:
        disc_killed = float(np.mean(kr <= k)) if n_killed > 0 else 0.0
        # Unresolved ratio@K across ALL (m, c) pairs = pairs NOT killed within top-K
        n_resolved_k = int(np.sum(kr <= k)) if n_killed > 0 else 0
        unresolved_all = float((n_pairs - n_resolved_k) / max(1, n_pairs))
        # Evaluated inputs up to K + remaining tail cost for unresolved pairs
        eval_up_to_k = float(np.sum(np.minimum(ae, k)))
        rem_verif_cost = float(np.sum(np.maximum(0.0, ae - k)))
        at_k[str(k)] = {
            "discovery_rate_killed": round(disc_killed, 4),
            "unresolved_pair_ratio_all": round(unresolved_all, 4),
            "eval_frac_up_to_k": round(eval_up_to_k / max(1.0, total_possible_evals), 5),
            "remaining_verif_cost_frac": round(rem_verif_cost / max(1.0, total_possible_evals), 5),
        }

    by_op = {}
    for op in sorted(op_all_tot.keys()):
        r_op = np.array(op_killed_ranks[op], dtype=np.float64)
        by_op[op] = {
            "n_pairs": len(op_all_tot[op]),
            "n_killed": len(r_op),
            "killed_frac": round(len(r_op) / max(1, len(op_all_tot[op])), 4),
            "median_rank_killed": round(float(np.median(r_op)), 2) if len(r_op) > 0 else None,
            "p95_rank_killed": round(float(np.percentile(r_op, 95)), 2) if len(r_op) > 0 else None,
            "eval_input_frac_all": round(float(np.sum(op_all_eval[op]) / max(1, np.sum(op_all_tot[op]))), 5),
        }

    return {
        "n_pairs": n_pairs,
        "n_killed_pairs": n_killed,
        "n_surviving_pairs": n_surv,
        "killed_pair_fraction": round(n_killed / max(1, n_pairs), 4),
        "killed_conditioned": {
            "median_rank": round(float(np.median(kr)), 2) if n_killed > 0 else None,
            "p90_rank": round(float(np.percentile(kr, 90)), 2) if n_killed > 0 else None,
            "p95_rank": round(float(np.percentile(kr, 95)), 2) if n_killed > 0 else None,
            "p99_rank": round(float(np.percentile(kr, 99)), 2) if n_killed > 0 else None,
            "mean_rank": round(float(np.mean(kr)), 2) if n_killed > 0 else None,
            "mean_rel_rank": round(float(np.mean(krel)), 5) if n_killed > 0 else None,
            "median_first_witness_margin": round(float(np.median(killed_first_margins)), 4) if n_killed > 0 else None,
        },
        "all_pairs_cost": {
            "total_possible_evals": int(total_possible_evals),
            "total_actual_evals": int(total_actual_evals),
            "evaluated_input_fraction": round(total_actual_evals / max(1.0, total_possible_evals), 5),
            "killed_pairs_eval_share": round(killed_cost / max(1.0, total_actual_evals), 4),
            "surviving_pairs_eval_share": round(surv_cost / max(1.0, total_actual_evals), 4),
        },
        "at_K": at_k,
        "by_operator": by_op,
    }


def run_witness_audit_for_config(m_name: str, ratio: float, seed: int, device: str, out_dir: Path):
    r_tag = "FO" if ratio == 0.0 else f"r{ratio:.3g}"
    out_path = out_dir / f"{m_name}_{r_tag}_s{seed}.json"
    print(f"\n=== Section 10 Witness Audit: {m_name} | {r_tag} | s{seed} | {device} ===")

    dev = torch.device(device)
    configure_precision(dev, strict_fp32=True)
    model, x_te, y_te, nc, _ = rle.load_model_and_data(m_name)
    mutants, _ = rle.get_locked_mutants(model, m_name, x_te, y_te, ratio, seed, gen_device=device)
    bs = rle.MODEL_BATCH_SIZES[m_name]
    y_np = y_te.numpy()

    van = run_vanilla(model, x_te, y_te, mutants, nc, batch_size=bs, device=device, return_kill_matrix=True)
    scores = extract_orig_scores_and_penult(model, x_te, y_te, nc, bs, device)
    correct_np = scores["correct_np"]
    mut_ops = [m.op for m in mutants]

    def _build_orders(score_arr: np.ndarray, descending: bool = False):
        out = []
        for c in range(nc):
            idx = np.where(correct_np & (y_np == c))[0]
            if len(idx) > 1:
                vals = -score_arr[idx] if descending else score_arr[idx]
                idx = idx[np.argsort(vals, kind="mergesort")]
            out.append(idx)
        return out

    orderings = {
        "Original": [np.where(correct_np & (y_np == c))[0] for c in range(nc)],
        "RawLogitMargin": _build_orders(scores["raw_margin"], descending=False),
        "SoftmaxMargin": _build_orders(scores["softmax_margin"], descending=False),
        "PredictiveEntropy": _build_orders(scores["entropy"], descending=True),
        "MaxConfidence": _build_orders(scores["max_conf"], descending=False),
        "NormalizedMargin": _build_orders(scores["norm_margin"], descending=False),
        "PenultFeatureDist": _build_orders(scores["feat_dist"], descending=True),
    }

    results = {}
    for name, c_ord in orderings.items():
        results[name] = evaluate_ordering(van.kill_matrix, y_np, correct_np, nc, c_ord, scores["raw_margin"], mut_ops)

    # Random order averaged across 5 seeds
    rand_runs = []
    for rseed in range(5):
        rng = np.random.default_rng(1000 + rseed)
        c_ord = []
        for c in range(nc):
            idx = np.where(correct_np & (y_np == c))[0]
            c_ord.append(idx[rng.permutation(len(idx))] if len(idx) > 1 else idx)
        rand_runs.append(evaluate_ordering(van.kill_matrix, y_np, correct_np, nc, c_ord, scores["raw_margin"], mut_ops))
    # Average key scalar fields for Random while preserving seed 0 full breakdown
    rand_agg = rand_runs[0]
    rand_agg["killed_conditioned"]["median_rank"] = round(float(np.mean([r["killed_conditioned"]["median_rank"] for r in rand_runs if r["killed_conditioned"]["median_rank"] is not None])), 2)
    rand_agg["killed_conditioned"]["p95_rank"] = round(float(np.mean([r["killed_conditioned"]["p95_rank"] for r in rand_runs if r["killed_conditioned"]["p95_rank"] is not None])), 2)
    rand_agg["all_pairs_cost"]["evaluated_input_fraction"] = round(float(np.mean([r["all_pairs_cost"]["evaluated_input_fraction"] for r in rand_runs])), 5)
    for k in K_LIST:
        ks = str(k)
        rand_agg["at_K"][ks]["discovery_rate_killed"] = round(float(np.mean([r["at_K"][ks]["discovery_rate_killed"] for r in rand_runs])), 4)
        rand_agg["at_K"][ks]["unresolved_pair_ratio_all"] = round(float(np.mean([r["at_K"][ks]["unresolved_pair_ratio_all"] for r in rand_runs])), 4)
    results["Random(5-seed)"] = rand_agg

    # Oracle lower bound
    results["Oracle"] = evaluate_ordering(
        van.kill_matrix, y_np, correct_np, nc, orderings["RawLogitMargin"], scores["raw_margin"], mut_ops, is_oracle=True
    )

    for name in ["Original", "Random(5-seed)", "RawLogitMargin", "SoftmaxMargin", "PredictiveEntropy", "MaxConfidence", "NormalizedMargin", "PenultFeatureDist", "Oracle"]:
        r = results[name]
        kc = r["killed_conditioned"]
        ac = r["all_pairs_cost"]
        print(
            f"  {name:<18s} | killed_med={str(kc['median_rank']):>6s} p95={str(kc['p95_rank']):>6s} | "
            f"Disc@28={r['at_K']['28']['discovery_rate_killed']:.3f} | "
            f"EvalFrac(all)={ac['evaluated_input_fraction']:.4f} (surv_share={ac['surviving_pairs_eval_share']:.2f})"
        )

    payload = {
        "model": m_name,
        "ratio": ratio,
        "ratio_tag": r_tag,
        "seed": seed,
        "ms_dm": float(van.ms_dm),
        "ms_classic": float(van.ms_classic),
        "num_mutants": len(mutants),
        "num_classes": nc,
        "orderings": results,
        "provenance": {"git": get_git_provenance(ROOT), "env": get_env_provenance(dev)},
    }
    atomic_save_json(out_path, payload)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device-filter", choices=["all", "cpu", "cuda"], default="all")
    args = parser.parse_args()

    specs = [
        ("fcnn-fmnist",         0.0,  42, "cpu"),
        ("fcnn-fmnist",         0.03, 42, "cpu"),
        ("lenet5-mnist",        0.0,  42, "cpu"),
        ("lenet5-mnist",        0.01, 42, "cpu"),
        ("lenet5-mnist",        0.03, 42, "cpu"),
        ("rnn-imdb",            0.0,  42, "cpu"),
        ("rnn-imdb",            0.03, 42, "cpu"),
        ("mobilenetv2-cifar10", 0.0,  42, "cuda"),
        ("mobilenetv2-cifar10", 0.01, 42, "cuda"),
        ("resnet10-cifar10",    0.0,  42, "cuda"),
        ("resnet10-cifar10",    0.01, 42, "cuda"),
        ("vit-cifar10",         0.0,  42, "cuda"),
        ("vit-cifar10",         0.01, 42, "cuda"),
    ]
    out_dir = ROOT / "experiments_v2" / "mechanism_audit" / "witness_dist"
    out_dir.mkdir(parents=True, exist_ok=True)
    for m, r, s, d in specs:
        if d == "cuda" and not torch.cuda.is_available():
            d = "cpu"
        if args.device_filter != "all" and d != args.device_filter:
            continue
        run_witness_audit_for_config(m, r, s, d, out_dir)


if __name__ == "__main__":
    main()
