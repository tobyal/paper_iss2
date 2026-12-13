"""
First-Principles Empirical Bottleneck Audit for DNN Mutation Testing Acceleration.
Measures across 4 diverse architectures (FCNN, LeNet5, ResNet10, RNN) and selection ratios (FO, 1%, 3%, 5%):
  B1: Prefix-collapse (mmi distribution -> theoretical ceiling of Mure prefix memoization)
  B2: Dead-input waste (|T \ T^+| / |T|) & Boundary-first witness rank for killed classes
  B3: Exact zero-delta absorption rate at earliest mutated layer mmi
  B4: Certified Lipschitz survival pruning rate (0.0000% false-negative verification!)
"""
import json
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_dmt/src")
from datasets import load_dataset
from models import build_model, LinearReluNode, ConvReluNode
from mutants import generate_mutants, apply_patch_inplace, restore_patch_inplace
from lipschitz import SuffixLipschitzOracle

CKPT_DIR = "/mnt/sda/ubuntu/lkx/papers/paper_dmt/checkpoints"
OUT_DIR = "/mnt/sda/ubuntu/lkx/papers/paper_dmt/results"
os.makedirs(OUT_DIR, exist_ok=True)


@torch.no_grad()
def audit_model(model_name: str, ratios=(0.0, 0.01, 0.03, 0.05), num_mutants=80, device="cuda"):
    ckpt = torch.load(os.path.join(CKPT_DIR, f"{model_name}_s42.pt"), map_location="cpu", weights_only=False)
    x_tr, y_tr, x_te, y_te, num_classes = load_dataset(ckpt["dataset"])
    model = build_model(model_name, num_classes)
    model.load_state_dict(ckpt["state_dict"])
    model.eval().to(device)

    # Original model full activations (batched) & predictions
    N = x_te.size(0)
    orig_logits_list = []
    for s in range(0, N, 512):
        orig_logits_list.append(model(x_te[s:s + 512].to(device)).cpu())
    orig_logits = torch.cat(orig_logits_list, dim=0)
    orig_preds = orig_logits.argmax(dim=1)
    correct_mask = (orig_preds == y_te)
    dead_frac = 1.0 - correct_mask.float().mean().item()

    # Exact normalized penultimate margin & raw logit margin on T^+
    oracle = SuffixLipschitzOracle(model.cpu(), x_te[:2])
    model.to(device)
    norm_margins = oracle.compute_normalized_margins(orig_logits, y_te)  # (N,)
    # Raw logit margin
    z_y = orig_logits[torch.arange(N), y_te]
    z_tmp = orig_logits.clone()
    z_tmp[torch.arange(N), y_te] = -1e9
    raw_margins = z_y - z_tmp.max(dim=1).values

    # Sort T^+ per class by ascending margin (boundary-first!)
    pos_idx = torch.where(correct_mask)[0]
    class_sorted_idx = {}
    for c in range(num_classes):
        ci = pos_idx[y_te[pos_idx] == c]
        order = torch.argsort(raw_margins[ci])
        class_sorted_idx[c] = ci[order]

    # Precompute original activations on T^+ (for models where it fits in RAM; for large feature maps compute per-batch)
    print(f"\n==================== AUDIT: {model_name} (N={N}, C={num_classes}, Acc={1-dead_frac:.4f}, Dead={dead_frac*100:.2f}%) ====================")
    print(f"Mutable nodes: {model.mutable_nodes} (total={model.total_mutable_neurons})")
    print(f"Suffix Lipschitz to penult: { {k: round(v, 3) if v < 1e9 else 'inf' for k, v in oracle.suffix_to_penult.items()} }")

    summary = {
        "model": model_name,
        "N": N,
        "C": num_classes,
        "test_acc": 1.0 - dead_frac,
        "dead_input_frac": dead_frac,
        "mutable_nodes": model.mutable_nodes,
        "ratios": {},
    }

    for r in ratios:
        first_order = (r == 0.0)
        tag = "FO" if first_order else f"{int(r*100)}%"
        mutants, mstats = generate_mutants(
            model, x_te, y_te,
            selection_rate=max(r, 0.01),
            num_mutants=num_mutants,
            threshold=0.1,
            seed=42,
            device=device,
            first_order=first_order,
            max_attempts=1500,
        )
        if len(mutants) == 0:
            print(f"  [{tag}] 0 mutants generated")
            continue

        # B1: mmi distribution
        mmis = [m.mmi for m in mutants]
        first_mutable = model.mutable_nodes[0][0]
        early_mmi_frac = sum(1 for x in mmis if x == first_mutable) / len(mmis)
        # Approximate Mure prefix fraction = fraction of mutable nodes strictly before mmi
        mut_node_ids = [ni for ni, _, _ in model.mutable_nodes]
        avg_prefix_nodes_frac = np.mean([sum(1 for ni in mut_node_ids if ni < m.mmi) / len(mut_node_ids) for m in mutants])

        # Evaluate exact kill matrix on T^+ and measure B2 (witness rank), B3 (zero delta), B4 (certified survival)
        witness_ranks = []
        witness_rel_ranks = []
        killed_class_total = 0
        total_class_pairs = 0
        zero_delta_fracs = []
        cert_surv_fracs = []
        cert_false_negatives = 0
        single_layer_mutants = 0

        # Sample up to 40 mutants for detailed per-input audit
        audit_muts = mutants[:min(40, len(mutants))]

        # Cache original activations on T^+ (only for models with manageable memory)
        pos_x = x_te[pos_idx]
        pos_y = y_te[pos_idx]
        pos_norm_m = norm_margins[pos_idx]
        n_pos = pos_x.size(0)

        # Precompute original node activations for all mutable nodes on T^+ (on CPU float32)
        orig_acts_pos = {}
        for s in range(0, n_pos, 512):
            acts_b = model.forward_all(pos_x[s:s + 512].to(device))
            for k, v in acts_b.items():
                if k not in orig_acts_pos:
                    orig_acts_pos[k] = []
                orig_acts_pos[k].append(v.cpu())
        for k in list(orig_acts_pos.keys()):
            orig_acts_pos[k] = torch.cat(orig_acts_pos[k], dim=0)

        # Build index map from original global index -> pos index
        global_to_pos = torch.full((N,), -1, dtype=torch.long)
        global_to_pos[pos_idx] = torch.arange(n_pos)
        class_sorted_pos = {c: global_to_pos[class_sorted_idx[c]] for c in range(num_classes)}

        for m in audit_muts:
            backup = apply_patch_inplace(model, m.patches, device=device)
            # Run exact mutated model on T^+
            m_logits_list = []
            # Also capture mutated output at m.mmi if single-layer mutant
            is_single_layer = (len(m.mutated_layers) == 1)
            mmi = m.mmi
            mmi_deltas_norm = []
            mmi_zero_count = 0

            for s in range(0, n_pos, 512):
                xb = pos_x[s:s + 512].to(device)
                acts_m = model.forward_all(xb)
                m_logits_list.append(acts_m[model.num_nodes - 1].cpu())
                if is_single_layer:
                    d_mmi = acts_m[mmi].cpu() - orig_acts_pos[mmi][s:s + 512]
                    d_flat = d_mmi.reshape(d_mmi.size(0), -1)
                    norms = torch.linalg.vector_norm(d_flat, ord=2, dim=1)
                    mmi_deltas_norm.append(norms)
                    mmi_zero_count += (norms == 0.0).sum().item()

            restore_patch_inplace(model, backup)
            m_logits = torch.cat(m_logits_list, dim=0)
            m_preds = m_logits.argmax(dim=1)
            killed_pos = (m_preds != pos_y)  # bool (n_pos,)

            # B2: witness rank per class
            for c in range(num_classes):
                total_class_pairs += 1
                sidx = class_sorted_pos[c]
                if len(sidx) == 0:
                    continue
                k_c = killed_pos[sidx]
                if k_c.any():
                    killed_class_total += 1
                    first_pos = int(torch.where(k_c)[0][0].item()) + 1
                    witness_ranks.append(first_pos)
                    witness_rel_ranks.append(first_pos / len(sidx))

            # B3 & B4: zero-delta & certified survival on single-layer mutants (non-last-layer)
            if is_single_layer and mmi < model.num_nodes - 1:
                single_layer_mutants += 1
                d_norms = torch.cat(mmi_deltas_norm, dim=0)
                zero_delta_fracs.append(mmi_zero_count / n_pos)

                # Tighter bound: if next layer is Linear, use column-sliced norm!
                neurons_mmi = m.neurons_by_layer()[mmi]
                nxt, col_norm = oracle.next_layer_sparse_column_norm(mmi, neurons_mmi)
                if nxt != -1 and np.isfinite(oracle.suffix_bound_from_node(nxt)):
                    L_eff = col_norm * oracle.suffix_bound_from_node(nxt)
                else:
                    L_eff = oracle.suffix_bound_from_node(mmi)

                if np.isfinite(L_eff):
                    # Sound safety margin (1 + 1e-4)
                    penult_ub = d_norms * L_eff * (1.0 + 1e-4) + 1e-5
                    certified = (penult_ub < pos_norm_m)
                    # Note: zero-delta inputs are ALSO trivially certified!
                    certified = certified | (d_norms == 0.0)
                    cert_surv_fracs.append(certified.float().mean().item())
                    # Verify ZERO false negatives!
                    fn = (certified & killed_pos).sum().item()
                    cert_false_negatives += int(fn)

        ms_dm = killed_class_total / max(1, total_class_pairs)
        med_rank = float(np.median(witness_ranks)) if witness_ranks else -1.0
        p90_rank = float(np.percentile(witness_ranks, 90)) if witness_ranks else -1.0
        mean_rel_rank = float(np.mean(witness_rel_ranks)) if witness_rel_ranks else -1.0
        z_frac = float(np.mean(zero_delta_fracs)) if zero_delta_fracs else 0.0
        c_frac = float(np.mean(cert_surv_fracs)) if cert_surv_fracs else 0.0

        print(
            f"  [{tag:>3s}] n={len(mutants):3d} | MS_DM={ms_dm:.3f} | "
            f"B1:early_mmi={early_mmi_frac*100:5.1f}% pref_frac={avg_prefix_nodes_frac*100:4.1f}% | "
            f"B2:wit_med={med_rank:5.1f} p90={p90_rank:6.1f} rel={mean_rel_rank*100:4.2f}% | "
            f"B3:zero_d={z_frac*100:5.1f}% | B4:cert_surv={c_frac*100:5.1f}% (FN={cert_false_negatives})"
        )
        summary["ratios"][tag] = {
            "num_mutants": len(mutants),
            "mutator_stats": mstats,
            "ms_dm": ms_dm,
            "early_mmi_frac": early_mmi_frac,
            "avg_prefix_nodes_frac": float(avg_prefix_nodes_frac),
            "witness_rank_median": med_rank,
            "witness_rank_p90": p90_rank,
            "witness_rel_rank_mean": mean_rel_rank,
            "zero_delta_frac": z_frac,
            "certified_survival_frac": c_frac,
            "certified_false_negatives": cert_false_negatives,
            "single_layer_audited": single_layer_mutants,
        }

    return summary


if __name__ == "__main__":
    all_res = {}
    for m in ["fcnn-fmnist", "lenet5-mnist", "resnet10-cifar10", "rnn-imdb"]:
        if os.path.exists(os.path.join(CKPT_DIR, f"{m}_s42.pt")):
            all_res[m] = audit_model(m, ratios=(0.0, 0.01, 0.03, 0.05), num_mutants=60, device="cuda")
    out_path = os.path.join(OUT_DIR, "bottleneck_audit.json")
    with open(out_path, "w") as f:
        json.dump(all_res, f, indent=2)
    print(f"\nSaved audit to {out_path}")
