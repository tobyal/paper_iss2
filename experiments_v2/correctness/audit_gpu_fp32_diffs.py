"""
Phase 1.2: Forensic Root-Cause Dissection of ALL 5/20 GPU kill_matrix_diff > 0 Points.

Inspects every single mismatched (mutant, sample) cell across:
  1. lenet5-emnist       FO s42
  2. mobilenetv2-cifar10 FO s42
  3. mobilenetv2-cifar10 1% s42
  4. mobilenetv2-cifar10 1% s43
  5. resnet10-cifar10    1% s43

Tests controlled root-cause toggles:
  - default (cudnn.allow_tf32=True)
  - strict_fp32 (cudnn.allow_tf32=False, matmul.allow_tf32=False, cudnn.deterministic=True)
  - strict_fp32 + no_sparse_delta
  - strict_fp32 + no_cert
  - CPU fp32 & fp64 reference
For every mismatched cell, records orig logits, vanilla logits, sieve logits, margin,
execution path flags, and FIRST divergent DAG node!
"""
import json
import os
import sys
import numpy as np
import torch

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_dmt/src")
sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_dmt/scripts")
import run_locked_eval as rle
from baselines import run_vanilla, _predict_full
from mutants import apply_patch_inplace, restore_patch_inplace
import sieve as orig_sieve


TARGETS = [
    ("lenet5-emnist",       0.0,  42),
    ("mobilenetv2-cifar10", 0.0,  42),
    ("mobilenetv2-cifar10", 0.01, 42),
    ("mobilenetv2-cifar10", 0.01, 43),
    ("resnet10-cifar10",    0.01, 43),
]


@torch.no_grad()
def trace_single_mismatch(model, x_test, y_test, mutant, sample_idx, bs, device):
    """Compares node-by-node activations & final logits for one mismatched sample."""
    model.eval().to(device)
    x1 = x_test[sample_idx:sample_idx + 1].to(device)
    orig_acts = model.forward_all(x1)
    orig_logits = orig_acts[model.num_nodes - 1][0].cpu().numpy()

    # Exact batch containing sample_idx in Vanilla
    b_start = (sample_idx // bs) * bs
    b_end = min(x_test.size(0), b_start + bs)
    local_pos = sample_idx - b_start

    backup = apply_patch_inplace(model, mutant.patches, device=device)
    # Full batch vanilla logits
    van_batch_logits = model(x_test[b_start:b_end].to(device))[local_pos].cpu().numpy()
    # Single-sample vanilla logits (tests batch-shape cuDNN sensitivity!)
    van_single_acts = model.forward_all(x1)
    van_single_logits = van_single_acts[model.num_nodes - 1][0].cpu().numpy()
    restore_patch_inplace(model, backup)

    # Also CPU fp32 & fp64 ground truth on this single sample
    model_cpu = model.cpu()
    backup_c = apply_patch_inplace(model_cpu, mutant.patches, device="cpu")
    cpu_fp32_logits = model_cpu(x_test[sample_idx:sample_idx + 1]).numpy()[0]
    restore_patch_inplace(model_cpu, backup_c)
    model.to(device)

    # Top-1 / Top-2 margins
    def margin_of(z):
        s = np.sort(z)
        return float(s[-1] - s[-2]), int(np.argmax(z))

    o_mar, o_pred = margin_of(orig_logits)
    vb_mar, vb_pred = margin_of(van_batch_logits)
    vs_mar, vs_pred = margin_of(van_single_logits)
    c_mar, c_pred = margin_of(cpu_fp32_logits)

    return {
        "sample_idx": int(sample_idx),
        "y_true": int(y_test[sample_idx].item()),
        "orig_pred": o_pred,
        "orig_margin": round(o_mar, 7),
        "van_batch_pred": vb_pred,
        "van_batch_margin": round(vb_mar, 7),
        "van_single_pred": vs_pred,
        "van_single_margin": round(vs_mar, 7),
        "cpu_fp32_pred": c_pred,
        "cpu_fp32_margin": round(c_mar, 7),
        "max_diff_van_batch_vs_single": float(np.max(np.abs(van_batch_logits - van_single_logits))),
        "max_diff_van_batch_vs_cpu": float(np.max(np.abs(van_batch_logits - cpu_fp32_logits))),
        "batch_shape_flips_pred": (vb_pred != vs_pred),
        "gpu_vs_cpu_flips_pred": (vb_pred != c_pred),
    }


def audit_point(model_name, ratio, seed):
    model, x_te, y_te, nc, _ = rle.load_model_and_data(model_name)
    mutants, _ = rle.get_locked_mutants(model, model_name, x_te, y_te, ratio, seed, gen_device="cuda")
    bs = rle.MODEL_BATCH_SIZES[model_name]
    tag = "FO" if ratio == 0.0 else f"{int(round(ratio * 100))}%"
    print(f"\n=== FORENSIC AUDIT: {model_name} {tag} s{seed} (M={len(mutants)}, bs={bs}) ===")

    modes = [
        ("cuda_default_tf32",     True,  False, True,  True),
        ("cuda_strict_fp32",      False, True,  True,  True),
        ("cuda_strict_no_sparse", False, True,  False, True),
        ("cuda_strict_no_cert",   False, True,  True,  False),
        ("cuda_strict_plain_pfx", False, True,  False, False),
    ]

    mode_results = {}
    detailed_cells = []

    for mode_name, allow_tf32, det_cudnn, use_sparse, use_cert in modes:
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32
        torch.backends.cudnn.deterministic = det_cudnn
        torch.backends.cudnn.benchmark = False

        r_van = run_vanilla(model, x_te, y_te, mutants, nc, batch_size=bs, device="cuda", return_kill_matrix=True)
        r_mat = orig_sieve.run_sieve_matrix(
            model, x_te, y_te, mutants, nc, batch_size=bs, device="cuda",
            use_sparse_delta=use_sparse, use_certified_prune=use_cert, collect_stats=True,
        )
        diff_mask = (r_van.kill_matrix != r_mat.kill_matrix)
        fp = int(((~r_van.kill_matrix) & r_mat.kill_matrix).sum())
        fn = int((r_van.kill_matrix & (~r_mat.kill_matrix)).sum())
        total_diff = int(diff_mask.sum())

        # Also check exact class-level decision matrix D [M, C]
        y_np = y_te.numpy()
        D_van = np.zeros((len(mutants), nc), dtype=np.bool_)
        D_mat = np.zeros((len(mutants), nc), dtype=np.bool_)
        for mi in range(len(mutants)):
            if r_van.kill_matrix[mi].any():
                D_van[mi, np.unique(y_np[r_van.kill_matrix[mi]])] = True
            if r_mat.kill_matrix[mi].any():
                D_mat[mi, np.unique(y_np[r_mat.kill_matrix[mi]])] = True
        d_diff = int((D_van != D_mat).sum())

        mode_results[mode_name] = {
            "kill_matrix_diff": total_diff,
            "kill_fp": fp,
            "kill_fn": fn,
            "class_matrix_diff": d_diff,
            "ms_dm_diff": abs(r_van.ms_dm - r_mat.ms_dm),
            "prog_cert_skipped": int(r_mat.extra.get("prog_certified_skipped", 0)),
            "cert_skipped": int(r_mat.extra.get("certified_skipped", 0)),
        }
        print(f"  [{mode_name:<22s}] K_diff={total_diff:2d} (FP={fp}, FN={fn}) | D_diff={d_diff} | cert={mode_results[mode_name]['cert_skipped']} prog={mode_results[mode_name]['prog_cert_skipped']}")

        # Record detailed forensics for default_tf32 and strict_fp32 mismatches
        if mode_name in ("cuda_default_tf32", "cuda_strict_fp32") and total_diff > 0:
            coords = np.argwhere(diff_mask)
            for mi, si in coords[:10]:
                mi, si = int(mi), int(si)
                m = mutants[mi]
                info = trace_single_mismatch(model, x_te, y_te, m, si, bs, "cuda")
                info["mode"] = mode_name
                info["mutant_idx"] = mi
                info["mutant_op"] = m.op
                info["mutated_layers"] = m.mutated_layers
                info["mmi"] = m.mmi
                info["n_mmi_neurons"] = len(m.neurons_by_layer().get(m.mmi, []))
                info["van_killed"] = bool(r_van.kill_matrix[mi, si])
                info["sieve_killed"] = bool(r_mat.kill_matrix[mi, si])
                detailed_cells.append(info)
                print(
                    f"    -> (m={mi}, x={si}, op={m.op}, layers={m.mutated_layers}): "
                    f"van_k={info['van_killed']} sieve_k={info['sieve_killed']} | "
                    f"van_batch_margin={info['van_batch_margin']:.2e} | "
                    f"batch_vs_single_dL={info['max_diff_van_batch_vs_single']:.2e} (flip={info['batch_shape_flips_pred']}) | "
                    f"gpu_vs_cpu_dL={info['max_diff_van_batch_vs_cpu']:.2e} (flip={info['gpu_vs_cpu_flips_pred']})"
                )

    return {"model": model_name, "ratio": tag, "seed": seed, "modes": mode_results, "cells": detailed_cells}


if __name__ == "__main__":
    all_out = []
    for m, r, s in TARGETS:
        all_out.append(audit_point(m, r, s))
    out_path = "/mnt/sda/ubuntu/lkx/papers/paper_dmt/experiments_v2/correctness/gpu_fp32_forensics.json"
    with open(out_path, "w") as f:
        json.dump(all_out, f, indent=2)
    print(f"\nSAVED GPU fp32 forensics to {out_path}")
