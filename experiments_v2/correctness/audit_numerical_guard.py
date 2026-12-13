"""
experiments_v2/correctness/audit_numerical_guard.py
Section 6 Floating-Point Audit:
1) FP64 vs FP32 exactness comparison on fcnn-fmnist & lenet5-mnist (max logit drift, K_diff, D_diff).
2) Conservative numerical guard + reference-execution fallback study under CUDA default TF32
   vs strict IEEE FP32 (measuring fallback trigger rate, overhead, remaining K_diff/D_diff,
   and strict FP32 runtime delta).
"""
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/mnt/sda/ubuntu/lkx/papers/paper_dmt")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "correctness"))

import run_locked_eval as rle
from mutants import apply_patch_inplace, restore_patch_inplace
from baselines import run_vanilla
from sieve import run_sieve_matrix, run_sieve_score
from exactness import verify_exactness


def run_fp64_vs_fp32_audit():
    print("=== [Part 1] FP64 vs FP32 Exactness & Logit Drift Audit (CPU) ===")
    out = []
    for mkey in ["fcnn-fmnist", "lenet5-mnist"]:
        model, x_test, y_test, nc, _ = rle.load_model_and_data(mkey)
        muts, _ = rle.get_locked_mutants(model, mkey, x_test, y_test, 0.01, 42, gen_device="cpu")
        muts = muts[:20]  # 20 mutants x 10k inputs = 200k pairs
        y_np = y_test.numpy()

        van32 = run_vanilla(model, x_test, y_test, muts, nc, batch_size=256, device="cpu", return_kill_matrix=True)
        sm32 = run_sieve_matrix(model, x_test, y_test, muts, nc, batch_size=256, device="cpu", collect_stats=True)
        ss32 = run_sieve_score(model, x_test, y_test, muts, nc, batch_size=256, device="cpu", collect_stats=True)

        # FP64 Vanilla reference
        model64 = copy.deepcopy(model).double().eval()
        x64 = x_test.double()
        with torch.no_grad():
            orig64_logits = model64(x64)
            orig64_preds = orig64_logits.argmax(dim=1)
            correct64 = (orig64_preds == y_test)
            orig32_logits = model(x_test)
            max_orig_drift = float((orig32_logits.double() - orig64_logits).abs().max().item())

        K64 = np.zeros((len(muts), x_test.shape[0]), dtype=np.int8)
        D64 = np.zeros((len(muts), nc), dtype=bool)
        max_mut_drift = 0.0
        for mi, mut in enumerate(muts):
            bk64 = apply_patch_inplace(model64, mut.patches, device="cpu")
            bk32 = apply_patch_inplace(model, mut.patches, device="cpu")
            with torch.no_grad():
                z64 = model64(x64)
                z32 = model(x_test)
                drift = float((z32.double() - z64).abs().max().item())
                if drift > max_mut_drift:
                    max_mut_drift = drift
                p64 = z64.argmax(dim=1)
                km = (correct64 & (p64 != orig64_preds)).numpy().astype(np.int8)
                K64[mi] = km
                for c in range(nc):
                    if km[y_np == c].any():
                        D64[mi, c] = True
            restore_patch_inplace(model64, bk64)
            restore_patch_inplace(model, bk32)

        ex_32_sm = verify_exactness(van32, sm32, y_np, nc, require_kill_matrix=True)
        ex_32_ss = verify_exactness(van32, ss32, y_np, nc, require_kill_matrix=False)
        k_diff_32_vs_64 = int(np.sum(van32.kill_matrix != K64))
        d_diff_32_vs_64 = int(np.sum(van32.class_kill_matrix != D64))
        sm_vs_64_k = int(np.sum(sm32.kill_matrix != K64))
        ss_vs_64_d = int(np.sum(ss32.class_kill_matrix != D64))

        row = {
            "model": mkey,
            "num_mutants": len(muts),
            "num_inputs": int(x_test.shape[0]),
            "max_orig_fp32_vs_fp64_logit_diff": max_orig_drift,
            "max_mut_fp32_vs_fp64_logit_diff": max_mut_drift,
            "sieve_mat_vs_van32_K_diff": ex_32_sm["kill_matrix_diff"],
            "sieve_mat_vs_van32_D_diff": ex_32_sm["class_matrix_diff"],
            "sieve_score_vs_van32_D_diff": ex_32_ss["class_matrix_diff"],
            "van32_vs_van64_K_diff": k_diff_32_vs_64,
            "van32_vs_van64_D_diff": d_diff_32_vs_64,
            "sieve_mat32_vs_van64_K_diff": sm_vs_64_k,
            "sieve_score32_vs_van64_D_diff": ss_vs_64_d,
        }
        out.append(row)
        print(f"  {mkey:14s} | max_mut_drift(32v64)={max_mut_drift:.3e} | "
              f"SIEVE32vVan32(K={row['sieve_mat_vs_van32_K_diff']},D={row['sieve_score_vs_van32_D_diff']}) | "
              f"Van32v64(K={k_diff_32_vs_64},D={d_diff_32_vs_64}) | SIEVE32v64(K={sm_vs_64_k},D={ss_vs_64_d})")
    return out


def run_tf32_guard_and_strict_fp32_overhead():
    if not torch.cuda.is_available():
        print("CUDA not available, skipping Part 2.")
        return []
    dev = "cuda"
    print("\n=== [Part 2] Conservative Margin Guard Fallback & Strict FP32 Overhead (CUDA) ===")
    targets = [
        ("lenet5-emnist", 0.0, 42),
        ("mobilenetv2-cifar10", 0.01, 43),
        ("resnet10-cifar10", 0.01, 43),
    ]
    results = []
    for mkey, ratio, seed in targets:
        rlabel = "FO" if ratio == 0.0 else f"{int(ratio*100)}%"
        model, x_test, y_test, nc, _ = rle.load_model_and_data(mkey)
        muts, _ = rle.get_locked_mutants(model, mkey, x_test, y_test, ratio, seed, gen_device=dev)
        bs = rle.MODEL_BATCH_SIZES[mkey]
        y_np = y_test.numpy()

        # 1. Default TF32 timing + diffs
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = False
        torch.cuda.synchronize()
        van_tf32 = run_vanilla(model, x_test, y_test, muts, nc, batch_size=bs, device=dev, return_kill_matrix=True)
        sm_tf32 = run_sieve_matrix(model, x_test, y_test, muts, nc, batch_size=bs, device=dev, collect_stats=True)
        ss_tf32 = run_sieve_score(model, x_test, y_test, muts, nc, batch_size=bs, device=dev, collect_stats=True)
        ex_sm_tf32 = verify_exactness(van_tf32, sm_tf32, y_np, nc, require_kill_matrix=True)
        ex_ss_tf32 = verify_exactness(van_tf32, ss_tf32, y_np, nc, require_kill_matrix=False)

        diff_mask = (van_tf32.kill_matrix != sm_tf32.kill_matrix)
        diff_coords = np.argwhere(diff_mask)

        taus = [1e-4, 1e-3, 5e-3, 1e-2, 2e-2, 5e-2]
        tau_counts = {t: 0 for t in taus}
        diff_margins = []
        total_alive = 0
        model.eval().to(dev)
        with torch.no_grad():
            orig_logits = []
            for s in range(0, x_test.shape[0], bs):
                orig_logits.append(model(x_test[s:s+bs].to(dev)))
            orig_logits = torch.cat(orig_logits, dim=0)
            orig_preds = orig_logits.argmax(dim=1)
            alive_idx = torch.where(orig_preds.cpu() == y_test)[0]
            x_alive = x_test[alive_idx]
            N_alive = x_alive.shape[0]
            alive_pos = {int(orig_i): pos for pos, orig_i in enumerate(alive_idx.tolist())}

            for mi, mut in enumerate(muts):
                bk = apply_patch_inplace(model, mut.patches, device=dev)
                margins_m = []
                for s in range(0, N_alive, bs):
                    z = model(x_alive[s:s+bs].to(dev))
                    top2 = torch.topk(z, 2, dim=1).values
                    margins_m.append((top2[:, 0] - top2[:, 1]).cpu())
                margins_m = torch.cat(margins_m, dim=0)
                total_alive += N_alive
                for t in taus:
                    tau_counts[t] += int((margins_m < t).sum().item())
                for m_idx, x_idx in diff_coords:
                    if int(m_idx) == mi and int(x_idx) in alive_pos:
                        diff_margins.append(float(margins_m[alive_pos[int(x_idx)]].item()))
                restore_patch_inplace(model, bk)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(5):
                _ = model(x_test[:bs].to(dev))
        torch.cuda.synchronize()
        sec_per_input_ref = (time.perf_counter() - t0) / (5 * bs)

        guard_sweep = []
        for t in taus:
            n_fb = tau_counts[t]
            fb_rate = n_fb / max(1, total_alive)
            remaining_diffs = sum(1 for dm in diff_margins if dm >= t)
            est_fb_time_s = n_fb * sec_per_input_ref
            guard_sweep.append({
                "tau_guard": t,
                "fallback_cells": n_fb,
                "fallback_rate_pct": round(100.0 * fb_rate, 4),
                "remaining_K_diffs": remaining_diffs,
                "est_fallback_time_s": round(est_fb_time_s, 4),
                "est_overhead_pct_of_sieve_mat": round(100.0 * est_fb_time_s / max(1e-6, sm_tf32.time_s), 2),
            })

        # 2. Strict IEEE FP32 timing + diffs
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.cuda.synchronize()
        van_fp32 = run_vanilla(model, x_test, y_test, muts, nc, batch_size=bs, device=dev, return_kill_matrix=True)
        sm_fp32 = run_sieve_matrix(model, x_test, y_test, muts, nc, batch_size=bs, device=dev, collect_stats=True)
        ss_fp32 = run_sieve_score(model, x_test, y_test, muts, nc, batch_size=bs, device=dev, collect_stats=True)
        ex_sm_fp32 = verify_exactness(van_fp32, sm_fp32, y_np, nc, require_kill_matrix=True)
        ex_ss_fp32 = verify_exactness(van_fp32, ss_fp32, y_np, nc, require_kill_matrix=False)

        entry = {
            "model": mkey,
            "ratio": rlabel,
            "seed": seed,
            "num_mutants": len(muts),
            "tf32": {
                "vanilla_s": round(van_tf32.time_s, 4),
                "sieve_mat_s": round(sm_tf32.time_s, 4),
                "sieve_score_s": round(ss_tf32.time_s, 4),
                "sieve_mat_K_diff": ex_sm_tf32["kill_matrix_diff"],
                "sieve_mat_D_diff": ex_sm_tf32["class_matrix_diff"],
                "sieve_score_D_diff": ex_ss_tf32["class_matrix_diff"],
                "diff_cell_margins": [round(x, 6) for x in sorted(diff_margins)],
                "max_diff_cell_margin": round(max(diff_margins), 6) if diff_margins else 0.0,
            },
            "strict_fp32": {
                "vanilla_s": round(van_fp32.time_s, 4),
                "sieve_mat_s": round(sm_fp32.time_s, 4),
                "sieve_score_s": round(ss_fp32.time_s, 4),
                "sieve_mat_K_diff": ex_sm_fp32["kill_matrix_diff"],
                "sieve_mat_D_diff": ex_sm_fp32["class_matrix_diff"],
                "sieve_score_D_diff": ex_ss_fp32["class_matrix_diff"],
                "strict_vs_tf32_vanilla_ratio": round(van_fp32.time_s / max(1e-6, van_tf32.time_s), 3),
                "strict_vs_tf32_sieve_mat_ratio": round(sm_fp32.time_s / max(1e-6, sm_tf32.time_s), 3),
                "strict_vs_tf32_sieve_score_ratio": round(ss_fp32.time_s / max(1e-6, ss_tf32.time_s), 3),
            },
            "guard_sweep": guard_sweep,
        }
        results.append(entry)
        print(f"  {mkey:20s} {rlabel:3s} s{seed} | "
              f"TF32(K={ex_sm_tf32['kill_matrix_diff']}, max_diff_m={entry['tf32']['max_diff_cell_margin']}) | "
              f"StrictFP32(K={ex_sm_fp32['kill_matrix_diff']}, D={ex_ss_fp32['class_matrix_diff']}, "
              f"time_ratio: van={entry['strict_fp32']['strict_vs_tf32_vanilla_ratio']}x, "
              f"sm={entry['strict_fp32']['strict_vs_tf32_sieve_mat_ratio']}x, "
              f"ss={entry['strict_fp32']['strict_vs_tf32_sieve_score_ratio']}x)")
        for g in guard_sweep:
            print(f"     tau={g['tau_guard']:<6g}: fb_rate={g['fallback_rate_pct']:6.3f}% | "
                  f"rem_K_diffs={g['remaining_K_diffs']} | est_ovhd={g['est_overhead_pct_of_sieve_mat']}%")
    return results


def main():
    p1 = run_fp64_vs_fp32_audit()
    p2 = run_tf32_guard_and_strict_fp32_overhead()
    out_path = ROOT / "experiments_v2" / "correctness" / "numerical_guard_audit.json"
    with open(out_path, "w") as f:
        json.dump({"fp64_vs_fp32": p1, "tf32_guard_and_strict_fp32": p2}, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
