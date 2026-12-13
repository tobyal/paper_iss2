"""
RQ5 Memory Footprint & Compression Audit across all 10 benchmark models.
Computes exact activation tensor footprints (in MB, fp32) for:
  - Mure / Mure-Opt (full-dataset prefix cache over all N inputs)
  - SIEVE-Matrix (streaming chunked prefix cache capped at 512 MB)
  - SIEVE-Score (Phase A hot-boundary subset N_A <= 28 * C inputs + margins/logits)
"""
import json
import math
import os
import sys
import time
import torch

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_dmt/src")
from datasets import load_dataset
from models import build_model
from lipschitz import SuffixLipschitzOracle

BASE_DIR = "/mnt/sda/ubuntu/lkx/papers/paper_dmt"
CKPT_DIR = os.path.join(BASE_DIR, "checkpoints")
RES_DIR = os.path.join(BASE_DIR, "results")

MODELS = [
    "fcnn-mnist", "fcnn-fmnist", "fcnn-kmnist",
    "lenet5-mnist", "lenet5-fmnist", "lenet5-emnist",
    "mobilenetv2-cifar10", "resnet10-cifar10",
    "rnn-imdb", "vit-cifar10",
]


def main():
    torch.set_num_threads(2)
    rows = []
    for m in MODELS:
        ckpt = torch.load(os.path.join(CKPT_DIR, f"{m}_s42.pt"), map_location="cpu", weights_only=False)
        _, _, x_te, y_te, nc = load_dataset(ckpt["dataset"])
        model = build_model(m, nc)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        N = int(x_te.shape[0])
        num_params = sum(p.numel() for p in model.parameters())

        # Trace activation shapes & Lipschitz oracle build time
        probe = x_te[:2]
        t0 = time.perf_counter()
        oracle = SuffixLipschitzOracle(model, probe)
        lip_ms = (time.perf_counter() - t0) * 1000.0

        # Nodes cached by full prefix memoization (all predecessors of mutable nodes + input -1)
        mut_nodes = [idx for idx, _, _ in model.mutable_nodes]
        total_mut_neurons = int(model.total_mutable_neurons)
        needed_nodes = set()
        for mi in mut_nodes:
            for d in model.dep_graph[mi]:
                needed_nodes.add(d)
        # Exclude raw input (-1) since raw x_te is already in memory
        needed_act_nodes = [k for k in needed_nodes if k >= 0]

        bytes_per_sample_needed = sum(oracle.act_dims[k] * 4 for k in needed_act_nodes)
        # Also include progressive-cert nodes if any
        prog_nodes = [k for k, ok in oracle.should_prog_cert.items() if ok and k not in needed_act_nodes]
        bytes_per_sample_sieve = bytes_per_sample_needed + sum(oracle.act_dims[k] * 4 for k in prog_nodes)

        # Compute exact |T+| and Phase A size N_A <= 28 * C
        with torch.no_grad():
            preds = []
            bs = 512
            for s in range(0, N, bs):
                preds.append(model(x_te[s:s+bs]).argmax(dim=1))
            preds = torch.cat(preds)
        correct = (preds == y_te)
        n_pos = int(correct.sum().item())
        n_phase_a = 0
        for c in range(nc):
            cnt_c = int((correct & (y_te == c)).sum().item())
            n_phase_a += min(cnt_c, 28)

        # Memory footprints in MB
        mem_mure_full_mb = (N * bytes_per_sample_needed) / (1024.0 ** 2)
        mem_mure_tpos_mb = (n_pos * bytes_per_sample_needed) / (1024.0 ** 2)
        mem_sieve_matrix_mb = min((n_pos * bytes_per_sample_sieve) / (1024.0 ** 2), 512.0)
        meta_bytes = n_pos * (nc + 2) * 4
        mem_sieve_score_mb = (n_phase_a * bytes_per_sample_sieve + meta_bytes) / (1024.0 ** 2)
        reduction_vs_mure = mem_mure_full_mb / max(mem_sieve_score_mb, 1e-6)
        reduction_vs_tpos = mem_mure_tpos_mb / max(mem_sieve_score_mb, 1e-6)

        row = {
            "model": m,
            "dataset": ckpt["dataset"],
            "test_acc": round(n_pos / N, 4),
            "num_classes": nc,
            "num_params": num_params,
            "N_test": N,
            "N_pos": n_pos,
            "N_phase_a": n_phase_a,
            "num_nodes": model.num_nodes,
            "num_mutable_nodes": len(mut_nodes),
            "total_mutable_neurons": total_mut_neurons,
            "bytes_per_sample_needed": bytes_per_sample_needed,
            "mem_mure_full_mb": round(mem_mure_full_mb, 2),
            "mem_mure_tpos_mb": round(mem_mure_tpos_mb, 2),
            "mem_sieve_matrix_mb": round(mem_sieve_matrix_mb, 2),
            "mem_sieve_score_mb": round(mem_sieve_score_mb, 2),
            "mem_reduction_vs_mure_x": round(reduction_vs_mure, 2),
            "mem_reduction_vs_tpos_x": round(reduction_vs_tpos, 2),
            "lipschitz_preproc_ms": round(lip_ms, 2),
            "prog_cert_nodes": [k for k, ok in oracle.should_prog_cert.items() if ok],
        }
        rows.append(row)
        print(
            f"{m:<20s} | N={N:5d} | N_A={n_phase_a:4d} | "
            f"Mure={mem_mure_full_mb:8.1f} MB | SIEVE-Mat={mem_sieve_matrix_mb:6.1f} MB | "
            f"SIEVE-Score={mem_sieve_score_mb:6.2f} MB ({reduction_vs_mure:5.1f}x smaller) | "
            f"Lip={lip_ms:5.1f}ms",
            flush=True,
        )

    out_path = os.path.join(RES_DIR, "rq5_memory_audit.json")
    with open(out_path, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"SAVED {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
