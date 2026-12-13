"""
Phase 1.1: Minimal Deterministic Counterexamples Proving Correctness Bugs in Original src/sieve.py.

Bug 1: GPU Streaming Phase B Tail Under-Scan (src/sieve.py lines 895-916)
  sched = (256, 1024, 10**9); bs_cur = min(step_bs, batch_size) if dev_is_cuda else step_bs
  On CUDA, scans at most 3 * batch_size inputs in seg_idx==1, silently missing witnesses beyond 3*batch_size!

Bug 2: DAG Progressive Certification Unsoundness on Parallel / Residual Branches (src/sieve.py lines 312-318, 515-544)
  prog_cert_map checks only ||acts[li] - orig_li||_2 even when node li is NOT a single-node vertex cut
  of the DAG, ignoring live nonzero perturbations on parallel skip branches (e.g., ResNet-10 nodes 16 & 17).
"""
import json
import os
import sys
import numpy as np
import torch

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_dmt/src")
from models import (
    MutationDAGModel,
    LinearReluNode,
    ConvReluNode,
    AddReluNode,
    GAPNode,
    build_model,
)
from mutants import MutantSpec
from lipschitz import SuffixLipschitzOracle
from baselines import run_vanilla
import sieve as orig_sieve


def build_residual_counterexample_dag():
    """
    Minimal 5-node residual DAG:
      node 0: Linear(4->4, relu=True)   [pre-branch trunk, mutated]
      node 1: Linear(4->4, relu=True)   [Branch A: ReLU zeros out perturbation on target input]
      node 2: Linear(4->4, relu=False)  [Branch B: identity skip carrying large perturbation!]
      node 3: AddRelu(node 1, node 2, activation=False)  [merge]
      node 4: Linear(4->2, relu=False)  [classifier head]
    Note: node 1 is NOT a DAG vertex cut because node 0 -> node 2 bypasses node 1!
    """
    n0 = LinearReluNode(4, 4, activation=True)
    n1 = LinearReluNode(4, 4, activation=True)
    n2 = LinearReluNode(4, 4, activation=False)
    n3 = AddReluNode(activation=False)
    n4 = LinearReluNode(4, 2, activation=False)

    with torch.no_grad():
        # Node 0: identity
        n0.linear.weight.copy_(torch.eye(4))
        n0.linear.bias.zero_()
        # Node 1 (Branch A): large negative bias so ReLU outputs 0 even after perturbation of node 0!
        n1.linear.weight.copy_(0.1 * torch.eye(4))
        n1.linear.bias.fill_(-100.0)
        # Node 2 (Branch B): strong pass-through of node 0
        n2.linear.weight.copy_(torch.eye(4))
        n2.linear.bias.zero_()
        # Node 4 (classifier): class 0 if h[0] > h[1] else class 1
        n4.linear.weight.zero_()
        n4.linear.weight[0, 0] = 1.0
        n4.linear.weight[1, 1] = 1.0
        n4.linear.bias.zero_()

    dep = {0: (-1,), 1: (0,), 2: (0,), 3: (1, 2), 4: (3,)}
    return MutationDAGModel([n0, n1, n2, n3, n4], dep)


def test_bug2_dag_prog_cert_counterexample():
    print("\n================ BUG 2: DAG PROGRESSIVE CERTIFICATION COUNTEREXAMPLE ================")
    model = build_residual_counterexample_dag()
    model.eval()

    # Input x = [2.0, 1.0, 0, 0] -> orig h = [2, 1, 0, 0] -> orig logits = [2.0, 1.0] -> class 0 (correctly predicted)
    # Large batch of 10 inputs so it behaves cleanly
    x = torch.zeros((10, 4), dtype=torch.float32)
    x[:, 0] = 2.0
    x[:, 1] = 1.0
    y = torch.zeros(10, dtype=torch.long)

    # Mutate ONLY node 0, neuron 1: flip weight[1,1] from +1.0 to +5.0 -> node0 out becomes [2.0, 5.0, 0, 0]!
    # Branch A (node 1): 0.1*[2,5,0,0] - 100 < 0 -> ReLU = [0,0,0,0] == orig_node1! ZERO delta at node 1!
    # Branch B (node 2): [2.0, 5.0, 0, 0] -> AddRelu -> logits = [2.0, 5.0] -> PREDICTION FLIPS TO CLASS 1 (KILLED)!
    w_new = np.array([[0.0, 5.0, 0.0, 0.0]], dtype=np.float32)
    m = MutantSpec(uid=0, op="gf", targets=[(0, 1)], patches={0: {"weight": (np.array([1], dtype=np.int64), w_new)}})

    # Force oracle.should_prog_cert[1] = True (mirroring what naturally happens on larger non-cut Conv nodes like ResNet-10 nodes 16 & 17)
    oracle = SuffixLipschitzOracle(model, x[:2])
    print("  Tiny DAG SuffixLipschitz:", oracle.suffix_to_penult)
    print("  Tiny DAG should_prog_cert (before forcing FLOPs gate):", oracle.should_prog_cert)

    # Also build a larger residual block where FLOPs gate naturally triggers should_prog_cert[non_cut_node] == True!
    # ResNet-10 natural check first:
    res10 = build_model("resnet10-cifar10", 10)
    res_oracle = SuffixLipschitzOracle(res10, torch.zeros((2, 3, 32, 32)))
    non_cut_prog = []
    for li, enabled in res_oracle.should_prog_cert.items():
        if enabled:
            # Compute true DAG cut set after node li: nodes u <= li consumed by any v > li
            cut = sorted({p for v in range(li + 1, res10.num_nodes) for p in res10.dep_graph[v] if p <= li})
            if cut != [li]:
                non_cut_prog.append({"node": li, "L_suf": res_oracle.suffix_to_penult[li], "true_cut": cut})
    print("  ResNet-10 UNSOUND non-cut nodes enabled in orig should_prog_cert:", non_cut_prog)

    # Now construct a natural (NO manual override!) wide residual DAG where FLOPs gate naturally enables node 1:
    # Node 0: Linear(4->64), Node 1: Linear(64->64, ReLU, bias=-100) [Branch A], Node 2: Linear(64->64) [Branch B],
    # Node 3: AddRelu(1, 2), Node 4: Linear(64->64, ReLU), Node 5: Linear(64->2)
    # At node 1: act_dim=64, rem_flops = 64*64 + 64*64 + 64*2 = 8320 > 12*64=768, and L_suf[1] <= 25!
    wn0 = LinearReluNode(4, 64, activation=True)
    wn1 = LinearReluNode(64, 64, activation=True)
    wn2 = LinearReluNode(64, 64, activation=False)
    wn3 = AddReluNode(activation=False)
    wn4 = LinearReluNode(64, 64, activation=True)
    wn5 = LinearReluNode(64, 2, activation=False)
    with torch.no_grad():
        for mod in (wn0, wn1, wn2, wn4, wn5):
            mod.linear.weight.zero_()
            mod.linear.bias.zero_()
        wn0.linear.weight[0, 0] = 1.0
        wn0.linear.weight[1, 1] = 1.0
        wn1.linear.weight[0, 0] = 0.1
        wn1.linear.bias.fill_(-100.0)  # ReLU dead -> exact 0 delta at Branch A!
        wn2.linear.weight[0, 0] = 1.0
        wn2.linear.weight[1, 1] = 1.0
        wn4.linear.weight[0, 0] = 1.0
        wn4.linear.weight[1, 1] = 1.0
        wn5.linear.weight[0, 0] = 1.0
        wn5.linear.weight[1, 1] = 1.0
    wmodel = MutationDAGModel([wn0, wn1, wn2, wn3, wn4, wn5], {0: (-1,), 1: (0,), 2: (0,), 3: (1, 2), 4: (3,), 5: (4,)})
    wmodel.eval()
    woracle = SuffixLipschitzOracle(wmodel, x[:2])
    cut_1 = sorted({p for v in range(2, wmodel.num_nodes) for p in wmodel.dep_graph[v] if p <= 1})
    print(f"  Natural Residual DAG: should_prog_cert={woracle.should_prog_cert}, node 1 L_suf={woracle.suffix_to_penult[1]:.2f}, true_cut(1)={cut_1}")

    # Mutate node 0 neuron 1 AND node 1 neuron 0 (so it's a multi-layer mutant -> skips single-layer mmi cert, enters prog_cert at li=max_mut=1!)
    w0_new = np.zeros((1, 4), dtype=np.float32); w0_new[0, 1] = 5.0
    w1_new = np.zeros((1, 64), dtype=np.float32); w1_new[0, 0] = 0.2  # still -100 bias -> still ReLU dead = 0 delta!
    wm = MutantSpec(
        uid=0, op="gf", targets=[(0, 1), (1, 0)],
        patches={
            0: {"weight": (np.array([1], dtype=np.int64), w0_new)},
            1: {"weight": (np.array([0], dtype=np.int64), w1_new)},
        },
    )

    r_van = run_vanilla(wmodel, x, y, [wm], num_classes=2, batch_size=10, device="cpu", return_kill_matrix=True)
    r_mat = orig_sieve.run_sieve_matrix(wmodel, x, y, [wm], num_classes=2, batch_size=10, device="cpu", collect_stats=True)
    fn_cnt = int((r_van.kill_matrix & (~r_mat.kill_matrix)).sum())
    print(f"  Vanilla MS_DM={r_van.ms_dm:.3f}, killed_inputs={int(r_van.kill_matrix.sum())}/10")
    print(f"  Orig SIEVE-Matrix MS_DM={r_mat.ms_dm:.3f}, killed_inputs={int(r_mat.kill_matrix.sum())}/10, FALSE_NEGATIVES={fn_cnt}, prog_cert_skipped={r_mat.extra['prog_certified_skipped']}")
    return {
        "resnet10_unsound_prog_nodes": non_cut_prog,
        "natural_dag_vanilla_killed": int(r_van.kill_matrix.sum()),
        "natural_dag_orig_sieve_matrix_killed": int(r_mat.kill_matrix.sum()),
        "natural_dag_false_negatives": fn_cnt,
        "natural_dag_prog_certified_skipped": int(r_mat.extra["prog_certified_skipped"]),
        "bug_reproduced": fn_cnt > 0,
    }


def test_bug1_gpu_phase_b_underscan():
    print("\n================ BUG 1: GPU STREAMING PHASE B TAIL UNDER-SCAN COUNTEREXAMPLE ================")
    if not torch.cuda.is_available():
        print("  CUDA not available, skipping.")
        return {"skipped": True}

    # Build a small Conv model with large spatial activation (>300 MB for N=1000 -> triggers Streaming Mode!)
    # Conv(1->128, 3x3, pad=1) on 1x32x32 -> 128*32*32*4 = 524 KB/sample; N=800 -> 419 MB > 300 MB -> Streaming Mode!
    c0 = ConvReluNode(1, 128, 3, stride=1, padding=1, use_bn=False, activation=True)
    gap = GAPNode()
    fc = LinearReluNode(128, 2, activation=False)
    with torch.no_grad():
        c0.conv.weight.zero_()
        c0.conv.bias.zero_()
        c0.conv.weight[0, 0, 1, 1] = 1.0  # channel 0 copies input
        c0.conv.weight[1, 0, 1, 1] = 1.0  # channel 1 copies input
        fc.linear.weight.zero_()
        fc.linear.bias.zero_()
        fc.linear.weight[0, 0] = 1.0       # logit 0 = mean(ch0)
        fc.linear.weight[1, 1] = 0.0       # logit 1 = 0 (orig always predicts class 0 for positive x!)
        fc.linear.bias[0] = 0.0
        fc.linear.bias[1] = 0.0
    model = MutationDAGModel([c0, gap, fc], {0: (-1,), 1: (0,), 2: (1,)})
    model.eval()

    # Construct N=700 samples all of class 0, with monotonically increasing margin (x=1.0 .. 10.0)
    # so index 699 is sorted to the VERY LAST position of Phase B tail!
    # Wait: Phase A takes 28 samples -> tail has 672 samples -> seg0=96, seg1=576.
    # With batch_size=128 on CUDA, orig sched=(256, 1024, 10**9) caps each step at 128 -> scans only 3*128=384 of 576!
    # Make ONLY sample 699 have a distinct feature in channel 2 (via pixel value) or put a spike ONLY at sample 699:
    N = 700
    x = torch.zeros((N, 1, 32, 32), dtype=torch.float32)
    # Set mean of ch0 = 1.0 + 0.01*i -> strictly ascending margin, so sample 699 has the HIGHEST margin (last in Phase B)!
    for i in range(N):
        x[i, 0, :, :] = 1.0 + 0.01 * i
    # Put a localized pattern at pixel (0,0) ONLY on sample 699 (where kernel (0,0) hits it via a mutated conv weight on channel 1!)
    # Wait: keep mean identical or even slightly higher so sample 699 stays last!
    x[N - 1, 0, 0, 0] = 5000.0
    y = torch.zeros(N, dtype=torch.long)

    # Mutate c0 channel 1 at kernel offset (0,0) = +1.0, bias = -2000.0, and fc weight[1,1] = 10.0:
    # For i < 699: pixel <= 8.0 -> ch1 pre-relu = x - 2000 < 0 -> ReLU = 0 -> logit1 = 0 < logit0 -> SURVIVES!
    # For i == 699: pixel (0,0) = 5000 -> ch1[0,0] = 3000 -> GAP(ch1) = 3000/1024 = 2.93 -> logit1 = 29.3 > logit0 (~12.9) -> KILLED!
    w_c1 = np.zeros((1, 1, 3, 3), dtype=np.float32)
    w_c1[0, 0, 1, 1] = 1.0
    b_c1 = np.array([-2000.0], dtype=np.float32)
    w_fc1 = np.zeros((1, 128), dtype=np.float32)
    w_fc1[0, 1] = 10.0
    m = MutantSpec(
        uid=0, op="gf", targets=[(0, 1), (2, 1)],
        patches={
            0: {"weight": (np.array([1], dtype=np.int64), w_c1), "bias": (np.array([1], dtype=np.int64), b_c1)},
            2: {"weight": (np.array([1], dtype=np.int64), w_fc1)},
        },
    )

    r_van = run_vanilla(model, x, y, [m], num_classes=2, batch_size=128, device="cuda", return_kill_matrix=True)
    r_sc_cuda = orig_sieve.run_sieve_score(model, x, y, [m], num_classes=2, batch_size=128, device="cuda", collect_stats=True)
    r_sc_cpu = orig_sieve.run_sieve_score(model, x, y, [m], num_classes=2, batch_size=128, device="cpu", collect_stats=True)

    print(f"  N={N}, batch_size=128, in_ram_mode={r_sc_cuda.extra['in_ram_mode']}")
    print(f"  Vanilla (CUDA)         : MS_DM={r_van.ms_dm:.3f}, killed_inputs={int(r_van.kill_matrix.sum())}, witness_idx={np.where(r_van.kill_matrix[0])[0].tolist()}")
    print(f"  Orig SIEVE-Score (CPU) : MS_DM={r_sc_cpu.ms_dm:.3f}, wave_inputs_eval={r_sc_cpu.extra['total_wave_inputs_evaluated']}")
    print(f"  Orig SIEVE-Score (CUDA): MS_DM={r_sc_cuda.ms_dm:.3f}, wave_inputs_eval={r_sc_cuda.extra['total_wave_inputs_evaluated']}  <-- MISSED LAST WITNESS!")
    bug_repro = (r_van.ms_dm > 0.0) and (r_sc_cuda.ms_dm == 0.0)
    return {
        "N": N,
        "batch_size": 128,
        "in_ram_mode": int(r_sc_cuda.extra["in_ram_mode"]),
        "vanilla_ms_dm": float(r_van.ms_dm),
        "witness_indices": np.where(r_van.kill_matrix[0])[0].tolist(),
        "orig_sieve_cpu_ms_dm": float(r_sc_cpu.ms_dm),
        "orig_sieve_cpu_eval_inputs": int(r_sc_cpu.extra["total_wave_inputs_evaluated"]),
        "orig_sieve_cuda_ms_dm": float(r_sc_cuda.ms_dm),
        "orig_sieve_cuda_eval_inputs": int(r_sc_cuda.extra["total_wave_inputs_evaluated"]),
        "bug_reproduced": bug_repro,
    }


if __name__ == "__main__":
    res = {
        "bug2_dag_prog_cert": test_bug2_dag_prog_cert_counterexample(),
        "bug1_gpu_phase_b_underscan": test_bug1_gpu_phase_b_underscan(),
    }
    out = "/mnt/sda/ubuntu/lkx/papers/paper_dmt/experiments_v2/correctness/bug_reproduction_evidence.json"
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSAVED bug reproduction evidence to {out}")
