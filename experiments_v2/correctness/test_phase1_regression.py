"""
Phase 1 Comprehensive Regression & Adversarial Exactness Test Suite (Sections 3-6).
Tests ALL 7 GPU/CPU Phase B tail scenarios, DAG residual progressive-cert soundness
(single-node cut + frontier cert), extreme numerical edge cases (tiny margin, tie,
underflow, NaN/Inf), and full [M, C] class matrix + [M, N] kill matrix verification
across real locked models under strict IEEE-754 FP32.
"""
import json
import os
import sys
import numpy as np
import torch

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_dmt/src")
sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_dmt/scripts")
sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_dmt/experiments_v2/correctness")

import run_locked_eval as rle
from models import (
    MutationDAGModel, LinearReluNode, ConvReluNode, AddReluNode, GAPNode, build_model
)
from mutants import MutantSpec
from lipschitz import SuffixLipschitzOracle
from baselines import run_vanilla, run_mure
from sieve import run_sieve_score, run_sieve_matrix
from exactness import verify_exactness


def set_strict_fp32():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def test_gpu_and_cpu_tail_scenarios():
    print("\n[TEST 1] Phase B Tail Coverage (7 Scenarios x Streaming & In-RAM x CPU & CUDA)")
    # Build 3-class Conv model (>300 MB for N=705 -> naturally streaming!)
    c0 = ConvReluNode(1, 128, 3, stride=1, padding=1, use_bn=False, activation=True)
    gap = GAPNode()
    fc = LinearReluNode(128, 3, activation=False)
    with torch.no_grad():
        c0.conv.weight.zero_(); c0.conv.bias.zero_()
        c0.conv.weight[0, 0, 1, 1] = 1.0  # signal for class 0
        c0.conv.weight[1, 0, 1, 1] = 1.0  # trigger channel
        c0.conv.weight[2, 0, 1, 1] = 1.0  # signal for class 1
        fc.linear.weight.zero_(); fc.linear.bias.zero_()
        fc.linear.weight[0, 0] = 1.0      # logit 0 = mean(ch0)
        fc.linear.weight[1, 2] = 0.0      # orig: class 1 uses bias trick below
        fc.linear.bias[0] = 0.0
        fc.linear.bias[1] = 0.0
        fc.linear.bias[2] = -10.0

    # Simpler clean 3-class Linear/Conv model where class 0 has 700 samples, class 1 has 150 samples, class 2 has 5 samples (imbalanced!)
    # Use 3 input channels so each class has clean orthogonal positive features!
    c0 = ConvReluNode(3, 128, 3, stride=1, padding=1, use_bn=False, activation=True)
    gap = GAPNode()
    fc = LinearReluNode(128, 3, activation=False)
    with torch.no_grad():
        c0.conv.weight.zero_(); c0.conv.bias.zero_()
        c0.conv.weight[0, 0, 1, 1] = 1.0  # ch0 reads in_c0
        c0.conv.weight[1, 1, 1, 1] = 1.0  # ch1 reads in_c1
        c0.conv.weight[2, 2, 1, 1] = 1.0  # ch2 reads in_c2
        c0.conv.weight[3, 0, 1, 1] = 1.0  # ch3 = trigger channel reading in_c0
        fc.linear.weight.zero_(); fc.linear.bias.zero_()
        fc.linear.weight[0, 0] = 1.0
        fc.linear.weight[1, 1] = 1.0
        fc.linear.weight[2, 2] = 1.0
    model = MutationDAGModel([c0, gap, fc], {0: (-1,), 1: (0,), 2: (1,)})
    model.eval()

    # Class 0: 700 samples (ascending margin), spike ONLY at sample 699 (last input in Phase B seg 1!)
    # Class 1: 150 samples (ascending margin), spike ONLY at sample 40 (Phase B seg 0 / mid tail!)
    # Class 2: 5 samples (fewer than Phase A=28, spike at sample 3 -> Phase A kill!)
    n0, n1, n2 = 700, 150, 5
    N = n0 + n1 + n2
    x = torch.zeros((N, 3, 32, 32), dtype=torch.float32)
    y = torch.zeros(N, dtype=torch.long)
    for i in range(n0):
        x[i, 0, :, :] = 1.0 + 0.01 * i
        y[i] = 0
    x[n0 - 1, 0, 0, 0] = 5000.0  # SOLE witness for class 0 at VERY LAST index!

    for i in range(n1):
        x[n0 + i, 1, :, :] = 1.0 + 0.02 * i
        y[n0 + i] = 1
    x[n0 + 40, 0, 0, 0] = 5000.0  # witness for class 1 in Phase B!

    for i in range(n2):
        x[n0 + n1 + i, 2, :, :] = 1.0 + 0.1 * i
        y[n0 + n1 + i] = 2
    x[n0 + n1 + 3, 0, 0, 0] = 5000.0  # witness for class 2 in Phase A!

    # Mutant 0: kills ONLY class 0 at VERY LAST input (n0-1), class 1 at mid-tail, class 2 in Phase A!
    w_c3 = np.zeros((1, 3, 3, 3), dtype=np.float32); w_c3[0, 0, 1, 1] = 1.0
    b_c3 = np.array([-2000.0], dtype=np.float32)
    w_fc2 = np.zeros((1, 128), dtype=np.float32); w_fc2[0, 3] = 20.0  # boosts class 2 on spike!
    w_fc0 = np.zeros((1, 128), dtype=np.float32); w_fc0[0, 0] = 1.0; w_fc0[0, 3] = 20.0  # boosts class 0 on spike -> kills class 1 & 2
    m0 = MutantSpec(
        uid=0, op="gf", targets=[(0, 3), (2, 2)],
        patches={
            0: {"weight": (np.array([3], dtype=np.int64), w_c3), "bias": (np.array([3], dtype=np.int64), b_c3)},
            2: {"weight": (np.array([2], dtype=np.int64), w_fc2)},
        },
    )
    # Mutant 1: ALL inputs survive (MS=0)!
    m1 = MutantSpec(
        uid=1, op="gf", targets=[(0, 3)],
        patches={0: {"bias": (np.array([3], dtype=np.int64), np.array([-99999.0], dtype=np.float32))}},
    )
    # Mutant 2: kills class 1 (Phase B) and class 2 (Phase A), while class 0 survives ALL 700 inputs!
    m2 = MutantSpec(
        uid=2, op="gf", targets=[(0, 3), (2, 0)],
        patches={
            0: {"weight": (np.array([3], dtype=np.int64), w_c3), "bias": (np.array([3], dtype=np.int64), b_c3)},
            2: {"weight": (np.array([0], dtype=np.int64), w_fc0)},
        },
    )
    mutants = [m0, m1, m2]
    y_np = y.numpy()

    out = []
    devs = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    for dev in devs:
        r_van = run_vanilla(model, x, y, mutants, num_classes=3, batch_size=128, device=dev, return_kill_matrix=True)
        for streaming in (True, False):
            in_ram_lim = 0 if streaming else 10**12
            r_sc = run_sieve_score(
                model, x, y, mutants, num_classes=3, batch_size=128, device=dev,
                use_streaming=streaming, in_ram_limit_bytes=in_ram_lim, collect_stats=True,
            )
            ex = verify_exactness(r_van, r_sc, y_np, 3, require_kill_matrix=False)
            print(f"  dev={dev:4s} streaming={str(streaming):5s} | van_D={r_van.class_kill_matrix.astype(int).tolist()} | sieve_D={r_sc.class_kill_matrix.astype(int).tolist()} | exact_ok={ex['exact_ok']}")
            assert ex["exact_ok"], f"FAILED tail test: {ex}"
            out.append({"device": dev, "streaming": streaming, "exactness": ex})
    return out


def test_dag_prog_cert_soundness():
    print("\n[TEST 2] DAG Progressive Certification Soundness (Residual DAG + ResNet-10)")
    # 1. ResNet-10 check: zero non-cut nodes in should_prog_cert!
    res10 = build_model("resnet10-cifar10", 10)
    res_oracle = SuffixLipschitzOracle(res10, torch.zeros((2, 3, 32, 32)))
    enabled_cuts = {li: res_oracle.dag_cut_after[li] for li, ok in res_oracle.should_prog_cert.items() if ok}
    print(f"  ResNet-10 enabled should_prog_cert nodes & cuts: {enabled_cuts}")
    for li, cut in enabled_cuts.items():
        assert cut == [li], f"UNSOUND non-cut node {li} with cut {cut}!"

    # 2. Natural Residual DAG counterexample (previously 10/10 FN!)
    wn0 = LinearReluNode(4, 64, activation=True)
    wn1 = LinearReluNode(64, 64, activation=True)
    wn2 = LinearReluNode(64, 64, activation=False)
    wn3 = AddReluNode(activation=False)
    wn4 = LinearReluNode(64, 64, activation=True)
    wn5 = LinearReluNode(64, 2, activation=False)
    with torch.no_grad():
        for mod in (wn0, wn1, wn2, wn4, wn5):
            mod.linear.weight.zero_(); mod.linear.bias.zero_()
        wn0.linear.weight[0, 0] = 1.0; wn0.linear.weight[1, 1] = 1.0
        wn1.linear.weight[0, 0] = 0.1; wn1.linear.bias.fill_(-100.0)
        wn2.linear.weight[0, 0] = 1.0; wn2.linear.weight[1, 1] = 1.0
        wn4.linear.weight[0, 0] = 1.0; wn4.linear.weight[1, 1] = 1.0
        wn5.linear.weight[0, 0] = 1.0; wn5.linear.weight[1, 1] = 1.0
    wmodel = MutationDAGModel([wn0, wn1, wn2, wn3, wn4, wn5], {0: (-1,), 1: (0,), 2: (0,), 3: (1, 2), 4: (3,), 5: (4,)})
    wmodel.eval()
    x = torch.zeros((10, 4), dtype=torch.float32); x[:, 0] = 2.0; x[:, 1] = 1.0
    y = torch.zeros(10, dtype=torch.long)
    w0_new = np.zeros((1, 4), dtype=np.float32); w0_new[0, 1] = 5.0
    w1_new = np.zeros((1, 64), dtype=np.float32); w1_new[0, 0] = 0.2
    wm = MutantSpec(
        uid=0, op="gf", targets=[(0, 1), (1, 0)],
        patches={
            0: {"weight": (np.array([1], dtype=np.int64), w0_new)},
            1: {"weight": (np.array([0], dtype=np.int64), w1_new)},
        },
    )
    r_van = run_vanilla(wmodel, x, y, [wm], num_classes=2, batch_size=10, device="cpu", return_kill_matrix=True)
    r_mat_cut = run_sieve_matrix(wmodel, x, y, [wm], num_classes=2, batch_size=10, device="cpu", use_prog_cert=True, use_frontier_cert=False, collect_stats=True)
    r_mat_fr = run_sieve_matrix(wmodel, x, y, [wm], num_classes=2, batch_size=10, device="cpu", use_prog_cert=True, use_frontier_cert=True, collect_stats=True)
    ex_cut = verify_exactness(r_van, r_mat_cut, y.numpy(), 2, require_kill_matrix=True)
    ex_fr = verify_exactness(r_van, r_mat_fr, y.numpy(), 2, require_kill_matrix=True)
    print(f"  Residual DAG fixed single-cut cert : exact_ok={ex_cut['exact_ok']} (FN={ex_cut['kill_fn']}, FP={ex_cut['kill_fp']})")
    print(f"  Residual DAG sound frontier cert   : exact_ok={ex_fr['exact_ok']} (FN={ex_fr['kill_fn']}, FP={ex_fr['kill_fp']})")
    assert ex_cut["exact_ok"] and ex_fr["exact_ok"]
    return {"resnet10_enabled_cuts": enabled_cuts, "single_cut": ex_cut, "frontier_cert": ex_fr}


def test_numerical_edge_cases():
    print("\n[TEST 3] Extreme Numerical Edge Cases (Tiny Margin 1e-7, Exact Tie 0.0, Subnormal 1e-38, NaN/Inf)")
    n0 = LinearReluNode(4, 8, activation=True)
    n1 = LinearReluNode(8, 2, activation=False)
    with torch.no_grad():
        n0.linear.weight.zero_(); n0.linear.bias.zero_()
        n0.linear.weight[0, 0] = 1.0; n0.linear.weight[1, 1] = 1.0; n0.linear.weight[2, 2] = 1.0
        n1.linear.weight.zero_(); n1.linear.bias.zero_()
        n1.linear.weight[0, 0] = 1.0; n1.linear.weight[1, 1] = 1.0; n1.linear.weight[1, 2] = 1.0
    model = MutationDAGModel([n0, n1], {0: (-1,), 1: (0,)})
    model.eval()

    x = torch.tensor([
        [1.0 + 1e-7, 1.0, 1.0, 0.0],   # tiny positive margin 1e-7 (well below 1e-5 guard!)
        [1.0,        1.0, 1.0, 0.0],   # exact tie margin = 0.0
        [1e-38,      0.0, 1e-38, 0.0], # subnormal underflow regime
        [2.0,        1.0, 1.0, 0.0],   # normal margin = 1.0
    ], dtype=torch.float32)
    y = torch.zeros(4, dtype=torch.long)

    # Mutant A: tiny perturbation that flips sample 0 (margin 1e-7)
    w_a = np.zeros((1, 4), dtype=np.float32); w_a[0, 2] = 1e-6
    m_tiny = MutantSpec(uid=0, op="gf", targets=[(0, 2)], patches={0: {"weight": (np.array([2], dtype=np.int64), w_a)}})
    # Mutant B: NaN weight injection (must NOT be certified survived!)
    w_nan = np.full((1, 4), np.nan, dtype=np.float32)
    m_nan = MutantSpec(uid=1, op="gf", targets=[(0, 2)], patches={0: {"weight": (np.array([2], dtype=np.int64), w_nan)}})
    # Mutant C: Inf weight injection (must NOT be certified survived!)
    w_inf = np.full((1, 4), np.inf, dtype=np.float32)
    m_inf = MutantSpec(uid=2, op="gf", targets=[(0, 2)], patches={0: {"weight": (np.array([2], dtype=np.int64), w_inf)}})

    muts = [m_tiny, m_nan, m_inf]
    r_van = run_vanilla(model, x, y, muts, num_classes=2, batch_size=4, device="cpu", return_kill_matrix=True)
    r_mat = run_sieve_matrix(model, x, y, muts, num_classes=2, batch_size=4, device="cpu", collect_stats=True)
    r_sc = run_sieve_score(model, x, y, muts, num_classes=2, batch_size=4, device="cpu", collect_stats=True)
    ex_mat = verify_exactness(r_van, r_mat, y.numpy(), 2, require_kill_matrix=True)
    ex_sc = verify_exactness(r_van, r_sc, y.numpy(), 2, require_kill_matrix=False)
    print(f"  Edge Cases SIEVE-Matrix: exact_ok={ex_mat['exact_ok']} | K_diff={ex_mat['kill_matrix_diff']} | D_diff={ex_mat['class_matrix_diff']}")
    print(f"  Edge Cases SIEVE-Score : exact_ok={ex_sc['exact_ok']} | D_diff={ex_sc['class_matrix_diff']}")
    assert ex_mat["exact_ok"] and ex_sc["exact_ok"]
    return {"sieve_matrix": ex_mat, "sieve_score": ex_sc}


def test_real_locked_models_strict_exactness():
    print("\n[TEST 4] Real Locked Models Full Class-Matrix D & Kill-Matrix K Verification (Strict IEEE FP32)")
    specs = [
        ("fcnn-fmnist",         0.01, 42, "cpu"),
        ("lenet5-mnist",        0.01, 42, "cpu"),
        ("lenet5-emnist",       0.0,  42, "cuda"),
        ("mobilenetv2-cifar10", 0.01, 42, "cuda"),
        ("resnet10-cifar10",    0.01, 43, "cuda"),
        ("rnn-imdb",            0.01, 42, "cuda"),
        ("vit-cifar10",         0.01, 42, "cuda"),
    ]
    rows = []
    for m_name, ratio, seed, dev in specs:
        if dev == "cuda" and not torch.cuda.is_available():
            dev = "cpu"
        model, x_te, y_te, nc, _ = rle.load_model_and_data(m_name)
        mutants, _ = rle.get_locked_mutants(model, m_name, x_te, y_te, ratio, seed, gen_device=dev)
        bs = rle.MODEL_BATCH_SIZES[m_name]
        y_np = y_te.numpy()

        r_van = run_vanilla(model, x_te, y_te, mutants, nc, batch_size=bs, device=dev, return_kill_matrix=True)
        r_mure = run_mure(model, x_te, y_te, mutants, nc, batch_size=bs, device=dev, single_pass_cache=True, return_kill_matrix=True)
        r_mat = run_sieve_matrix(model, x_te, y_te, mutants, nc, batch_size=bs, device=dev, collect_stats=True)
        r_sc = run_sieve_score(model, x_te, y_te, mutants, nc, batch_size=bs, device=dev, collect_stats=True)

        ex_mure = verify_exactness(r_van, r_mure, y_np, nc, require_kill_matrix=True)
        ex_mat = verify_exactness(r_van, r_mat, y_np, nc, require_kill_matrix=True)
        ex_sc = verify_exactness(r_van, r_sc, y_np, nc, require_kill_matrix=False)
        print(
            f"  {m_name:<20s} r={ratio:.2f} {dev:4s} | "
            f"Mure-Opt(K={ex_mure['kill_matrix_diff']},D={ex_mure['class_matrix_diff']}) | "
            f"SIEVE-Mat(K={ex_mat['kill_matrix_diff']},D={ex_mat['class_matrix_diff']},chunk={r_mat.extra['chunk_size']}) | "
            f"SIEVE-Score(D={ex_sc['class_matrix_diff']},FP={ex_sc['class_fp']},FN={ex_sc['class_fn']})"
        )
        assert ex_mure["exact_ok"], f"Mure-Opt failed on {m_name}: {ex_mure}"
        assert ex_mat["exact_ok"], f"SIEVE-Matrix failed on {m_name}: {ex_mat}"
        assert ex_sc["exact_ok"], f"SIEVE-Score failed on {m_name}: {ex_sc}"
        rows.append({
            "model": m_name, "ratio": ratio, "seed": seed, "device": dev,
            "mure_opt": ex_mure, "sieve_matrix": ex_mat, "sieve_score": ex_sc,
            "sieve_matrix_chunk_size": r_mat.extra["chunk_size"],
        })
    return rows


if __name__ == "__main__":
    set_strict_fp32()
    summary = {
        "test1_tail_scenarios": test_gpu_and_cpu_tail_scenarios(),
        "test2_dag_prog_cert": test_dag_prog_cert_soundness(),
        "test3_numerical_edge_cases": test_numerical_edge_cases(),
        "test4_real_locked_models": test_real_locked_models_strict_exactness(),
    }
    out_path = "/mnt/sda/ubuntu/lkx/papers/paper_dmt/experiments_v2/correctness/phase1_regression_results.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nALL PHASE 1 REGRESSION TESTS PASSED! Saved to {out_path}")
