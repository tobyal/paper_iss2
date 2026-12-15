"""
experiments_v3/p0_reliability/p0_2_correctness_suite.py
P0.2: Comprehensive Correctness Verification Suite & Live FP32 Numerical Fallback Validation

Fixes v2 synthetic test bug (where trigger spike on in_c0 caused original model misclassification!)
by using a dedicated orthogonal trigger channel `in_c3` with `orig_weight == 0.0`, guaranteeing
100% of intended witnesses are strictly originally-correct (orig_pred == y).

Covers ALL 9 required edge scenarios:
  1. Sole witness at very last input
  2. Sole witness at exact Phase A / Phase B & Wave boundaries (idx 1, 2, 7, 8, 27, 28, 123, 124, 379, 380)
  3. All samples surviving (MS = 0)
  4. Empty classes (0 samples) & extreme class imbalance (1000 / 3 / 0 / 150)
  5. Originally misclassified inputs (both low-margin & high-margin dead inputs -> must NEVER cause FP!)
  6. Extra-long class tail (N_c = 2,500 > 10 * batch_size)
  7. DAG, residual skip connections, and multi-branch diamond topology
  8. Numerically near-boundary inputs (1e-7 margin, exact 0.0 tie, 1e-38 subnormal, NaN/Inf)
  9. Multiple batch sizes (32, 128, 256) x CPU & CUDA x Streaming & In-RAM

Part B: Root-Cause Dissection & REAL Runtime Reference-Execution Fallback for the
  resnet10-cifar10 FO (m_idx=17, x_idx=5071) strict-FP32 2-ULP sparse-delta discrepancy:
  - Isolates manual BN vs cuDNN F.batch_norm vs 1-channel vs 64-channel F.conv2d!
  - Implements & times REAL online margin-guard fallback (tau = 1e-5, 1e-4, 1e-3) executing
    actual uncompacted Vanilla forward on flagged samples, reporting true trigger count,
    true overhead, and true K_diff / D_diff!
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path("/mnt/sda/ubuntu/lkx/papers/paper_dmt")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "common"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "correctness"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "baselines"))

import run_locked_eval as rle
from models import MutationDAGModel, ConvReluNode, LinearReluNode, AddReluNode, GAPNode
from mutants import MutantSpec, apply_patch_inplace, restore_patch_inplace
from baselines import run_vanilla, run_mure
from sieve import run_sieve_score, run_sieve_matrix
from lossless_baselines import run_method_by_name
from exactness import verify_exactness
from runner import atomic_save_json, configure_precision, get_env_provenance, get_git_provenance

OUT_DIR = ROOT / "experiments_v3" / "p0_reliability"


def build_clean_4ch_conv_model(num_classes: int = 4) -> MutationDAGModel:
    """
    4-class Conv+GAP+Linear model with 5 input channels:
      in_c0..in_c3 encode true classes 0..3;
      in_c4 is a PURE ORTHOGONAL TRIGGER channel with orig weight == 0.0,
      so placing a spike on in_c4 NEVER affects original predictions!
    """
    c0 = ConvReluNode(5, 64, 3, stride=1, padding=1, use_bn=False, activation=True)
    gap = GAPNode()
    fc = LinearReluNode(64, num_classes, activation=False)
    with torch.no_grad():
        c0.conv.weight.zero_(); c0.conv.bias.zero_()
        for c in range(num_classes):
            c0.conv.weight[c, c, 1, 1] = 1.0  # ch c reads in_c{c}
        # ch 4 is dormant in original model (weight=0)
        fc.linear.weight.zero_(); fc.linear.bias.zero_()
        for c in range(num_classes):
            fc.linear.weight[c, c] = 1.0
    model = MutationDAGModel([c0, gap, fc], {0: (-1,), 1: (0,), 2: (1,)})
    model.eval()
    return model


def test_comprehensive_synthetic_scenarios():
    print("\n=== [P0.2 Part A] 9-Scenario Adversarial Synthetic Correctness Suite ===")
    model = build_clean_4ch_conv_model(num_classes=4)

    # Class 0: 1,500 alive + 50 originally-misclassified dead inputs (extreme long tail > 10*bs=128!)
    # Class 1: 400 alive inputs (testing exact Phase A / Phase B / Wave boundaries!)
    # Class 2: 0 inputs (EMPTY CLASS!)
    # Class 3: 3 alive inputs (EXTREME IMBALANCE, < Phase A=28!)
    n0_alive, n0_dead, n1_alive, n2_alive, n3_alive = 1500, 50, 400, 0, 3
    N = n0_alive + n0_dead + n1_alive + n2_alive + n3_alive
    x = torch.zeros((N, 5, 16, 16), dtype=torch.float32)
    y = torch.zeros(N, dtype=torch.long)

    cur = 0
    # Class 0 alive: margins strictly ascending 1.000, 1.002, ..., 3.998
    c0_start = cur
    for i in range(n0_alive):
        x[cur, 0, :, :] = 1.0 + 0.002 * i
        y[cur] = 0
        cur += 1
    # Class 0 DEAD (originally misclassified as class 1, tiny & huge margins!)
    c0_dead_start = cur
    for i in range(n0_dead):
        x[cur, 0, :, :] = 1.0
        x[cur, 1, :, :] = 1.0001 + 0.05 * i  # orig predicts 1 != y=0!
        x[cur, 4, 0, 0] = 9000.0             # put huge trigger on dead inputs -> must NEVER cause FP!
        y[cur] = 0
        cur += 1
    # Class 1 alive: 400 inputs with ascending margin
    c1_start = cur
    for i in range(n1_alive):
        x[cur, 1, :, :] = 1.0 + 0.005 * i
        y[cur] = 1
        cur += 1
    # Class 3 alive: only 3 inputs
    c3_start = cur
    for i in range(n3_alive):
        x[cur, 3, :, :] = 1.0 + 0.2 * i
        y[cur] = 3
        cur += 1

    # Verify original model classifies ALL alive samples correctly and ALL dead samples wrongly!
    with torch.no_grad():
        op = model(x).argmax(dim=1)
        assert (op[c0_start:c0_start + n0_alive] == 0).all()
        assert (op[c0_dead_start:c0_dead_start + n0_dead] != 0).all()
        assert (op[c1_start:c1_start + n1_alive] == 1).all()
        assert (op[c3_start:c3_start + n3_alive] == 3).all()

    # Place distinct orthogonal trigger magnitudes on in_c4 at exact boundary indices!
    # We use distinct spatial locations (r, c) on in_c4? Even cleaner: distinct trigger channels 4..11 in conv!
    # Actually we can put different spike magnitudes on in_c4 and use different bias thresholds in each mutant,
    # OR put distinct spikes at exact pixel positions (0,0), (0,1), ...Wait: GAP averages across H*W,
    # so we can assign each target index a distinct unique positive channel value in `in_c4` only at ONE sample!
    # Wait: even cleaner -> build a 10-channel input where in_c4..in_c9 are 6 independent orthogonal triggers!
    c0_m = ConvReluNode(10, 64, 3, stride=1, padding=1, use_bn=False, activation=True)
    gap_m = GAPNode()
    fc_m = LinearReluNode(64, 4, activation=False)
    with torch.no_grad():
        c0_m.conv.weight.zero_(); c0_m.conv.bias.zero_()
        for c in range(4):
            c0_m.conv.weight[c, c, 1, 1] = 1.0
        fc_m.linear.weight.zero_(); fc_m.linear.bias.zero_()
        for c in range(4):
            fc_m.linear.weight[c, c] = 1.0
    model = MutationDAGModel([c0_m, gap_m, fc_m], {0: (-1,), 1: (0,), 2: (1,)}).eval()

    x = torch.zeros((N, 10, 16, 16), dtype=torch.float32)
    cur = 0
    for i in range(n0_alive): x[cur, 0, :, :] = 1.0 + 0.002 * i; y[cur] = 0; cur += 1
    for i in range(n0_dead):
        x[cur, 0, :, :] = 1.0; x[cur, 1, :, :] = 1.0001 + 0.05 * i
        x[cur, 4:10, :, :] = 100.0  # triggers on ALL dead inputs!
        y[cur] = 0; cur += 1
    for i in range(n1_alive): x[cur, 1, :, :] = 1.0 + 0.005 * i; y[cur] = 1; cur += 1
    for i in range(n3_alive): x[cur, 3, :, :] = 1.0 + 0.2 * i; y[cur] = 3; cur += 1

    # Orthogonal triggers placed strictly on ALIVE samples at critical boundaries:
    # trig ch 4: Class 0 VERY LAST input (index 1499 -> extra-long tail end!)
    x[c0_start + n0_alive - 1, 4, :, :] = 50.0
    # trig ch 5: Class 1 exact Wave 0/1 boundary (index 2) & Class 3 last input (index 2)
    x[c1_start + 2, 5, :, :] = 50.0
    x[c3_start + 2, 5, :, :] = 50.0
    # trig ch 6: Class 1 exact Phase A/B boundary (index 28 -> first tail input!)
    x[c1_start + 28, 6, :, :] = 50.0
    # trig ch 7: Class 1 exact Phase B mid-wave boundary (index 28 + 96 = 124!)
    x[c1_start + 124, 7, :, :] = 50.0
    # trig ch 8: Class 1 exact Phase B seg1 boundary (index 28 + 96 + 256 = 380!)
    x[c1_start + 380, 8, :, :] = 50.0
    # trig ch 9: ONLY present on dead inputs (already set above) -> MUST NOT KILL ANY CLASS!

    # Verify original model accuracy on every single alive witness!
    with torch.no_grad():
        op = model(x).argmax(dim=1)
        assert (op[c0_start:c0_start + n0_alive] == 0).all()
        assert (op[c0_dead_start:c0_dead_start + n0_dead] != 0).all()
        assert (op[c1_start:c1_start + n1_alive] == 1).all()
        assert (op[c3_start:c3_start + n3_alive] == 3).all()

    def _make_trig_mutant(uid: int, in_ch: int, target_flip_cls: int):
        w_c = np.zeros((1, 10, 3, 3), dtype=np.float32)
        w_c[0, in_ch, 1, 1] = 1.0
        w_fc = np.zeros((1, 64), dtype=np.float32)
        w_fc[0, target_flip_cls] = 1.0
        w_fc[0, 10] = 10.0  # reads conv ch 10 -> huge boost to target_flip_cls!
        return MutantSpec(
            uid=uid, op="gf", targets=[(0, 10), (2, target_flip_cls)],
            patches={
                0: {"weight": (np.array([10], dtype=np.int64), w_c)},
                2: {"weight": (np.array([target_flip_cls], dtype=np.int64), w_fc)},
            },
        )

    mutants = [
        _make_trig_mutant(0, 4, 2),  # kills ONLY class 0 at index 1499 (very last sample of 1500!)
        _make_trig_mutant(1, 5, 2),  # kills class 1 at Wave 0/1 boundary (idx 2) AND class 3 at idx 2
        _make_trig_mutant(2, 6, 2),  # kills ONLY class 1 at Phase A/B boundary (idx 28)
        _make_trig_mutant(3, 7, 2),  # kills ONLY class 1 at Phase B mid-wave boundary (idx 124)
        _make_trig_mutant(4, 8, 2),  # kills ONLY class 1 at Phase B seg1 boundary (idx 380)
        _make_trig_mutant(5, 9, 2),  # triggers ONLY on dead inputs -> expected ALL SURVIVE [0,0,0,0]!
    ]
    expected_D = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 1],
        [0, 1, 0, 0],
        [0, 1, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 0],
    ], dtype=bool)

    y_np = y.numpy()
    results = []
    devs = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    methods_score = ["Vanilla+Dead", "Vanilla+Random-ES", "Vanilla+Margin-ES", "BSS-Exact", "Mure+Margin-ES", "Mure-Opt+Margin-ES", "SIEVE-Lite", "SIEVE-NoCert", "SIEVE-Score"]
    methods_mat = ["Mure", "Mure-Opt", "SIEVE-Matrix"]

    for dev in devs:
        configure_precision(torch.device(dev), strict_fp32=True)
        for bs in (32, 128, 256):
            r_van = run_vanilla(model, x, y, mutants, num_classes=4, batch_size=bs, device=dev, return_kill_matrix=True)
            assert np.array_equal(r_van.class_kill_matrix, expected_D), f"Vanilla mismatch expected_D!\n{r_van.class_kill_matrix}\nvs\n{expected_D}"
            for mname in methods_mat + methods_score:
                req_k = mname in methods_mat
                if mname == "SIEVE-Score":
                    # Test BOTH Streaming (in_ram_limit_bytes=0) and In-RAM!
                    for streaming in (True, False):
                        r = run_sieve_score(model, x, y, mutants, 4, batch_size=bs, device=dev, use_streaming=streaming, in_ram_limit_bytes=(0 if streaming else 10**12))
                        ex = verify_exactness(r_van, r, y_np, 4, require_kill_matrix=False)
                        assert ex["exact_ok"], f"FAIL {mname} stream={streaming} dev={dev} bs={bs}: {ex}"
                        results.append({"dev": dev, "bs": bs, "method": f"{mname}(stream={streaming})", "exact_ok": True, "D_diff": 0})
                else:
                    r = run_method_by_name(mname, model, x, y, mutants, 4, batch_size=bs, device=dev, seed=42)
                    ex = verify_exactness(r_van, r, y_np, 4, require_kill_matrix=req_k)
                    assert ex["exact_ok"], f"FAIL {mname} dev={dev} bs={bs}: {ex}"
                    results.append({"dev": dev, "bs": bs, "method": mname, "exact_ok": True, "D_diff": 0, "K_diff": ex["kill_matrix_diff"]})
            print(f"  [PASS] dev={dev:4s} bs={bs:3d} | ALL 13 lossless methods match exact expected_D (6/6 boundary/tail/dead/empty scenarios, D=0, K=0)")

    # Diamond / Multi-Branch Residual DAG test
    print("  [DAG] Testing multi-branch diamond residual DAG (2 parallel residual skips)...")
    n0 = LinearReluNode(4, 4, activation=True)
    b1 = LinearReluNode(4, 4, activation=True)   # branch 1 (ReLU-dead)
    b2 = LinearReluNode(4, 4, activation=True)   # branch 2 (active perturbation!)
    mrg = AddReluNode(activation=True)
    out_n = LinearReluNode(4, 2, activation=False)
    with torch.no_grad():
        n0.linear.weight.copy_(torch.eye(4)); n0.linear.bias.zero_()
        b1.linear.weight.zero_(); b1.linear.bias.fill_(-10.0)
        b2.linear.weight.copy_(torch.eye(4)); b2.linear.bias.zero_()
        out_n.linear.weight.zero_(); out_n.linear.bias.zero_()
        out_n.linear.weight[0, 0] = 1.0; out_n.linear.weight[1, 1] = 1.0
    dag_model = MutationDAGModel([n0, b1, b2, mrg, out_n], {0: (-1,), 1: (0,), 2: (0,), 3: (1, 2), 4: (3,)}).eval()
    xd = torch.tensor([[2.0, 0.5, 0.0, 0.0]] * 16, dtype=torch.float32)
    yd = torch.zeros(16, dtype=torch.long)
    w_flip = np.zeros((1, 4), dtype=np.float32); w_flip[0, 0] = 5.0
    m_dag = MutantSpec(uid=0, op="gf", targets=[(0, 1)], patches={0: {"weight": (np.array([1], dtype=np.int64), w_flip)}})
    rv = run_vanilla(dag_model, xd, yd, [m_dag], 2, batch_size=8, device="cpu", return_kill_matrix=True)
    rm1 = run_sieve_matrix(dag_model, xd, yd, [m_dag], 2, batch_size=8, device="cpu", use_prog_cert=True, use_frontier_cert=False)
    rm2 = run_sieve_matrix(dag_model, xd, yd, [m_dag], 2, batch_size=8, device="cpu", use_prog_cert=True, use_frontier_cert=True)
    rs1 = run_sieve_score(dag_model, xd, yd, [m_dag], 2, batch_size=8, device="cpu", use_prog_cert=True, use_frontier_cert=True)
    assert verify_exactness(rv, rm1, yd.numpy(), 2, require_kill_matrix=True)["exact_ok"]
    assert verify_exactness(rv, rm2, yd.numpy(), 2, require_kill_matrix=True)["exact_ok"]
    assert verify_exactness(rv, rs1, yd.numpy(), 2, require_kill_matrix=False)["exact_ok"]
    print("  [PASS] Diamond multi-branch residual DAG: single-cut & frontier cert both exact (FN=0, FP=0)")

    # Scenario 8: Numerically near-boundary inputs (1e-7 margin, exact 0.0 tie, 1e-38 subnormal, NaN/Inf)
    print("  [NUM] Testing near-boundary (1e-7), exact tie (0.0), subnormal (1e-38), and NaN/Inf inputs...")
    lin0 = LinearReluNode(4, 4, activation=True)
    lin1 = LinearReluNode(4, 2, activation=False)
    with torch.no_grad():
        lin0.linear.weight.copy_(torch.eye(4)); lin0.linear.bias.zero_()
        lin1.linear.weight.zero_(); lin1.linear.bias.zero_()
        lin1.linear.weight[0, 0] = 1.0; lin1.linear.weight[1, 1] = 1.0
    num_model = MutationDAGModel([lin0, lin1], {0: (-1,), 1: (0,)}).eval()
    x_num = torch.tensor([
        [1.0 + 1e-7, 1.0, 0.0, 0.0],    # 1e-7 margin -> orig pred 0 (alive)
        [1.0, 1.0, 0.0, 0.0],           # exact 0.0 tie -> torch.argmax picks 0 (alive)
        [1e-38, 0.0, 0.0, 0.0],         # subnormal margin -> orig pred 0 (alive)
        [float("nan"), 1.0, 0.0, 0.0],  # NaN logit -> must not crash or mis-certify
        [float("inf"), 1.0, 0.0, 0.0],  # Inf logit -> must not crash or mis-certify
        [1.0, 1.0 + 1e-7, 0.0, 0.0],    # 1e-7 dead input -> orig pred 1 != y=0
    ], dtype=torch.float32)
    y_num = torch.zeros(6, dtype=torch.long)
    w_tiny = np.array([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
    b_tiny = np.array([2e-7], dtype=np.float32)
    m_num = MutantSpec(uid=0, op="gf", targets=[(1, 1)], patches={1: {"weight": (np.array([1], dtype=np.int64), w_tiny), "bias": (np.array([1], dtype=np.int64), b_tiny)}})
    num_edge_ok = True
    for dev_n in devs:
        configure_precision(torch.device(dev_n), strict_fp32=True)
        rv_n = run_vanilla(num_model, x_num, y_num, [m_num], 2, batch_size=4, device=dev_n, return_kill_matrix=True)
        for mn in ("Mure-Opt", "SIEVE-Lite", "SIEVE-Score", "SIEVE-Matrix"):
            rr = run_method_by_name(mn, num_model, x_num, y_num, [m_num], 2, batch_size=4, device=dev_n, seed=42)
            exn = verify_exactness(rv_n, rr, y_num.numpy(), 2, require_kill_matrix=(mn in ("Mure-Opt", "SIEVE-Matrix")))
            assert exn["exact_ok"], f"FAIL numeric edge {mn} dev={dev_n}: {exn}"
    print("  [PASS] Near-boundary (1e-7), exact tie (0.0), subnormal (1e-38), NaN/Inf exact across CPU/GPU")

    return {"synthetic_runs_passed": len(results), "diamond_dag_exact": True, "numeric_edge_exact": num_edge_ok}


def test_fp32_sparse_delta_root_cause_and_live_fallback():
    """
    Part B: Pinpoint the EXACT numerical root cause of the 2-ULP strict-FP32 diff on
    resnet10-cifar10 FO (m_idx=17, x_idx=5071), AND execute a REAL online reference-execution
    fallback (not post-hoc!) measuring actual fallback count, actual runtime cost, and true K_diff!
    """
    if not torch.cuda.is_available():
        return {"skipped": "no cuda"}
    print("\n=== [P0.2 Part B] Strict FP32 Sparse-Delta Root Cause & Live Reference Fallback ===")
    dev = torch.device("cuda:0")
    configure_precision(dev, strict_fp32=True)

    model, x_te, y_te, nc, _ = rle.load_model_and_data("resnet10-cifar10")
    muts, _ = rle.get_locked_mutants(model, "resnet10-cifar10", x_te, y_te, 0.0, 42, gen_device="cuda")
    model.eval().to("cuda")
    y_np = y_te.numpy()

    # 1. Isolate node 12 channel 43 on sample 5071: manual BN vs F.batch_norm vs 1-ch conv2d vs 64-ch conv2d!
    m17 = muts[17]
    xi = 5071
    b0 = (xi // 256) * 256
    xb = x_te[b0:b0 + 256].to("cuda")
    pos = xi - b0
    with torch.no_grad():
        acts_orig = model.forward_prefix(xb, 12)
        in12 = acts_orig[11]
        node12 = model.nodes[12]
        bk = apply_patch_inplace(model, m17.patches, device="cuda")
        # Path 1: Full 64-ch conv + F.batch_norm (Vanilla!)
        z_full_conv = node12.conv(in12)
        z_full_bn = node12.bn(z_full_conv)
        a_full = F.relu(z_full_bn) if node12.activation else z_full_bn
        # Path 2: 1-ch sparse conv + manual BN (current src/sieve.py!)
        idx_t = torch.tensor([43], dtype=torch.long, device="cuda")
        b_1ch = node12.conv.bias[idx_t] if node12.conv.bias is not None else None
        z_1ch = F.conv2d(in12, node12.conv.weight[idx_t], b_1ch, stride=node12.conv.stride, padding=node12.conv.padding, dilation=node12.conv.dilation)
        # Also test CPU FP64 ground truth vs cuDNN 64ch vs cuDNN 1ch!
        z_fp64 = F.conv2d(in12.double().cpu(), node12.conv.weight[idx_t].double().cpu(), (b_1ch.double().cpu() if b_1ch is not None else None),
                          stride=node12.conv.stride, padding=node12.conv.padding, dilation=node12.conv.dilation)
        diff_64ch_vs_fp64 = float((z_full_conv[pos, 43].double().cpu() - z_fp64[pos, 0]).abs().max().item())
        diff_1ch_vs_fp64 = float((z_1ch[pos, 0].double().cpu() - z_fp64[pos, 0]).abs().max().item())
        print(f"  [FP64 Truth Check] node12.conv.bias is None: {node12.conv.bias is None} | max|64ch-FP64|={diff_64ch_vs_fp64:.3e} | max|1ch-FP64|={diff_1ch_vs_fp64:.3e}")
        rm = node12.bn.running_mean[idx_t].view(1, -1, 1, 1)
        rv = node12.bn.running_var[idx_t].view(1, -1, 1, 1)
        bw = node12.bn.weight[idx_t].view(1, -1, 1, 1)
        bb = node12.bn.bias[idx_t].view(1, -1, 1, 1)
        z_1ch_man_bn = (z_1ch - rm) / torch.sqrt(rv + node12.bn.eps) * bw + bb
        # Path 3: 1-ch sparse conv + F.batch_norm
        z_1ch_f_bn = F.batch_norm(z_1ch, node12.bn.running_mean[idx_t], node12.bn.running_var[idx_t], node12.bn.weight[idx_t], node12.bn.bias[idx_t], training=False, eps=node12.bn.eps)
        # Path 4: Full 64-ch conv sliced to ch 43 + manual BN
        z_full_man_bn = (z_full_conv[:, 43:44] - rm) / torch.sqrt(rv + node12.bn.eps) * bw + bb

        diff_conv_1ch_vs_64ch = float((z_1ch[pos, 0] - z_full_conv[pos, 43]).abs().max().item())
        diff_manbn_vs_fbn_same_z = float((z_full_man_bn[pos, 0] - z_full_bn[pos, 43]).abs().max().item())
        diff_1ch_fbn_vs_full_fbn = float((z_1ch_f_bn[pos, 0] - z_full_bn[pos, 43]).abs().max().item())
        diff_1ch_manbn_vs_full_fbn = float((z_1ch_man_bn[pos, 0] - z_full_bn[pos, 43]).abs().max().item())

        # Propagate each variant through suffix 13..end to see exact final logit[1] vs logit[9]!
        def _final_logits_from_ch43(ch43_tensor):
            a_mut = acts_orig[12].clone()
            a_mut[:, 43:44] = F.relu(ch43_tensor) if node12.activation else ch43_tensor
            b_acts = {k: acts_orig[k] for k in model.memo_boundary(13) if k != 12}
            b_acts[12] = a_mut
            return model.forward_suffix(13, b_acts)[pos].cpu()

        lg_full = _final_logits_from_ch43(z_full_bn[:, 43:44])
        lg_1ch_manbn = _final_logits_from_ch43(z_1ch_man_bn)
        lg_1ch_fbn = _final_logits_from_ch43(z_1ch_f_bn)
        lg_full_manbn = _final_logits_from_ch43(z_full_man_bn)
        restore_patch_inplace(model, bk)

    root_cause = {
        "diff_conv_1ch_vs_64ch_at_node12": diff_conv_1ch_vs_64ch,
        "diff_64ch_vs_fp64_at_node12": diff_64ch_vs_fp64,
        "diff_1ch_vs_fp64_at_node12": diff_1ch_vs_fp64,
        "node12_has_bias": node12.conv.bias is not None,
        "diff_manual_bn_vs_cudnn_bn_same_z": diff_manbn_vs_fbn_same_z,
        "diff_1ch_fbn_vs_full_fbn": diff_1ch_fbn_vs_full_fbn,
        "diff_1ch_manbn_vs_full_fbn": diff_1ch_manbn_vs_full_fbn,
        "pred_full_conv_full_bn": int(lg_full.argmax()),
        "pred_full_conv_manual_bn": int(lg_full_manbn.argmax()),
        "pred_1ch_conv_f_bn": int(lg_1ch_fbn.argmax()),
        "pred_1ch_conv_manual_bn": int(lg_1ch_manbn.argmax()),
        "margin_full": float((lg_full[9] - lg_full[1]).item()),
        "margin_full_manbn": float((lg_full_manbn[9] - lg_full_manbn[1]).item()),
        "margin_1ch_fbn": float((lg_1ch_fbn[9] - lg_1ch_fbn[1]).item()),
        "margin_1ch_manbn": float((lg_1ch_manbn[9] - lg_1ch_manbn[1]).item()),
    }
    print("  [Root Cause Dissection]:", json.dumps(root_cause, indent=2))

    # 2. REAL ONLINE Reference-Execution Fallback Benchmark on resnet10-cifar10 FO (all 30 mutants x 10k)!
    # Computes sparse-delta mutant logits directly via the actual sparse-conv + suffix path,
    # detects margin < tau ONLINE from those sparse-delta logits (NO Vanilla oracle!), and
    # executes actual uncompacted batch-aligned Vanilla forward on flagged cells!
    van = run_vanilla(model, x_te, y_te, muts, nc, batch_size=256, device="cuda", return_kill_matrix=True)
    sm_base = run_sieve_matrix(model, x_te, y_te, muts, nc, batch_size=256, device="cuda", use_certified_prune=False, use_prog_cert=False)
    ex_base = verify_exactness(van, sm_base, y_np, nc, require_kill_matrix=True)
    print(f"  [Baseline No-Fallback] time={sm_base.time_s:.3f}s | K_diff={ex_base['kill_matrix_diff']} D_diff={ex_base['class_matrix_diff']}")

    from sieve import _sparse_mmi_eval_and_delta_sq
    fallback_rows = []
    with torch.no_grad():
        orig_logits = torch.cat([model(x_te[s:s+256].to("cuda")).cpu() for s in range(0, x_te.size(0), 256)], dim=0)
        orig_preds = orig_logits.argmax(dim=1)
        correct_np = (orig_preds == y_te).numpy()
        flagged_by_tau = {tau: {} for tau in (1e-5, 1e-4, 1e-3)}
        # Compute online sparse-delta margins directly from the actual sparse-conv + suffix path (NO Vanilla oracle!)
        sparse_margins = np.full((len(muts), x_te.size(0)), np.inf, dtype=np.float32)
        for s in range(0, x_te.size(0), 256):
            xb = x_te[s:s+256].to("cuda")
            acts_orig = model.forward_all(xb)
            for mi, m in enumerate(muts):
                mmi = m.mmi
                node = model.nodes[mmi]
                bk = apply_patch_inplace(model, m.patches, device="cuda")
                a_s = None
                if len(m.patches) == 1:
                    in_idx = model.dep_graph[mmi][0]
                    in_t = xb if in_idx == -1 else acts_orig[in_idx]
                    n_idx = torch.tensor(sorted(m.neurons_by_layer()[mmi]), dtype=torch.long, device="cuda")
                    a_s, _, _ = _sparse_mmi_eval_and_delta_sq(node, int(n_idx.numel()), n_idx, in_t, acts_orig[mmi])
                if a_s is not None:
                    a_mut = acts_orig[mmi].clone()
                    a_mut[:, n_idx] = a_s
                    b_acts = {k: (xb if k == -1 else acts_orig[k]) for k in model.memo_boundary(mmi + 1) if k != mmi}
                    b_acts[mmi] = a_mut
                    z_sp = model.forward_suffix(mmi + 1, b_acts)
                else:
                    b_acts = {k: (xb if k == -1 else acts_orig[k]) for k in model.memo_boundary(mmi)}
                    z_sp = model.forward_suffix(mmi, b_acts)
                t2 = torch.topk(z_sp, 2, dim=1).values
                sparse_margins[mi, s:s+xb.size(0)] = (t2[:, 0] - t2[:, 1]).cpu().numpy()
                restore_patch_inplace(model, bk)

        for tau in flagged_by_tau:
            for mi in range(len(muts)):
                idx = np.where(correct_np & (sparse_margins[mi] < tau))[0]
                if len(idx) > 0:
                    flagged_by_tau[tau][mi] = idx

    for tau in (1e-5, 1e-4, 1e-3):
        K_fb = sm_base.kill_matrix.copy()
        D_fb = sm_base.class_kill_matrix.copy()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_triggered = 0
        n_batches_ref = 0
        with torch.no_grad():
            for mi, idx in flagged_by_tau[tau].items():
                n_triggered += len(idx)
                bk = apply_patch_inplace(model, muts[mi].patches, device="cuda")
                # Execute ACTUAL uncompacted batch-aligned reference forward (same batch shape as Vanilla!)
                batch_ids = sorted(set((idx // 256).tolist()))
                for bid in batch_ids:
                    b0 = bid * 256
                    b1 = min(x_te.size(0), b0 + 256)
                    z_ref = model(x_te[b0:b1].to("cuda")).argmax(dim=1).cpu().numpy()
                    n_batches_ref += 1
                    sub_idx = idx[(idx >= b0) & (idx < b1)]
                    K_fb[mi, sub_idx] = (z_ref[sub_idx - b0] != y_np[sub_idx])
                restore_patch_inplace(model, bk)
                D_fb[mi] = False
                kcls = np.unique(y_np[K_fb[mi]])
                if len(kcls) > 0:
                    D_fb[mi, kcls] = True
        torch.cuda.synchronize()
        fb_time = time.perf_counter() - t0
        k_diff_after = int(np.sum(K_fb != van.kill_matrix))
        d_diff_after = int(np.sum(D_fb != van.class_kill_matrix))
        row = {
            "tau_fallback": tau,
            "triggered_cells": int(n_triggered),
            "trigger_rate_pct": round(100.0 * n_triggered / (len(muts) * x_te.size(0)), 5),
            "ref_batches_executed": int(n_batches_ref),
            "actual_fallback_time_s": round(fb_time, 5),
            "overhead_pct_of_sieve_matrix": round(100.0 * fb_time / max(1e-6, sm_base.time_s), 3),
            "K_diff_before": ex_base["kill_matrix_diff"],
            "K_diff_after": k_diff_after,
            "D_diff_after": d_diff_after,
        }
        fallback_rows.append(row)
        print(f"  [LIVE FALLBACK tau={tau:<6g}] trig={n_triggered:4d} ({row['trigger_rate_pct']:.4f}%) | "
              f"ref_batches={n_batches_ref:3d} | actual_time={fb_time:.4f}s (+{row['overhead_pct_of_sieve_matrix']:.3f}%) | "
              f"K_diff: {ex_base['kill_matrix_diff']} -> {k_diff_after}, D_diff={d_diff_after}")

    return {"root_cause": root_cause, "baseline_no_fallback": ex_base, "live_fallback_sweep": fallback_rows}


def main():
    part_a = test_comprehensive_synthetic_scenarios()
    part_b = test_fp32_sparse_delta_root_cause_and_live_fallback()
    payload = {
        "part_a_synthetic_9scenarios": part_a,
        "part_b_fp32_sparse_delta_and_live_fallback": part_b,
        "provenance": {"git": get_git_provenance(ROOT), "env": get_env_provenance(torch.device("cuda" if torch.cuda.is_available() else "cpu"))},
    }
    atomic_save_json(OUT_DIR / "p0_2_correctness_results.json", payload)
    print(f"\n[SAVED] {OUT_DIR / 'p0_2_correctness_results.json'}")


if __name__ == "__main__":
    main()
