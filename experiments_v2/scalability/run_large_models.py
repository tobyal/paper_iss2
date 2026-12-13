"""
experiments_v2/scalability/run_large_models.py
Section 17: Standard Larger Model Architectures (ResNet-18: 11.2M params, 8 residual blocks;
VGG-11-BN: 9.2M params, 8 conv + 3 FC layers) constructed faithfully as MutationDAGModel on CIFAR-10.
Trains / loads cached checkpoints under experiments_v2/scalability/ckpts/, records full architectural
metadata (params, FLOPs, depth, DAG topology, activation footprint, mutable units, test accuracy,
mutant acceptance rate), and benchmarks Vanilla, Mure-Opt, Mure-Opt-GPU-Resident, Vanilla+Margin-ES,
Mure-Opt+Margin-ES, Mure-GPU+Margin-ES, SIEVE-Lite, SIEVE-NoCert, SIEVE-Score, SIEVE-Matrix!
"""
import argparse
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
sys.path.insert(0, str(ROOT / "experiments_v2" / "gpu_profiling"))

from datasets import load_dataset
from models import (
    MutationDAGModel, ConvReluNode, AddReluNode, MaxPoolNode,
    GAPNode, FlattenNode, LinearReluNode,
)
from lipschitz import SuffixLipschitzOracle
from mutants import generate_mutants, eval_accuracy
from baselines import run_vanilla
from lossless_baselines import run_method_by_name
from run_gpu_strong_baselines import run_mure_gpu_resident, run_gpu_margin_es
from exactness import verify_exactness
from runner import atomic_save_json, configure_precision, get_env_provenance, get_git_provenance, warmup_model


def build_resnet18_cifar(num_classes=10) -> MutationDAGModel:
    """Standard ResNet-18 (11.17M params, 2-2-2-2 basic residual blocks, CIFAR 3x3 stem)."""
    nodes = []
    dep = {}

    def add(mod, preds):
        idx = len(nodes)
        nodes.append(mod)
        dep[idx] = tuple(preds)
        return idx

    x = add(ConvReluNode(3, 64, 3, stride=1, padding=1, use_bn=True, activation=True), [-1])

    def res_block(x_idx, in_c, out_c, stride):
        y = add(ConvReluNode(in_c, out_c, 3, stride=stride, padding=1, use_bn=True, activation=True), [x_idx])
        y = add(ConvReluNode(out_c, out_c, 3, stride=1, padding=1, use_bn=True, activation=False), [y])
        if stride != 1 or in_c != out_c:
            sc = add(ConvReluNode(in_c, out_c, 1, stride=stride, padding=0, use_bn=True, activation=False), [x_idx])
        else:
            sc = x_idx
        return add(AddReluNode(activation=True), [y, sc])

    # Layer 1: 2 blocks (64->64)
    x = res_block(x, 64, 64, 1)
    x = res_block(x, 64, 64, 1)
    # Layer 2: 2 blocks (64->128)
    x = res_block(x, 64, 128, 2)
    x = res_block(x, 128, 128, 1)
    # Layer 3: 2 blocks (128->256)
    x = res_block(x, 128, 256, 2)
    x = res_block(x, 256, 256, 1)
    # Layer 4: 2 blocks (256->512)
    x = res_block(x, 256, 512, 2)
    x = res_block(x, 512, 512, 1)

    x = add(GAPNode(), [x])
    x = add(LinearReluNode(512, num_classes, False), [x])
    return MutationDAGModel(nodes, dep)


def build_vgg11_bn_cifar(num_classes=10) -> MutationDAGModel:
    """Standard VGG-11-BN (9.75M params, 8 Conv-BN-ReLU + 5 MaxPool + 2 FC) for CIFAR-10."""
    cfg = [64, "M", 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"]
    nodes = []
    dep = {}
    in_c = 3
    prev = -1
    for v in cfg:
        idx = len(nodes)
        if v == "M":
            nodes.append(MaxPoolNode(2, 2))
        else:
            nodes.append(ConvReluNode(in_c, v, 3, stride=1, padding=1, use_bn=True, activation=True))
            in_c = v
        dep[idx] = (prev,)
        prev = idx
    # Flatten -> Linear(512, 512) -> Linear(512, 10)
    idx = len(nodes); nodes.append(FlattenNode()); dep[idx] = (prev,); prev = idx
    idx = len(nodes); nodes.append(LinearReluNode(512, 512, True)); dep[idx] = (prev,); prev = idx
    idx = len(nodes); nodes.append(LinearReluNode(512, num_classes, False)); dep[idx] = (prev,)
    return MutationDAGModel(nodes, dep)


def train_or_load(arch: str, x_tr, y_tr, x_te, y_te, nc: int, ckpt_dir: Path, device: str):
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{arch}_cifar10_s42.pt"
    model = build_resnet18_cifar(nc) if arch == "resnet18" else build_vgg11_bn_cifar(nc)
    if ckpt_path.exists():
        d = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(d["state_dict"])
        model.eval()
        return model, float(d["test_acc"])

    print(f"  [TRAIN] Training {arch} on CIFAR-10 ({device}, 10 epochs)...")
    torch.manual_seed(42)
    np.random.seed(42)
    model.to(device).train()
    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)
    n_tr = x_tr.size(0)
    bs = 128
    for ep in range(10):
        perm = torch.randperm(n_tr)
        for s in range(0, n_tr, bs):
            idx = perm[s:s+bs]
            xb, yb = x_tr[idx].to(device), y_tr[idx].to(device)
            # Light horizontal flip augmentation
            if torch.rand(1).item() < 0.5:
                xb = torch.flip(xb, dims=[3])
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    acc = eval_accuracy(model, x_te, y_te, batch_size=256, device=device)
    print(f"  [TRAINED] {arch}: CIFAR-10 test_acc = {acc:.4f}")
    model.cpu()
    torch.save({"state_dict": model.state_dict(), "test_acc": acc, "arch": arch}, ckpt_path)
    return model, float(acc)


def evaluate_large_model(arch: str, out_dir: Path, device: str = "cuda"):
    dev = torch.device(device)
    configure_precision(dev, strict_fp32=True)
    x_tr, y_tr, x_te, y_te, nc = load_dataset("cifar10")
    model, test_acc = train_or_load(arch, x_tr, y_tr, x_te, y_te, nc, out_dir / "ckpts", device)
    model.eval().to(device)

    n_params = sum(p.numel() for p in model.parameters())
    oracle = SuffixLipschitzOracle(model, x_te[:2].to(device))
    tot_flops = sum(oracle.node_flops.values())
    total_units = sum(u for _, _, u in model.mutable_nodes)
    acts = model.forward_all(x_te[:1].to(device))
    act_mb_10k = sum(t.numel() * 4 for t in acts.values()) * 10000 / (1024 ** 2)
    single_cuts = {i: oracle.dag_cut_after[i] for i in range(model.num_nodes - 1) if oracle.should_prog_cert.get(i, False)}

    print(f"\n=== Section 17 Large Model: {arch} | params={n_params/1e6:.2f}M | FLOPs={tot_flops/1e6:.1f}M | "
          f"nodes={model.num_nodes} | mutable_units={total_units} | acc={test_acc:.4f} | total_act_10k={act_mb_10k:.0f}MB ===")

    bs = 256
    y_np = y_te.numpy()
    warmup_model(model, x_te, dev, n=64)

    ratio_results = []
    for ratio in (0.0, 0.01):
        r_tag = "FO" if ratio == 0.0 else "1%"
        t_gen0 = time.perf_counter()
        muts, mstats = generate_mutants(
            model, x_te, y_te, selection_rate=max(ratio, 0.01),
            num_mutants=24, threshold=0.1, seed=42, device=device,
            first_order=(ratio == 0.0), max_attempts=500,
        )
        print(f"  [{arch} {r_tag}] generated {len(muts)} mutants in {time.perf_counter()-t_gen0:.1f}s ({mstats})")
        ref = run_vanilla(model, x_te, y_te, muts, nc, batch_size=bs, device=device, return_kill_matrix=True)

        methods_out = {"Vanilla": {"time_s": round(ref.time_s, 4), "speedup": 1.0, "exact_ok": True}}
        for mname in ["Mure-Opt", "Vanilla+Margin-ES", "Mure-Opt+Margin-ES", "SIEVE-Lite", "SIEVE-NoCert", "SIEVE-Score", "SIEVE-Matrix"]:
            res = run_method_by_name(mname, model, x_te, y_te, muts, nc, batch_size=bs, device=device, seed=42)
            req_k = mname in ("Mure-Opt", "SIEVE-Matrix")
            ex = verify_exactness(ref, res, y_np, nc, require_kill_matrix=req_k)
            assert ex["exact_ok"], f"Large model exactness fail {arch} {mname}: {ex}"
            methods_out[mname] = {
                "time_s": round(res.time_s, 4),
                "preprocess_s": round(res.preprocess_s, 4),
                "speedup": round(ref.time_s / max(1e-9, res.time_s), 3),
                "exact_ok": ex["exact_ok"],
            }
            print(f"    {mname:<22s} | {res.time_s:7.3f}s | {methods_out[mname]['speedup']:6.2f}x | exact={ex['exact_ok']}")

        # Also test GPU-resident Mure-Opt & GPU+Margin-ES (2GB budget)
        if device == "cuda":
            for label, fn, req_k in [
                ("Mure-Opt-GPU-Res(2GB)", lambda: run_mure_gpu_resident(model, x_te, y_te, muts, nc, batch_size=bs, device="cuda", single_pass_cache=True, vram_budget_bytes=2*(1024**3)), True),
                ("Mure-GPU+Margin-ES(2GB)", lambda: run_gpu_margin_es(model, x_te, y_te, muts, nc, batch_size=bs, device="cuda", vram_budget_bytes=2*(1024**3), phase_b_gpu=True), False),
            ]:
                res = fn()
                ex = verify_exactness(ref, res, y_np, nc, require_kill_matrix=req_k)
                assert ex["exact_ok"]
                methods_out[label] = {
                    "time_s": round(res.time_s, 4),
                    "preprocess_s": round(res.preprocess_s, 4),
                    "speedup": round(ref.time_s / max(1e-9, res.time_s), 3),
                    "exact_ok": ex["exact_ok"],
                }
                print(f"    {label:<22s} | {res.time_s:7.3f}s | {methods_out[label]['speedup']:6.2f}x | exact={ex['exact_ok']}")

        ratio_results.append({
            "ratio": ratio, "ratio_tag": r_tag, "num_mutants": len(muts),
            "op_counts": mstats, "ms_dm": float(ref.ms_dm), "ms_classic": float(ref.ms_classic),
            "methods": methods_out,
        })

    atomic_save_json(out_dir / f"large_model_{arch}.json", {
        "arch": arch, "dataset": "cifar10", "device": device,
        "params": int(n_params), "flops": float(tot_flops), "num_nodes": model.num_nodes,
        "mutable_layers": len(model.mutable_nodes), "mutable_units": int(total_units),
        "test_acc": round(test_acc, 5), "total_act_mb_10k": round(act_mb_10k, 1),
        "sound_prog_cert_cuts": {str(k): v for k, v in single_cuts.items()},
        "results": ratio_results,
        "provenance": {"git": get_git_provenance(ROOT), "env": get_env_provenance(dev)},
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archs", nargs="*", default=["resnet18", "vgg11_bn"])
    args = parser.parse_args()
    out_dir = ROOT / "experiments_v2" / "scalability" / "large_models"
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for a in args.archs:
        evaluate_large_model(a, out_dir, device=dev)


if __name__ == "__main__":
    main()
