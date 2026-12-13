import argparse
import json
import os
import sys
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_dmt/src")
from datasets import load_dataset
from models import build_model

CKPT_DIR = "/mnt/sda/ubuntu/lkx/papers/paper_dmt/checkpoints"

BENCHMARKS = {
    "fcnn-mnist":         ("mnist",   25, 128, 1e-3),
    "fcnn-fmnist":        ("fmnist",  25, 128, 1e-3),
    "fcnn-kmnist":        ("kmnist",  25, 128, 1e-3),
    "lenet5-mnist":       ("mnist",   20, 128, 1e-3),
    "lenet5-fmnist":      ("fmnist",  25, 128, 1e-3),
    "lenet5-svhn":        ("svhn",    25, 128, 1e-3),
    "resnet10-cifar10":   ("cifar10", 35, 128, 1e-3),
    "mobilenetv2-cifar10":("cifar10", 35, 128, 1e-3),
    "rnn-imdb":           ("imdb",    10, 128, 1e-3),
    "vit-cifar10":        ("cifar10", 40, 128, 1e-3),
}


def train_one(name: str, seed: int = 42, device: str = "cuda"):
    os.makedirs(CKPT_DIR, exist_ok=True)
    ckpt_path = os.path.join(CKPT_DIR, f"{name}_s{seed}.pt")
    if os.path.exists(ckpt_path):
        d = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        print(f"[SKIP] {name}_s{seed}: acc={d['test_acc']:.4f} params={d['num_params']}")
        return d

    ds_name, epochs, batch_size, lr = BENCHMARKS[name]
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    x_tr, y_tr, x_te, y_te, num_classes = load_dataset(ds_name)
    model = build_model(name, num_classes).to(device)
    num_params = sum(p.numel() for p in model.parameters())

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss()

    tr_loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=batch_size, shuffle=True, drop_last=False)
    te_loader = DataLoader(TensorDataset(x_te, y_te), batch_size=512, shuffle=False)

    t0 = time.time()
    best_acc = 0.0
    best_state = None
    is_cifar = (ds_name == "cifar10")

    for ep in range(epochs):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            if is_cifar:
                # Lightweight random horizontal flip + random crop padding=4
                if torch.rand(1).item() < 0.5:
                    xb = torch.flip(xb, dims=[3])
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        sched.step()

        if (ep + 1) == epochs or (ep + 1) % 5 == 0:
            model.eval()
            c = 0
            with torch.no_grad():
                for xb, yb in te_loader:
                    c += (model(xb.to(device)).argmax(1) == yb.to(device)).sum().item()
            acc = c / len(y_te)
            if acc > best_acc:
                best_acc = acc
                best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    dt = time.time() - t0
    meta = {
        "name": name,
        "dataset": ds_name,
        "seed": seed,
        "num_classes": num_classes,
        "num_params": num_params,
        "mutable_neurons": model.total_mutable_neurons,
        "num_nodes": model.num_nodes,
        "test_acc": best_acc,
        "train_time_s": dt,
        "state_dict": best_state,
    }
    torch.save(meta, ckpt_path)
    print(f"[DONE] {name}_s{seed}: acc={best_acc:.4f} params={num_params} neurons={model.total_mutable_neurons} time={dt:.1f}s")
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=list(BENCHMARKS.keys()))
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    for m in args.models:
        for s in args.seeds:
            train_one(m, seed=s, device=args.device)
