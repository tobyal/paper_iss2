"""
experiments_v2/memory_profiling/run_actual_memory_audit.py
Section 19: Isolated-Subprocess Real Peak RSS & CUDA Memory Measurement.
Spawns ONE fresh Python subprocess per (model, method) so OS VmHWM / ru_maxrss
and CUDA peak allocated/reserved memory are 100% uncontaminated by earlier methods!
Compares:
  - Theoretical activation cache footprint
  - Baseline idle RSS (after model + dataset load)
  - Actual Peak Process RSS (VmHWM / ru_maxrss)
  - Actual Delta Peak RSS (peak - baseline)
  - Peak CUDA Allocated & Reserved MB (when device=cuda)
Explicitly verifies whether SIEVE-Matrix's 512 MB cap & SIEVE-Score's 300 MB streaming cap hold in real memory!
"""
import argparse
import json
import os
import resource
import subprocess
import sys
from pathlib import Path

ROOT = Path("/mnt/sda/ubuntu/lkx/papers/paper_dmt")
PY = sys.executable


def _read_vm_mb():
    rss = hwm = -1.0
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss = float(line.split()[1]) / 1024.0
                elif line.startswith("VmHWM:"):
                    hwm = float(line.split()[1]) / 1024.0
    except Exception:
        pass
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return rss, max(hwm, ru)


def worker_mode(model_name: str, ratio: float, seed: int, method: str, device: str):
    import torch
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(ROOT / "experiments_v2" / "common"))
    sys.path.insert(0, str(ROOT / "experiments_v2" / "baselines"))

    import run_locked_eval as rle
    from runner import configure_precision
    from lossless_baselines import run_method_by_name
    from sieve import run_sieve_score, run_sieve_matrix

    dev = torch.device(device)
    configure_precision(dev, strict_fp32=True)
    model, x_te, y_te, nc, _ = rle.load_model_and_data(model_name)
    mutants, _ = rle.get_locked_mutants(model, model_name, x_te, y_te, ratio, seed, gen_device=device)
    bs = rle.MODEL_BATCH_SIZES[model_name]

    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize()
    rss_base, hwm_base = _read_vm_mb()

    # Background 20ms VmRSS sampler strictly during method execution (excludes load_dataset HWM!)
    import threading, time as _t
    stop_evt = threading.Event()
    peak_method_rss = [rss_base]
    def _poll():
        while not stop_evt.is_set():
            r_now, _ = _read_vm_mb()
            if r_now > peak_method_rss[0]:
                peak_method_rss[0] = r_now
            _t.sleep(0.02)
    thr = threading.Thread(target=_poll, daemon=True)
    thr.start()

    if method == "SIEVE-Score-ForceRAM":
        res = run_sieve_score(model, x_te, y_te, mutants, nc, batch_size=bs, device=device, use_streaming=False, collect_stats=True)
    elif method == "SIEVE-Matrix-512MB":
        res = run_sieve_matrix(model, x_te, y_te, mutants, nc, batch_size=bs, device=device, max_cache_bytes=512 * 1024 * 1024, collect_stats=True)
    elif method == "SIEVE-Score-300MB":
        res = run_sieve_score(model, x_te, y_te, mutants, nc, batch_size=bs, device=device, in_ram_limit_bytes=300 * 1024 * 1024, collect_stats=True)
    else:
        res = run_method_by_name(method, model, x_te, y_te, mutants, nc, batch_size=bs, device=device, seed=seed)

    if device == "cuda":
        torch.cuda.synchronize()
    stop_evt.set()
    thr.join(timeout=1.0)
    rss_end, hwm_peak = _read_vm_mb()
    peak_method_rss[0] = max(peak_method_rss[0], rss_end)

    # Estimate theoretical activation cache (full N, activations only)
    with torch.no_grad():
        acts = model.forward_all(x_te[:1].to(device))
        needed = set()
        for m in mutants:
            needed.update(model.memo_boundary(m.mmi))
        bps = sum(int((x_te[:1] if k == -1 else acts[k]).numel() * 4) for k in needed)
    theo_full_cache_mb = bps * x_te.size(0) / (1024 ** 2)

    out = {
        "model": model_name,
        "ratio": ratio,
        "method": method,
        "device": device,
        "time_s": round(float(res.time_s), 4),
        "baseline_rss_mb": round(rss_base, 2),
        "end_rss_mb": round(rss_end, 2),
        "method_peak_rss_mb": round(peak_method_rss[0], 2),
        "method_delta_rss_mb": round(peak_method_rss[0] - rss_base, 2),
        "process_vmhwm_mb": round(hwm_peak, 2),
        "peak_rss_mb": round(peak_method_rss[0], 2),
        "delta_peak_rss_mb": round(peak_method_rss[0] - rss_base, 2),
        "theo_full_prefix_cache_mb": round(theo_full_cache_mb, 2),
        "cuda_peak_alloc_mb": round(torch.cuda.max_memory_allocated(dev) / (1024 ** 2), 2) if device == "cuda" else None,
        "cuda_peak_reserved_mb": round(torch.cuda.max_memory_reserved(dev) / (1024 ** 2), 2) if device == "cuda" else None,
        "chunk_size": (res.extra or {}).get("chunk_size"),
        "in_ram_mode": (res.extra or {}).get("in_ram_mode"),
    }
    print("RESULT_JSON:" + json.dumps(out))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--model", type=str)
    parser.add_argument("--ratio", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--method", type=str)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--device-filter", choices=["all", "cpu", "cuda"], default="all")
    args = parser.parse_args()

    if args.worker:
        worker_mode(args.model, args.ratio, args.seed, args.method, args.device)
        return

    specs = [
        ("lenet5-mnist",        0.01, 42, "cpu"),
        ("lenet5-emnist",       0.0,  42, "cpu"),
        ("mobilenetv2-cifar10", 0.01, 42, "cuda"),
        ("resnet10-cifar10",    0.01, 42, "cuda"),
        ("vit-cifar10",         0.01, 42, "cuda"),
    ]
    methods = [
        "Vanilla",
        "Mure",
        "Mure-Opt",
        "Mure-Opt+Margin-ES",
        "SIEVE-Matrix-512MB",
        "SIEVE-Score-300MB",
        "SIEVE-Score-ForceRAM",
    ]
    out_dir = ROOT / "experiments_v2" / "memory_profiling"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for m, r, s, d in specs:
        if args.device_filter != "all" and d != args.device_filter:
            continue
        print(f"\n=== Section 19 Actual Peak Memory Audit: {m} r={r} ({d}) ===")
        for meth in methods:
            cmd = [
                PY, str(Path(__file__).resolve()),
                "--worker", "--model", m, "--ratio", str(r), "--seed", str(s),
                "--method", meth, "--device", d,
            ]
            p = subprocess.run(cmd, capture_output=True, text=True)
            row = None
            for line in p.stdout.splitlines():
                if line.startswith("RESULT_JSON:"):
                    row = json.loads(line[len("RESULT_JSON:"):])
            if row is None:
                print(f"  [ERROR] {meth}: {p.stderr[-300:]}")
                all_rows.append({"model": m, "method": meth, "device": d, "error": p.stderr[-300:]})
            else:
                all_rows.append(row)
                print(
                    f"  {meth:<22s} | peak_RSS={row['peak_rss_mb']:7.1f}MB (delta={row['delta_peak_rss_mb']:7.1f}MB) | "
                    f"theo_pfx={row['theo_full_prefix_cache_mb']:7.1f}MB | VRAM={row['cuda_peak_alloc_mb']}MB | "
                    f"chunk={row['chunk_size']} in_ram={row['in_ram_mode']} | {row['time_s']}s"
                )
        with open(out_dir / f"actual_memory_{args.device_filter}.json", "w") as f:
            json.dump(all_rows, f, indent=2)


if __name__ == "__main__":
    main()
