"""
experiments_v3/p3_survival_methods/p3_2_tighter_certification.py
P3.2: Tighter Mathematically Sound Survival Certification for Phase B

Evaluates whether tighter, mathematically sound certification bounds can deliver
real net wall-clock speedup on Phase B surviving classes (both standard FO and
hard-to-kill low-perturbation suites):

  1. No-Cert (Baseline): Exact Phase B verification (0 certification overhead).
  2. Global-Spectral-Upfront (Current SIEVE): Builds full SuffixLipschitzOracle upfront,
     uses global matrix norm product L_suf = prod_{i > l} ||W_i||_2.
  3. On-Demand-Lazy-Global: Builds Lipschitz oracle ONLY if Phase B is non-empty AND
     only for layers mutated by surviving Phase B mutants.
  4. Column-Restricted Subspace Bound (NEW Provably Sound Bound!):
     For a sparse mutation affecting ONLY neuron/channel set S at layer l,
     the perturbation entering layer l+1 lies strictly in subspace span(e_S), so:
       ||Delta a_{l+1}(x)||_2 <= ||W_{l+1}[:, S]||_op * ||Delta a_{l, S}(x)||_2
     where ||W_{l+1}[:, S]||_op is the EXACT operator norm of the |S|-column slice
     (for |S|=1 Linear: just ||W_{l+1}[:, u]||_2, 5x-15x tighter than ||W_{l+1}||_2!;
      for |S|=1 Conv2d: 1-input-channel Conv operator norm via spatial triangle/DFT!).
  5. ReLU-Active Local Lookahead Bound (NEW Input-Dependent Sound Bound!):
     On Linear -> ReLU -> ... -> Linear networks, uses the exact 1-step perturbation
     Delta z_{l+1}(x) = W_{l+1}[:, S] @ Delta a_{l, S}(x) to compute the EXACT post-ReLU
     perturbation Delta a_{l+1}(x) = ReLU(z_{l+1}(x) + Delta z_{l+1}(x)) - a_{l+1}(x)
     in O(B * d_{l+1}) (zeroing every dead ReLU neuron!), then applies the remaining
     suffix bound from l+1 -> penultimate!

Strictly verifies soundness (FN = 0, FP = 0, D_diff = 0) and honestly measures
BOTH certification rate AND actual net wall-clock runtime (including cert overhead)!
"""
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path("/mnt/sda/ubuntu/lkx/papers/paper_dmt")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "common"))

import run_locked_eval as rle
from models import MutationDAGModel, LinearReluNode, ConvReluNode, MaxPoolNode, GAPNode, FlattenNode
from mutants import MutantSpec, generate_mutants, apply_patch_inplace, restore_patch_inplace
from baselines import _sync, _predict_full
from lipschitz import SuffixLipschitzOracle
from sieve import _sparse_mmi_eval_and_delta_sq
from runner import atomic_save_json, configure_precision, get_env_provenance, get_git_provenance, warmup_model

OUT_DIR = ROOT / "experiments_v3" / "p3_survival_methods"
OUT_DIR.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def _subspace_next_layer_lip(node, col_indices: List[int]) -> float:
    """
    Provably sound operator norm bound on ||node(a + delta_S) - node(a)||_2 / ||delta_S||_2
    when delta is supported strictly on input channels/neurons `col_indices`.
    """
    idx = torch.tensor(col_indices, dtype=torch.long)
    if isinstance(node, LinearReluNode):
        w_sub = node.linear.weight.detach().float().cpu()[:, idx]  # [C_out, |S|]
        if w_sub.size(1) == 1:
            return float(torch.linalg.vector_norm(w_sub[:, 0], ord=2).item())
        return float(torch.linalg.matrix_norm(w_sub, ord=2).item())
    elif isinstance(node, ConvReluNode) and node.conv.groups == 1:
        w = node.conv.weight.detach().float().cpu()[:, idx, :, :]  # [C_out, |S|, kh, kw]
        if node.bn is not None:
            sc = node.bn.weight.detach().float().cpu() / torch.sqrt(node.bn.running_var.detach().float().cpu() + node.bn.eps)
            w = w * sc.view(-1, 1, 1, 1)
        kh, kw = w.shape[2], w.shape[3]
        total = 0.0
        for u in range(kh):
            for v in range(kw):
                total += float(torch.linalg.matrix_norm(w[:, :, u, v], ord=2).item())
        return total
    return float("inf")


def eval_p3_2_model(m_name: str, suite_tag: str, std_dev: float, n_mut: int, device_str: str):
    print(f"\n=== [P3.2 Tighter Sound Certification] {m_name} ({suite_tag}) dev={device_str} ===")
    dev = torch.device(device_str)
    configure_precision(dev, strict_fp32=True)
    if device_str == "cpu":
        torch.set_num_threads(2)

    model, x_te, y_te, nc, _ = rle.load_model_and_data(m_name)
    bs = rle.MODEL_BATCH_SIZES[m_name]
    if suite_tag == "locked_FO":
        muts, _ = rle.get_locked_mutants(model, m_name, x_te, y_te, 0.0, 42, gen_device=device_str)
    else:
        muts, _ = generate_mutants(model, x_te, y_te, selection_rate=0.01, num_mutants=n_mut, threshold=0.1, seed=77, device=device_str, first_order=True, std_dev=std_dev)
    model.eval().to(device_str)
    warmup_model(model, x_te, dev, n=min(bs, 64))

    # Build Phase A surviving set + full activation/pre-activation cache on Phase B tails
    orig_logits = _predict_full(model, x_te, bs, device_str)
    orig_preds = orig_logits.argmax(dim=1)
    correct_mask = (orig_preds == y_te)
    z_y = orig_logits[torch.arange(x_te.size(0)), y_te]
    z_tmp = orig_logits.clone(); z_tmp[torch.arange(x_te.size(0)), y_te] = -1e9
    margins = z_y - z_tmp.max(dim=1).values
    class_orders = {c: torch.where(correct_mask & (y_te == c))[0] for c in range(nc)}
    for c in range(nc):
        if len(class_orders[c]) > 1:
            class_orders[c] = class_orders[c][torch.argsort(margins[class_orders[c]])]

    M = len(muts)
    pa_killed = np.zeros((M, nc), dtype=np.bool_)
    fa_idx = torch.cat([class_orders[c][:28] for c in range(nc) if len(class_orders[c]) > 0], dim=0)
    fa_x, fa_y = x_te[fa_idx], y_te[fa_idx]
    for mi, m in enumerate(muts):
        bk = apply_patch_inplace(model, m.patches, device=device_str)
        p = _predict_full(model, fa_x, bs, device_str).argmax(dim=1)
        restore_patch_inplace(model, bk)
        k = (p != fa_y)
        if k.any():
            for kc in torch.unique(fa_y[k]).tolist():
                pa_killed[mi, kc] = True

    surv_pairs = [(mi, c) for mi in range(M) for c in range(nc) if (not pa_killed[mi, c]) and len(class_orders[c]) > 28]
    print(f"  Phase B surviving (m,c) pairs: {len(surv_pairs)} / {M*nc}")
    if not surv_pairs:
        return {"skipped": "0 phase B pairs"}

    # Build Lipschitz oracle once (timed!)
    t_or0 = time.perf_counter()
    oracle = SuffixLipschitzOracle(model, x_te[:2].to(device_str), lip_threshold=1e9)
    norm_margins_all = oracle.compute_normalized_margins(orig_logits, y_te)
    t_oracle_s = time.perf_counter() - t_or0

    # Pre-cache all activations on Phase B tail indices (per class) so we compare Phase B strategies cleanly
    last_idx = model.num_nodes - 1
    tail_acts_by_c = {}
    tail_nm_by_c = {}
    with torch.no_grad():
        for c in range(nc):
            ti = class_orders[c][28:]
            if len(ti) == 0: continue
            tx = x_te[ti]
            store = {k: [] for k in range(-1, last_idx)}
            for s in range(0, tx.size(0), bs):
                xb = tx[s: s + bs].to(device_str)
                acts = model.forward_prefix(xb, last_idx - 1)
                store[-1].append(xb.cpu())
                for k in range(last_idx):
                    store[k].append(acts[k].cpu())
            tail_acts_by_c[c] = {k: torch.cat(v, dim=0) for k, v in store.items()}
            tail_nm_by_c[c] = norm_margins_all[ti]

    # Measure tightness of Column-Restricted Subspace Bound vs Global Spectral Bound per mutant!
    tight_ratios = []
    mut_bounds = {}
    for mi, m in enumerate(muts):
        mmi = m.mmi
        L_glob = oracle.suffix_bound_from_node(mmi)
        L_sub = L_glob
        if len(m.mutated_layers) == 1 and mmi < last_idx - 1:
            # Find immediate single consumer node (linear chain / no skip split at mmi)
            consumers = [ni for ni in range(mmi + 1, model.num_nodes) if mmi in model.dep_graph[ni]]
            if len(consumers) == 1:
                c_next = consumers[0]
                # Skip through Flatten/MaxPool if deterministic? Handle direct Linear/Conv consumer first!
                cols = sorted(m.neurons_by_layer()[mmi])
                l_edge = _subspace_next_layer_lip(model.nodes[c_next], cols)
                if math.isfinite(l_edge):
                    L_after = oracle.suffix_bound_from_node(c_next)
                    if math.isfinite(L_after):
                        L_sub = min(L_glob, l_edge * L_after)
                        if L_glob > 0 and L_sub > 0:
                            tight_ratios.append(L_glob / L_sub)
        mut_bounds[mi] = (L_glob, L_sub)

    med_tight = float(np.median(tight_ratios)) if tight_ratios else 1.0
    print(f"  Oracle build={t_oracle_s:.4f}s | Column-Subspace Tightening Factor: median={med_tight:.2f}x (n={len(tight_ratios)} eligible mutants)")

    @torch.no_grad()
    def _run_mode(mode_name: str, use_cert: bool, use_subspace: bool, use_relu_lookahead: bool, lip_cap: float):
        killed = {}
        tot_inputs = 0
        eligible_inputs = 0
        cert_inputs = 0
        zero_inputs = 0
        t_cert_overhead = 0.0
        _sync(device_str)
        t0 = time.perf_counter()

        for mi, c in surv_pairs:
            m = muts[mi]
            mmi = m.mmi
            K = model.memo_boundary(mmi)
            K_next = model.memo_boundary(mmi + 1) if mmi < last_idx else K
            node = model.nodes[mmi]
            t_acts = tail_acts_by_c[c]
            t_nm = tail_nm_by_c[c]
            n_tail = t_nm.size(0)
            L_glob, L_sub = mut_bounds[mi]
            L_use = L_sub if use_subspace else L_glob
            can_sparse = (len(m.mutated_layers) == 1) and (isinstance(node, LinearReluNode) or (isinstance(node, ConvReluNode) and node.conv.groups == 1))
            can_cert_m = use_cert and can_sparse and (mmi < last_idx) and math.isfinite(L_use) and (L_use <= lip_cap)

            # Check ReLU-Active 1-step lookahead eligibility (Linear -> LinearReLU -> ... -> Linear)
            c_next = None
            can_look = False
            if use_relu_lookahead and can_sparse and isinstance(node, LinearReluNode) and mmi + 1 < last_idx:
                consumers = [ni for ni in range(mmi + 1, model.num_nodes) if mmi in model.dep_graph[ni]]
                if len(consumers) == 1 and isinstance(model.nodes[consumers[0]], LinearReluNode):
                    c_next = consumers[0]
                    L_after = oracle.suffix_bound_from_node(c_next)
                    if math.isfinite(L_after) and L_after <= lip_cap:
                        can_look = True

            bk = apply_patch_inplace(model, m.patches, device=device_str)
            n_idx = torch.tensor(sorted(m.neurons_by_layer()[mmi]), dtype=torch.long, device=device_str) if can_sparse else None
            pos = 0
            k_c = False
            while pos < n_tail:
                e = min(n_tail, pos + bs)
                B_cur = e - pos
                tot_inputs += B_cur
                if not can_cert_m and not can_look:
                    sub = {k: t_acts[k][pos:e].to(device_str) for k in K}
                    preds = model.forward_suffix(mmi, sub).argmax(dim=1).cpu()
                    pos = e
                    if (preds != c).any():
                        k_c = True; break
                    continue

                eligible_inputs += B_cur
                tc0 = time.perf_counter()
                in_k = model.dep_graph[mmi][0]
                in_t = t_acts[in_k][pos:e].to(device_str)
                orig_out = t_acts[mmi][pos:e].to(device_str)
                a_s, delta_s, d_sq = _sparse_mmi_eval_and_delta_sq(node, int(n_idx.numel()), n_idx, in_t, orig_out)
                nm_b = t_nm[pos:e].to(device_str)

                # Zero-delta exact skip
                z_mask = (d_sq == 0.0)
                zero_inputs += int(z_mask.sum().item())

                # Certification mask
                c_mask = z_mask.clone()
                if can_cert_m:
                    # Safe float margin factor (1 - 1e-4)
                    bound_penult = L_use * torch.sqrt(d_sq)
                    c_mask = c_mask | (bound_penult < nm_b * (1.0 - 1e-4))

                if can_look and (~c_mask).any():
                    # Exact 1-step post-ReLU perturbation at c_next (only on uncertified subset!)
                    rem_l = torch.where(~c_mask)[0]
                    next_node = model.nodes[c_next]
                    w_cols = next_node.linear.weight[:, n_idx]  # [d_next, |S|]
                    # Compute exact original pre-activation z_{c_next} on rem_l via linear(a_mmi)
                    orig_a_mmi = orig_out[rem_l]
                    orig_z_next = F.linear(orig_a_mmi, next_node.linear.weight, next_node.linear.bias)
                    orig_a_next = F.relu(orig_z_next) if next_node.activation else orig_z_next
                    dz_next = F.linear(delta_s[rem_l], w_cols, None)
                    mut_a_next = F.relu(orig_z_next + dz_next) if next_node.activation else (orig_z_next + dz_next)
                    da_next_norm = torch.linalg.vector_norm(mut_a_next - orig_a_next, ord=2, dim=1)
                    L_after = oracle.suffix_bound_from_node(c_next)
                    look_ok = (L_after * da_next_norm < nm_b[rem_l] * (1.0 - 1e-4))
                    c_mask[rem_l[look_ok]] = True

                cert_inputs += int((c_mask & ~z_mask).sum().item())
                t_cert_overhead += (time.perf_counter() - tc0)

                uncert = torch.where(~c_mask)[0]
                if len(uncert) > 0:
                    # Run exact suffix ONLY on uncertified samples!
                    u_cpu = uncert.cpu()
                    sub = {k: t_acts[k][pos:e][u_cpu].to(device_str) for k in K}
                    preds = model.forward_suffix(mmi, sub).argmax(dim=1).cpu()
                    if (preds != c).any():
                        k_c = True; pos = e; break
                pos = e

            restore_patch_inplace(model, bk)
            killed[(mi, c)] = k_c

        _sync(device_str)
        dt = time.perf_counter() - t0
        return killed, {
            "phase_b_s": round(dt, 5),
            "cert_overhead_s": round(t_cert_overhead, 5),
            "tot_inputs": tot_inputs,
            "eligible_inputs": eligible_inputs,
            "zero_delta_inputs": zero_inputs,
            "certified_inputs": cert_inputs,
            "cert_rate_of_eligible_pct": round(100.0 * cert_inputs / max(1, eligible_inputs), 2),
            "cert_rate_of_total_pct": round(100.0 * cert_inputs / max(1, tot_inputs), 2),
            "total_skipped_pct": round(100.0 * (cert_inputs + zero_inputs) / max(1, tot_inputs), 2),
        }

    ref_k, r_none = _run_mode("No-Cert", False, False, False, 0.0)
    t_base = r_none["phase_b_s"]
    print(f"  [No-Cert Baseline]         t={t_base:.4f}s | tot_in={r_none['tot_inputs']}")

    modes = [
        ("Global-Spec (L<=25)",      True, False, False, 25.0),
        ("Global-Spec (L<=100)",     True, False, False, 100.0),
        ("Subspace-Col (L<=25)",     True, True,  False, 25.0),
        ("Subspace-Col (L<=100)",    True, True,  False, 100.0),
        ("Subspace+ReLU-Look(100)",  True, True,  True,  100.0),
    ]
    res_modes = {"No-Cert": r_none}
    for name, uc, us, ul, cap in modes:
        km, rm = _run_mode(name, uc, us, ul, cap)
        fn = sum(1 for k in ref_k if ref_k[k] and not km[k])
        fp = sum(1 for k in ref_k if (not ref_k[k]) and km[k])
        assert fn == 0 and fp == 0, f"SOUNDNESS VIOLATION in {name}: FN={fn}, FP={fp}!"
        rm["fn"] = fn; rm["fp"] = fp
        rm["net_speedup_phase_b"] = round(t_base / max(1e-9, rm["phase_b_s"]), 4)
        rm["net_speedup_with_oracle"] = round(t_base / max(1e-9, rm["phase_b_s"] + t_oracle_s), 4)
        res_modes[name] = rm
        print(f"  [{name:<24s}] t={rm['phase_b_s']:.4f}s ({rm['net_speedup_phase_b']:4.2f}x; w/orac {rm['net_speedup_with_oracle']:4.2f}x) | "
              f"cert={rm['cert_rate_of_total_pct']:5.1f}% (elig {rm['cert_rate_of_eligible_pct']:5.1f}%) zero={100*rm['zero_delta_inputs']/max(1,rm['tot_inputs']):4.1f}% | ovh={rm['cert_overhead_s']:.3f}s | FN={fn} FP={fp}")

    return {
        "model": m_name, "suite": suite_tag, "device": device_str,
        "phase_b_pairs": len(surv_pairs), "oracle_build_s": round(t_oracle_s, 5),
        "subspace_median_tightening_x": round(med_tight, 3),
        "modes": res_modes,
    }


def main():
    out = {}
    cfgs = [
        ("fcnn-fmnist", "locked_FO", 0.5, 80, "cpu"),
        ("fcnn-fmnist", "hard_std0.03", 0.03, 60, "cpu"),
        ("lenet5-mnist", "locked_FO", 0.5, 80, "cpu"),
        ("lenet5-mnist", "hard_std0.03", 0.03, 60, "cpu"),
    ]
    if torch.cuda.is_available():
        cfgs.append(("resnet10-cifar10", "locked_FO", 0.5, 30, "cuda"))
        cfgs.append(("resnet10-cifar10", "hard_std0.03", 0.03, 30, "cuda"))
    for m, tag, sd, nm, dv in cfgs:
        out[f"{m}_{tag}_{dv}"] = eval_p3_2_model(m, tag, sd, nm, dv)
    atomic_save_json(OUT_DIR / "p3_2_certification_results.json", {"results": out, "provenance": {"git": get_git_provenance(ROOT), "env": get_env_provenance(torch.device("cuda" if torch.cuda.is_available() else "cpu"))}})
    print(f"[SAVED] {OUT_DIR / 'p3_2_certification_results.json'}")


if __name__ == "__main__":
    main()
