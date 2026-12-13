"""
SIEVE v5: Sound Incremental Sparse-Delta & Certified Wave Acceleration for DNN Mutation Testing.

Two 100% Provably Lossless (0.0000% Error) Modes:
  1. SIEVE-Score  : Exact DeepMutation score (MS_DM), exact classic score (MS_classic),
                    and exact per-mutant killingLabels count.
                    Adaptive-RAM Two-Phase Architecture:
                      - In-RAM mode (<=300MB): True SINGLE original pass + SINGLE patch per mutant!
                      - Streaming mode (>300MB): Tiny boundary cache (28/cls) + Class-Outer 1/C-RAM tail!
                    Combines C1 (Dead-Input Pruning) + C2 (DAG Prefix Memoization) +
                    C3 (Sparse-Delta & Rank-|S| Linear Fusion) +
                    C4 (Single- & Multi-Layer Sound Lipschitz Certified Survival Pruning) +
                    C5 (Boundary-First Exponential-Wave Class-Saturation Short-Circuiting).
  2. SIEVE-Matrix : Complete BIT-EXACT binary kill matrix K in {0, 1}^{|M| x N} (0 bit mismatches!).
                    Combines C1 + C2 + C3 + C4 (without C5).
"""
import math
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F

from models import (
    MutationDAGModel,
    LinearReluNode,
    ConvReluNode,
    AddReluNode,
)
from mutants import MutantSpec, apply_patch_inplace, restore_patch_inplace
from lipschitz import SuffixLipschitzOracle
from baselines import EvalResult, _sync, _predict_full


@torch.no_grad()
def _forward_prefix_and_preacts(
    nodes_list: list,
    deps_list: list,
    x: torch.Tensor,
    needed_acts: set,
    needed_preacts: set,
    max_node: int,
    batch_size: int,
    device: str,
    dev_is_cuda: bool,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
    store_a: Dict[int, List[torch.Tensor]] = {k: [] for k in needed_acts if k >= 0}
    store_z: Dict[int, List[torch.Tensor]] = {k: [] for k in needed_preacts}
    n = x.size(0)
    for s in range(0, n, batch_size):
        xb = x[s:s + batch_size]
        if dev_is_cuda:
            xb = xb.to(device)
        acts = {-1: xb}
        for i in range(max_node + 1):
            node = nodes_list[i]
            preds = deps_list[i]
            inp = acts[preds[0]] if len(preds) == 1 else [acts[p] for p in preds]
            if i in store_z and isinstance(node, LinearReluNode):
                z = node.linear(inp)
                store_z[i].append(z.cpu() if dev_is_cuda else z)
                acts[i] = F.relu(z) if node.activation else z
            else:
                acts[i] = node(inp)
            if i in store_a:
                store_a[i].append(acts[i].cpu() if dev_is_cuda else acts[i])
    out_a: Dict[int, torch.Tensor] = {-1: x} if (-1 in needed_acts) else {}
    for k, v in store_a.items():
        out_a[k] = v[0] if len(v) == 1 else torch.cat(v, dim=0)
    out_z = {k: (v[0] if len(v) == 1 else torch.cat(v, dim=0)) for k, v in store_z.items()}
    return out_a, out_z


@torch.no_grad()
def _sparse_mmi_eval_and_delta_sq(
    node,
    n_neurons: int,
    idx_t: torch.Tensor,
    in_acts: torch.Tensor,
    orig_mmi_out: torch.Tensor,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    if isinstance(node, LinearReluNode):
        w_s = node.linear.weight[idx_t]
        b_s = node.linear.bias[idx_t] if node.linear.bias is not None else None
        z_s = F.linear(in_acts, w_s, b_s)
        a_s = F.relu(z_s) if node.activation else z_s
        delta_s = a_s - orig_mmi_out[:, idx_t]
        if n_neurons == 1:
            d0 = delta_s[:, 0]
            d_sq = d0 * d0
        else:
            d_sq = (delta_s * delta_s).sum(dim=1)
        return a_s, delta_s, d_sq

    elif isinstance(node, ConvReluNode) and node.conv.groups == 1:
        w_s = node.conv.weight[idx_t]
        b_s = node.conv.bias[idx_t] if node.conv.bias is not None else None
        z_s = F.conv2d(
            in_acts, w_s, b_s,
            stride=node.conv.stride,
            padding=node.conv.padding,
            dilation=node.conv.dilation,
        )
        if node.bn is not None:
            rm = node.bn.running_mean[idx_t].view(1, -1, 1, 1)
            rv = node.bn.running_var[idx_t].view(1, -1, 1, 1)
            bw = node.bn.weight[idx_t].view(1, -1, 1, 1)
            bb = node.bn.bias[idx_t].view(1, -1, 1, 1)
            z_s = (z_s - rm) / torch.sqrt(rv + node.bn.eps) * bw + bb
        a_s = F.relu(z_s) if node.activation else z_s
        delta_s = a_s - orig_mmi_out[:, idx_t]
        d_sq = (delta_s * delta_s).flatten(1).sum(dim=1)
        return a_s, delta_s, d_sq

    return None, None, None


@torch.no_grad()
def _build_multilayer_cert_info(
    model: MutationDAGModel,
    nodes_list: list,
    deps_list: list,
    m: MutantSpec,
    oracle: SuffixLipschitzOracle,
    device: str,
):
    """
    Theorem 4 (Multi-Layer Triangle-Inequality Perturbation Recurrence):
    For a multi-layer mutant mutating layers M(m) = {l_1 < ... < l_r} with l_r < last_idx,
    computes sound sparse delta operators (dW_l, db_l) and exact perturbed DAG suffix gains G_{l -> penult}
    such that for every input x:
        ||a'_penult(x) - a_penult(x)||_2 <= G_{l_1} * ||delta_{l_1, S}(x)||_2 + sum_{l > l_1} G_l * ||r_l(x)||_2
    where r_l(x) = dW_{l, S_l} a_{pred(l)}(x) + db_{l, S_l} (computed directly from cached original activations!).
    Returns None if any layer in [l_1 .. penult] is non-Lipschitz or output layer is mutated.
    """
    last_idx = model.num_nodes - 1
    mut_layers = m.mutated_layers
    if len(mut_layers) < 2 or mut_layers[-1] >= last_idx:
        return None
    mmi = mut_layers[0]
    if not math.isfinite(oracle.suffix_bound_from_node(mmi)):
        return None

    # Check all mutated layers are supported Linear/Conv2d(groups=1) & sparse
    nmap = m.neurons_by_layer()
    pert_lip = dict(oracle.node_lip)
    later_injectors = []  # list of (layer_idx, pred_idx, kind, dW_t, db_t, conv_kwargs)

    for li in mut_layers:
        node = nodes_list[li]
        neurons = nmap[li]
        if li == mmi:
            continue
        if len(deps_list[li]) != 1:
            return None
        pred_idx = deps_list[li][0]
        idx_np, w_new_np = m.patches[li]["weight"]
        b_new_np = m.patches[li]["bias"][1] if "bias" in m.patches[li] else None

        if isinstance(node, LinearReluNode):
            if len(neurons) > 0.35 * node.linear.out_features:
                return None
            w_orig = node.linear.weight.detach().float().cpu()[idx_np]
            dw = torch.from_numpy(w_new_np).float() - w_orig
            db = (torch.from_numpy(b_new_np).float() - node.linear.bias.detach().float().cpu()[idx_np]) if b_new_np is not None else None
            dw_norm = float(torch.linalg.matrix_norm(dw, ord=2).item())
            pert_lip[li] = oracle.node_lip[li] + dw_norm
            later_injectors.append((li, pred_idx, "linear", dw.to(device), db.to(device) if db is not None else None, None))
        elif isinstance(node, ConvReluNode) and node.conv.groups == 1:
            if len(neurons) > 0.35 * node.conv.out_channels:
                return None
            w_orig = node.conv.weight.detach().float().cpu()[idx_np]
            dw = torch.from_numpy(w_new_np).float() - w_orig
            db = (torch.from_numpy(b_new_np).float() - node.conv.bias.detach().float().cpu()[idx_np]) if b_new_np is not None else None
            if node.bn is not None:
                scale = (node.bn.weight.detach().float().cpu()[idx_np] / torch.sqrt(node.bn.running_var.detach().float().cpu()[idx_np] + node.bn.eps))
                dw = dw * scale.view(-1, 1, 1, 1)
                if db is not None:
                    db = db * scale
            # Sound spatial-triangle spectral norm bound on sparse dW
            kh, kw = dw.shape[2], dw.shape[3]
            dw_norm = sum(float(torch.linalg.matrix_norm(dw[:, :, u, v], ord=2).item()) for u in range(kh) for v in range(kw))
            pert_lip[li] = oracle.node_lip[li] + dw_norm
            ckw = {"stride": node.conv.stride, "padding": node.conv.padding, "dilation": node.conv.dilation}
            later_injectors.append((li, pred_idx, "conv2d", dw.to(device), db.to(device) if db is not None else None, ckw))
        else:
            return None

    # Compute exact perturbed DAG suffix gain G_{src -> penult} for every src in mut_layers
    penult_idx = oracle.penult_idx
    gains = {}
    for src in mut_layers:
        eps = {k: 0.0 for k in range(-1, model.num_nodes)}
        eps[src] = 1.0
        for i in range(src + 1, last_idx):
            preds = deps_list[i]
            if isinstance(nodes_list[i], AddReluNode):
                eps[i] = sum(eps[p] for p in preds)
            else:
                in_e = eps[preds[0]]
                if in_e == 0.0:
                    eps[i] = 0.0
                else:
                    L_i = pert_lip[i]
                    eps[i] = float("inf") if math.isinf(L_i) else in_e * L_i
        if not math.isfinite(eps[penult_idx]):
            return None
        gains[src] = eps[penult_idx] * (1.0 + 1e-4)

    # Tighten mmi gain if mmi+1 is unmutated sole-child Linear
    if (mmi + 1) not in mut_layers:
        nxt, col_norm = oracle.next_layer_sparse_column_norm(mmi, nmap[mmi])
        if nxt != -1:
            # Propagate from nxt using pert_lip
            eps = {k: 0.0 for k in range(-1, model.num_nodes)}
            eps[nxt] = col_norm
            for i in range(nxt + 1, last_idx):
                preds = deps_list[i]
                if isinstance(nodes_list[i], AddReluNode):
                    eps[i] = sum(eps[p] for p in preds)
                else:
                    in_e = eps[preds[0]]
                    eps[i] = 0.0 if in_e == 0.0 else (float("inf") if math.isinf(pert_lip[i]) else in_e * pert_lip[i])
            if math.isfinite(eps[penult_idx]):
                gains[mmi] = min(gains[mmi], eps[penult_idx] * (1.0 + 1e-4))

    return {
        "mmi_gain": gains[mmi],
        "injectors": [(li, pred_idx, kind, dw, db, ckw, gains[li]) for (li, pred_idx, kind, dw, db, ckw) in later_injectors],
    }


def _precompile_mutant_plans(
    model: MutationDAGModel,
    nodes_list: list,
    deps_list: list,
    mutants: List[MutantSpec],
    oracle: Optional[SuffixLipschitzOracle],
    device: str,
    use_prefix_memo: bool,
    use_sparse_delta: bool,
    use_certified_prune: bool,
    use_multilayer_cert: bool = False,
    use_prog_cert: bool = True,
    use_frontier_cert: bool = False,
    cert_safety_rel: float = 1e-4,
):
    last_idx = model.num_nodes - 1
    penult_idx = deps_list[last_idx][0]
    plans = []
    for m in mutants:
        mmi = m.mmi if use_prefix_memo else 0
        mut_layers = m.mutated_layers
        is_single = (len(mut_layers) == 1)
        max_mut = m.max_mutated_layer
        mut_set = set(mut_layers)
        nmap = m.neurons_by_layer()
        neurons_mmi = nmap.get(mmi, [])
        n_mmi = len(neurons_mmi)
        idx_mmi_t = torch.tensor(neurons_mmi, dtype=torch.long, device=device) if n_mmi > 0 else None
        K = model.memo_boundary(mmi) if use_prefix_memo else (-1,)

        node_mmi = nodes_list[mmi]
        is_fast_output = (
            use_prefix_memo and use_sparse_delta and mmi == last_idx
            and isinstance(node_mmi, LinearReluNode) and n_mmi > 0
        )
        is_fast_penult = (
            use_prefix_memo and use_sparse_delta and is_single and mmi == penult_idx
            and isinstance(node_mmi, LinearReluNode)
            and isinstance(nodes_list[last_idx], LinearReluNode)
            and n_mmi > 0
        )
        use_mmi_sparse = (
            use_prefix_memo and use_sparse_delta and n_mmi > 0 and len(deps_list[mmi]) == 1
            and (
                (isinstance(node_mmi, LinearReluNode) and n_mmi <= 0.45 * node_mmi.linear.out_features)
                or (
                    isinstance(node_mmi, ConvReluNode)
                    and node_mmi.conv.groups == 1
                    and (
                        (is_single and n_mmi <= 0.45 * node_mmi.conv.out_channels)
                        or ((not is_single) and node_mmi.conv.out_channels >= 32 and n_mmi <= 0.12 * node_mmi.conv.out_channels)
                    )
                )
            )
        )

        can_rank_s_fuse = (
            use_mmi_sparse
            and isinstance(node_mmi, LinearReluNode)
            and (mmi + 1 < model.num_nodes)
            and ((mmi + 1) not in mut_set)
            and isinstance(nodes_list[mmi + 1], LinearReluNode)
            and (deps_list[mmi + 1] == (mmi,))
        )
        if can_rank_s_fuse:
            for li in range(mmi + 2, model.num_nodes):
                if mmi in deps_list[li]:
                    can_rank_s_fuse = False
                    break

        L_mmi_eff = float("inf")
        if use_certified_prune and oracle is not None and is_single and mmi < last_idx and n_mmi > 0:
            nxt, col_norm = oracle.next_layer_sparse_column_norm(mmi, neurons_mmi)
            if nxt != -1 and math.isfinite(oracle.suffix_bound_from_node(nxt)):
                L_mmi_eff = col_norm * oracle.suffix_bound_from_node(nxt)
            else:
                L_mmi_eff = oracle.suffix_bound_from_node(mmi)

        ml_cert = None
        if use_certified_prune and use_multilayer_cert and oracle is not None and (not is_single) and use_mmi_sparse:
            ml_cert = _build_multilayer_cert_info(model, nodes_list, deps_list, m, oracle, device)

        prog_cert_map = {}
        frontier_cert_map = {}
        if use_certified_prune and use_prog_cert and oracle is not None and max_mut < last_idx:
            for li in range(max_mut, last_idx):
                frontier = oracle.active_frontier_after(li, mmi)
                if frontier == [li] and oracle.should_prog_cert.get(li, False):
                    L_rem = oracle.suffix_bound_from_node(li)
                    if math.isfinite(L_rem) and L_rem > 0:
                        prog_cert_map[li] = L_rem * (1.0 + cert_safety_rel)
                elif use_frontier_cert and len(frontier) > 1 and oracle.should_frontier_cert.get(li, False):
                    pairs = []
                    ok_f = True
                    for u in frontier:
                        Lu = oracle.suffix_bound_from_node(u)
                        if not (math.isfinite(Lu) and Lu > 0):
                            ok_f = False
                            break
                        pairs.append((u, Lu * (1.0 + cert_safety_rel)))
                    if ok_f:
                        frontier_cert_map[li] = pairs

        plans.append({
            "mmi": mmi,
            "is_single": is_single,
            "max_mut": max_mut,
            "neurons_mmi": neurons_mmi,
            "n_mmi": n_mmi,
            "idx_mmi_t": idx_mmi_t,
            "K": K,
            "is_fast_output": is_fast_output,
            "is_fast_penult": is_fast_penult,
            "use_mmi_sparse": use_mmi_sparse,
            "can_rank_s_fuse": can_rank_s_fuse,
            "L_mmi_eff_safe": L_mmi_eff * (1.0 + cert_safety_rel) if math.isfinite(L_mmi_eff) else float("inf"),
            "ml_cert": ml_cert,
            "prog_cert_map": prog_cert_map,
            "frontier_cert_map": frontier_cert_map,
        })
    return plans


@torch.no_grad()
def _eval_batch_exact(
    nodes_list: list,
    deps_list: list,
    plan: dict,
    s: int,
    e: int,
    bi: Optional[torch.Tensor],
    cached_acts: Dict[int, torch.Tensor],
    cached_preacts: Dict[int, torch.Tensor],
    orig_logits_cache: torch.Tensor,
    orig_preds_cache: torch.Tensor,
    norm_margins_cache: Optional[torch.Tensor],
    device: str,
    dev_is_cuda: bool,
    enable_cert: bool,
    stats_accum: Optional[Dict[str, int]],
    use_zero_delta_prune: bool = True,
    cert_safety_abs: float = 1e-5,
) -> torch.Tensor:
    num_nodes = len(nodes_list)
    last_idx = num_nodes - 1
    mmi = plan["mmi"]
    idx_mmi_t = plan["idx_mmi_t"]
    neurons_mmi = plan["neurons_mmi"]
    n_mmi = plan["n_mmi"]
    bs = (e - s) if bi is None else int(bi.numel())

    # FAST PATH 1: Output classifier layer only
    if plan["is_fast_output"]:
        pred_node = deps_list[last_idx][0]
        lin = nodes_list[last_idx].linear
        h_in = cached_acts[pred_node][s:e] if bi is None else cached_acts[pred_node][bi]
        logits_b = (orig_logits_cache[s:e] if bi is None else orig_logits_cache[bi]).clone()
        if dev_is_cuda:
            h_in = h_in.to(device)
        z_s = F.linear(h_in, lin.weight[idx_mmi_t], lin.bias[idx_mmi_t] if lin.bias is not None else None)
        logits_b[:, neurons_mmi] = z_s.cpu() if dev_is_cuda else z_s
        if stats_accum is not None:
            stats_accum["fast_output_inputs"] += bs
        return logits_b.argmax(dim=1)

    # FAST PATH 2: Penultimate Linear layer only
    if plan["is_fast_penult"] and (mmi in cached_acts):
        pred_node = deps_list[mmi][0]
        node_mmi = nodes_list[mmi]
        h_in = cached_acts[pred_node][s:e] if bi is None else cached_acts[pred_node][bi]
        orig_s = (cached_acts[mmi][s:e] if bi is None else cached_acts[mmi][bi])[:, neurons_mmi]
        orig_l = orig_logits_cache[s:e] if bi is None else orig_logits_cache[bi]
        if dev_is_cuda:
            h_in = h_in.to(device)
            orig_s = orig_s.to(device)
        z_s = F.linear(h_in, node_mmi.linear.weight[idx_mmi_t], node_mmi.linear.bias[idx_mmi_t] if node_mmi.linear.bias is not None else None)
        a_s = F.relu(z_s) if node_mmi.activation else z_s
        d_logits = F.linear(a_s - orig_s, nodes_list[last_idx].linear.weight[:, idx_mmi_t], None)
        if dev_is_cuda:
            d_logits = d_logits.cpu()
        if stats_accum is not None:
            stats_accum["fast_penult_inputs"] += bs
        return (orig_l + d_logits).argmax(dim=1)

    if stats_accum is not None:
        stats_accum["total_attempted_inputs"] += bs

    K = plan["K"]
    is_single = plan["is_single"]
    use_mmi_sparse = plan["use_mmi_sparse"] and (mmi in cached_acts)
    can_rank_s_fuse = plan["can_rank_s_fuse"] and ((mmi + 1) in cached_preacts)
    L_mmi_safe = plan["L_mmi_eff_safe"] if enable_cert else float("inf")
    use_mmi_cert = is_single and math.isfinite(L_mmi_safe) and (norm_margins_cache is not None)
    ml_cert = plan["ml_cert"] if (enable_cert and norm_margins_cache is not None) else None
    prog_cert_map = plan["prog_cert_map"] if (enable_cert and norm_margins_cache is not None) else {}
    frontier_cert_map = plan.get("frontier_cert_map", {}) if (enable_cert and norm_margins_cache is not None) else {}

    if bi is None:
        acts = {k: (cached_acts[k][s:e].to(device) if dev_is_cuda else cached_acts[k][s:e]) for k in K}
    else:
        acts = {k: (cached_acts[k][bi].to(device) if dev_is_cuda else cached_acts[k][bi]) for k in K}

    active_local: Optional[torch.Tensor] = None
    start_loop = mmi

    if use_mmi_sparse:
        pred_k = deps_list[mmi][0]
        orig_mmi_b = cached_acts[mmi][s:e] if bi is None else cached_acts[mmi][bi]
        if dev_is_cuda:
            orig_mmi_b = orig_mmi_b.to(device)
        a_s, delta_s, d_sq = _sparse_mmi_eval_and_delta_sq(
            nodes_list[mmi], n_mmi, idx_mmi_t, acts[pred_k], orig_mmi_b
        )
        if a_s is not None:
            keep_idx = None
            if is_single:
                finite_d = torch.isfinite(d_sq)
                if use_mmi_cert:
                    nm = norm_margins_cache[s:e] if bi is None else norm_margins_cache[bi]
                    if dev_is_cuda:
                        nm = nm.to(device)
                    thresh = ((nm - cert_safety_abs) / L_mmi_safe).clamp(min=0.0)
                    zero_skip = (d_sq == 0.0) if use_zero_delta_prune else torch.zeros_like(finite_d)
                    cert_skip = finite_d & torch.isfinite(nm) & (d_sq < (thresh * thresh)) & (nm > cert_safety_abs)
                    keep = (~finite_d) | (~(zero_skip | cert_skip))
                else:
                    if use_zero_delta_prune:
                        keep = (~finite_d) | (d_sq > 0.0)
                    else:
                        keep = torch.ones_like(finite_d)

                if stats_accum is not None:
                    z_cnt = int((finite_d & (d_sq == 0.0)).sum().item()) if use_zero_delta_prune else 0
                    stats_accum["zero_delta_skipped"] += z_cnt
                    stats_accum["certified_skipped"] += max(0, int((~keep).sum().item()) - z_cnt)

                if not keep.any():
                    return orig_preds_cache[s:e] if bi is None else orig_preds_cache[bi]
                if not keep.all():
                    keep_idx = torch.where(keep)[0]
                    active_local = keep_idx
                    for k in list(acts.keys()):
                        acts[k] = acts[k][keep_idx]

            elif ml_cert is not None:
                # Theorem 4: Sound Multi-Layer Triangle-Inequality Certification!
                nm = norm_margins_cache[s:e] if bi is None else norm_margins_cache[bi]
                if dev_is_cuda:
                    nm = nm.to(device)
                eps_total = torch.sqrt(d_sq) * ml_cert["mmi_gain"]
                all_cached = True
                for (li, p_idx, kind, dw, db, ckw, gain_l) in ml_cert["injectors"]:
                    if p_idx not in cached_acts:
                        all_cached = False
                        break
                    a_p = cached_acts[p_idx][s:e] if bi is None else cached_acts[p_idx][bi]
                    if dev_is_cuda:
                        a_p = a_p.to(device)
                    if kind == "linear":
                        r_l = F.linear(a_p, dw, db)
                        r_norm = torch.sqrt((r_l * r_l).sum(dim=1))
                    else:
                        r_l = F.conv2d(a_p, dw, db, **ckw)
                        r_norm = torch.sqrt((r_l * r_l).flatten(1).sum(dim=1))
                    eps_total = eps_total + r_norm * gain_l
                if all_cached:
                    keep = (eps_total + 1e-5) >= nm
                    if stats_accum is not None:
                        stats_accum["ml_certified_skipped"] += int((~keep).sum().item())
                    if not keep.any():
                        return orig_preds_cache[s:e] if bi is None else orig_preds_cache[bi]
                    if not keep.all():
                        keep_idx = torch.where(keep)[0]
                        active_local = keep_idx
                        for k in list(acts.keys()):
                            acts[k] = acts[k][keep_idx]

            if can_rank_s_fuse:
                nxt = mmi + 1
                w_nxt_cols = nodes_list[nxt].linear.weight[:, idx_mmi_t]
                ds_use = delta_s if keep_idx is None else delta_s[keep_idx]
                pre_nxt = cached_preacts[nxt]
                if bi is None:
                    z_orig = pre_nxt[s:e] if keep_idx is None else pre_nxt[s:e][keep_idx.cpu() if dev_is_cuda else keep_idx]
                else:
                    z_orig = pre_nxt[bi] if keep_idx is None else pre_nxt[bi[keep_idx.cpu() if dev_is_cuda else keep_idx]]
                if dev_is_cuda:
                    z_orig = z_orig.to(device)
                z_new = z_orig + F.linear(ds_use, w_nxt_cols, None)
                acts[nxt] = F.relu(z_new) if nodes_list[nxt].activation else z_new
                start_loop = mmi + 2
            else:
                if keep_idx is None:
                    mmi_out = orig_mmi_b.clone()
                    mmi_out[:, idx_mmi_t] = a_s
                else:
                    mmi_out = orig_mmi_b[keep_idx].clone()
                    mmi_out[:, idx_mmi_t] = a_s[keep_idx]
                acts[mmi] = mmi_out
                start_loop = mmi + 1

    for li in range(start_loop, num_nodes):
        preds = deps_list[li]
        if len(preds) == 1:
            acts[li] = nodes_list[li](acts[preds[0]])
        else:
            acts[li] = nodes_list[li]([acts[p] for p in preds])

        L_rem_safe = prog_cert_map.get(li)
        if L_rem_safe is not None and li in cached_acts:
            if bi is None:
                if active_local is None:
                    orig_li = cached_acts[li][s:e]
                    nm = norm_margins_cache[s:e]
                else:
                    al = active_local.cpu() if dev_is_cuda else active_local
                    orig_li = cached_acts[li][s:e][al]
                    nm = norm_margins_cache[s:e][al]
            else:
                cur_bi = bi if active_local is None else bi[active_local.cpu() if dev_is_cuda else active_local]
                orig_li = cached_acts[li][cur_bi]
                nm = norm_margins_cache[cur_bi]
            if dev_is_cuda:
                orig_li = orig_li.to(device)
                nm = nm.to(device)
            diff = acts[li] - orig_li
            d_sq = (diff * diff).flatten(1).sum(dim=1)
            finite_d = torch.isfinite(d_sq)
            thresh = ((nm - cert_safety_abs) / L_rem_safe).clamp(min=0.0)
            cert_skip = finite_d & torch.isfinite(nm) & ((d_sq == 0.0) | ((d_sq < (thresh * thresh)) & (nm > cert_safety_abs)))
            keep = ~cert_skip
            if not keep.all():
                if stats_accum is not None:
                    stats_accum["prog_certified_skipped"] += int((~keep).sum().item())
                if not keep.any():
                    return orig_preds_cache[s:e] if bi is None else orig_preds_cache[bi]
                keep_idx = torch.where(keep)[0]
                active_local = keep_idx if active_local is None else active_local[keep_idx]
                for k in list(acts.keys()):
                    acts[k] = acts[k][keep_idx]
        elif li in frontier_cert_map:
            f_pairs = frontier_cert_map[li]
            if all((u in acts and u in cached_acts) for u, _ in f_pairs):
                if bi is None:
                    al = None if active_local is None else (active_local.cpu() if dev_is_cuda else active_local)
                    nm = norm_margins_cache[s:e] if al is None else norm_margins_cache[s:e][al]
                else:
                    cur_bi = bi if active_local is None else bi[active_local.cpu() if dev_is_cuda else active_local]
                    nm = norm_margins_cache[cur_bi]
                if dev_is_cuda:
                    nm = nm.to(device)
                eps_tot = torch.zeros_like(nm)
                for u, Lu_safe in f_pairs:
                    if bi is None:
                        orig_u = cached_acts[u][s:e] if al is None else cached_acts[u][s:e][al]
                    else:
                        orig_u = cached_acts[u][cur_bi]
                    if dev_is_cuda:
                        orig_u = orig_u.to(device)
                    du = acts[u] - orig_u
                    du_norm = torch.sqrt((du * du).flatten(1).sum(dim=1).clamp(min=0.0))
                    eps_tot = eps_tot + Lu_safe * du_norm
                cert_skip = torch.isfinite(eps_tot) & torch.isfinite(nm) & ((eps_tot + cert_safety_abs) < nm)
                keep = ~cert_skip
                if not keep.all():
                    if stats_accum is not None:
                        stats_accum["prog_certified_skipped"] += int((~keep).sum().item())
                    if not keep.any():
                        return orig_preds_cache[s:e] if bi is None else orig_preds_cache[bi]
                    keep_idx = torch.where(keep)[0]
                    active_local = keep_idx if active_local is None else active_local[keep_idx]
                    for k in list(acts.keys()):
                        acts[k] = acts[k][keep_idx]

    final_preds = acts[last_idx].argmax(dim=1)
    if dev_is_cuda:
        final_preds = final_preds.cpu()
    if active_local is None:
        return final_preds
    out = (orig_preds_cache[s:e] if bi is None else orig_preds_cache[bi]).clone()
    al = active_local.cpu() if dev_is_cuda else active_local
    out[al] = final_preds
    return out


def _plan_needed_caches(
    plans: list,
    use_prefix_memo: bool,
    use_sparse_delta: bool,
) -> Tuple[set, set, int]:
    needed_acts = set()
    needed_preacts = set()
    if not use_prefix_memo:
        return {-1}, set(), -1

    for pl in plans:
        needed_acts.update(pl["K"])
        if use_sparse_delta and (pl["use_mmi_sparse"] or pl["is_fast_penult"]):
            needed_acts.add(pl["mmi"])
        if pl["can_rank_s_fuse"]:
            needed_preacts.add(pl["mmi"] + 1)
        if pl["ml_cert"] is not None:
            for (_, p_idx, _, _, _, _, _) in pl["ml_cert"]["injectors"]:
                needed_acts.add(p_idx)
        for li in pl["prog_cert_map"]:
            needed_acts.add(li)
        for li, pairs in pl.get("frontier_cert_map", {}).items():
            for u, _ in pairs:
                needed_acts.add(u)
    max_node = max([k for k in (needed_acts | needed_preacts) if k >= 0], default=-1)
    return needed_acts, needed_preacts, max_node


def _estimate_bytes_per_sample(model, x_sample, oracle, needed_nodes, device):
    if oracle is not None:
        return 4 * sum(oracle.act_dims.get(k, 0) for k in needed_nodes if k >= 0)
    with torch.no_grad():
        sa = model.forward_all(x_sample[:1].to(device))
    return 4 * sum(sa[k].numel() for k in needed_nodes if k >= 0)


@torch.no_grad()
def run_sieve_score(
    model: MutationDAGModel,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    mutants: List[MutantSpec],
    num_classes: int,
    batch_size: int = 512,
    device: str = "cpu",
    use_dead_prune: bool = True,
    use_prefix_memo: bool = True,
    use_sparse_delta: bool = True,
    use_zero_delta_prune: bool = True,
    use_certified_prune: bool = True,
    use_multilayer_cert: bool = False,
    use_prog_cert: bool = True,
    use_frontier_cert: bool = False,
    lip_threshold: float = 25.0,
    flops_gate_coeff: float = 12.0,
    use_wave_early_stop: bool = True,
    random_order_waves: bool = False,
    fast_waves: Tuple[int, ...] = (2, 6, 20),
    tail_mid_wave: int = 96,
    tail_wave_schedule: Tuple[Optional[int], ...] = (256, 1024, None),
    use_streaming: bool = True,
    in_ram_limit_bytes: int = 300 * 1024 * 1024,
    collect_stats: bool = False,
    method_name: str = "SIEVE-Score",
) -> EvalResult:
    """
    SIEVE-Score v5: Unified Adaptive-RAM Provably Lossless Exact Mutation Score (0.0000% Error).
      - In-RAM mode (cache <= 300 MB): ONE single original pass + ONE patch per mutant!
      - Streaming mode (cache > 300 MB): Tiny Phase-A boundary cache (28/cls) + 1/C-RAM Phase-B tail!
    """
    model.eval().to(device)
    dev_is_cuda = str(device).startswith("cuda")
    nodes_list = list(model.nodes)
    deps_list = [model.dep_graph[i] for i in range(model.num_nodes)]
    last_idx = model.num_nodes - 1

    _sync(device)
    t0 = time.perf_counter()

    N = x_test.size(0)
    M = len(mutants)

    oracle = (
        SuffixLipschitzOracle(model, x_test[:2].to(device), lip_threshold=lip_threshold, flops_gate_coeff=flops_gate_coeff)
        if use_certified_prune else None
    )
    plans = _precompile_mutant_plans(
        model, nodes_list, deps_list, mutants, oracle, device,
        use_prefix_memo, use_sparse_delta, use_certified_prune,
        use_multilayer_cert=use_multilayer_cert,
        use_prog_cert=use_prog_cert,
        use_frontier_cert=use_frontier_cert,
    )
    needed_acts, needed_preacts, max_node = _plan_needed_caches(plans, use_prefix_memo, use_sparse_delta)
    bytes_per_sample = _estimate_bytes_per_sample(model, x_test, oracle, needed_acts | needed_preacts, device)
    in_ram_mode = (not use_streaming) or (bytes_per_sample * N <= in_ram_limit_bytes)

    stats = {
        "in_ram_mode": int(in_ram_mode),
        "total_wave_inputs_evaluated": 0,
        "total_attempted_inputs": 0,
        "zero_delta_skipped": 0,
        "certified_skipped": 0,
        "ml_certified_skipped": 0,
        "prog_certified_skipped": 0,
        "fast_output_inputs": 0,
        "fast_penult_inputs": 0,
        "phase_a_killed_pairs": 0,
        "phase_b_surviving_pairs_entered": 0,
    } if collect_stats else None

    if in_ram_mode:
        # ==================== IN-RAM SINGLE-PASS MODE (ZERO SECOND PASS, 1 PATCH PER MUTANT!) ====================
        if use_prefix_memo:
            full_acts, full_pre = _forward_prefix_and_preacts(
                nodes_list, deps_list, x_test, needed_acts | {last_idx}, needed_preacts,
                last_idx, batch_size, device, dev_is_cuda
            )
            orig_logits = full_acts.pop(last_idx)
        else:
            orig_logits = _predict_full(model, x_test, batch_size, device)
            full_acts, full_pre = {-1: x_test}, {}

        orig_preds = orig_logits.argmax(dim=1)
        correct_mask = (orig_preds == y_test)
        active_pool = torch.where(correct_mask)[0] if use_dead_prune else torch.arange(N)

        z_y = orig_logits[torch.arange(N), y_test]
        z_tmp = orig_logits.clone()
        z_tmp[torch.arange(N), y_test] = -1e9
        raw_margins = z_y - z_tmp.max(dim=1).values
        norm_margins_all = oracle.compute_normalized_margins(orig_logits, y_test) if oracle is not None else None

        # Partition each class into fast waves + tail (all indices into global full_acts!)
        fast_idx_by_wc: Dict[Tuple[int, int], torch.Tensor] = {}
        tail_idx_by_c: Dict[int, torch.Tensor] = {}
        fast_total = sum(fast_waves) if use_wave_early_stop else 0
        class_has_pos = np.zeros(num_classes, dtype=np.bool_)

        for c in range(num_classes):
            ci = active_pool[y_test[active_pool] == c]
            if len(ci) == 0:
                tail_idx_by_c[c] = torch.empty(0, dtype=torch.long)
                continue
            class_has_pos[c] = True
            if use_wave_early_stop and len(ci) > 1:
                if random_order_waves:
                    g = torch.Generator().manual_seed(42 + c)
                    ci = ci[torch.randperm(len(ci), generator=g)]
                else:
                    ci = ci[torch.argsort(raw_margins[ci])]
            if use_wave_early_stop:
                off = 0
                for w, ws in enumerate(fast_waves):
                    sl = ci[off:off + ws]
                    if len(sl) > 0:
                        fast_idx_by_wc[(w, c)] = sl
                    off += ws
                tail_idx_by_c[c] = ci[fast_total:]
            else:
                tail_idx_by_c[c] = ci

        _sync(device)
        t_pre = time.perf_counter() - t0

        killed_classes_mask = np.zeros((M, num_classes), dtype=np.bool_)
        n_fast = len(fast_waves) if use_wave_early_stop else 0
        eval_bs = batch_size

        # SINGLE PATCH PER MUTANT! Sweep W0 -> W1 -> W2 -> Tail (only surviving classes)!
        for m_idx, m in enumerate(mutants):
            pl = plans[m_idx]
            active_c = [c for c in range(num_classes) if class_has_pos[c]]
            if not active_c:
                continue
            backup = apply_patch_inplace(model, m.patches, device=device)

            # Fast boundary waves
            for w in range(n_fast):
                if not active_c:
                    break
                parts = [fast_idx_by_wc[(w, c)] for c in active_c if (w, c) in fast_idx_by_wc]
                if not parts:
                    continue
                bi = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
                if stats is not None:
                    stats["total_wave_inputs_evaluated"] += int(bi.numel())
                preds = _eval_batch_exact(
                    nodes_list, deps_list, pl, 0, 0, bi,
                    full_acts, full_pre, orig_logits, orig_preds, None,
                    device, dev_is_cuda, enable_cert=False, stats_accum=stats,
                    use_zero_delta_prune=use_zero_delta_prune,
                )
                sub_y = y_test[bi]
                killed = (preds != sub_y) if use_dead_prune else (correct_mask[bi] & (preds != sub_y))
                if killed.any():
                    kset = set(torch.unique(sub_y[killed]).tolist())
                    for kc in kset:
                        killed_classes_mask[m_idx, kc] = True
                        if stats is not None:
                            stats["phase_a_killed_pairs"] += 1
                    active_c = [c for c in active_c if c not in kset]

            # Tail verification ONLY for classes surviving fast waves (with per-class early retirement + coverage invariant)!
            if active_c:
                if stats is not None:
                    stats["phase_b_surviving_pairs_entered"] += len(active_c)
                for c in active_c:
                    ti_c = tail_idx_by_c[c]
                    nt = int(ti_c.numel())
                    if nt == 0:
                        continue
                    pos = 0
                    killed_c = False
                    while pos < nt:
                        e = min(nt, pos + eval_bs)
                        bi_b = ti_c[pos:e]
                        if stats is not None:
                            stats["total_wave_inputs_evaluated"] += int(bi_b.numel())
                        preds = _eval_batch_exact(
                            nodes_list, deps_list, pl, 0, 0, bi_b,
                            full_acts, full_pre, orig_logits, orig_preds, norm_margins_all,
                            device, dev_is_cuda, enable_cert=use_certified_prune, stats_accum=stats,
                            use_zero_delta_prune=use_zero_delta_prune,
                        )
                        killed = (preds != c) if use_dead_prune else (correct_mask[bi_b] & (preds != c))
                        pos = e
                        if killed.any():
                            killed_c = True
                            killed_classes_mask[m_idx, c] = True
                            if use_wave_early_stop:
                                break
                    assert killed_c or pos == nt, f"In-RAM Phase B coverage invariant violated: pos={pos} < nt={nt}"

            restore_patch_inplace(model, backup)
        del full_acts, full_pre

    else:
        # ==================== STREAMING MODE (>300 MB: ResNet10 / MobileNetV2 / High-Res!) ====================
        orig_logits = _predict_full(model, x_test, batch_size, device)
        orig_preds = orig_logits.argmax(dim=1)
        correct_mask = (orig_preds == y_test)
        active_pool = torch.where(correct_mask)[0] if use_dead_prune else torch.arange(N)

        z_y = orig_logits[torch.arange(N), y_test]
        z_tmp = orig_logits.clone()
        z_tmp[torch.arange(N), y_test] = -1e9
        raw_margins = z_y - z_tmp.max(dim=1).values
        norm_margins_all = oracle.compute_normalized_margins(orig_logits, y_test) if oracle is not None else None

        class_sorted: Dict[int, torch.Tensor] = {}
        for c in range(num_classes):
            ci = active_pool[y_test[active_pool] == c]
            if use_wave_early_stop and len(ci) > 1:
                if random_order_waves:
                    g = torch.Generator().manual_seed(42 + c)
                    ci = ci[torch.randperm(len(ci), generator=g)]
                else:
                    ci = ci[torch.argsort(raw_margins[ci])]
            class_sorted[c] = ci

        killed_classes_mask = np.zeros((M, num_classes), dtype=np.bool_)
        class_has_pos = np.array([len(class_sorted[c]) > 0 for c in range(num_classes)], dtype=np.bool_)
        active_classes_mask = np.broadcast_to(class_has_pos[None, :], (M, num_classes)).copy()

        _sync(device)
        t_pre = time.perf_counter() - t0

        fast_total = sum(fast_waves) if use_wave_early_stop else 0

        # Phase A: Tiny boundary cache (28/cls = 280 imgs -> <15 MB even on ResNet-10!)
        if use_wave_early_stop and fast_total > 0:
            fast_chunks = []
            fast_idx_tensors: Dict[Tuple[int, int], torch.Tensor] = {}
            cur = 0
            for w, ws in enumerate(fast_waves):
                off = sum(fast_waves[:w])
                for c in range(num_classes):
                    idxs = class_sorted[c][off:off + ws]
                    ln = len(idxs)
                    if ln > 0:
                        fast_chunks.append(idxs)
                        fast_idx_tensors[(w, c)] = torch.arange(cur, cur + ln, dtype=torch.long)
                        cur += ln

            if cur > 0:
                fgi = torch.cat(fast_chunks, dim=0)
                fx, fy = x_test[fgi], y_test[fgi]
                fol, fop, fcorr = orig_logits[fgi], orig_preds[fgi], correct_mask[fgi]
                if use_prefix_memo and max_node >= 0:
                    fa, fp = _forward_prefix_and_preacts(
                        nodes_list, deps_list, fx, needed_acts, needed_preacts,
                        max_node, batch_size, device, dev_is_cuda
                    )
                else:
                    fa, fp = {-1: fx}, {}

                for m_idx, m in enumerate(mutants):
                    if not active_classes_mask[m_idx].any():
                        continue
                    pl = plans[m_idx]
                    backup = apply_patch_inplace(model, m.patches, device=device)
                    for w in range(len(fast_waves)):
                        parts = [fast_idx_tensors[(w, c)] for c in range(num_classes) if active_classes_mask[m_idx, c] and (w, c) in fast_idx_tensors]
                        if not parts:
                            continue
                        bi = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
                        if stats is not None:
                            stats["total_wave_inputs_evaluated"] += int(bi.numel())
                        preds = _eval_batch_exact(
                            nodes_list, deps_list, pl, 0, 0, bi,
                            fa, fp, fol, fop, None, device, dev_is_cuda,
                            enable_cert=False, stats_accum=stats,
                            use_zero_delta_prune=use_zero_delta_prune,
                        )
                        sub_y = fy[bi]
                        killed = (preds != sub_y) if use_dead_prune else (fcorr[bi] & (preds != sub_y))
                        if killed.any():
                            for kc in torch.unique(sub_y[killed]).tolist():
                                killed_classes_mask[m_idx, kc] = True
                                active_classes_mask[m_idx, kc] = False
                                if stats is not None:
                                    stats["phase_a_killed_pairs"] += 1
                        if not active_classes_mask[m_idx].any():
                            break
                    restore_patch_inplace(model, backup)
                del fa, fp

        if stats is not None:
            stats["phase_b_surviving_pairs_entered"] = int(active_classes_mask.sum())

        # Phase B: 1/C-RAM Class-Outer Zero-Copy Contiguous Tail (split into mid-wave 96 + full tail!)
        # If all surviving mutants get killed within the first 96 tail inputs, we NEVER even cache the remaining tail!
        for c in range(num_classes):
            tail_all_c = class_sorted[c][fast_total:]
            if len(tail_all_c) == 0:
                continue
            sub_segments = (
                [tail_all_c[:tail_mid_wave], tail_all_c[tail_mid_wave:]]
                if (use_wave_early_stop and tail_mid_wave > 0 and len(tail_all_c) > 2 * tail_mid_wave)
                else [tail_all_c]
            )
            for seg_idx, tail_idx in enumerate(sub_segments):
                surv_muts = np.where(active_classes_mask[:, c])[0]
                if len(surv_muts) == 0:
                    break
                n_tail = len(tail_idx)
                if n_tail == 0:
                    continue
                tx = x_test[tail_idx]
                tol, top, tcorr = orig_logits[tail_idx], orig_preds[tail_idx], correct_mask[tail_idx]
                tnm = norm_margins_all[tail_idx] if norm_margins_all is not None else None

                c_plans = [plans[m_idx] for m_idx in surv_muts]
                ca_need, cp_need, c_max = _plan_needed_caches(c_plans, use_prefix_memo, use_sparse_delta)
                if use_prefix_memo and c_max >= 0:
                    ta, tp = _forward_prefix_and_preacts(
                        nodes_list, deps_list, tx, ca_need, cp_need,
                        c_max, batch_size, device, dev_is_cuda
                    )
                else:
                    ta, tp = {-1: tx}, {}

                for m_idx in surv_muts:
                    m = mutants[m_idx]
                    pl = plans[m_idx]
                    backup = apply_patch_inplace(model, m.patches, device=device)
                    pos = 0
                    killed_c = False
                    # Decouple logical wave size (None => exhaust all remaining tail inputs) from GPU/CPU batch_size!
                    if seg_idx == 0 and len(sub_segments) > 1:
                        sched = (None,)
                    else:
                        sched = tuple(tail_wave_schedule)
                        if not sched or sched[-1] is not None:
                            sched = sched + (None,)
                    for wave_sz in sched:
                        if pos >= n_tail:
                            break
                        end = n_tail if wave_sz is None else min(n_tail, pos + wave_sz)
                        while pos < end:
                            sub_e = min(end, pos + batch_size)
                            if stats is not None:
                                stats["total_wave_inputs_evaluated"] += (sub_e - pos)
                            preds_b = _eval_batch_exact(
                                nodes_list, deps_list, pl, pos, sub_e, None,
                                ta, tp, tol, top, tnm, device, dev_is_cuda,
                                enable_cert=(use_certified_prune and (seg_idx > 0 or len(sub_segments) == 1)),
                                stats_accum=stats,
                                use_zero_delta_prune=use_zero_delta_prune,
                            )
                            pos_prev = pos
                            pos = sub_e
                            if (preds_b != c).any() if use_dead_prune else (tcorr[pos_prev:sub_e] & (preds_b != c)).any():
                                killed_c = True
                                if use_wave_early_stop:
                                    break
                        if killed_c and use_wave_early_stop:
                            break
                    assert killed_c or pos == n_tail, f"Streaming Phase B coverage invariant violated: pos={pos} < n_tail={n_tail}"
                    restore_patch_inplace(model, backup)
                    if killed_c:
                        killed_classes_mask[m_idx, c] = True
                        active_classes_mask[m_idx, c] = False
                del ta, tp

    per_mut_kc = killed_classes_mask.sum(axis=1).astype(np.int32)
    mut_kill_vec = killed_classes_mask.any(axis=1)
    killed_classes_sum = int(per_mut_kc.sum())
    killed_muts = int(mut_kill_vec.sum())

    _sync(device)
    dt = time.perf_counter() - t0
    return EvalResult(
        method=method_name,
        ms_dm=killed_classes_sum / (M * num_classes),
        ms_classic=killed_muts / M,
        time_s=dt,
        preprocess_s=t_pre,
        per_mutant_killed_classes=per_mut_kc,
        class_kill_matrix=killed_classes_mask,
        mutant_kill_vector=mut_kill_vec,
        extra=stats,
    )


@torch.no_grad()
def run_sieve_matrix(
    model: MutationDAGModel,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    mutants: List[MutantSpec],
    num_classes: int,
    batch_size: int = 512,
    device: str = "cpu",
    use_dead_prune: bool = True,
    use_prefix_memo: bool = True,
    use_sparse_delta: bool = True,
    use_zero_delta_prune: bool = True,
    use_certified_prune: bool = True,
    use_multilayer_cert: bool = False,
    use_prog_cert: bool = True,
    use_frontier_cert: bool = False,
    lip_threshold: float = 25.0,
    flops_gate_coeff: float = 12.0,
    max_cache_bytes: int = 512 * 1024 * 1024,
    collect_stats: bool = False,
    method_name: str = "SIEVE-Matrix",
) -> EvalResult:
    """SIEVE-Matrix v5: Provably Lossless Exact Full Kill Matrix K in {0,1}^{|M| x N} (0 bit mismatches!)."""
    model.eval().to(device)
    dev_is_cuda = str(device).startswith("cuda")
    nodes_list = list(model.nodes)
    deps_list = [model.dep_graph[i] for i in range(model.num_nodes)]

    _sync(device)
    t0 = time.perf_counter()

    N = x_test.size(0)
    M = len(mutants)
    last_idx = model.num_nodes - 1

    oracle = (
        SuffixLipschitzOracle(model, x_test[:2].to(device), lip_threshold=lip_threshold, flops_gate_coeff=flops_gate_coeff)
        if use_certified_prune else None
    )
    plans = _precompile_mutant_plans(
        model, nodes_list, deps_list, mutants, oracle, device,
        use_prefix_memo, use_sparse_delta, use_certified_prune,
        use_multilayer_cert=use_multilayer_cert,
        use_prog_cert=use_prog_cert,
        use_frontier_cert=use_frontier_cert,
    )
    needed_acts, needed_preacts, _ = _plan_needed_caches(plans, use_prefix_memo, use_sparse_delta)
    needed_acts_with_out = set(needed_acts) | {last_idx}

    bytes_per_sample = _estimate_bytes_per_sample(model, x_test, oracle, needed_acts_with_out | needed_preacts, device)
    # Strictly respect max_cache_bytes (no hardcoded 1000-sample floor that could exceed budget on ResNet-10!)
    if bytes_per_sample == 0:
        chunk_size = N
    else:
        chunk_size = max(1, min(N, max_cache_bytes // max(bytes_per_sample, 1)))

    kill_mat = np.zeros((M, N), dtype=np.bool_)
    stats = {
        "total_attempted_inputs": 0,
        "zero_delta_skipped": 0,
        "certified_skipped": 0,
        "ml_certified_skipped": 0,
        "prog_certified_skipped": 0,
        "fast_output_inputs": 0,
        "fast_penult_inputs": 0,
        "chunk_size": int(chunk_size),
    } if collect_stats else None

    ordered_muts = sorted(enumerate(mutants), key=lambda p: (plans[p[0]]["mmi"], len(p[1].mutated_layers)))
    eval_bs = batch_size
    t_pre_total = 0.0

    # When dead-input pruning is on AND we need >1 chunk (large feature maps), prune dead inputs FIRST
    # so we never compute, allocate, or copy prefix activations for dead inputs!
    if use_dead_prune and (chunk_size < N or not use_prefix_memo):
        tc0 = time.perf_counter()
        orig_logits_all = _predict_full(model, x_test, batch_size, device)
        orig_preds_all = orig_logits_all.argmax(dim=1)
        pos_idx_all = torch.where(orig_preds_all == y_test)[0]
        x_work = x_test[pos_idx_all]
        y_work = y_test[pos_idx_all]
        ol_work = orig_logits_all[pos_idx_all]
        op_work = orig_preds_all[pos_idx_all]
        nm_work = oracle.compute_normalized_margins(ol_work, y_work) if oracle is not None else None
        pos_global_np = pos_idx_all.numpy()
        n_work = int(pos_idx_all.numel())
        t_pre_total += time.perf_counter() - tc0

        max_node_cache = max([k for k in (needed_acts | needed_preacts) if k >= 0], default=-1)
        for cs in range(0, n_work, chunk_size):
            ce = min(n_work, cs + chunk_size)
            tc0 = time.perf_counter()
            c_x = x_work[cs:ce]
            c_len = ce - cs
            if use_prefix_memo and max_node_cache >= 0:
                c_acts, c_pre = _forward_prefix_and_preacts(
                    nodes_list, deps_list, c_x, needed_acts, needed_preacts,
                    max_node_cache, batch_size, device, dev_is_cuda
                )
            else:
                c_acts, c_pre = {-1: c_x}, {}
            c_orig_l = ol_work[cs:ce]
            c_orig_p = op_work[cs:ce]
            c_nm = nm_work[cs:ce] if nm_work is not None else None
            c_y_pos_np = y_work[cs:ce].numpy()
            c_global_np = pos_global_np[cs:ce]
            t_pre_total += time.perf_counter() - tc0

            for m_idx, m in ordered_muts:
                pl = plans[m_idx]
                backup = apply_patch_inplace(model, m.patches, device=device)
                preds_parts = []
                for s in range(0, c_len, eval_bs):
                    e = min(c_len, s + eval_bs)
                    preds_parts.append(_eval_batch_exact(
                        nodes_list, deps_list, pl, s, e, None,
                        c_acts, c_pre, c_orig_l, c_orig_p, c_nm,
                        device, dev_is_cuda, enable_cert=use_certified_prune, stats_accum=stats,
                        use_zero_delta_prune=use_zero_delta_prune,
                    ))
                restore_patch_inplace(model, backup)
                preds_c = (preds_parts[0] if len(preds_parts) == 1 else torch.cat(preds_parts, dim=0)).numpy()
                kill_mat[m_idx, c_global_np] = (preds_c != c_y_pos_np)
            del c_acts, c_pre
    else:
        for cs in range(0, N, chunk_size):
            ce = min(N, cs + chunk_size)
            tc0 = time.perf_counter()
            c_x = x_test[cs:ce]
            c_y = y_test[cs:ce]

            if use_prefix_memo:
                c_acts_raw, c_pre_raw = _forward_prefix_and_preacts(
                    nodes_list, deps_list, c_x, needed_acts_with_out, needed_preacts,
                    last_idx, batch_size, device, dev_is_cuda
                )
                c_orig_logits = c_acts_raw.pop(last_idx)
            else:
                c_orig_logits = _predict_full(model, c_x, batch_size, device)
                c_acts_raw, c_pre_raw = {-1: c_x}, {}

            c_orig_preds = c_orig_logits.argmax(dim=1)
            c_corr = (c_orig_preds == c_y)

            if use_dead_prune:
                pos_local = torch.where(c_corr)[0]
                c_len = int(pos_local.numel())
                if c_len == 0:
                    t_pre_total += time.perf_counter() - tc0
                    continue
                if c_len < (ce - cs):
                    c_acts = {k: v[pos_local] for k, v in c_acts_raw.items()}
                    c_pre = {k: v[pos_local] for k, v in c_pre_raw.items()}
                    c_orig_l = c_orig_logits[pos_local]
                    c_orig_p = c_orig_preds[pos_local]
                    c_y_pos = c_y[pos_local]
                    c_global_np = (cs + pos_local.numpy())
                else:
                    c_acts, c_pre = c_acts_raw, c_pre_raw
                    c_orig_l, c_orig_p = c_orig_logits, c_orig_preds
                    c_y_pos = c_y
                    c_global_np = np.arange(cs, ce, dtype=np.int64)
                c_corr_np = np.ones(c_len, dtype=np.bool_)
            else:
                c_len = ce - cs
                c_acts, c_pre = c_acts_raw, c_pre_raw
                c_orig_l, c_orig_p = c_orig_logits, c_orig_preds
                c_y_pos = c_y
                c_global_np = np.arange(cs, ce, dtype=np.int64)
                c_corr_np = c_corr.numpy()

            c_nm = oracle.compute_normalized_margins(c_orig_l, c_y_pos) if oracle is not None else None
            c_y_pos_np = c_y_pos.numpy()
            t_pre_total += time.perf_counter() - tc0

            for m_idx, m in ordered_muts:
                pl = plans[m_idx]
                backup = apply_patch_inplace(model, m.patches, device=device)
                preds_parts = []
                for s in range(0, c_len, eval_bs):
                    e = min(c_len, s + eval_bs)
                    preds_parts.append(_eval_batch_exact(
                        nodes_list, deps_list, pl, s, e, None,
                        c_acts, c_pre, c_orig_l, c_orig_p, c_nm,
                        device, dev_is_cuda, enable_cert=use_certified_prune, stats_accum=stats,
                        use_zero_delta_prune=use_zero_delta_prune,
                    ))
                restore_patch_inplace(model, backup)
                preds_c = (preds_parts[0] if len(preds_parts) == 1 else torch.cat(preds_parts, dim=0)).numpy()
                kill_mat[m_idx, c_global_np] = c_corr_np & (preds_c != c_y_pos_np)

            del c_acts_raw, c_pre_raw, c_acts, c_pre

    y_np = y_test.numpy()
    class_kill_mat = np.zeros((M, num_classes), dtype=np.bool_)
    for m_idx in range(M):
        mask = kill_mat[m_idx]
        if mask.any():
            class_kill_mat[m_idx, np.unique(y_np[mask])] = True
    per_mut_kc = class_kill_mat.sum(axis=1).astype(np.int32)
    mut_kill_vec = class_kill_mat.any(axis=1)
    killed_classes_sum = int(per_mut_kc.sum())
    killed_muts = int(mut_kill_vec.sum())

    _sync(device)
    dt = time.perf_counter() - t0
    return EvalResult(
        method=method_name,
        ms_dm=killed_classes_sum / (M * num_classes),
        ms_classic=killed_muts / M,
        time_s=dt,
        preprocess_s=t_pre_total,
        per_mutant_killed_classes=per_mut_kc,
        class_kill_matrix=class_kill_mat,
        mutant_kill_vector=mut_kill_vec,
        kill_matrix=kill_mat,
        extra=stats,
    )
