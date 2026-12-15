"""
experiments_v3/p3_survival_methods/p3_1_batched_multi_mutant.py
P3.1: Multi-Mutant Batched Suffix Verification for Phase B Surviving Classes

Tests three genuinely lossless multi-mutant batching strategies against standard
mutant-by-mutant execution (SIEVE-Lite / Mure-Opt+Margin-ES-Optimized):

  1. Seq-Mutant (Baseline): Standard mutant-outer/class-outer sequential suffix execution.
  2. CMSB (Cross-Mutant Shared-Suffix Batching):
     - Groups surviving Phase B mutants sharing the same `max_mutated_layer == l_max`.
     - If l_max < last_idx: evaluates each mutant up to l_max (or via batched layer-l_max
       for single-layer Linear/Conv mutants -> ZERO patching!), concatenates the G mutant
       activation tensors along the BATCH dim [G*B, ...], and executes the shared unmutated
       suffix `model.forward_suffix(l_max + 1, ...)` ONCE with standard cuDNN/BLAS kernels!
     - If l_max == last_idx (output-layer single-layer mutants): stacks [G, C, D] weights and
       runs ONE single `torch.einsum("bd,gcd->gbc", h_penult, W_stack) + b_stack`!
  3. ZeroPatch-Grouped+CMSB:
     - Same as CMSB, PLUS fuses layer `l_max` itself for all G single-layer Linear/Conv(groups=1)
       mutants into ONE batched `einsum` (Linear) or `F.conv2d(..., groups=G)` (Conv2d) call —
       ZERO in-place `apply_patch_inplace` calls in Phase B!
  4. VMAP-Suffix (`torch.vmap(torch.func.functional_call)`):
     - Evaluates G arbitrary mutants (even multi-layer!) sharing `(mmi, K)` via PyTorch `vmap`
       over stacked suffix parameter trees. Logs honest speedups or dispatch overhead/errors.

Sweeps group batch cap G in {1, 2, 4, 8, 16, 32} across CPU & GPU, standard FO/1% AND
hard-to-kill surviving suites (where Phase B dominates >75% of runtime!).
Verifies exactness (D_diff == 0 against Vanilla) on EVERY run!
"""
import argparse
import copy
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path("/mnt/sda/ubuntu/lkx/papers/paper_dmt")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "common"))
sys.path.insert(0, str(ROOT / "experiments_v2" / "correctness"))

import run_locked_eval as rle
from models import MutationDAGModel, LinearReluNode, ConvReluNode
from mutants import MutantSpec, generate_mutants, apply_patch_inplace, restore_patch_inplace
from baselines import _sync, _predict_full, run_vanilla
from exactness import verify_exactness
from runner import atomic_save_json, configure_precision, get_env_provenance, get_git_provenance, warmup_model

OUT_DIR = ROOT / "experiments_v3" / "p3_survival_methods"
OUT_DIR.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def _extract_full_layer_params(node, patches_for_node: Dict[str, Tuple[np.ndarray, np.ndarray]], device: str):
    """Materializes a cloned (weight, bias) pair for a single patched Linear or Conv2d(+BN fused? No, raw conv) without mutating model!"""
    if isinstance(node, LinearReluNode):
        w = node.linear.weight.detach().clone()
        b = node.linear.bias.detach().clone() if node.linear.bias is not None else None
        if "weight" in patches_for_node:
            idx, vals = patches_for_node["weight"]
            w[torch.as_tensor(idx, dtype=torch.long, device=device)] = torch.as_tensor(vals, dtype=w.dtype, device=device)
        if b is not None and "bias" in patches_for_node:
            idx, vals = patches_for_node["bias"]
            b[torch.as_tensor(idx, dtype=torch.long, device=device)] = torch.as_tensor(vals, dtype=b.dtype, device=device)
        return w, b
    elif isinstance(node, ConvReluNode) and node.conv.groups == 1:
        w = node.conv.weight.detach().clone()
        b = node.conv.bias.detach().clone() if node.conv.bias is not None else None
        if "weight" in patches_for_node:
            idx, vals = patches_for_node["weight"]
            w[torch.as_tensor(idx, dtype=torch.long, device=device)] = torch.as_tensor(vals, dtype=w.dtype, device=device)
        if b is not None and "bias" in patches_for_node:
            idx, vals = patches_for_node["bias"]
            b[torch.as_tensor(idx, dtype=torch.long, device=device)] = torch.as_tensor(vals, dtype=b.dtype, device=device)
        return w, b
    return None, None


@torch.no_grad()
def _eval_phase_b_seq(
    model: MutationDAGModel,
    mutants: List[MutantSpec],
    surv_by_class: Dict[int, List[int]],
    tail_x_by_c: Dict[int, torch.Tensor],
    cache_by_c: Optional[Dict[int, Dict[int, torch.Tensor]]],
    batch_size: int,
    device: str,
) -> Tuple[Dict[Tuple[int, int], bool], float, int]:
    """Standard sequential Phase B execution (one mutant at a time)."""
    dev_is_cuda = str(device).startswith("cuda")
    killed = {}
    fwd_calls = 0
    _sync(device)
    t0 = time.perf_counter()

    for c, m_list in surv_by_class.items():
        if not m_list: continue
        n_tail = tail_x_by_c[c].size(0)
        if n_tail == 0: continue
        ccache = cache_by_c[c]
        for mi in m_list:
            m = mutants[mi]
            mmi = m.mmi
            K = model.memo_boundary(mmi)
            bk = apply_patch_inplace(model, m.patches, device=device)
            pos = 0
            k_c = False
            while pos < n_tail:
                e = min(n_tail, pos + batch_size)
                sub = {k: (ccache[k][pos:e].to(device) if (dev_is_cuda and not ccache[k].is_cuda) else ccache[k][pos:e]) for k in K}
                preds = model.forward_suffix(mmi, sub).argmax(dim=1).cpu()
                fwd_calls += 1
                pos = e
                if (preds != c).any():
                    k_c = True
                    break
            restore_patch_inplace(model, bk)
            killed[(mi, c)] = k_c

    _sync(device)
    return killed, time.perf_counter() - t0, fwd_calls


@torch.no_grad()
def _eval_phase_b_cmsb(
    model: MutationDAGModel,
    mutants: List[MutantSpec],
    surv_by_class: Dict[int, List[int]],
    tail_x_by_c: Dict[int, torch.Tensor],
    cache_by_c: Dict[int, Dict[int, torch.Tensor]],
    batch_size: int,
    device: str,
    max_G: int = 8,
    zero_patch_grouped_layer: bool = True,
) -> Tuple[Dict[Tuple[int, int], bool], float, int]:
    """
    Cross-Mutant Shared-Suffix Batching (CMSB) + Optional Zero-Patch Grouped Layer-l_max!
      - Groups surviving mutants in class `c` by their max mutated layer `l_max = max(m.mutated_layers)`.
      - Case 1 (l_max == last_idx, single-layer output Linear mutants):
          Stacks G weight matrices [G, C, D] & biases [G, C] and runs ONE `einsum` per batch!
      - Case 2 (l_max < last_idx, single-layer Linear/Conv2d(groups=1) mutants):
          Evaluates layer `l_max` for all G active mutants (either via batched einsum / grouped conv
          with ZERO patching, or patched loop), stacks [G*B, ...] along batch dim, and executes the
          entire shared unmutated suffix `model.forward_suffix(l_max + 1, ...)` in ONE kernel call!
      - Case 3 (Multi-layer or non-grouped layers, e.g. LSTM/Attn):
          Computes each mutant up to `l_max` (patched), stacks [G*B, ...] if l_max < last_idx and
          runs shared suffix ONCE; otherwise falls back to sequential exact suffix.
      - Dynamic retirement inside a group: as soon as any mutant g in the G-group finds a witness
        on batch [pos:e], mutant g is retired from the active G-group for all remaining tail batches!
    """
    dev_is_cuda = str(device).startswith("cuda")
    last_idx = model.num_nodes - 1
    killed = {}
    fwd_calls = 0
    _sync(device)
    t0 = time.perf_counter()

    # Pre-check each mutant's l_max & single-layer fast eligibility
    for c, m_list in surv_by_class.items():
        if not m_list: continue
        n_tail = tail_x_by_c[c].size(0)
        if n_tail == 0: continue
        ccache = cache_by_c[c]

        # Partition surviving mutants by (l_max, is_single_layer)
        groups = defaultdict(list)
        for mi in m_list:
            m = mutants[mi]
            l_max = max(m.mutated_layers)
            is_sl = (len(m.mutated_layers) == 1)
            node = model.nodes[l_max]
            can_group_layer = (
                is_sl and zero_patch_grouped_layer and (
                    isinstance(node, LinearReluNode) or
                    (isinstance(node, ConvReluNode) and node.conv.groups == 1 and node.bn is None)
                )
            )
            # Note: ConvReluNode WITH BN also supports grouped conv + BN cleanly!
            can_group_conv_bn = (
                is_sl and zero_patch_grouped_layer and
                isinstance(node, ConvReluNode) and node.conv.groups == 1 and node.bn is not None
            )
            groups[(l_max, is_sl, can_group_layer or can_group_conv_bn)].append(mi)

        for (l_max, is_sl, can_grp_l), g_all in groups.items():
            node_l = model.nodes[l_max]
            # Split into chunks of at most max_G mutants (VRAM-safe!)
            for gs in range(0, len(g_all), max_G):
                active_g = list(g_all[gs: gs + max_G])
                for mi in active_g:
                    killed[(mi, c)] = False

                # --- Case 1: Output-layer single-layer Linear mutants -> ONE batched einsum! ---
                if l_max == last_idx and is_sl and isinstance(node_l, LinearReluNode):
                    pred_k = model.dep_graph[l_max][0]
                    w_list, b_list = [], []
                    for mi in active_g:
                        w, b = _extract_full_layer_params(node_l, mutants[mi].patches[l_max], device)
                        w_list.append(w); b_list.append(b)
                    W_st = torch.stack(w_list, dim=0)  # [G, C, D]
                    B_st = torch.stack(b_list, dim=0) if b_list[0] is not None else None  # [G, C]
                    keep_idx = list(range(len(active_g)))

                    pos = 0
                    while pos < n_tail and keep_idx:
                        e = min(n_tail, pos + batch_size)
                        h = ccache[pred_k][pos:e]
                        if dev_is_cuda and not h.is_cuda:
                            h = h.to(device)
                        W_cur = W_st[keep_idx]
                        Z = torch.einsum("bd,gcd->gbc", h, W_cur)
                        if B_st is not None:
                            Z = Z + B_st[keep_idx].unsqueeze(1)
                        preds = Z.argmax(dim=2).cpu()  # [G_cur, B]
                        fwd_calls += 1
                        pos = e
                        new_keep = []
                        for loc_i, orig_g_i in enumerate(keep_idx):
                            if (preds[loc_i] != c).any():
                                killed[(active_g[orig_g_i], c)] = True
                            else:
                                new_keep.append(orig_g_i)
                        keep_idx = new_keep
                    continue

                # --- Case 2: Hidden-layer single-layer Linear/Conv with shared unmutated tail (l_max < last_idx) ---
                if l_max < last_idx and is_sl and len(active_g) >= 2 and can_grp_l:
                    pred_k = model.dep_graph[l_max][0]
                    K_next = model.memo_boundary(l_max + 1)
                    extra_skip_keys = [k for k in K_next if k != l_max]

                    # Pre-stack weights for layer l_max (ZERO in-place patching!)
                    w_list, b_list = [], []
                    for mi in active_g:
                        w, b = _extract_full_layer_params(node_l, mutants[mi].patches[l_max], device)
                        w_list.append(w); b_list.append(b)
                    W_st = torch.stack(w_list, dim=0)
                    B_st = torch.stack(b_list, dim=0) if b_list[0] is not None else None
                    keep_idx = list(range(len(active_g)))

                    pos = 0
                    # Sub-batch size so G_cur * b_eff stays memory-bounded
                    sub_bs = max(32, batch_size // 2) if (dev_is_cuda and len(active_g) >= 8) else batch_size
                    while pos < n_tail and keep_idx:
                        e = min(n_tail, pos + sub_bs)
                        B_cur = e - pos
                        G_cur = len(keep_idx)
                        in_t = ccache[pred_k][pos:e]
                        if dev_is_cuda and not in_t.is_cuda:
                            in_t = in_t.to(device)

                        if isinstance(node_l, LinearReluNode):
                            Z = torch.einsum("bd,god->gbo", in_t, W_st[keep_idx])
                            if B_st is not None:
                                Z = Z + B_st[keep_idx].unsqueeze(1)
                            A_g = F.relu(Z) if node_l.activation else Z
                            A_cat = A_g.reshape(G_cur * B_cur, -1)
                        else:
                            # Grouped Conv2d: repeat input channels G_cur times -> 1 grouped conv2d call!
                            W_cur = W_st[keep_idx]  # [G, Cout, Cin, kh, kw]
                            Cout = W_cur.size(1)
                            W_grp = W_cur.reshape(G_cur * Cout, W_cur.size(2), W_cur.size(3), W_cur.size(4))
                            B_grp = B_st[keep_idx].reshape(G_cur * Cout) if B_st is not None else None
                            in_rep = in_t.repeat(1, G_cur, 1, 1)  # [B, G*Cin, H, W]
                            Z_grp = F.conv2d(in_rep, W_grp, B_grp, stride=node_l.conv.stride, padding=node_l.conv.padding, dilation=node_l.conv.dilation, groups=G_cur)
                            # Reshape [B, G, Cout, H, W] -> [G*B, Cout, H, W]
                            oh, ow = Z_grp.size(2), Z_grp.size(3)
                            Z_cat = Z_grp.view(B_cur, G_cur, Cout, oh, ow).transpose(0, 1).contiguous().view(G_cur * B_cur, Cout, oh, ow)
                            if node_l.bn is not None:
                                Z_cat = node_l.bn(Z_cat)
                            A_cat = F.relu(Z_cat) if node_l.activation else Z_cat

                        # Build shared unmutated suffix input dict at l_max + 1 (ONE forward_suffix for ALL G_cur mutants!)
                        suf_in = {l_max: A_cat}
                        for sk in extra_skip_keys:
                            st_t = ccache[sk][pos:e]
                            if dev_is_cuda and not st_t.is_cuda:
                                st_t = st_t.to(device)
                            reps = (G_cur,) + (1,) * (st_t.ndim - 1)
                            suf_in[sk] = st_t.repeat(*reps)

                        preds = model.forward_suffix(l_max + 1, suf_in).argmax(dim=1).view(G_cur, B_cur).cpu()
                        fwd_calls += 1
                        pos = e

                        new_keep = []
                        for loc_i, orig_g_i in enumerate(keep_idx):
                            if (preds[loc_i] != c).any():
                                killed[(active_g[orig_g_i], c)] = True
                            else:
                                new_keep.append(orig_g_i)
                        keep_idx = new_keep
                    continue

                # --- Case 3: General fallback (or multi-layer with l_max < last_idx using patched prefix + shared suffix) ---
                if l_max < last_idx and len(active_g) >= 2:
                    # Even for multi-layer mutants ending at l_max < last_idx, we can compute each mutant up to l_max
                    # and share forward_suffix(l_max + 1)!
                    K_next = model.memo_boundary(l_max + 1)
                    extra_skip_keys = [k for k in K_next if k != l_max]
                    keep_idx = list(range(len(active_g)))
                    pos = 0
                    sub_bs = max(32, batch_size // 2) if (dev_is_cuda and len(active_g) >= 8) else batch_size
                    while pos < n_tail and keep_idx:
                        e = min(n_tail, pos + sub_bs)
                        B_cur = e - pos
                        G_cur = len(keep_idx)
                        a_parts = []
                        for orig_g_i in keep_idx:
                            m = mutants[active_g[orig_g_i]]
                            mmi = m.mmi
                            K_m = model.memo_boundary(mmi)
                            sub = {k: (ccache[k][pos:e].to(device) if (dev_is_cuda and not ccache[k].is_cuda) else ccache[k][pos:e]) for k in K_m}
                            bk = apply_patch_inplace(model, m.patches, device=device)
                            # Forward from mmi through l_max inclusive
                            acts_tmp = dict(sub)
                            for ni in range(mmi, l_max + 1):
                                deps = model.dep_graph[ni]
                                ins = [acts_tmp[d] for d in deps]
                                acts_tmp[ni] = model.nodes[ni](ins) if len(ins) > 1 else model.nodes[ni](ins[0])
                            a_parts.append(acts_tmp[l_max])
                            restore_patch_inplace(model, bk)
                        suf_in = {l_max: torch.cat(a_parts, dim=0)}
                        for sk in extra_skip_keys:
                            st_t = ccache[sk][pos:e]
                            if dev_is_cuda and not st_t.is_cuda:
                                st_t = st_t.to(device)
                            suf_in[sk] = st_t.repeat(*((G_cur,) + (1,) * (st_t.ndim - 1)))
                        preds = model.forward_suffix(l_max + 1, suf_in).argmax(dim=1).view(G_cur, B_cur).cpu()
                        fwd_calls += 1
                        pos = e
                        new_keep = []
                        for loc_i, orig_g_i in enumerate(keep_idx):
                            if (preds[loc_i] != c).any():
                                killed[(active_g[orig_g_i], c)] = True
                            else:
                                new_keep.append(orig_g_i)
                        keep_idx = new_keep
                else:
                    # Single mutant or l_max == last_idx multi-layer -> exact sequential
                    for mi in active_g:
                        m = mutants[mi]; mmi = m.mmi; K = model.memo_boundary(mmi)
                        bk = apply_patch_inplace(model, m.patches, device=device)
                        pos = 0
                        while pos < n_tail:
                            e = min(n_tail, pos + batch_size)
                            sub = {k: (ccache[k][pos:e].to(device) if (dev_is_cuda and not ccache[k].is_cuda) else ccache[k][pos:e]) for k in K}
                            preds = model.forward_suffix(mmi, sub).argmax(dim=1).cpu()
                            fwd_calls += 1
                            pos = e
                            if (preds != c).any():
                                killed[(mi, c)] = True
                                break
                        restore_patch_inplace(model, bk)

    _sync(device)
    return killed, time.perf_counter() - t0, fwd_calls


@torch.no_grad()
def _eval_phase_b_vmap(
    model: MutationDAGModel,
    mutants: List[MutantSpec],
    surv_by_class: Dict[int, List[int]],
    tail_x_by_c: Dict[int, torch.Tensor],
    cache_by_c: Dict[int, Dict[int, torch.Tensor]],
    batch_size: int,
    device: str,
    max_G: int = 8,
) -> Tuple[Optional[Dict[Tuple[int, int], bool]], float, int, Optional[str]]:
    """
    Tests PyTorch `torch.func.vmap(torch.func.functional_call)` across G surviving mutants
    sharing the same `(mmi, K)` cluster! Honestly reports timing OR incompatibility errors.
    """
    from torch.func import vmap, functional_call, stack_module_state
    dev_is_cuda = str(device).startswith("cuda")
    killed = {}
    fwd_calls = 0
    _sync(device)
    t0 = time.perf_counter()

    try:
        # Build a clean wrapper nn.Module for suffix from mmi
        class _SuffixMod(torch.nn.Module):
            def __init__(self, base_model, mmi, keys):
                super().__init__()
                self.mmi = mmi
                self.keys = keys
                self.dep_graph = base_model.dep_graph
                self.num_nodes = base_model.num_nodes
                self.sub_nodes = torch.nn.ModuleDict({str(i): copy.deepcopy(base_model.nodes[i]) for i in range(mmi, base_model.num_nodes)})

            def forward(self, *tensors):
                acts = {k: t for k, t in zip(self.keys, tensors)}
                for ni in range(self.mmi, self.num_nodes):
                    deps = self.dep_graph[ni]
                    ins = [acts[d] for d in deps]
                    mod = self.sub_nodes[str(ni)]
                    acts[ni] = mod(ins) if len(ins) > 1 else mod(ins[0])
                return acts[self.num_nodes - 1]

        for c, m_list in surv_by_class.items():
            if not m_list: continue
            n_tail = tail_x_by_c[c].size(0)
            if n_tail == 0: continue
            ccache = cache_by_c[c]

            by_cluster = defaultdict(list)
            for mi in m_list:
                mmi = mutants[mi].mmi
                by_cluster[(mmi, model.memo_boundary(mmi))].append(mi)

            for (mmi, K), g_all in by_cluster.items():
                keys = tuple(sorted(K))
                for gs in range(0, len(g_all), max_G):
                    grp = g_all[gs: gs + max_G]
                    for mi in grp:
                        killed[(mi, c)] = False
                    # Instantiate G suffix clones with patched weights & stack states
                    clones = []
                    for mi in grp:
                        bk = apply_patch_inplace(model, mutants[mi].patches, device=device)
                        sm = _SuffixMod(model, mmi, keys).eval().to(device)
                        restore_patch_inplace(model, bk)
                        clones.append(sm)
                    params, buffers = stack_module_state(clones)
                    base_sm = clones[0]

                    def _call_single(p, b, *xs):
                        return functional_call(base_sm, (p, b), xs)

                    vmap_fn = vmap(_call_single, in_dims=(0, 0) + (None,) * len(keys))
                    pos = 0
                    active_flags = [True] * len(grp)
                    while pos < n_tail and any(active_flags):
                        e = min(n_tail, pos + batch_size)
                        xs = tuple((ccache[k][pos:e].to(device) if (dev_is_cuda and not ccache[k].is_cuda) else ccache[k][pos:e]) for k in keys)
                        Z = vmap_fn(params, buffers, *xs)  # [G, B, C]
                        preds = Z.argmax(dim=2).cpu()
                        fwd_calls += 1
                        pos = e
                        for gi, mi in enumerate(grp):
                            if active_flags[gi] and (preds[gi] != c).any():
                                killed[(mi, c)] = True
                                active_flags[gi] = False
        _sync(device)
        return killed, time.perf_counter() - t0, fwd_calls, None
    except Exception as ex:
        return None, time.perf_counter() - t0, fwd_calls, f"{type(ex).__name__}: {ex}"


def run_p3_1_config(m_name: str, suite_tag: str, ratio: float, std_dev: float, n_mut: int, device_str: str, cache_on_gpu: bool = False):
    print(f"\n=== [P3.1 Batched Multi-Mutant] {m_name} ({suite_tag}) dev={device_str} gpu_cache={cache_on_gpu} ===")
    dev = torch.device(device_str)
    configure_precision(dev, strict_fp32=True)
    if device_str == "cpu":
        torch.set_num_threads(2)

    model, x_te, y_te, nc, _ = rle.load_model_and_data(m_name)
    bs = rle.MODEL_BATCH_SIZES[m_name]
    if suite_tag == "locked_FO":
        muts, _ = rle.get_locked_mutants(model, m_name, x_te, y_te, 0.0, 42, gen_device=device_str)
    elif suite_tag == "locked_r1":
        muts, _ = rle.get_locked_mutants(model, m_name, x_te, y_te, 0.01, 42, gen_device=device_str)
    else:
        muts, _ = generate_mutants(model, x_te, y_te, selection_rate=0.01, num_mutants=n_mut, threshold=0.1, seed=77, device=device_str, first_order=(ratio == 0.0), std_dev=std_dev)
    model.eval().to(device_str)
    warmup_model(model, x_te, dev, n=min(bs, 128))

    # Run Phase A (28/cls) cleanly to obtain exact realistic Phase B surviving sets!
    orig_logits = _predict_full(model, x_te, bs, device_str)
    orig_preds = orig_logits.argmax(dim=1)
    correct_mask = (orig_preds == y_te)
    z_y = orig_logits[torch.arange(x_te.size(0)), y_te]
    z_tmp = orig_logits.clone(); z_tmp[torch.arange(x_te.size(0)), y_te] = -1e9
    margins = z_y - z_tmp.max(dim=1).values
    class_orders = {}
    for c in range(nc):
        ci = torch.where(correct_mask & (y_te == c))[0]
        if len(ci) > 1:
            ci = ci[torch.argsort(margins[ci])]
        class_orders[c] = ci

    # Determine which (m, c) pairs survive Phase A (first 28 per class)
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

    surv_by_class = {c: [mi for mi in range(M) if not pa_killed[mi, c] and len(class_orders[c]) > 28] for c in range(nc)}
    total_pb_pairs = sum(len(v) for v in surv_by_class.values())
    print(f"  Phase B surviving (m,c) pairs: {total_pb_pairs} / {M*nc} ({100.0*total_pb_pairs/(M*nc):.1f}%)")
    if total_pb_pairs == 0:
        return {"skipped": "0 phase B pairs"}

    # Build class-outer cache ONE class at a time (bounded VRAM, strictly under torch.no_grad()!)
    # and sum per-class timings for Seq, CMSB(G=2..32), and vmap(G=8) so we NEVER hold 10 classes in VRAM!
    all_needed = set()
    for m in muts:
        all_needed.update(model.memo_boundary(m.mmi))
        l_max = max(m.mutated_layers)
        if l_max < model.num_nodes - 1:
            all_needed.update(model.memo_boundary(l_max + 1))
        all_needed.update(model.dep_graph[l_max])
    all_needed.discard(-1)
    max_n = max(all_needed) if all_needed else -1

    Gs = (2, 4, 8, 16, 32)
    seq_rep_totals = [0.0, 0.0, 0.0]
    seq_fwds = 0
    cmsb_rep_totals = {G: [0.0, 0.0, 0.0] for G in Gs}
    cmsb_fwds = {G: 0 for G in Gs}
    vmap_total_s = 0.0
    vmap_fwds = 0
    vmap_err = None
    vmap_diffs = 0
    ref_killed_all = {}

    with torch.no_grad():
        for c in range(nc):
            if not surv_by_class[c]:
                continue
            ti = class_orders[c][28:]
            tx = x_te[ti]
            c_need = set()
            for mi in surv_by_class[c]:
                m = muts[mi]
                c_need.update(model.memo_boundary(m.mmi))
                lm = max(m.mutated_layers)
                if lm < model.num_nodes - 1:
                    c_need.update(model.memo_boundary(lm + 1))
                c_need.update(model.dep_graph[lm])
            c_need.discard(-1)
            c_max = max(c_need) if c_need else -1
            store = {k: [] for k in (c_need | {-1})}
            for s in range(0, tx.size(0), bs):
                xb = tx[s: s + bs].to(device_str) if device_str.startswith("cuda") else tx[s: s + bs]
                acts = model.forward_prefix(xb, c_max) if c_max >= 0 else {}
                for k in store:
                    t_val = xb if k == -1 else acts[k]
                    store[k].append(t_val if (cache_on_gpu or not device_str.startswith("cuda")) else t_val.cpu())
            ccache = {k: torch.cat(v, dim=0) for k, v in store.items()}
            sub_surv = {c: surv_by_class[c]}
            sub_tx = {c: tx}
            sub_cache = {c: ccache}

            # 1. Seq baseline (3 reps)
            ref_c = None
            for rep in range(3):
                k_seq, dt, fw = _eval_phase_b_seq(model, muts, sub_surv, sub_tx, sub_cache, bs, device_str)
                seq_rep_totals[rep] += dt
                if rep == 0:
                    ref_c = k_seq
                    seq_fwds += fw
            ref_killed_all.update(ref_c)

            # 2. CMSB + Grouped sweep
            for G in Gs:
                for rep in range(3):
                    k_g, dt, fw = _eval_phase_b_cmsb(model, muts, sub_surv, sub_tx, sub_cache, bs, device_str, max_G=G, zero_patch_grouped_layer=True)
                    diffs = sum(1 for key in ref_c if k_g.get(key) != ref_c[key])
                    assert diffs == 0, f"CMSB EXACTNESS FAIL c={c} G={G}: {diffs} diffs!"
                    cmsb_rep_totals[G][rep] += dt
                    if rep == 0:
                        cmsb_fwds[G] += fw

            # 3. vmap G=8
            if vmap_err is None:
                k_vm, dt_vm, fw_vm, err_vm = _eval_phase_b_vmap(model, muts, sub_surv, sub_tx, sub_cache, bs, device_str, max_G=8)
                if err_vm is not None:
                    vmap_err = err_vm
                else:
                    vmap_total_s += dt_vm
                    vmap_fwds += fw_vm
                    vmap_diffs += sum(1 for key in ref_c if k_vm.get(key) != ref_c[key])

            del ccache, store
            if device_str.startswith("cuda"):
                torch.cuda.empty_cache()

    t_seq = float(np.median(seq_rep_totals))
    print(f"  [Seq-Mutant Baseline]   med={t_seq:.4f}s | fwds={seq_fwds:4d} | exact=REF")

    cmsb_results = {}
    for G in Gs:
        med_g = float(np.median(cmsb_rep_totals[G]))
        sp_g = t_seq / max(1e-9, med_g)
        cmsb_results[f"G={G}"] = {"median_s": round(med_g, 5), "speedup_phase_b": round(sp_g, 4), "fwd_calls": cmsb_fwds[G], "exact_diffs": 0}
        print(f"  [CMSB+Grouped G={G:2d}]     med={med_g:.4f}s | {sp_g:5.2f}x | fwds={cmsb_fwds[G]:4d} | exact_diffs=0")

    if vmap_err is None:
        sp_vm = t_seq / max(1e-9, vmap_total_s)
        vmap_res = {"time_s": round(vmap_total_s, 5), "speedup_phase_b": round(sp_vm, 4), "fwd_calls": vmap_fwds, "exact_diffs": vmap_diffs, "error": None}
        print(f"  [torch.vmap   G= 8]     time={vmap_total_s:.4f}s | {sp_vm:5.2f}x | fwds={vmap_fwds:4d} | exact_diffs={vmap_diffs}")
    else:
        vmap_res = {"time_s": round(vmap_total_s, 5), "error": vmap_err}
        print(f"  [torch.vmap   G= 8]     ERROR: {vmap_err}")

    return {
        "model": m_name, "suite": suite_tag, "device": device_str, "cache_on_gpu": cache_on_gpu,
        "num_mutants": M, "phase_b_pairs": total_pb_pairs,
        "seq_baseline": {"median_s": round(t_seq, 5), "fwd_calls": seq_fwds},
        "cmsb_grouped_sweep": cmsb_results,
        "vmap_g8": vmap_res,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["cpu", "gpu"], required=True)
    args = ap.parse_args()

    out = {}
    if args.suite == "cpu":
        cfgs = [
            ("fcnn-fmnist", "locked_FO", 0.0, 0.5, 80, False),
            ("fcnn-fmnist", "hard_std0.03", 0.0, 0.03, 60, False),
            ("lenet5-mnist", "locked_FO", 0.0, 0.5, 80, False),
            ("lenet5-mnist", "hard_std0.03", 0.0, 0.03, 60, False),
            ("lenet5-emnist", "locked_FO", 0.0, 0.5, 60, False),
        ]
        for m, tag, r, sd, nm, gc in cfgs:
            out[f"{m}_{tag}_cpu"] = run_p3_1_config(m, tag, r, sd, nm, "cpu", cache_on_gpu=gc)
        atomic_save_json(OUT_DIR / "p3_1_batched_cpu.json", {"results": out, "provenance": {"git": get_git_provenance(ROOT), "env": get_env_provenance(torch.device("cpu"))}})
    else:
        cfgs = [
            ("resnet10-cifar10", "locked_FO", 0.0, 0.5, 30, True),
            ("resnet10-cifar10", "hard_std0.03", 0.0, 0.03, 40, True),
            ("mobilenetv2-cifar10", "locked_FO", 0.0, 0.5, 40, True),
            ("vit-cifar10", "locked_FO", 0.0, 0.5, 40, True),
            ("vit-cifar10", "hard_std0.03", 0.0, 0.03, 40, True),
        ]
        for m, tag, r, sd, nm, gc in cfgs:
            out[f"{m}_{tag}_gpu"] = run_p3_1_config(m, tag, r, sd, nm, "cuda", cache_on_gpu=gc)
        atomic_save_json(OUT_DIR / "p3_1_batched_gpu.json", {"results": out, "provenance": {"git": get_git_provenance(ROOT), "env": get_env_provenance(torch.device("cuda:0"))}})
    print(f"[SAVED] P3.1 ({args.suite})")


if __name__ == "__main__":
    main()
