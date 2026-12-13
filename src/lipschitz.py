import math
from typing import Dict, List, Tuple
import torch
import torch.nn as nn

from models import (
    MutationDAGModel,
    FlattenNode,
    LinearReluNode,
    ConvReluNode,
    MaxPoolNode,
    GAPNode,
    AddReluNode,
)


@torch.no_grad()
def conv2d_exact_spectral_bound(conv: nn.Conv2d, bn: nn.BatchNorm2d, in_h: int, in_w: int) -> float:
    """
    Provably sound upper bound on ||Conv(+BN)(x)||_2 / ||x||_2 for input spatial shape (in_h, in_w).
    - 1x1 conv or depthwise conv: exact spectral norm (instantaneous).
    - Small convs (C_out * C_in <= 4096): exact Parseval 2D-DFT torus max singular value.
    - Large convs: exact spatial-offset triangle bound sum_{u,v} ||W[:,:,u,v]||_2 (< 2ms, 100% sound!).
    """
    w = conv.weight.detach().float().cpu()  # (C_out, C_in/g, k_h, k_w)
    if bn is not None:
        scale = bn.weight.detach().float().cpu() / torch.sqrt(bn.running_var.detach().float().cpu() + bn.eps)
        w = w * scale.view(-1, 1, 1, 1)

    c_out, c_in_g, kh, kw = w.shape
    if kh == 1 and kw == 1:
        if conv.groups == 1:
            return float(torch.linalg.matrix_norm(w.reshape(c_out, c_in_g), ord=2).item())
        elif conv.groups == c_out and c_in_g == 1:
            return float(w.abs().max().item())

    if conv.groups == c_out and c_in_g == 1:
        nh, nw = in_h + kh - 1, in_w + kw - 1
        w_fft = torch.fft.fft2(w, s=(nh, nw))
        return float(w_fft.abs().max().item())

    if conv.groups == 1 and (c_out * c_in_g <= 4096) and (in_h * in_w <= 1024):
        nh, nw = in_h + kh - 1, in_w + kw - 1
        w_fft = torch.fft.fft2(w, s=(nh, nw))
        mats = w_fft.permute(2, 3, 0, 1).reshape(nh * nw, c_out, c_in_g)
        return float(torch.linalg.svdvals(mats)[:, 0].max().item())

    # Provably sound spatial triangle inequality: ||sum_{u,v} T_{u,v}(W_{u,v})||_2 <= sum_{u,v} ||W_{u,v}||_2
    # (Each shift operator T_{u,v} with zero padding + stride subsampling has operator norm <= 1.)
    total = 0.0
    if conv.groups == 1:
        for u in range(kh):
            for v in range(kw):
                total += float(torch.linalg.matrix_norm(w[:, :, u, v], ord=2).item())
    else:
        g = conv.groups
        c_out_g = c_out // g
        for u in range(kh):
            for v in range(kw):
                max_g = 0.0
                for gi in range(g):
                    sub = w[gi * c_out_g:(gi + 1) * c_out_g, :, u, v]
                    sv = float(torch.linalg.matrix_norm(sub, ord=2).item())
                    if sv > max_g:
                        max_g = sv
                total += max_g
    return total


def _estimate_node_flops(node: nn.Module, in_shape: Tuple[int, ...], out_shape: Tuple[int, ...]) -> int:
    """Analytical per-sample MACs for cost-aware certification gating."""
    if isinstance(node, LinearReluNode):
        return int(node.linear.in_features * node.linear.out_features)
    elif isinstance(node, ConvReluNode):
        c_out, oh, ow = out_shape[-3], out_shape[-2], out_shape[-1]
        c_in_g = node.conv.in_channels // node.conv.groups
        kh, kw = node.conv.kernel_size
        return int(c_out * oh * ow * c_in_g * kh * kw)
    return 0


class SuffixLipschitzOracle:
    """
    Precomputes provably sound layer-wise l2 Lipschitz constants, suffix multipliers
    from every node to the penultimate representation, exact normalized penultimate margins,
    and analytical FLOP counts for cost-aware certification gating.
    """
    def __init__(
        self,
        model: MutationDAGModel,
        sample_input: torch.Tensor,
        lip_threshold: float = 25.0,
        flops_gate_coeff: float = 12.0,
    ):
        self.model = model
        self.num_nodes = model.num_nodes
        self.last_idx = self.num_nodes - 1
        self.lip_threshold = float(lip_threshold)
        self.flops_gate_coeff = float(flops_gate_coeff)
        assert isinstance(model.nodes[self.last_idx], LinearReluNode) and not model.nodes[self.last_idx].activation

        model.eval()
        with torch.no_grad():
            acts = model.forward_all(sample_input[:1])
        self.shapes = {k: tuple(v.shape[1:]) for k, v in acts.items()}
        self.act_dims = {k: int(math.prod(sh)) for k, sh in self.shapes.items()}

        self.node_flops: Dict[int, int] = {}
        self.node_lip: Dict[int, float] = {}
        for i, node in enumerate(model.nodes):
            preds = model.dep_graph[i]
            self.node_flops[i] = _estimate_node_flops(node, self.shapes[preds[0]], self.shapes[i])
            if isinstance(node, FlattenNode):
                self.node_lip[i] = 1.0
            elif isinstance(node, MaxPoolNode):
                k = node.pool.kernel_size
                s = node.pool.stride
                k = k if isinstance(k, int) else k[0]
                s = s if isinstance(s, int) else s[0]
                self.node_lip[i] = float(math.ceil(k / s))
            elif isinstance(node, GAPNode):
                in_shape = self.shapes[preds[0]]
                self.node_lip[i] = 1.0 / math.sqrt(float(in_shape[-2] * in_shape[-1]))
            elif isinstance(node, AddReluNode):
                self.node_lip[i] = 1.0
            elif isinstance(node, LinearReluNode):
                w = node.linear.weight.detach().float().cpu()
                self.node_lip[i] = float(torch.linalg.matrix_norm(w, ord=2).item())
            elif isinstance(node, ConvReluNode):
                in_shape = self.shapes[preds[0]]
                self.node_lip[i] = conv2d_exact_spectral_bound(node.conv, node.bn, in_shape[-2], in_shape[-1])
            else:
                self.node_lip[i] = float("inf")

        # Remaining FLOPs strictly after node i
        self.rem_flops: Dict[int, int] = {}
        running = 0
        for i in range(self.num_nodes - 1, -1, -1):
            self.rem_flops[i] = running
            running += self.node_flops[i]

        # Propagate unit perturbation eps[s]=1.0 through unmutated DAG to penultimate node
        self.penult_idx = model.dep_graph[self.last_idx][0]
        self.suffix_to_penult: Dict[int, float] = {}
        for s in range(self.num_nodes - 1):
            eps = {k: 0.0 for k in range(-1, self.num_nodes)}
            eps[s] = 1.0
            for i in range(s + 1, self.last_idx):
                preds = model.dep_graph[i]
                if isinstance(model.nodes[i], AddReluNode):
                    eps[i] = sum(eps[p] for p in preds)
                else:
                    in_e = eps[preds[0]]
                    if in_e == 0.0:
                        eps[i] = 0.0
                    else:
                        L_i = self.node_lip[i]
                        eps[i] = float("inf") if math.isinf(L_i) else in_e * L_i
            self.suffix_to_penult[s] = eps[self.penult_idx]

        # Exact pairwise margin row norms at final linear layer: ||w_c - w_j||_2
        W_last = model.nodes[self.last_idx].linear.weight.detach().float().cpu()
        diff = W_last.unsqueeze(1) - W_last.unsqueeze(0)
        self.margin_row_norms = torch.linalg.vector_norm(diff, ord=2, dim=-1)

        # Exact DAG vertex cuts: dag_cut_after[i] = all nodes u <= i consumed by any future node v > i.
        # Single-node progressive certification at node i is provably sound ONLY if no parallel/skip branch
        # carrying perturbation from [mmi..i] bypasses node i (i.e. active_frontier_after(i, mmi) == [i]).
        self.dag_cut_after: Dict[int, List[int]] = {}
        self.is_single_node_cut: Dict[int, bool] = {}
        for i in range(self.num_nodes - 1):
            cut = sorted({
                p
                for v in range(i + 1, self.num_nodes)
                for p in model.dep_graph[v]
                if p <= i
            })
            self.dag_cut_after[i] = cut
            self.is_single_node_cut[i] = (cut == [i])

        # Cost-aware, tightness-aware, AND DAG-cut-sound progressive certification gate per node:
        self.should_prog_cert: Dict[int, bool] = {}
        self.should_frontier_cert: Dict[int, bool] = {}
        for i in range(self.num_nodes - 1):
            cost_ok = self.rem_flops[i] > self.flops_gate_coeff * self.act_dims[i]
            tight_ok = (
                math.isfinite(self.suffix_to_penult[i])
                and self.suffix_to_penult[i] <= self.lip_threshold
            )
            self.should_prog_cert[i] = bool(self.is_single_node_cut[i] and tight_ok and cost_ok)
            cut_tight = (
                len(self.dag_cut_after[i]) >= 1
                and all(
                    u >= 0 and math.isfinite(self.suffix_to_penult.get(u, float("inf")))
                    and self.suffix_to_penult[u] <= self.lip_threshold
                    for u in self.dag_cut_after[i]
                )
            )
            self.should_frontier_cert[i] = bool(cut_tight and cost_ok)

    def active_frontier_after(self, node_idx: int, mmi: int) -> List[int]:
        """Nodes u in dag_cut_after[node_idx] that may carry nonzero perturbation (u >= mmi)."""
        return [u for u in self.dag_cut_after.get(node_idx, []) if u >= mmi]

    @torch.no_grad()
    def compute_normalized_margins(self, orig_logits: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        z = orig_logits.detach().float().cpu()
        y = y_true.detach().long().cpu()
        N = z.size(0)
        z_y = z[torch.arange(N), y].unsqueeze(1)
        gaps = z_y - z
        norms = self.margin_row_norms[y]
        ratios = gaps / norms.clamp(min=1e-12)
        ratios[torch.arange(N), y] = float("inf")
        return ratios.min(dim=1).values

    def suffix_bound_from_node(self, node_idx: int) -> float:
        return self.suffix_to_penult.get(node_idx, float("inf"))

    def next_layer_sparse_column_norm(self, src_node: int, neuron_indices: List[int]) -> Tuple[int, float]:
        children = [i for i in range(src_node + 1, self.num_nodes) if src_node in self.model.dep_graph[i]]
        if len(children) != 1:
            return -1, float("inf")
        nxt = children[0]
        mod = self.model.nodes[nxt]
        if isinstance(mod, LinearReluNode) and nxt != self.last_idx:
            W = mod.linear.weight.detach().float().cpu()[:, neuron_indices]
            return nxt, float(torch.linalg.matrix_norm(W, ord=2).item())
        return -1, float("inf")
