import copy
import random
from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import numpy as np
import torch


@dataclass
class MutantSpec:
    uid: int
    op: str  # 'gf', 'ws', 'nai', 'neb'
    targets: List[Tuple[int, int]]  # list of (node_idx, neuron_idx)
    # patches[node_idx] = dict of param_name -> (indices_tensor_1d, new_values_tensor)
    patches: Dict[int, Dict[str, Tuple[np.ndarray, np.ndarray]]] = field(default_factory=dict)

    @property
    def mmi(self) -> int:
        return min(ni for ni, _ in self.targets)

    @property
    def max_mutated_layer(self) -> int:
        return max(ni for ni, _ in self.targets)

    @property
    def mutated_layers(self) -> List[int]:
        return sorted(set(ni for ni, _ in self.targets))

    def neurons_by_layer(self) -> Dict[int, List[int]]:
        d: Dict[int, List[int]] = {}
        for ni, u in self.targets:
            d.setdefault(ni, []).append(u)
        return {k: sorted(set(v)) for k, v in d.items()}


def _lstm_gate_indices(neuron_idx: int, hidden_size: int) -> np.ndarray:
    return np.array([neuron_idx + g * hidden_size for g in range(4)], dtype=np.int64)


def _apply_op_to_params(mod, kind: str, neurons: List[int], op: str, rng: np.random.Generator, std_dev: float = 0.5):
    """Returns (orig_patch, new_patch) dicts mapping param_name -> (idx_1d, values_np)."""
    orig_patch = {}
    new_patch = {}
    if kind in ("linear", "conv2d"):
        idx = np.array(sorted(set(neurons)), dtype=np.int64)
        w = mod.weight.detach().cpu().numpy()
        w_orig = w[idx].copy()
        w_new = w_orig.copy()
        has_bias = mod.bias is not None
        if has_bias:
            b = mod.bias.detach().cpu().numpy()
            b_orig = b[idx].copy()
            b_new = b_orig.copy()

        if op == "gf":
            w_new += rng.normal(0.0, std_dev, size=w_new.shape).astype(w_new.dtype)
            if has_bias:
                b_new += rng.normal(0.0, std_dev, size=b_new.shape).astype(b_new.dtype)
        elif op == "ws":
            for k in range(len(idx)):
                flat = w_new[k].reshape(-1)
                rng.shuffle(flat)
                w_new[k] = flat.reshape(w_new[k].shape)
        elif op == "nai":
            w_new = -w_new
            if has_bias:
                b_new = -b_new
        elif op == "neb":
            w_new[...] = 0.0
            if has_bias:
                b_new[...] = 0.0
        else:
            raise ValueError(f"Unknown op: {op}")

        orig_patch["weight"] = (idx, w_orig)
        new_patch["weight"] = (idx, w_new)
        if has_bias:
            orig_patch["bias"] = (idx, b_orig)
            new_patch["bias"] = (idx, b_new)

    elif kind == "lstm":
        h = mod.hidden_size
        gate_idx = np.concatenate([_lstm_gate_indices(u, h) for u in sorted(set(neurons))])
        for pname in ("weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0"):
            p = getattr(mod, pname).detach().cpu().numpy()
            p_orig = p[gate_idx].copy()
            p_new = p_orig.copy()
            if op == "gf":
                p_new += rng.normal(0.0, std_dev, size=p_new.shape).astype(p_new.dtype)
            elif op == "ws":
                if pname.startswith("weight"):
                    for k in range(len(gate_idx)):
                        flat = p_new[k].reshape(-1)
                        rng.shuffle(flat)
                        p_new[k] = flat.reshape(p_new[k].shape)
            elif op == "nai":
                p_new = -p_new
            elif op == "neb":
                p_new[...] = 0.0
            orig_patch[pname] = (gate_idx, p_orig)
            new_patch[pname] = (gate_idx, p_new)
    else:
        raise ValueError(f"Unknown kind: {kind}")

    return orig_patch, new_patch


def apply_patch_inplace(model, patches: Dict[int, Dict[str, Tuple[np.ndarray, np.ndarray]]], device=None):
    """Applies sparse weight patches in-place; returns backup dict for exact restore."""
    backup = {}
    with torch.no_grad():
        for node_idx, pdict in patches.items():
            mod, _ = model.get_mutable_module(node_idx)
            bdict = {}
            for pname, (idx_np, vals_np) in pdict.items():
                param = getattr(mod, pname)
                dev = param.device if device is None else device
                idx_t = torch.from_numpy(idx_np).to(dev)
                bdict[pname] = (idx_np, param.data[idx_t].detach().clone())
                param.data[idx_t] = torch.from_numpy(vals_np).to(dev, dtype=param.dtype)
            backup[node_idx] = bdict
    return backup


def restore_patch_inplace(model, backup):
    """Restores sparse weights from backup returned by apply_patch_inplace."""
    with torch.no_grad():
        for node_idx, bdict in backup.items():
            mod, _ = model.get_mutable_module(node_idx)
            for pname, (idx_np, vals_t) in bdict.items():
                param = getattr(mod, pname)
                idx_t = torch.from_numpy(idx_np).to(param.device)
                param.data[idx_t] = vals_t


def materialize_mutant_model(model, mutant: MutantSpec):
    """Creates a full deep-copied mutated nn.Module (for Vanilla/Mure baseline comparison)."""
    m = copy.deepcopy(model)
    apply_patch_inplace(m, mutant.patches)
    return m


@torch.no_grad()
def eval_accuracy(model, x, y, batch_size=512, device="cpu"):
    model.eval()
    correct = 0
    n = x.size(0)
    for s in range(0, n, batch_size):
        xb = x[s:s + batch_size].to(device)
        yb = y[s:s + batch_size].to(device)
        pred = model(xb).argmax(dim=1)
        correct += (pred == yb).sum().item()
    return correct / n


@torch.no_grad()
def generate_mutants(
    model,
    x_eval,
    y_eval,
    selection_rate: float = 0.01,
    num_mutants: int = 200,
    threshold: float = 0.1,
    seed: int = 42,
    device: str = "cuda",
    first_order: bool = False,
    std_dev: float = 0.5,
    max_attempts: int = 5000,
) -> Tuple[List[MutantSpec], Dict[str, int]]:
    """
    Faithful DeepMutation++ / Mure mutant generator (GF, WS, NAI, NEB).
    Uses fast GPU/CPU quality check acc*(1-thr) <= acc' <= acc*(1+thr).
    """
    model = model.to(device)
    model.eval()
    orig_acc = eval_accuracy(model, x_eval, y_eval, batch_size=1024, device=device)
    acc_lb = orig_acc * (1.0 - threshold)
    acc_ub = orig_acc * (1.0 + threshold)

    pool = []
    for node_idx, _, units in model.mutable_nodes:
        for u in range(units):
            pool.append((node_idx, u))

    if first_order:
        sample_size = 1
    else:
        sample_size = max(1, int(selection_rate * len(pool)))

    py_rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    mutants: List[MutantSpec] = []
    stats = {"gf": 0, "ws": 0, "nai": 0, "neb": 0}
    uid = 0
    attempts = 0
    ops = ["gf", "ws", "nai", "neb"]

    while len(mutants) < num_mutants and attempts < max_attempts:
        attempts += 1
        targets = py_rng.sample(pool, sample_size)
        by_layer: Dict[int, List[int]] = {}
        for ni, u in targets:
            by_layer.setdefault(ni, []).append(u)

        for op in ops:
            if len(mutants) >= num_mutants:
                break
            patches = {}
            for ni, us in by_layer.items():
                mod, kind = model.get_mutable_module(ni)
                _, new_p = _apply_op_to_params(mod, kind, us, op, np_rng, std_dev=std_dev)
                patches[ni] = new_p

            backup = apply_patch_inplace(model, patches, device=device)
            m_acc = eval_accuracy(model, x_eval, y_eval, batch_size=1024, device=device)
            restore_patch_inplace(model, backup)

            if acc_lb <= m_acc <= acc_ub:
                mutants.append(MutantSpec(uid=uid, op=op, targets=targets, patches=patches))
                stats[op] += 1
                uid += 1

    return mutants, stats
