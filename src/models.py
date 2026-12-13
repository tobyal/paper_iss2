import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class FlattenNode(nn.Module):
    def forward(self, x):
        return x.reshape(x.size(0), -1)


class LinearReluNode(nn.Module):
    def __init__(self, in_features, out_features, activation=True):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.activation = activation

    def forward(self, x):
        z = self.linear(x)
        return F.relu(z) if self.activation else z


class ConvReluNode(nn.Module):
    def __init__(self, in_c, out_c, kernel_size, stride=1, padding=0, groups=1,
                 use_bn=False, activation=True):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, kernel_size, stride=stride,
                              padding=padding, groups=groups, bias=True)
        self.bn = nn.BatchNorm2d(out_c) if use_bn else None
        self.activation = activation

    def forward(self, x):
        z = self.conv(x)
        if self.bn is not None:
            z = self.bn(z)
        return F.relu(z) if self.activation else z


class MaxPoolNode(nn.Module):
    def __init__(self, kernel_size=2, stride=2):
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size, stride)

    def forward(self, x):
        return self.pool(x)


class GAPNode(nn.Module):
    def forward(self, x):
        return x.mean(dim=(-2, -1))


class AddReluNode(nn.Module):
    def __init__(self, activation=True):
        super().__init__()
        self.activation = activation

    def forward(self, inputs):
        z = inputs[0] + inputs[1]
        return F.relu(z) if self.activation else z


class EmbeddingNode(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim)

    def forward(self, x):
        return self.emb(x)


class LSTMNode(nn.Module):
    def __init__(self, input_size, hidden_size, return_sequences=True):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.return_sequences = return_sequences

    def forward(self, x):
        out, _ = self.lstm(x)
        return out if self.return_sequences else out[:, -1, :]


class PatchEmbedNode(nn.Module):
    def __init__(self, in_c=3, embed_dim=128, patch_size=4, img_size=32):
        super().__init__()
        self.conv = nn.Conv2d(in_c, embed_dim, kernel_size=patch_size, stride=patch_size)
        num_patches = (img_size // patch_size) ** 2
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, embed_dim) * 0.02)

    def forward(self, x):
        b = x.size(0)
        p = self.conv(x).flatten(2).transpose(1, 2)  # (B, N, D)
        cls = self.cls_token.expand(b, -1, -1)
        return torch.cat([cls, p], dim=1) + self.pos_embed


class TransformerAttnNode(nn.Module):
    def __init__(self, dim=128, num_heads=4):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)

    def forward(self, x):
        h = self.norm(x)
        out, _ = self.attn(h, h, h, need_weights=False)
        return x + out


class TransformerFFN1Node(nn.Module):
    """First MLP layer in Transformer block (mutable Linear + GELU)."""
    def __init__(self, dim=128, mlp_dim=256):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.linear = nn.Linear(dim, mlp_dim)

    def forward(self, x):
        return F.gelu(self.linear(self.norm(x)))


class TransformerFFN2Node(nn.Module):
    """Second MLP layer + residual add with pre-FFN skip input."""
    def __init__(self, mlp_dim=256, dim=128):
        super().__init__()
        self.linear = nn.Linear(mlp_dim, dim)

    def forward(self, inputs):
        # inputs = [ffn1_out, residual_x]
        return inputs[1] + self.linear(inputs[0])


class CLSNormNode(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        return self.norm(x[:, 0, :])


class MutationDAGModel(nn.Module):
    """
    Explicit topological DAG of layers/nodes.
    dep_graph[i] = tuple of predecessor node indices (-1 denotes raw input x).
    """
    def __init__(self, nodes, dep_graph):
        super().__init__()
        self.nodes = nn.ModuleList(nodes)
        self.dep_graph = dep_graph  # dict[int, tuple[int, ...]]
        self.num_nodes = len(nodes)
        self.mutable_nodes = self._discover_mutable_nodes()
        self.total_mutable_neurons = sum(u for _, _, u in self.mutable_nodes)

    def _discover_mutable_nodes(self):
        res = []
        for i, m in enumerate(self.nodes):
            if isinstance(m, LinearReluNode):
                res.append((i, "linear", m.linear.out_features))
            elif isinstance(m, ConvReluNode):
                res.append((i, "conv2d", m.conv.out_channels))
            elif isinstance(m, LSTMNode):
                res.append((i, "lstm", m.lstm.hidden_size))
            elif isinstance(m, TransformerFFN1Node):
                res.append((i, "linear", m.linear.out_features))
            elif isinstance(m, TransformerFFN2Node):
                res.append((i, "linear", m.linear.out_features))
        return res

    def get_mutable_module(self, node_idx):
        m = self.nodes[node_idx]
        if isinstance(m, (LinearReluNode, TransformerFFN1Node, TransformerFFN2Node)):
            return m.linear, "linear"
        elif isinstance(m, ConvReluNode):
            return m.conv, "conv2d"
        elif isinstance(m, LSTMNode):
            return m.lstm, "lstm"
        raise ValueError(f"Node {node_idx} ({type(m)}) is not mutable")

    def memo_boundary(self, mmi: int):
        """Exact Mure memoization boundary K for earliest mutated layer mmi."""
        deps = set()
        for li in range(mmi, self.num_nodes):
            for p in self.dep_graph[li]:
                if p < mmi:
                    deps.add(p)
        return tuple(sorted(deps))

    def forward(self, x):
        acts = {-1: x}
        for i, node in enumerate(self.nodes):
            preds = self.dep_graph[i]
            if len(preds) == 1:
                acts[i] = node(acts[preds[0]])
            else:
                acts[i] = node([acts[p] for p in preds])
        return acts[self.num_nodes - 1]

    def forward_all(self, x):
        acts = {-1: x}
        for i, node in enumerate(self.nodes):
            preds = self.dep_graph[i]
            if len(preds) == 1:
                acts[i] = node(acts[preds[0]])
            else:
                acts[i] = node([acts[p] for p in preds])
        return acts

    def forward_prefix(self, x, max_idx: int):
        acts = {-1: x}
        for i in range(max_idx + 1):
            preds = self.dep_graph[i]
            if len(preds) == 1:
                acts[i] = self.nodes[i](acts[preds[0]])
            else:
                acts[i] = self.nodes[i]([acts[p] for p in preds])
        return acts

    def forward_suffix(self, start_idx: int, boundary_acts: dict):
        acts = dict(boundary_acts)
        for i in range(start_idx, self.num_nodes):
            preds = self.dep_graph[i]
            if len(preds) == 1:
                acts[i] = self.nodes[i](acts[preds[0]])
            else:
                acts[i] = self.nodes[i]([acts[p] for p in preds])
        return acts[self.num_nodes - 1]


def build_fcnn(num_classes=10):
    nodes = [
        FlattenNode(),                     # 0
        LinearReluNode(784, 50, True),     # 1 (mutable, 50)
        LinearReluNode(50, 50, True),      # 2 (mutable, 50)
        LinearReluNode(50, 50, True),      # 3 (mutable, 50)
        LinearReluNode(50, num_classes, False),  # 4 (mutable, C)
    ]
    dep = {i: (i - 1,) for i in range(len(nodes))}
    return MutationDAGModel(nodes, dep)


def build_lenet5(in_channels=1, img_size=28, num_classes=10):
    flat_dim = 16 * 4 * 4 if img_size == 28 else 16 * 5 * 5
    nodes = [
        ConvReluNode(in_channels, 6, 5, 1, 0, use_bn=False, activation=True),  # 0
        MaxPoolNode(2, 2),                                                     # 1
        ConvReluNode(6, 16, 5, 1, 0, use_bn=False, activation=True),           # 2
        MaxPoolNode(2, 2),                                                     # 3
        FlattenNode(),                                                         # 4
        LinearReluNode(flat_dim, 120, True),                                   # 5
        LinearReluNode(120, 84, True),                                         # 6
        LinearReluNode(84, num_classes, False),                                # 7
    ]
    dep = {i: (i - 1,) for i in range(len(nodes))}
    return MutationDAGModel(nodes, dep)


def build_resnet10(num_classes=10):
    """Exact ResNet-10 from Mure resnet10-cifar10.py with true residual DAG skip edges."""
    nodes = []
    dep = {}

    def add_node(mod, preds):
        idx = len(nodes)
        nodes.append(mod)
        dep[idx] = tuple(preds)
        return idx

    x = add_node(ConvReluNode(3, 64, 3, stride=1, padding=1, use_bn=True, activation=True), [-1])

    def add_res_block(x_idx, in_c, out_c, stride=1):
        y = add_node(ConvReluNode(in_c, out_c, 3, stride=stride, padding=1, use_bn=True, activation=True), [x_idx])
        y = add_node(ConvReluNode(out_c, out_c, 3, stride=1, padding=1, use_bn=True, activation=False), [y])
        if stride != 1 or in_c != out_c:
            sc = add_node(ConvReluNode(in_c, out_c, 1, stride=stride, padding=0, use_bn=True, activation=False), [x_idx])
        else:
            sc = x_idx
        return add_node(AddReluNode(activation=True), [y, sc])

    x = add_res_block(x, 64, 64, stride=1)
    x = add_res_block(x, 64, 64, stride=1)
    x = add_res_block(x, 64, 128, stride=2)
    x = add_res_block(x, 128, 256, stride=2)
    x = add_res_block(x, 256, 512, stride=2)
    x = add_node(GAPNode(), [x])
    x = add_node(LinearReluNode(512, num_classes, False), [x])
    return MutationDAGModel(nodes, dep)


def build_mobilenetv2(num_classes=10):
    """Exact depthwise-separable MobileNetV2 from Mure mobilenetv2-cifar10.py."""
    nodes = []
    dep = {}

    def add_node(mod, preds):
        idx = len(nodes)
        nodes.append(mod)
        dep[idx] = tuple(preds)
        return idx

    x = add_node(ConvReluNode(3, 32, 3, stride=2, padding=1, use_bn=True, activation=True), [-1])
    in_c = 32
    for out_c, s in [(64, 1), (128, 2), (128, 1), (256, 2), (256, 1), (512, 2)]:
        x = add_node(ConvReluNode(in_c, out_c, 1, stride=1, padding=0, use_bn=True, activation=True), [x])
        x = add_node(ConvReluNode(out_c, out_c, 3, stride=s, padding=1, groups=out_c, use_bn=True, activation=True), [x])
        in_c = out_c
    x = add_node(GAPNode(), [x])
    x = add_node(LinearReluNode(512, num_classes, False), [x])
    return MutationDAGModel(nodes, dep)


def build_rnn_lstm(vocab_size=20000, num_classes=2):
    """Exact 2-layer LSTM from Mure rnn-imdb.py / rnn-reuters.py."""
    nodes = [
        EmbeddingNode(vocab_size, 128),          # 0
        LSTMNode(128, 64, return_sequences=True), # 1 (mutable, 64)
        LSTMNode(64, 64, return_sequences=False), # 2 (mutable, 64)
        LinearReluNode(64, num_classes, False),   # 3 (mutable, C)
    ]
    dep = {i: (i - 1,) for i in range(len(nodes))}
    return MutationDAGModel(nodes, dep)


def build_minivit(num_classes=10, dim=128, depth=4, heads=4, mlp_dim=256):
    """Modern 4-block Vision Transformer for CIFAR-10 (addressing Mure Sec. 8 Future Work)."""
    nodes = []
    dep = {}

    def add_node(mod, preds):
        idx = len(nodes)
        nodes.append(mod)
        dep[idx] = tuple(preds)
        return idx

    x = add_node(PatchEmbedNode(3, dim, patch_size=4, img_size=32), [-1])
    for _ in range(depth):
        x = add_node(TransformerAttnNode(dim, heads), [x])
        h = add_node(TransformerFFN1Node(dim, mlp_dim), [x])
        x = add_node(TransformerFFN2Node(mlp_dim, dim), [h, x])
    x = add_node(CLSNormNode(dim), [x])
    x = add_node(LinearReluNode(dim, num_classes, False), [x])
    return MutationDAGModel(nodes, dep)


def build_model(model_name: str, num_classes: int):
    mn = model_name.lower()
    if mn.startswith("fcnn-"):
        return build_fcnn(num_classes)
    elif mn.startswith("lenet5-svhn"):
        return build_lenet5(in_channels=3, img_size=32, num_classes=num_classes)
    elif mn.startswith("lenet5-"):
        return build_lenet5(in_channels=1, img_size=28, num_classes=num_classes)
    elif mn.startswith("resnet10-"):
        return build_resnet10(num_classes)
    elif mn.startswith("mobilenetv2-"):
        return build_mobilenetv2(num_classes)
    elif mn.startswith("rnn-"):
        return build_rnn_lstm(20000, num_classes)
    elif mn.startswith("vit-"):
        return build_minivit(num_classes)
    else:
        raise ValueError(f"Unknown model: {model_name}")
