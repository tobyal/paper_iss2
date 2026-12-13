import os
import urllib.request
import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import TensorDataset
import torchvision
import torchvision.transforms as T

DATA_ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_dmt/data"
MURE_DATASETS = "/mnt/sda/ubuntu/lkx/papers/paper_dmt/baseline/mure/experiments/models/datasets"


def load_dataset(name: str):
    """Returns (x_train, y_train, x_test, y_test, num_classes) as torch tensors."""
    os.makedirs(DATA_ROOT, exist_ok=True)
    name = name.lower()

    if name == "mnist":
        tr = torchvision.datasets.MNIST(DATA_ROOT, train=True, download=True)
        te = torchvision.datasets.MNIST(DATA_ROOT, train=False, download=True)
        x_tr = tr.data.float().unsqueeze(1) / 255.0
        y_tr = tr.targets.long()
        x_te = te.data.float().unsqueeze(1) / 255.0
        y_te = te.targets.long()
        return x_tr, y_tr, x_te, y_te, 10

    elif name == "fmnist":
        tr = torchvision.datasets.FashionMNIST(DATA_ROOT, train=True, download=True)
        te = torchvision.datasets.FashionMNIST(DATA_ROOT, train=False, download=True)
        x_tr = tr.data.float().unsqueeze(1) / 255.0
        y_tr = tr.targets.long()
        x_te = te.data.float().unsqueeze(1) / 255.0
        y_te = te.targets.long()
        return x_tr, y_tr, x_te, y_te, 10

    elif name == "kmnist":
        x_tr = np.load(os.path.join(MURE_DATASETS, "kmnist-train-imgs.npz"))["arr_0"]
        y_tr = np.load(os.path.join(MURE_DATASETS, "kmnist-train-labels.npz"))["arr_0"]
        x_te = np.load(os.path.join(MURE_DATASETS, "kmnist-test-imgs.npz"))["arr_0"]
        y_te = np.load(os.path.join(MURE_DATASETS, "kmnist-test-labels.npz"))["arr_0"]
        x_tr = torch.from_numpy(x_tr).float().unsqueeze(1) / 255.0
        y_tr = torch.from_numpy(y_tr).long()
        x_te = torch.from_numpy(x_te).float().unsqueeze(1) / 255.0
        y_te = torch.from_numpy(y_te).long()
        return x_tr, y_tr, x_te, y_te, 10

    elif name == "emnist":
        mat = sio.loadmat(os.path.join(MURE_DATASETS, "emnist-letters.mat"))["dataset"][0][0]
        x_tr = mat[0][0][0][0].reshape(-1, 28, 28).transpose(0, 2, 1).copy()
        y_tr = mat[0][0][0][1].reshape(-1) - 1
        x_te = mat[1][0][0][0].reshape(-1, 28, 28).transpose(0, 2, 1).copy()
        y_te = mat[1][0][0][1].reshape(-1) - 1
        x_tr = torch.from_numpy(x_tr).float().unsqueeze(1) / 255.0
        y_tr = torch.from_numpy(y_tr).long()
        x_te = torch.from_numpy(x_te).float().unsqueeze(1) / 255.0
        y_te = torch.from_numpy(y_te).long()
        return x_tr, y_tr, x_te, y_te, 26

    elif name == "svhn":
        tr = torchvision.datasets.SVHN(DATA_ROOT, split="train", download=True)
        te = torchvision.datasets.SVHN(DATA_ROOT, split="test", download=True)
        x_tr = torch.from_numpy(tr.data).float() / 255.0
        y_tr = torch.from_numpy(tr.labels).long()
        x_te = torch.from_numpy(te.data).float() / 255.0
        y_te = torch.from_numpy(te.labels).long()
        return x_tr, y_tr, x_te, y_te, 10

    elif name == "cifar10":
        tr = torchvision.datasets.CIFAR10(DATA_ROOT, train=True, download=True)
        te = torchvision.datasets.CIFAR10(DATA_ROOT, train=False, download=True)
        x_tr = torch.from_numpy(tr.data).permute(0, 3, 1, 2).float() / 255.0
        y_tr = torch.tensor(tr.targets, dtype=torch.long)
        x_te = torch.from_numpy(te.data).permute(0, 3, 1, 2).float() / 255.0
        y_te = torch.tensor(te.targets, dtype=torch.long)
        return x_tr, y_tr, x_te, y_te, 10

    elif name == "imdb":
        # Exact Keras IMDB dataset (25k train, 25k test, max_features=20000, maxlen=80)
        imdb_path = os.path.join(DATA_ROOT, "imdb.npz")
        if not os.path.exists(imdb_path):
            url = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/imdb.npz"
            urllib.request.urlretrieve(url, imdb_path)
        with np.load(imdb_path, allow_pickle=True) as f:
            x_tr_raw, y_tr = f["x_train"], f["y_train"]
            x_te_raw, y_te = f["x_test"], f["y_test"]
        max_features = 20000
        maxlen = 80

        def pad_seqs(seqs):
            out = np.zeros((len(seqs), maxlen), dtype=np.int64)
            for i, s in enumerate(seqs):
                s = [w if w < max_features else 2 for w in s]
                s = s[-maxlen:]
                out[i, maxlen - len(s):] = s
            return out

        x_tr = torch.from_numpy(pad_seqs(x_tr_raw)).long()
        y_tr = torch.from_numpy(y_tr).long()
        x_te = torch.from_numpy(pad_seqs(x_te_raw)).long()
        y_te = torch.from_numpy(y_te).long()
        return x_tr, y_tr, x_te, y_te, 2

    else:
        raise ValueError(f"Unknown dataset: {name}")
