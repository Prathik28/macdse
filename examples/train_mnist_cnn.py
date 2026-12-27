#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Train a small CNN on MNIST and save its float weights for macdse.

    python train_mnist_cnn.py MNIST_DIR OUT.npz [--epochs 5]

MNIST_DIR holds the four idx files (train-images-idx3-ubyte[.gz], ...).
Needs torch (only for training); the macdse task itself needs only numpy.
Network: conv3x3(1->16) pool, conv3x3(16->32) pool, conv3x3(32->64), fc(3136->128), fc(128->10).
"""
import argparse, gzip, os, struct
import numpy as np


def read_idx(path):
    for p in (path, path + ".gz"):
        if os.path.exists(p):
            op = gzip.open if p.endswith(".gz") else open
            with op(p, "rb") as f:
                b = f.read()
            nd = b[3]
            dims = struct.unpack(">" + "I" * nd, b[4:4 + 4 * nd])
            return np.frombuffer(b, np.uint8, offset=4 + 4 * nd).reshape(dims)
    raise FileNotFoundError(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mnist_dir"); ap.add_argument("out"); ap.add_argument("--epochs", type=int, default=5)
    a = ap.parse_args()
    import torch, torch.nn as nn, torch.nn.functional as F
    torch.manual_seed(0)
    d = a.mnist_dir
    xtr, ytr = read_idx(f"{d}/train-images-idx3-ubyte"), read_idx(f"{d}/train-labels-idx1-ubyte")
    xte, yte = read_idx(f"{d}/t10k-images-idx3-ubyte"), read_idx(f"{d}/t10k-labels-idx1-ubyte")
    X = torch.tensor(xtr, dtype=torch.float32).unsqueeze(1) / 255
    Y = torch.tensor(ytr, dtype=torch.long)
    Xt = torch.tensor(xte, dtype=torch.float32).unsqueeze(1) / 255
    Yt = torch.tensor(yte, dtype=torch.long)

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.c1, s.c2, s.c3 = nn.Conv2d(1, 16, 3, padding=1), nn.Conv2d(16, 32, 3, padding=1), nn.Conv2d(32, 64, 3, padding=1)
            s.f1, s.f2 = nn.Linear(64 * 7 * 7, 128), nn.Linear(128, 10)

        def forward(s, x):
            x = F.max_pool2d(F.relu(s.c1(x)), 2)
            x = F.max_pool2d(F.relu(s.c2(x)), 2)
            x = F.relu(s.c3(x))
            return s.f2(F.relu(s.f1(x.flatten(1))))

    net = Net()
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    for ep in range(a.epochs):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 128):
            j = perm[i:i + 128]
            opt.zero_grad(); F.cross_entropy(net(X[j]), Y[j]).backward(); opt.step()
        with torch.no_grad():
            acc = (net(Xt).argmax(1) == Yt).float().mean().item()
        print(f"epoch {ep + 1}: test accuracy {100 * acc:.2f}%", flush=True)
    sd = {k: v.detach().numpy() for k, v in net.state_dict().items()}
    np.savez(a.out, xte=xte, yte=yte, **sd)


if __name__ == "__main__":
    main()
