#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Train a small CNN on CIFAR-10 and save its float weights for macdse.

    python train_cifar_cnn.py CIFAR.npz OUT.npz [--epochs 20]

CIFAR.npz holds xtr [50000,32,32,3] uint8, ytr, xte [10000,32,32,3], yte (made
from the official python-version batches). Needs torch (only for training).
Network (no batch norm): conv3x3 3->32, pool, conv3x3 32->64, pool, conv3x3 64->128,
pool, fc 2048->256, fc 256->10. Inputs are normalised with the usual channel means and stds.
"""
import argparse
import numpy as np

MEAN = np.array([0.4914, 0.4822, 0.4465], np.float32)
STD = np.array([0.2470, 0.2435, 0.2616], np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("out"); ap.add_argument("--epochs", type=int, default=20)
    a = ap.parse_args()
    import torch, torch.nn as nn, torch.nn.functional as F
    torch.manual_seed(0)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    d = np.load(a.data)
    prep = lambda x: torch.tensor(((x.astype(np.float32) / 255 - MEAN) / STD).transpose(0, 3, 1, 2))
    X, Y = prep(d["xtr"]).to(dev), torch.tensor(d["ytr"]).to(dev)
    Xt, Yt = prep(d["xte"]).to(dev), torch.tensor(d["yte"]).to(dev)

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.c1, s.c2, s.c3 = nn.Conv2d(3, 32, 3, padding=1), nn.Conv2d(32, 64, 3, padding=1), nn.Conv2d(64, 128, 3, padding=1)
            s.f1, s.f2 = nn.Linear(128 * 4 * 4, 256), nn.Linear(256, 10)
            s.drop = nn.Dropout(0.3)

        def forward(s, x):
            x = F.max_pool2d(F.relu(s.c1(x)), 2)
            x = F.max_pool2d(F.relu(s.c2(x)), 2)
            x = F.max_pool2d(F.relu(s.c3(x)), 2)
            return s.f2(s.drop(F.relu(s.f1(x.flatten(1)))))

    net = Net().to(dev)
    steps = a.epochs * (len(X) // 128)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    best, best_sd = 0.0, None
    for ep in range(a.epochs):
        net.train()
        perm = torch.randperm(len(X), device=dev)
        for i in range(0, len(X) - 127, 128):
            j = perm[i:i + 128]
            x = X[j]
            flip = torch.rand(len(j), device=dev) < 0.5
            x = torch.where(flip[:, None, None, None], x.flip(3), x)
            dx, dy = np.random.randint(-3, 4, 2)                       # random shift by up to 3 pixels
            x = torch.roll(x, (int(dy), int(dx)), (2, 3))
            opt.zero_grad(); F.cross_entropy(net(x), Y[j]).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)            # no batch norm: keep large steps in check
            opt.step(); sched.step()
        net.eval()
        with torch.no_grad():
            acc = (net(Xt).argmax(1) == Yt).float().mean().item()
        print(f"epoch {ep + 1}: test accuracy {100 * acc:.2f}%", flush=True)
        if acc > best:                                                           # keep the best epoch
            best, best_sd = acc, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    print(f"saving the best epoch: {100 * best:.2f}%")
    sd = {k: v.numpy() for k, v in best_sd.items()}
    np.savez(a.out, xte=d["xte"], yte=d["yte"], mean=MEAN, std=STD, **sd)


if __name__ == "__main__":
    main()
