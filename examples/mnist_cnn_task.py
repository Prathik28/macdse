# SPDX-License-Identifier: Apache-2.0
"""macdse task: error rate of a small MNIST CNN whose conv and fully connected
layers run on a PE (convolutions as im2col matmuls).

    macdse eval-task RUN_DIR --task examples/mnist_cnn_task.py:MnistCnnErrorRate --task-arg model=mnist_cnn.npz

    python examples/mnist_cnn_task.py export mnist_cnn.npz layers.npz     # int8 operands for a layer-level sweep

mnist_cnn.npz comes from train_mnist_cnn.py. Needs only numpy. Activations are
int8 per tensor (99.99th percentile clip, per batch of 1000 images), weights int8
per output channel. Pooling, ReLU and the argmax stay in float.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from macdse.tasks import Task

LAYERS = [("conv1", "c1"), ("conv2", "c2"), ("conv3", "c3"), ("fc1", "f1"), ("fc2", "f2")]


def im2col(x):
    """x [N,H,W,C] -> [N*H*W, 9*C] patches of a 3x3 convolution with padding 1 (order: ky, kx, c)."""
    N, H, W, C = x.shape
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
    cols = [xp[:, ky:ky + H, kx:kx + W, :] for ky in range(3) for kx in range(3)]
    return np.concatenate(cols, axis=-1).reshape(N * H * W, 9 * C)


def pool(x):
    N, H, W, C = x.shape
    return x.reshape(N, H // 2, 2, W // 2, 2, C).max((2, 4))


class Weights:
    def __init__(self, path):
        d = np.load(path)
        self.xte, self.yte = d["xte"], d["yte"]
        self.b, self.wmat = {}, {}
        for name, k in LAYERS:
            w = d[k + ".weight"]
            if w.ndim == 4:                                     # [Cout,Cin,3,3] -> [9*Cin, Cout] in (ky,kx,c) order
                w = w.transpose(2, 3, 1, 0).reshape(-1, w.shape[0])
            else:
                if name == "fc1":                               # torch flattens [C,H,W]; we flatten [H,W,C]
                    w = w.reshape(w.shape[0], 64, 7, 7).transpose(0, 2, 3, 1).reshape(w.shape[0], -1)
                w = w.T
            self.wmat[name] = w.astype(np.float64)
            self.b[name] = d[k + ".bias"].astype(np.float64)


def quantize_weights(W):
    q = {}
    for name, w in W.wmat.items():
        sb = np.abs(w).max(0) / 127
        q[name] = (np.clip(np.round(w / sb), -127, 127).astype(np.int8), sb)
    return q


def forward(W, q, x, matmul, pct=99.99):
    """x: [N,28,28] uint8. matmul(name, A int8 [R,K], B int8 [K,M]) -> int64 [R,M]."""
    N = len(x)

    def lin(name, A):
        wq, sb = q[name]
        sa = (1 / 127) if name == "conv1" else np.percentile(np.abs(A), pct) / 127
        aq = np.clip(np.round(A / sa), -127, 127).astype(np.int8)
        return matmul(name, aq, wq).astype(np.float64) * (sa * sb) + W.b[name]

    h = x.astype(np.float64).reshape(N, 28, 28, 1) / 255
    h = pool(np.maximum(lin("conv1", im2col(h)).reshape(N, 28, 28, 16), 0))
    h = pool(np.maximum(lin("conv2", im2col(h)).reshape(N, 14, 14, 32), 0))
    h = np.maximum(lin("conv3", im2col(h)).reshape(N, 7, 7, 64), 0)
    h = np.maximum(lin("fc1", h.reshape(N, -1)), 0)
    return lin("fc2", h)


class MnistCnnErrorRate(Task):
    name = "MNIST CNN on a PE: error rate"
    score_label = "error rate (%)"
    budgets = (0.1, 0.25, 0.5, 1.0)

    def __init__(self, model, images="10000", batch="1000"):
        self.W = Weights(model)
        self.q = quantize_weights(self.W)
        self.n, self.batch = int(images), int(batch)

    def run(self, matmul):
        wrong = 0
        for i in range(0, self.n, self.batch):
            x, y = self.W.xte[i:i + self.batch], self.W.yte[i:i + self.batch]
            wrong += int((forward(self.W, self.q, x, matmul).argmax(1) != y).sum())
        return dict(score=100.0 * wrong / self.n, images=self.n)


def export(model, out, images=200, rows=512, seed=0):
    """Save int8 operands of every layer (A_<layer> [rows,K], B_<layer> [K,M]) for a layer-level sweep."""
    W = Weights(model)
    q = quantize_weights(W)
    rng = np.random.default_rng(seed)
    arrs = {}

    def grab(name, A, B):
        idx = rng.choice(len(A), min(rows, len(A)), replace=False)
        arrs["A_" + name], arrs["B_" + name] = A[idx], B
        return A.astype(np.float64) @ B.astype(np.float64)

    forward(W, q, W.xte[:images], lambda n, A, B: np.rint(grab(n, A, B)).astype(np.int64))
    np.savez(out, **arrs)
    for k in sorted(arrs):
        if k.startswith("A_"):
            print(k[2:], "A", arrs[k].shape, "B", arrs["B_" + k[2:]].shape)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "export":
        export(sys.argv[2], sys.argv[3])
    else:
        print(__doc__)
