# SPDX-License-Identifier: Apache-2.0
"""macdse task: error rate of a small CIFAR-10 CNN whose conv and fully connected
layers run on a PE (convolutions as im2col matmuls).

    macdse eval-task RUN_DIR --task examples/cifar_cnn_task.py:CifarCnnErrorRate --task-arg model=cifar_cnn.npz

    python examples/cifar_cnn_task.py export cifar_cnn.npz layers.npz     # int8 operands for a layer-level sweep

cifar_cnn.npz comes from train_cifar_cnn.py. Needs only numpy. Activations are int8 per
tensor (99.99th percentile clip, per batch), weights int8 per output channel; pooling,
ReLU and the argmax stay in float. Test images run in batches to bound memory.
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from macdse.tasks import Task
from mnist_cnn_task import im2col, pool

LAYERS = [("conv1", "c1"), ("conv2", "c2"), ("conv3", "c3"), ("fc1", "f1"), ("fc2", "f2")]


class Weights:
    def __init__(self, path):
        d = np.load(path)
        self.xte, self.yte = d["xte"], d["yte"]
        self.mean, self.std = d["mean"].astype(np.float64), d["std"].astype(np.float64)
        self.b, self.wmat = {}, {}
        for name, k in LAYERS:
            w = d[k + ".weight"]
            if w.ndim == 4:                                     # [Cout,Cin,3,3] -> [9*Cin, Cout] in (ky,kx,c) order
                w = w.transpose(2, 3, 1, 0).reshape(-1, w.shape[0])
            else:
                if name == "fc1":                               # torch flattens [C,H,W]; we flatten [H,W,C]
                    w = w.reshape(w.shape[0], 128, 4, 4).transpose(0, 2, 3, 1).reshape(w.shape[0], -1)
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
    """x: [N,32,32,3] uint8. matmul(name, A int8 [R,K], B int8 [K,M]) -> int64 [R,M] (None: float)."""
    N = len(x)

    def lin(name, A):
        if matmul is None:
            return A @ W.wmat[name] + W.b[name]
        wq, sb = q[name]
        sa = np.percentile(np.abs(A), pct) / 127
        aq = np.clip(np.round(A / sa), -127, 127).astype(np.int8)
        return matmul(name, aq, wq).astype(np.float64) * (sa * sb) + W.b[name]

    h = (x.astype(np.float64) / 255 - W.mean) / W.std
    h = pool(np.maximum(lin("conv1", im2col(h)).reshape(N, 32, 32, 32), 0))
    h = pool(np.maximum(lin("conv2", im2col(h)).reshape(N, 16, 16, 64), 0))
    h = pool(np.maximum(lin("conv3", im2col(h)).reshape(N, 8, 8, 128), 0))
    h = np.maximum(lin("fc1", h.reshape(N, -1)), 0)
    return lin("fc2", h)


class CifarCnnErrorRate(Task):
    name = "CIFAR-10 CNN on a PE: error rate"
    score_label = "error rate (%)"
    budgets = (0.25, 0.5, 1.0, 2.0)

    def __init__(self, model, images="3000", batch="200"):
        self.W = Weights(model)
        self.q = quantize_weights(self.W)
        self.n, self.batch = int(images), int(batch)

    def run(self, matmul):
        wrong = 0
        for i in range(0, self.n, self.batch):
            x, y = self.W.xte[i:min(i + self.batch, self.n)], self.W.yte[i:min(i + self.batch, self.n)]
            wrong += int((forward(self.W, self.q, x, matmul).argmax(1) != y).sum())
        return dict(score=100.0 * wrong / self.n, images=self.n)


def export(model, out, images=100, rows=512, seed=0):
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
