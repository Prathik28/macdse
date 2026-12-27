# SPDX-License-Identifier: Apache-2.0
"""macdse task: masked-residue perplexity of ESM-2 150M (a protein language model) when
its 182 weight matmuls run on a PE.

    macdse eval-task RUN_DIR --task examples/esm2_mlm_task.py:Esm2MaskedPerplexity \\
        --task-arg model_dir=<dir with model.safetensors, vocab.txt> --task-arg fasta=<protein FASTA file>

    python examples/esm2_mlm_task.py export MODEL_DIR FASTA OUT.npz        # int8 operands for a layer-level sweep

A fixed 15% of the residues of each of the first `n_seqs` sequences (default 80, length at most
`max_len`) is replaced by <mask>; the score is exp(mean negative log-likelihood of the true
residue at the masked positions) over the full 33-token vocabulary (lower is better). Masked-residue
accuracy is reported too. Needs numpy only.
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from macdse.tasks import Task
from esm2_np import ESM2, int8_lin, MASK, PAD


def read_fasta(path, n, max_len):
    seqs, cur = [], None
    with open(path) as f:
        for line in f:
            if line.startswith(">"):
                cur = []
                seqs.append(cur)
            else:
                cur.append(line.strip())
    seqs = [("".join(s)) for s in seqs]
    return [s for s in seqs if len(s) <= max_len][:n]


def make_batches(model, seqs, batch, frac, seed):
    """Sorted by length, padded; returns [(ids_masked, ids_true, attn_mask, masked_positions)]."""
    rng = np.random.default_rng(seed)
    enc = [model.encode(s) for s in seqs]
    order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
    out = []
    for b in range(0, len(order), batch):
        idx = order[b:b + batch]
        T = max(len(enc[i]) for i in idx)
        true = np.full((len(idx), T), PAD, np.int64)
        mask = np.zeros((len(idx), T), bool)
        pos = np.zeros((len(idx), T), bool)
        for r, i in enumerate(idx):
            L = len(enc[i])
            true[r, :L] = enc[i]
            mask[r, :L] = True
            k = max(1, int(round(frac * (L - 2))))
            pos[r, 1 + rng.choice(L - 2, k, replace=False)] = True
        ids = np.where(pos, MASK, true)
        out.append((ids, true, mask, pos))
    return out


class Esm2MaskedPerplexity(Task):
    name = "ESM-2 150M on a PE: masked-residue perplexity"
    score_label = "perplexity"
    budgets = (0.05, 0.1, 0.25, 0.5)

    def __init__(self, model_dir, fasta, n_seqs="80", max_len="200", mask_frac="0.15", seed="0", act="token", batch="16"):
        self.m = ESM2(model_dir)
        self.batches = make_batches(self.m, read_fasta(fasta, int(n_seqs), int(max_len)), int(batch), float(mask_frac), int(seed))
        self.act = act
        self._float = None

    def _score(self, lin):
        nll, hit, n = 0.0, 0, 0
        for ids, true, mask, pos in self.batches:
            lg = self.m.forward(ids, mask, lin)[pos].astype(np.float64)
            tgt = true[pos]
            lg -= lg.max(1, keepdims=True)
            nll += float((np.log(np.exp(lg).sum(1)) - lg[np.arange(len(tgt)), tgt]).sum())
            hit += int((lg.argmax(1) == tgt).sum()); n += len(tgt)
        return float(np.exp(nll / n)), 100.0 * hit / n, n

    def run(self, matmul):
        if self._float is None:
            self._float = self._score(None)
        ppl, acc, n = self._score(int8_lin(self.m, matmul, self.act))
        return dict(score=ppl, accuracy=acc, float_ppl=self._float[0], float_accuracy=self._float[1], masked_residues=n, act=self.act)


def export(model_dir, fasta, out, rows=128, cols=128, seed=0,
           names=("l0.q", "l0.fc1", "l0.fc2", "l14.q", "l14.o", "l14.fc1", "l14.fc2", "l29.q", "l29.o", "l29.fc1", "l29.fc2", "head_dense", "head_dec")):
    m = ESM2(model_dir)
    ids, true, mask, pos = make_batches(m, read_fasta(fasta, 16, 200), 16, 0.15, 0)[0]
    rng = np.random.default_rng(seed)
    arrs = {}

    def grab(name, A):
        if name not in names:
            return
        sa = np.maximum(np.abs(A).max(1, keepdims=True), 1e-12) / 127
        w = m.W[name]
        sb = np.abs(w).max(0) / 127
        ri = rng.choice(len(A), min(rows, len(A)), replace=False)
        ci = rng.choice(w.shape[1], min(cols, w.shape[1]), replace=False)
        key = name.replace(".", "_")
        arrs["A_" + key] = np.clip(np.round(A[ri] / sa[ri]), -127, 127).astype(np.int8)
        arrs["B_" + key] = np.clip(np.round(w[:, ci] / sb[ci]), -127, 127).astype(np.int8)

    m.forward(ids, mask, capture=grab)
    np.savez(out, **arrs)
    for k in sorted(arrs):
        if k.startswith("A_"):
            print(k[2:], "A", arrs[k].shape, "B", arrs["B_" + k[2:]].shape)


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "export":
        export(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        print(__doc__)
