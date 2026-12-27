# SPDX-License-Identifier: Apache-2.0
"""macdse task: perplexity of GPT-2 small when its 48 weight matmuls (QKV, attention
output, MLP up and down projection in all 12 blocks) run on a PE.

    macdse eval-task RUN_DIR --task examples/gpt2_ppl_task.py:Gpt2Perplexity \\
        --task-arg model_dir=<dir with model.safetensors + tokenizer.json> --task-arg text=<plain text file>

    python examples/gpt2_ppl_task.py export MODEL_DIR TEXT OUT.npz       # int8 operands for a layer-level sweep

The text is cut into non-overlapping windows of `ctx` tokens (default 256) and scored
on the first `tokens` tokens (default 3072); perplexity is exp(mean next-token
negative log-likelihood). The output head (tied to the token embeddings) and the
attention score matmuls stay in float. Run with a Python that has numpy and tokenizers.
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from macdse.tasks import Task
from gpt2_np import GPT2, int8_lin


def windows(model, text, tokens, ctx):
    ids = np.array(model.tok.encode(text).ids[:tokens], dtype=np.int64)
    n = len(ids) // ctx
    return ids[:n * ctx].reshape(n, ctx)


class Gpt2Perplexity(Task):
    name = "GPT-2 small on a PE: perplexity"
    score_label = "perplexity"
    budgets = (0.1, 0.25, 0.5, 1.0)

    def __init__(self, model_dir, text, tokens="3072", ctx="256", act="token", batch="6"):
        self.m = GPT2(model_dir)
        with open(text) as f:
            self.ids = windows(self.m, f.read(), int(tokens), int(ctx))
        self.act, self.batch = act, int(batch)
        self._float = None

    def _ppl(self, lin):
        tot, n = 0.0, 0
        for i in range(0, len(self.ids), self.batch):
            t, k = self.m.nll(self.ids[i:i + self.batch], lin)
            tot += t; n += k
        return float(np.exp(tot / n))

    def run(self, matmul):
        if self._float is None:
            self._float = self._ppl(None)
        return dict(score=self._ppl(int8_lin(self.m.W, matmul, self.act)), float_ppl=self._float,
                    tokens=int(self.ids.size), act=self.act)


def export(model_dir, text, out, layers=(0, 5, 11), rows=128, cols=128, seed=0):
    m = GPT2(model_dir)
    with open(text) as f:
        ids = windows(m, f.read(), 1024, 256)[:4]
    rng = np.random.default_rng(seed)
    arrs, info = {}, {}

    def grab(li, op, A, B):
        if li not in layers:
            return
        flat = A.reshape(-1, A.shape[-1])
        sa = np.maximum(np.abs(flat).max(1, keepdims=True), 1e-12) / 127          # per-token, as the task does
        sb = np.abs(B).max(0) / 127
        ri = rng.choice(len(flat), rows, replace=False)
        ci = rng.choice(B.shape[1], cols, replace=False)
        arrs[f"A_L{li}_{op}"] = np.clip(np.round(flat[ri] / sa[ri]), -127, 127).astype(np.int8)
        arrs[f"B_L{li}_{op}"] = np.clip(np.round(B[:, ci] / sb[ci]), -127, 127).astype(np.int8)

    m.hidden(ids, capture=grab)
    np.savez(out, **arrs)
    for k in sorted(arrs):
        if k.startswith("A_"):
            print(k[2:], "A", arrs[k].shape, "B", arrs["B_" + k[2:]].shape)


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "export":
        export(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        print(__doc__)
