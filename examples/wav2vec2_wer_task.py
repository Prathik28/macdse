# SPDX-License-Identifier: Apache-2.0
"""macdse task: word error rate of wav2vec 2.0 base (CTC, no language model) when all of
its weight matmuls (feature-extractor convolutions, feature projection, positional
convolution, the 12 transformer blocks and the CTC head) run on a PE.

    macdse eval-task RUN_DIR --task examples/wav2vec2_wer_task.py:Wav2Vec2WER \\
        --task-arg model_dir=<dir with model.safetensors, vocab.json> --task-arg clips_dir=<dir of .wav + .txt>

    python examples/wav2vec2_wer_task.py export MODEL_DIR CLIPS_DIR OUT.npz      # int8 operands for a layer-level sweep

clips_dir holds 16 kHz mono wavs, each with a same-named .txt reference transcript.
Activations are scaled per row (per time frame), weights per output channel. Needs numpy only.
"""
import glob, os, sys, wave
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from macdse.tasks import Task
from wav2vec2_np import Wav2Vec2, int8_lin
from whisper_np import wer_counts


def read_wav(path):
    with wave.open(path) as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1, "need 16 kHz mono wav"
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768


class Wav2Vec2WER(Task):
    name = "wav2vec 2.0 base on a PE: WER"
    score_label = "WER (%)"
    budgets = (0.5, 1.0, 2.0, 5.0)

    def __init__(self, model_dir, clips_dir, act="token"):
        self.m = Wav2Vec2(model_dir)
        wavs = sorted(glob.glob(os.path.join(clips_dir, "*.wav")))
        assert wavs, f"no .wav files in {clips_dir}"
        self.refs = [open(w[:-4] + ".txt").read() for w in wavs]
        self.audio = [read_wav(w) for w in wavs]
        self.act = act
        self._float = None

    def _wer(self, hyps, refs):
        e = n = 0
        for h, r in zip(hyps, refs):
            a, b = wer_counts(r, h)
            e += a; n += b
        return 100.0 * e / n, n

    def _transcribe(self, lin):
        return [self.m.decode(self.m.forward(a, lin)) for a in self.audio]

    def run(self, matmul):
        if self._float is None:
            self._float = self._transcribe(None)
        hyps = self._transcribe(int8_lin(self.m, matmul, self.act))
        score, words = self._wer(hyps, self.refs)
        return dict(score=score, wer_vs_float=self._wer(hyps, self._float)[0],
                    float_wer=self._wer(self._float, self.refs)[0], words=words, act=self.act)


def export(model_dir, clips_dir, out, rows=128, cols=128, seed=0,
           names=("fe1", "fe3", "fe5", "fp", "pos0", "pos8", "l0.q", "l0.fc1", "l0.fc2", "l5.o", "l5.fc1", "l5.fc2", "l11.q", "l11.fc2", "head")):
    m = Wav2Vec2(model_dir)
    wav = read_wav(sorted(glob.glob(os.path.join(clips_dir, "*.wav")))[0])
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

    m.forward(wav, capture=grab)
    np.savez(out, **arrs)
    for k in sorted(arrs):
        if k.startswith("A_"):
            print(k[2:], "A", arrs[k].shape, "B", arrs["B_" + k[2:]].shape)


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "export":
        export(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        print(__doc__)
