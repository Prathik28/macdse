# SPDX-License-Identifier: Apache-2.0
"""macdse task: word error rate of Whisper-small when its encoder's weight
matmuls (QKV, attention output, MLP fc1 and fc2 in all 12 blocks) run on a PE.

    python -m macdse eval-task RUN_DIR --task examples/whisper_wer_task.py:WhisperEncoderWER \\
        --task-arg model_dir=<faster-whisper-small dir> --task-arg clips_dir=<dir of .wav + .txt pairs>

clips_dir holds 16 kHz mono wavs, each with a same-named .txt reference
transcript. Run it with a Python that has numpy, tokenizers and faster_whisper.
The decoder, attention scores and norms stay in float.
"""
import glob, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from whisper_np import Whisper, int8_lin, wer_counts
from macdse.tasks import Task


class WhisperEncoderWER(Task):
    name = "Whisper-small encoder on a PE: WER"
    score_label = "WER (%)"
    budgets = (0.5, 1.0, 2.0, 5.0)

    def __init__(self, model_dir, clips_dir, batch="2"):
        self.wh = Whisper(model_dir)
        wavs = sorted(glob.glob(os.path.join(clips_dir, "*.wav")))
        assert wavs, f"no .wav files in {clips_dir}"
        self.refs = [open(w[:-4] + ".txt").read() for w in wavs]
        self.mels = [self.wh.mel(w) for w in wavs]
        self.batch = int(batch)
        self._float = None

    def _transcribe(self, lin):
        encs = []
        for i in range(0, len(self.mels), self.batch):
            encs += list(self.wh.encode(self.mels[i:i + self.batch], lin=lin))
        return self.wh.decode_batch(encs)

    def _wer(self, hyps, refs):
        e = n = 0
        for h, r in zip(hyps, refs):
            a, b = wer_counts(r, h)
            e += a; n += b
        return 100.0 * e / n, n

    def run(self, matmul):
        if self._float is None:
            self._float = self._transcribe(None)
        hyps = self._transcribe(int8_lin(self.wh.W, matmul))
        score, words = self._wer(hyps, self.refs)
        return dict(score=score, wer_vs_float=self._wer(hyps, self._float)[0],
                    float_wer=self._wer(self._float, self.refs)[0], words=words)
