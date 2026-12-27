#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Export real int8 matmul operands from Whisper-small's encoder for macdse.

Reads a faster-whisper (CTranslate2) model.bin, runs the encoder in numpy on a
speech clip (checked against CTranslate2's own encoder output), and for the
matmuls in a few layers (QKV, attention output, MLP fc1, fc2) saves quantized
int8 inputs and weights as  A_<layer>_<op> [N,K]  and  B_<layer>_<op> [K,M].

  python export_whisper_small.py MODEL_DIR AUDIO.wav OUT.npz [--layers 0,5,11] [--rows 128] [--cols 128]

Needs numpy and faster_whisper (for the mel front end and the reference check).
Quantization: activations per tensor, symmetric, clipped at the 99.99th
percentile; weights per output channel, symmetric.
"""
import argparse, json, os, sys, wave
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from whisper_np import Whisper


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir"); ap.add_argument("audio"); ap.add_argument("out")
    ap.add_argument("--layers", default="0,5,11"); ap.add_argument("--rows", type=int, default=128)
    ap.add_argument("--cols", type=int, default=128); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    layers = [int(x) for x in a.layers.split(",")]
    wh = Whisper(a.model_dir)
    mel = wh.mel(a.audio)
    cap = {}
    y = wh.encode([mel], capture=lambda li, op, A, B: cap.setdefault(li, {}).__setitem__(op, (A[0], B)) if li in layers else None)[0]
    import ctranslate2
    ref = ctranslate2.models.Whisper(a.model_dir, device="cpu", compute_type="float32")
    r = np.array(ref.encode(ctranslate2.StorageView.from_array(mel[None])))[0]
    cos = float((y * r).sum() / (np.linalg.norm(y) * np.linalg.norm(r)))
    print(f"encoder output vs CTranslate2: cosine {cos:.6f}, max abs diff {np.abs(y - r).max():.4f}")
    assert cos > 0.999, "numpy encoder does not match the reference; do not trust the tensors"
    rng = np.random.default_rng(a.seed)
    arrs, info = {}, {}
    for li in layers:
        for op, (A, B) in cap[li].items():
            amax = np.percentile(np.abs(A), 99.99)
            sa = amax / 127
            sb = np.abs(B).max(0) / 127
            Aq = np.clip(np.round(A / sa), -127, 127).astype(np.int8)
            Bq = np.clip(np.round(B / sb), -127, 127).astype(np.int8)
            ri = rng.choice(A.shape[0], a.rows, replace=False)
            ci = rng.choice(B.shape[1], a.cols, replace=False)
            Af, Bf = A[ri], B[:, ci]
            yq = (Aq[ri].astype(np.int64) @ Bq[:, ci].astype(np.int64)) * sa * sb[ci]
            yf = Af @ Bf
            key = f"L{li}_{op}"
            arrs[f"A_{key}"], arrs[f"B_{key}"] = Aq[ri], Bq[:, ci]
            info[key] = dict(K=int(A.shape[1]), quant_rel_rmse_vs_float=float(np.sqrt(((yq - yf) ** 2).sum() / (yf ** 2).sum())),
                             act_absmax_over_p9999=float(np.abs(A).max() / amax),
                             act_nonzero_frac=float((Aq != 0).mean()))
    np.savez(a.out, **arrs)
    json.dump(info, open(a.out.replace(".npz", "_info.json"), "w"), indent=1)
    for k, v in info.items():
        print(f"{k:10} K={v['K']:5}  int8-vs-float error {100 * v['quant_rel_rmse_vs_float']:5.2f}%  outlier ratio {v['act_absmax_over_p9999']:.1f}")


if __name__ == "__main__":
    main()
