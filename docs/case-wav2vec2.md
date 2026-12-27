# Case study: wav2vec 2.0 base on macdse

A second speech model with a very different design from Whisper: a convolutional feature extractor on the raw waveform, a transformer encoder, and a CTC head that is decoded greedily with no language model. The score is word error rate (WER) on 278 words of test speech.

## Setup

- **Model:** `facebook/wav2vec2-base-960h` (95M parameters), `model.safetensors` (377,607,901 bytes) plus `config.json` and `vocab.json` from Hugging Face, re-implemented in numpy (`examples/wav2vec2_np.py`). The model files are not stored in this repository.
- **Data:** the 4 text-to-speech clips of the Whisper case study (4 voices, 278 words, texts in `whisper_clips/`). On these the numpy model reads the sentences correctly apart from character-level slips (float WER **15.47%**).
- **Task:** `examples/wav2vec2_wer_task.py` routes **all** weight matmuls through the PE emulator: the 7 convolutions of the feature extractor, the feature projection, the grouped positional convolution, the 12 transformer blocks (q, k, v, out, up, down) and the CTC head. Attention scores, norms and activations stay in float. Activations are scaled per row (per time frame), weights per output channel. Exact int8 WER is **17.27%** (+1.8 over float); with one scale per tensor it is 24.5% (the same outlier effect as GPT-2).
- **Sweep:** 314 layer-level configs (activation width 8 to 5, weight width 8 to 3, 0 to 2 dropped columns or rows, truncating or rounding, `*`, array and Booth, 24-bit accumulators); 25 hand-picked candidates through the whole task (each run takes 1 to 5 minutes on this Mac); power for 7 finalists. sky130 hd, 20 MHz, pre-layout. Baseline: 4551 µm², 114.0 µW.

## Results

One word is 0.36 points. Exact int8 WER 17.27%.

| Config | Area | Power | WER |
|---|---|---|---|
| default baseline (20-bit accumulator) | 0 | 0 | **28.78** |
| exact 8-bit array, 24-bit accumulator | +2.4% | −6.1% | 17.27 |
| exact Booth, 8-bit | −17.8% | −18.2% | 17.27 |
| `*` `i6x8` (6-bit activations, 8-bit weights), rounded | −20.7% | −25.5% | 17.27 |
| **Booth `i6x8`, rounded** | **−26.2%** | **−26.9%** | **17.27** |
| Booth `i7x8` (7-bit activations), rounded | −19.1% | −19.8% | 12.23 |
| Booth `i7x8`, not rounded | −21.3% | −21.3% | 58.27 |
| Booth `i8x6` (6-bit weights), rounded | −30.3% | −32.5% | 100 (no output) |
| every other config with weights under 8 bits | | | 97 to 100 |

![task-level: increase in WER vs area](img/wav2vec2_task_wer.png)

## What it shows

1. **The weights must stay at 8 bits; the activations can drop to 6.** With 8-bit weights, rounded 6-bit activations transcribe exactly as well as int8 at −26% area and −27% power. Every config with narrower weights produced an empty transcript (all blanks): the logits move by about half their size (error 4.1 to 4.6 against a logit RMS of 9.1) and the CTC blank wins everywhere. This is the opposite of Whisper, MNIST and CIFAR (weights tolerant) and echoes GPT-2 only in that one operand is the bottleneck.
2. **A handful of overflows cost 11.5 points.** The default 20-bit accumulator overflows on about 5 outputs in 100 million, and WER goes from 17.27% to 28.78%. A single large pre-activation that wraps is enough to damage a CTC decoder. The task report flags it; a 24-bit accumulator removes it.
3. **The cheap layer-level sweep is a weaker guide here** (rank correlation 0.54 with the task-level increase, against 0.85 to 0.94 on the other models), because the model has a cliff: layer errors of 9% to 16% were harmless for the activations and fatal for the weights.
4. **The WER is noisy in both directions.** Rounded 7-bit activations scored 12.23%, better than float (15.47%), and many near-lossless configs sit on 17.27 exactly. A model that makes character-level slips without a language model reacts unpredictably to tiny perturbations, so only the cliffs (collapse to 97 to 100%, or 58% without rounding) are conclusive, not a few points up or down.
5. **Rounding again matters:** truncated 7-bit activations give 58.3% against 12.2% rounded.

## Limits

- 278 words of clean synthetic speech and one decoder without a language model; real, noisy speech may be less (or more) sensitive.
- One width per operand for the whole network. The tool has no per-layer widths, and keeping the first convolutions and the head at 8 bits while narrowing the rest would likely do better than any single setting here; this is the clearest feature gap this model exposes.
- 24-bit accumulators for every config (the exact array is therefore 2.4% larger than the 20-bit baseline), pre-layout sky130 estimates, power from sampled layer operands.

## Reproduce

```sh
# MODEL_DIR holds model.safetensors, config.json, vocab.json; CLIPS_DIR holds .wav + .txt pairs
python examples/wav2vec2_wer_task.py export MODEL_DIR CLIPS_DIR layers.npz
macdse sweep --workload layers.npz --liberty cells.lib --in-w 8,7,6,5 --b-w 8,7,6,5,4,3 --trunc 0,1,2 --acc-w 24 --round 0,1 --mul 0,1,2 --out run
macdse eval-task run --task examples/wav2vec2_wer_task.py:Wav2Vec2WER --task-arg model_dir=MODEL_DIR --task-arg clips_dir=CLIPS_DIR --names "i8 T0 p0 a24 wrap bth,i6x8 T0 p0 a24 wrap rnd bth" --jobs 2
```
