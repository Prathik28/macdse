# Case study: Whisper-small encoder on macdse

A test of whether macdse is useful on a model bigger than the bundled digits network, whether the earlier picks transfer, and (after adding task-level checks) whether the arithmetic it recommends still transcribes speech.

## Setup

- **Model:** the 12-layer encoder of Whisper-small (768-wide), read from a faster-whisper (CTranslate2, float16) `model.bin`. The decoder is a plain numpy re-implementation (`examples/whisper_np.py`) whose greedy transcript matches faster-whisper's word for word on the test clip.
- **Layer-level export:** `examples/export_whisper_small.py` runs the encoder in numpy (checked against CTranslate2's own encoder output: cosine 1.000001) and saves the int8 operands of four matmuls (QKV, attention output, MLP fc1, fc2) in layers 0, 5 and 11, 128 rows x 128 columns each. Activations are int8 per tensor (clipped at the 99.99th percentile), weights int8 per output channel. Quantizing to int8 already costs 0.8 to 7.6% output error against float (mean 2.6%).
- **Layer-level sweep:** 691 configs (operand bits 8 to 5, truncation 0 to 4, product shift 0 to 4, accumulator 18 to 24 bits, wrap or saturate, truncate or round), area and layer error for all; power for the 10 finalists. Sky130 hd, 20 MHz. RTL and gate-level checks all passed.
- **Task-level check:** `examples/whisper_wer_task.py` runs all 48 weight matmuls of the encoder (QKV, attention out, fc1, fc2 in all 12 blocks) through the PE emulator, decodes in float, and scores the word error rate (WER) on 4 text-to-speech clips (4 voices, 278 words, texts in `whisper_clips/`).

![layer-level: area vs output error, 691 configs](img/whisper_area_loss.png)

## Layer-level results (first view, from the sampled matmuls)

Baseline: 4553 µm², 111.0 µW, 20-bit wrapping accumulator. Output error is the RMS error of the sampled matmul outputs against exact int8 products, averaged over the 12 matmuls.

| Config | Area | Power | Output error |
|---|---|---|---|
| 7-bit operands, rounded | −21% | −25% | 6.9% |
| 6-bit operands, rounded | −33% | −40% | 9.2% |
| 5-bit operands, rounded | −48% | −54% | 18.2% |
| 8-bit, truncate 2, product shift 4, rounded | −6% | −16% | 4.1% |

The digits picks (accumulators of 15 and 17 bits) overflow in every sampled row and give 170 to 300% output error.

## Task-level results: word error rate

Exact int8 WER: **1.439%** (4 word errors in 278 words; the float32 model gives the same). One word is 0.36 points. Overflow is the share of all matmul outputs in the whole encoder whose sum left the accumulator range (`whisper_small_overflow_counts.txt`).

| Config | Area | Power | WER | Overflowing outputs |
|---|---|---|---|---|
| 7-bit rounded, 20-bit acc | −20.3% | −23.3% | 1.439 (+0.00) | 0 |
| 7-bit rounded, 18-bit acc, shift 2 | −20.2% | −24.0% | 1.439 (+0.00) | 0 |
| **6-bit rounded, 20-bit acc** | **−31.8%** | **−38.0%** | **1.439 (+0.00)** | 0 |
| 6-bit rounded, 18-bit acc, shift 4 | −28.3% | −35.9% | 1.439 (+0.00) | 0 |
| 6-bit rounded, 19-bit acc | −33.1% | −39.5% | 1.799 (+0.36) | 0.0003% |
| 8-bit, truncate 2, shift 4, rounded, 18-bit | −5.8% | −16.1% | 1.079 (−0.36) | not measured |
| 5-bit rounded, 19-bit acc | −48.0% | −53.8% | 13.67 (+12.2) | |
| 7-bit, truncated not rounded, 19-bit | −25.0% | −29.5% | 2.158 (+0.72) | |
| 6-bit, truncated not rounded | −40.1% | n/a | 99.3 | |
| 8-bit, array truncation 4 columns | −17.8% | n/a | 99.6 | |
| exact 8-bit, 18-bit acc, wrap / saturate | −6.4% / −3.6% | n/a | 99.3 / 143.5 | 0.009% (sat) |

Full list: `whisper_small_task_report.md` and `whisper_small_task_results.csv`.

![task-level: increase in WER vs area](img/whisper_task_wer.png)

## What it shows

1. **Narrow operands are fine here, if rounded.** 6-bit rounded operands with a 20-bit accumulator transcribe the 278 words exactly as well as int8 (WER 1.439%) at −32% area and −38% power, even though their layer-level output error is 9%. The 5-bit version (18% layer error) breaks (13.7% WER). So on this sample the tolerance boundary lies between a 9% and an 18% layer error, and the earlier worry that 7 to 9% layer error was too much was too cautious.
2. **Rounding is essential.** Truncating the dropped bits instead of rounding is biased and accumulates over thousands of terms: 99% WER at 6 bits, +0.72 points even at 7 bits. The same goes for dropping partial-product columns of the multiplier (2 to 4 columns): about 99% WER, even with the constant compensation.
3. **The layer-level sweep ranked configs well** (rank correlation 0.94 with the task-level increase over the 19 configs with no overflow), so a cheap sweep is a fair way to choose candidates. It did not predict where the cliff is, which is why the task check matters.
4. **The sample understated the accumulator width.** An earlier version of this analysis, based only on the sampled matmuls, concluded otherwise. The 12 sampled matmuls needed 19 bits; over the whole encoder the worst dot products need **20 bits** (layers 5 and 6). A 19-bit accumulator overflows on 751 of 249 million outputs (0.0003%). That was harmless to WER for 7-bit and 8-bit operands but coincides with the one lossy 6-bit result (+0.36 points). The sample-based conclusions that "19 bits is lossless" and that "saturation is the safe way to go narrower" do not hold for the whole model: an 18-bit exact accumulator gives 99% (wrap) and 143% (saturate) WER.
5. **The product shift makes a narrow accumulator free for narrow operands.** With 7-bit operands the product's two low bits are zero, so shifting by 2 and using 18 bits covers the same range as 20 bits with no overflow and no loss (likewise shift 4 with 6 bits). In this flow it saves no area over simply using 20 bits, because synthesis already drops the constant-zero low bits.
6. **The safe Whisper-small recipe from this run:** round the operands to 6 bits and keep a 20-bit accumulator: about a third less area and 38% less power, same WER, on this sample.

## Update: Booth multipliers and separate operand widths

With `--mul 2` and `--b-w` (see [case-booth.md](case-booth.md)) a better recipe was found on the same task: on a Booth multiplier, 6-bit activations with 4-bit rounded weights, or 6-bit activations with 8-bit weights and 2 Booth rows dropped, keep the exact-int8 WER (1.439%) at about −54% to −55% area and power, against −32% and −38% for the symmetric 6-bit recipe above (an array multiplier with the same 6x4 widths gets −44.5% area and −51% power).

## Limits

- **A small, easy test set.** 4 synthetic-voice clips, 278 words of clean read speech; one word error is 0.36 points, so differences of one or two words are noise. Noisy or accented real speech is likely more sensitive. Re-run with your own audio before relying on a pick.
- **Only the encoder's weight matmuls** use the PE arithmetic; the decoder, attention score matmuls and norms stay in float. Activations are quantized dynamically per tensor.
- **Emulator status:** exact for operand width, rounding, array truncation and wrapping accumulators; statistical for the product shift (none of the picks above needs it to be exact); exact sequential recomputation for saturating outputs up to a cap.
- **Area and power** are pre-layout sky130 estimates from one PE, not a full array (see the README). The power of the 8 bit-width finalists comes from the layer-level stream.
- **The overflow check counts outputs whose final sum is out of range;** a running sum that leaves the range and returns is not counted.

## What this changed in the tool

- Multi-matmul `npz` workloads; round-to-nearest option; accumulator-bits hint in every report; `--refine`; `--only` (run named configs).
- Task-level loss: the fast emulator, the task plugin API, and `eval-task` with per-config checkpoints, `--append`, an overflow counter and a layer-vs-task proxy check.
