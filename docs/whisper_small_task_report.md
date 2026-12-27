# macdse task-level report: Whisper-small encoder on a PE: WER

- Score: WER (%) (lower is better). Exact int8 baseline: **1.439**; wer_vs_float 0.0; float_wer 1.4388489208633093; words 278.
- The task sample has 278 words: one word error is 0.36 points, so differences of one or two words are noise.
- 21 configs were run through the whole task with the PE emulator (see macdse/emulate.py for what is exact and what is approximate).

## Best config within each score budget (increase over the exact int8 baseline, in WER (%) points)

| Budget | Config | Area | Layer loss | Score | Increase |
|---|---|---|---|---|---|
| ≤ 0.5 | `i6 T0 p0 a19 wrap rnd` | -33.1% | 9.19 | 1.799 | +0.360 |
| ≤ 1.0 | `i6 T0 p0 a19 wrap rnd` | -33.1% | 9.19 | 1.799 | +0.360 |
| ≤ 2.0 | `i6 T0 p0 a19 wrap rnd` | -33.1% | 9.19 | 1.799 | +0.360 |
| ≤ 5.0 | `i6 T0 p0 a19 wrap rnd` | -33.1% | 9.19 | 1.799 | +0.360 |

## Is the cheap layer-level loss a good proxy?

Rank correlation between layer-level loss and task-level increase over the 19 non-overflowing configs: **0.94**. The layer-level sweep ranks configs well; the cheap sweep can be trusted to choose candidates.

## All configs run

Overflow = share of all matmul outputs in the task whose sum left the accumulator range (blank if not measured).

| Config | Area | Layer loss | Score | Increase | Overflow |
|---|---|---|---|---|---|
| `i5 T4 p0 a24 wrap` | -56.9% | 3236.75 | 100.000 | +98.561 | |
| `i5 T2 p0 a20 wrap` | -53.0% | 998.32 | 100.000 | +98.561 | |
| `i5 T0 p0 a19 wrap` | -52.7% | 105.63 | 153.597 | +152.158 | |
| `i5 T0 p0 a19 wrap rnd` | -48.0% | 18.17 | 13.669 | +12.230 | |
| `i6 T0 p0 a19 wrap` | -40.1% | 27.20 | 99.281 | +97.842 | |
| `i6 T2 p0 a19 wrap rnd` | -36.0% | 277.63 | 98.921 | +97.482 | |
| `i6 T0 p0 a19 wrap rnd` | -33.1% | 9.19 | 1.799 | +0.360 | |
| `i6 T0 p2 a18 wrap rnd` | -32.7% | 9.19 | 1.439 | +0.000 | |
| `i6 T0 p0 a20 wrap rnd` | -31.8% | 9.19 | 1.439 | +0.000 | |
| `i6 T0 p4 a18 wrap rnd` | -28.3% | 9.19 | 1.439 | +0.000 | |
| `i7 T0 p0 a19 wrap` | -25.0% | 7.74 | 2.158 | +0.719 | |
| `i7 T0 p0 a19 wrap rnd` | -21.0% | 6.92 | 1.439 | +0.000 | |
| `i7 T0 p0 a20 wrap rnd` | -20.3% | 6.92 | 1.439 | +0.000 | |
| `i7 T0 p2 a18 wrap rnd` | -20.2% | 6.92 | 1.439 | +0.000 | |
| `i8 T4 p0 a19 wrap` | -17.8% | 45.27 | 99.640 | +98.201 | |
| `i8 T0 p0 a18 wrap` | -6.4% | 5.93 | 99.281 | +97.842 | sample: yes |
| `i8 T2 p4 a18 wrap rnd` | -5.8% | 4.08 | 1.079 | -0.360 | |
| `i8 T0 p0 a19 wrap` | -5.0% | 0.00 | 1.439 | +0.000 | |
| `i8 T0 p2 a18 sat` | -4.9% | 6.17 | 0.719 | -0.719 | |
| `i8 T0 p0 a18 sat` | -3.6% | 0.61 | 143.525 | +142.086 | sample: yes |
| `baseline` | +0.0% | 0.00 | 1.439 | +0.000 | |

## Limits

- The emulator is exact for operand width, truncation, rounding and wrapping accumulators, statistical for the product shift, and approximate where a saturating accumulator saturates (see `macdse/emulate.py`).
- Only the matmuls the task routes through `matmul` use the PE arithmetic; everything else stays in float.
- The score comes from the task's own data sample; a small sample means small differences are noise.
