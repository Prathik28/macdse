# macdse task-level report: MNIST CNN on a PE: error rate

- Score: error rate (%) (lower is better). Exact int8 baseline: **1.090**; images 10000.
- **Warning: the baseline config overflows on 0.0051% of outputs in this task** (its 20-bit accumulator is too narrow), so it is not an exact reference; the score above is from exact int8 products.
- 61 configs were run through the whole task with the PE emulator (see macdse/emulate.py for what is exact and what is approximate).

## Best config within each score budget (increase over the exact int8 baseline, in error rate (%) points)

| Budget | Config | Area | Layer loss | Score | Increase |
|---|---|---|---|---|---|
| ≤ 0.1 | `i5 T0 p2 a20 wrap rnd` | -44.4% | 4.32 | 1.110 | +0.020 |
| ≤ 0.25 | `i4 T0 p0 a22 wrap rnd` | -54.8% | 8.39 | 1.230 | +0.140 |
| ≤ 0.5 | `i4 T0 p0 a22 wrap rnd` | -54.8% | 8.39 | 1.230 | +0.140 |
| ≤ 1.0 | `i4 T0 p0 a22 wrap rnd` | -54.8% | 8.39 | 1.230 | +0.140 |

## Is the cheap layer-level loss a good proxy?

Rank correlation between layer-level loss and task-level increase over the 60 non-overflowing configs: **0.85**. The layer-level sweep ranks configs well; the cheap sweep can be trusted to choose candidates.

## All configs run

Overflow = share of all matmul outputs in the task whose sum left the accumulator range (blank if not measured).

| Config | Area | Layer loss | Score | Increase | Overflow |
|---|---|---|---|---|---|
| `i4 T4 p2 a22 wrap` | -69.4% | 1385.66 | 89.600 | +88.510 | 0.0000% |
| `i4 T4 p4 a20 wrap` | -69.4% | 1385.66 | 89.600 | +88.510 | 0.0000% |
| `i4 T4 p4 a20 sat` | -67.6% | 1385.66 | 89.600 | +88.510 | 0.0000% |
| `i4 T4 p2 a22 sat` | -67.6% | 1385.66 | 89.600 | +88.510 | 0.0000% |
| `i4 T4 p2 a22 wrap rnd` | -67.2% | 1370.73 | 90.510 | +89.420 | 0.0000% |
| `i4 T4 p4 a20 wrap rnd` | -67.2% | 1370.73 | 90.510 | +89.420 | 0.0000% |
| `i4 T4 p2 a22 sat rnd` | -65.0% | 1370.73 | 90.510 | +89.420 | 0.0000% |
| `i4 T4 p4 a22 wrap rnd` | -64.7% | 1370.73 | 90.510 | +89.420 | 0.0000% |
| `i4 T2 p0 a22 wrap` | -61.7% | 326.56 | 89.110 | +88.020 | 0.0000% |
| `i4 T2 p2 a20 wrap` | -61.7% | 326.56 | 89.110 | +88.020 | 0.0000% |
| `i4 T2 p4 a18 wrap` | -61.7% | 326.56 | 89.110 | +88.020 | 0.0000% |
| `i5 T4 p0 a22 wrap` | -60.2% | 293.14 | 89.590 | +88.500 | 0.0000% |
| `i5 T4 p2 a20 wrap` | -60.2% | 293.14 | 89.590 | +88.500 | 0.0000% |
| `i5 T4 p4 a18 wrap` | -60.2% | 293.14 | 89.590 | +88.500 | 0.0000% |
| `i4 T2 p4 a18 sat` | -60.0% | 326.56 | 89.110 | +88.020 | 0.0000% |
| `i5 T4 p4 a18 sat` | -59.0% | 293.14 | 89.590 | +88.500 | 0.0000% |
| `i4 T0 p0 a22 wrap` | -57.8% | 33.00 | 25.580 | +24.490 | 0.0000% |
| `i4 T0 p2 a20 wrap` | -57.8% | 33.00 | 25.580 | +24.490 | 0.0000% |
| `i4 T0 p4 a18 wrap` | -57.8% | 33.00 | 25.580 | +24.490 | 0.0000% |
| `i5 T4 p2 a20 wrap rnd` | -56.1% | 282.70 | 89.440 | +88.350 | 0.0000% |
| `i4 T0 p4 a18 sat` | -55.3% | 33.00 | 25.580 | +24.490 | 0.0000% |
| `i4 T0 p0 a22 wrap rnd` | -54.8% | 8.39 | 1.230 | +0.140 | 0.0000% |
| `i4 T0 p2 a20 wrap rnd` | -54.3% | 8.39 | 1.230 | +0.140 | 0.0000% |
| `i4 T0 p4 a18 wrap rnd` | -54.3% | 8.39 | 1.230 | +0.140 | 0.0000% |
| `i4 T0 p4 a18 sat rnd` | -53.2% | 8.39 | 1.230 | +0.140 | 0.0000% |
| `i5 T0 p2 a20 wrap rnd` | -44.4% | 4.32 | 1.110 | +0.020 | 0.0000% |
| `i5 T0 p4 a18 wrap rnd` | -44.4% | 4.32 | 1.110 | +0.020 | 0.0000% |
| `i5 T0 p0 a22 wrap rnd` | -43.0% | 4.32 | 1.110 | +0.020 | 0.0000% |
| `i5 T0 p2 a22 wrap rnd` | -41.9% | 4.32 | 1.110 | +0.020 | 0.0000% |
| `i6 T0 p2 a20 wrap rnd` | -29.2% | 3.01 | 1.010 | -0.080 | 0.0000% |
| `i6 T0 p0 a22 wrap rnd` | -29.0% | 3.01 | 1.010 | -0.080 | 0.0000% |
| `i6 T0 p4 a18 wrap rnd` | -28.3% | 3.01 | 1.010 | -0.080 | 0.0000% |
| `i6 T0 p4 a18 sat rnd` | -26.9% | 3.01 | 1.010 | -0.080 | 0.0000% |
| `i7 T0 p0 a22 wrap` | -22.3% | 2.83 | 1.180 | +0.090 | 0.0000% |
| `i7 T0 p2 a20 wrap` | -21.8% | 2.83 | 1.180 | +0.090 | 0.0000% |
| `i7 T0 p2 a20 sat` | -20.1% | 2.83 | 1.180 | +0.090 | 0.0000% |
| `i7 T0 p0 a22 sat` | -18.8% | 2.83 | 1.180 | +0.090 | 0.0000% |
| `i8 T4 p4 a18 wrap` | -14.0% | 2.48 | 1.210 | +0.120 | 0.0000% |
| `i8 T4 p4 a18 sat` | -12.6% | 2.48 | 1.210 | +0.120 | 0.0000% |
| `i8 T4 p4 a20 wrap` | -11.3% | 2.48 | 1.210 | +0.120 | 0.0000% |
| `i8 T4 p4 a20 sat` | -10.3% | 2.48 | 1.210 | +0.120 | 0.0000% |
| `i8 T2 p4 a18 wrap` | -8.5% | 1.45 | 1.150 | +0.060 | 0.0000% |
| `i8 T2 p4 a18 sat` | -7.7% | 1.45 | 1.150 | +0.060 | 0.0000% |
| `i8 T2 p2 a20 wrap` | -7.6% | 0.27 | 1.080 | -0.010 | 0.0000% |
| `i8 T2 p4 a20 wrap` | -7.3% | 1.45 | 1.150 | +0.060 | 0.0000% |
| `i8 T2 p0 a22 wrap` | -6.5% | 1.20 | 1.000 | -0.090 | 0.0000% |
| `i8 T0 p4 a18 wrap` | -6.3% | 1.39 | 1.140 | +0.050 | 0.0000% |
| `i8 T2 p4 a20 sat` | -5.8% | 1.45 | 1.150 | +0.060 | 0.0000% |
| `i8 T2 p4 a18 wrap rnd` | -5.8% | 0.19 | 1.080 | -0.010 | 0.0000% |
| `i8 T2 p4 a18 sat rnd` | -4.8% | 0.19 | 1.080 | -0.010 | 0.0000% |
| `i8 T2 p2 a20 sat` | -4.4% | 0.27 | 1.080 | -0.010 | 0.0000% |
| `i8 T2 p4 a20 wrap rnd` | -4.3% | 0.19 | 1.080 | -0.010 | 0.0000% |
| `i8 T2 p2 a22 wrap` | -3.9% | 0.27 | 1.080 | -0.010 | 0.0000% |
| `i8 T0 p2 a20 wrap` | -3.5% | 0.22 | 1.080 | -0.010 | 0.0000% |
| `i8 T2 p4 a20 sat rnd` | -1.9% | 0.19 | 1.080 | -0.010 | 0.0000% |
| `baseline` | +0.0% | 10.35 | 1.040 | -0.050 | 0.0051% |
| `i8 T0 p0 a22 wrap` | +0.6% | 0.00 | 1.090 | +0.000 | 0.0000% |
| `i8 T0 p2 a20 wrap rnd` | +1.2% | 0.11 | 1.070 | -0.020 | 0.0000% |
| `i8 T0 p0 a22 sat` | +2.2% | 0.00 | 1.090 | +0.000 | 0.0000% |
| `i8 T0 p2 a22 wrap rnd` | +2.3% | 0.11 | 1.070 | -0.020 | 0.0000% |
| `i8 T0 p2 a22 sat rnd` | +6.3% | 0.11 | 1.070 | -0.020 | 0.0000% |

## Limits

- The emulator is exact for operand width, truncation, rounding and wrapping accumulators, statistical for the product shift, and approximate where a saturating accumulator saturates (see `macdse/emulate.py`).
- Only the matmuls the task routes through `matmul` use the PE arithmetic; everything else stays in float.
- The score comes from the task's own data sample; a small sample means small differences are noise.
