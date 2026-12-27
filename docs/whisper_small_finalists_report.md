# macdse report: whisper_small.npz

- Library: `sky130_fd_sc_hd__tt_025C_1v80.lib`  |  clock for power: 20.0 MHz
- Loss = output error (RMS % of exact, mean over matmuls). Configs: 10. Generated with macdse 0.1.0 on 2026-12-27.
- Note: 12 matmul(s), K = 768, 3072; loss is output error vs exact int8 products, not task accuracy.
- The largest exact dot product in this workload needs 19 signed accumulator bits. Narrower accumulators overflow somewhere: wrapping then fails badly, saturating degrades gracefully.
- Baseline (exact int8 multiplier, 20-bit wrapping accumulator): 4553 µm², 111.0 µW.

## Best config within each loss budget (minimising power)

| Loss budget | Config | Area | Power | Loss |
|---|---|---|---|---|
| ≤ 0.5 | `i8 T0 p0 a19 wrap` | -5.0% | -12.5% | 0.000 |
| ≤ 1.0 | `i8 T0 p0 a19 wrap` | -5.0% | -12.5% | 0.000 |
| ≤ 2.0 | `i8 T0 p0 a19 wrap` | -5.0% | -12.5% | 0.000 |
| ≤ 5.0 | `i8 T2 p4 a18 wrap rnd` | -5.8% | -16.1% | 4.079 |

## Pareto front (area vs loss)

| Config | Area (µm²) | Power (µW) | Loss |
|---|---|---|---|
| `i5 T4 p4 a19 wrap` | 1907 | 49.1 | 3236.753 |
| `i5 T2 p0 a20 wrap` | 2141 | 51.1 | 998.321 |
| `i5 T0 p0 a19 wrap` | 2153 | 49.7 | 105.633 |
| `i5 T0 p0 a19 wrap rnd` | 2366 | 51.3 | 18.169 |
| `i6 T0 p0 a19 wrap rnd` | 3044 | 67.2 | 9.192 |
| `i7 T0 p0 a19 wrap` | 3415 | 78.3 | 7.743 |
| `i7 T0 p0 a19 wrap rnd` | 3597 | 83.7 | 6.917 |
| `i8 T2 p4 a18 wrap rnd` | 4290 | 93.1 | 4.079 |
| `i8 T0 p0 a19 wrap` | 4327 | 97.1 | 0.000 |

## Checks

- RTL vs model mismatches: none
- Gate-level netlist vs model mismatches: none

## Limits

- Area is yosys + abc, not post-route. Power is from zero-delay gate-level simulation: no glitch power, no wire capacitance.
- One PE, not a full array; fixed overhead (SPI, control, clock tree) is not included.
- Loss is measured on the supplied workload only; re-run on your own tensors before relying on a pick.
