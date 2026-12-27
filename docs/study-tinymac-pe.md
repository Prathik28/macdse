# How much arithmetic does a tiny INT8 MAC really need?

An area, accuracy and power study of the TinyMAC processing element (PE).
Everything here is reproducible from this folder; numbers are from open-source tools, not silicon.

## Summary

- Narrowing the multiplier and the accumulator **together** cuts PE area by 41 to 55% and power by 39 to 51% for 0.00 to 0.36 percentage points of accuracy loss on a small digit classifier.
- **Saturating** matters more than width: a 16-bit accumulator that overflows on 92% of images keeps 95.5% accuracy when saturating and falls to about 57% when wrapping.
- A shifted (right-shifted product) accumulator only helps with 8-bit operands. Once operands are 7 or 6 bits wide, the low product bits are already zero and the shift gives nothing extra.
- Power tracks area closely (correlation 0.99 across 271 configs), but saves a few points less, because the flops do not shrink with the multiplier.

## Question

TinyMAC's PE multiplies two int8 values with an exact `*` and adds the product into a 20-bit wrapping accumulator. How much of that is needed? Which cheaper arithmetic gives the best area, power and accuracy trade-off, and does it hold up when the two parts are changed together?

## Method

**Parameterized PE** (`rtl/pe_param.v`, same ports as `src/tinymac_pe.v`; defaults reproduce it exactly):

| Parameter | Meaning |
|---|---|
| `IN_W` | keep the top N bits of each int8 operand (8, 7, 6, 5, 4) |
| `MUL` / `TRUNC` | exact `*`, or an explicit Baugh-Wooley AND array that drops partial-product columns below weight `TRUNC` and adds a constant compensation |
| `ACC_W` | accumulator width |
| `SAT` | wrap (as TinyMAC) or saturate on overflow |
| `PSHIFT` | right-shift each product before accumulating, so the accumulator can be narrower |

**Workload.** A 64-24-10 MLP trained on the UCI 8x8 handwritten digits (1797 images) and quantized to int8. Every dot product, in both layers, is run through a bit-accurate Python model of the PE. Results average 5 random train/test splits (449 test images each). The exact int8 baseline scores 96.70%. This is a real dataset, but it is **not** 28x28 MNIST.

**Area.** Yosys `synth`, `dfflibmap` and `abc` against the sky130 hd typical-corner liberty file; area includes the PE's flops.

**Power.** The same netlist is simulated at gate level in iverilog (SkyWater cell models) on the MLP's own operand stream (8 images, about 14,500 cycles per config). The VCD goes to OpenSTA `report_power` at 20 MHz, TinyMAC's clock spec.

**Checks.** For all 331 configs, the RTL matches the Python model on random vectors in iverilog, and the synthesized gate-level netlist matches the model on every cycle of the workload. The default config also matches the original `tinymac_pe.v`.

## Results

### Multiplier and accumulator changed one at a time

Baseline: 4566 µm², 91.6 µW, 96.70% accuracy. "Drop" is in percentage points.

| Config | Area | Power | Accuracy drop |
|---|---|---|---|
| Explicit array, exact | −2% | −9% | 0.00 |
| Array, truncate 4 columns | −16% | −20% | +0.04 |
| Array, truncate 6 columns | −29% | −31% | +0.22 |
| 7-bit operands | −25% | −22% | +0.18 |
| 6-bit operands | −39% | −34% | +0.49 |
| 5-bit operands | −54% | −46% | +2.98 |
| 4-bit operands | −63% | −55% | +29.5 |
| 17-bit accumulator, wrap | −11% | −6% | 0.00 |
| 15-bit, `PSHIFT` 2, wrap | −19% | −20% | −0.04 |
| 16-bit, wrap | −13% | −8% | +39.6 |
| 16-bit, saturate | −11% | −7% | +1.20 |

![accuracy vs area, single-factor sweeps](img/study_single.png)

### Both changed together (271 configs)

![joint sweep: accuracy vs area](img/study_joint.png)

| Joint config (operand bits, truncation, accumulator) | Area | Power | Accuracy drop |
|---|---|---|---|
| 7-bit, trunc 4, `PSHIFT` 2, 15-bit acc | −41% | −39% | +0.00 |
| 6-bit, trunc 2, 17-bit acc | −47% | −43% | +0.13 |
| 6-bit, trunc 4, 17-bit acc | −55% | −51% | +0.36 |

The first row is the lowest-risk pick; the second is the best balance. All three use a wrapping accumulator. Making them saturating costs about 2 to 3 points of area and 2 to 3 points of power with identical accuracy here.

### Power

![power: accuracy vs power, and power saving vs area saving](img/study_power.png)

## Findings

1. **Combining beats either alone.** At a 0.3-point accuracy budget the best single-factor config saves 42% area; the best joint config saves 47%.
2. **Truncation is cheap, narrow operands are cheap until about 6 bits.** Dropping 4 low partial-product columns costs about 0.04 points; 5-bit and 4-bit operands collapse because simple truncation is biased for non-negative activations. Rounding or per-tensor scaling would probably recover part of that.
3. **Wrap versus saturate is a safety question, not an area one.** On this MLP, wrapping accumulators of 17 bits or more (or the equivalent shifted width) lose nothing, with at most 0.5% of images seeing an overflow; below that, wrapping fails badly and saturation degrades gracefully. The safe width depends on the workload: on random full-range inputs with 1024-term dot products, even the 17-bit accumulators overflow every time.
4. **The shift is redundant below 8-bit operands.** With 6-bit operands, `PSHIFT` of 0, 2 and 4 give nearly identical area and accuracy because the low product bits are already zero.
5. **Power follows area.** The best config for power inside each accuracy budget differs from the best for area by 1 to 2 points. Power savings run a little under area savings (for example 51% against 55%), because about 39% of baseline power is in the flops. Part of the first step's power drop (−9%) comes from swapping `*` for an explicit array, which synthesizes better here.

## Limits

- **One small task.** A single MLP on 8x8 digits. A convolution layer or another network could shift the best accumulator width and the truncation point.
- **Estimates, not silicon.** Area is yosys plus abc, not post-route; individual points move by 1 to 2%. Power comes from zero-delay simulation: **no glitch power** (array multipliers glitch, so absolute power is probably underestimated) and **no wire capacitance**. Typical corner only, a single clock rate.
- **A single PE.** A full 2x2 array with SPI and BIST adds fixed overhead that dilutes every percentage above.
- **Statistics.** 5 seeds of 449 images give about 0.1 points of resolution, so differences under about 0.2 points are noise. The 5-seed baseline (96.70%) is lower than a 3-seed run (97.92%); compare only within one run.
- **Not covered:** rounding instead of truncating operands, per-layer width choices, larger arrays, and measurement on the Tiny Tapeout chip.

## Reproduce

Needs Python with numpy and matplotlib (a virtual environment is fine), iverilog, yosys, OpenSTA, a sky130 hd liberty file and the SkyWater cell models. Paths default to this machine's locations and can be overridden with `LIB`, `STA` and `SKY130_V`.

```sh
python3 harness.py --seeds 5                      # single-factor sweep -> results.csv
python3 harness.py --joint --seeds 5 --out results_joint.csv
python3 power.py --imgs 8 --out power.csv         # gate-level power, single factor
python3 power.py --joint --imgs 8 --out power_joint.csv
python3 plot.py && python3 plot_joint.py && python3 plot_power.py
```

Files: `rtl/pe_param.v` (the PE), `tb/` (testbenches), `harness.py` (model, sweep, area), `power.py` (gate-level power), `plot*.py`, `data/digits.csv.gz` (UCI optical digits, from the scikit-learn data directory), `*.csv` (results).
