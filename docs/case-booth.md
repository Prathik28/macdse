# Case study: radix-4 Booth multipliers in the sweep

`--mul 2` adds a radix-4 Booth multiplier next to the exact `*` (`--mul 0`) and the Baugh-Wooley array (`--mul 1`). The multiplier operand `b` (the weights, in the bundled tasks) is recoded into ceil(width/2) signed digits in {−2, −1, 0, 1, 2}, so there are half as many partial-product rows. Two variants:

- **Exact Booth** (`--trunc 0`): the same numerical result as the exact product, different hardware.
- **Booth with dropped rows** (`--trunc R`): the R lowest rows are removed. The product then uses a copy of `b` rounded to the nearest multiple of 4^R, so this is a coarser *weight* precision, with no change to the activations. There is no compensation constant.

RTL, the Python model and the emulator agree bit for bit (tests cover widths 2 to 8, rounding, shift and saturation), so Booth configs also run in task-level checks.

## Setup

The MNIST CNN of [case-mnist-cnn.md](case-mnist-cnn.md) (exact int8 error rate 1.09%), sky130 hd, 20 MHz, 22-bit accumulators so that no output overflows. 175 configs (operand width 8 to 4, 0 to 4 dropped columns or rows, product shift 0 or 4, truncating or rounding, `*`, array and Booth) in the layer-level sweep; the 79 best by (area, layer error) through the full task on all 10,000 images. Power for the finalists.

Baseline: 4551 µm², 71.7 µW. One image is 0.01 points.

## Results

| Config | Area | Power | Error rate |
|---|---|---|---|
| exact 8-bit array, 22-bit acc | −1% | −11% | 1.09% |
| exact 8-bit **Booth**, 22-bit acc | −21% | **+13%** | 1.09% |
| 6-bit rounded array | −29% | −28% | 1.01% |
| 5-bit rounded array | −44% | −38% | 1.11% |
| 4-bit rounded array | −55% | −48% | 1.23% |
| **7-bit Booth, 2 rows dropped** | **−57%** | **−39%** | **1.08%** |
| 6-bit Booth, 1 row dropped | −57% | −37% | 1.11% |
| **5-bit Booth, 1 row dropped** | **−63%** | **−47%** | **1.22%** |
| 4-bit rounded Booth | −60% | −44% | 1.23% |

Best area for each task-error budget, among configs with no overflow:

| Error increase allowed | exact `*` | array | Booth |
|---|---|---|---|
| ≤ 0.0 | −32% | −29% | **−57%** |
| ≤ 0.1 | −46% | −44% | **−57%** |
| ≤ 0.25 | −57% | −55% | **−63%** |

![task-level: increase in error rate vs area, all multipliers](img/booth_task_error.png)

## What it shows

1. **Exact Booth saves area but costs power.** At 8 bits it is 21% smaller than the baseline but draws 13% more power (and 27% more than the explicit array): the recoding and row-select logic switch a lot. The sky130 result repeats on Nangate45 (area about the same as the array, power about 15% higher). If power matters more than area, exact Booth is not the choice here.
2. **Booth with dropped rows is the best multiplier in this sweep.** At zero task-error increase it is −57% area and −39% power, against −29% and −28% for the best array or `*` configuration. At a 0.25-point budget it reaches −63% area.
3. **Part of that gain was asymmetric precision, and the next section tests it.** Dropping rows rounds only the weights, while `--in-w` narrowed both operands together, so this comparison favoured Booth. The Booth variant is still a good way to get that asymmetry cheaply.
4. **The same arithmetic can differ in power by more than in area.** Compare the exact-Booth and array rows above: a smaller area was a larger power.

## Fair comparison: separate operand widths (`--b-w`)

`--b-w` now sets the bits kept of the weights independently of `--in-w` (the activations), for every multiplier. The same MNIST CNN, sky130, 22-bit accumulators, 354 configs (activation width 8 to 5, weight width 8 to 2, 0 to 2 dropped columns or rows, truncating or rounding, `*`, array and Booth); the 117 best by (area, layer error) through the full task. Names read `i5x4`: 5-bit activations, 4-bit weights.

Best area for each task-error budget among configs with no overflow (baseline 4551 µm², 71.7 µW, exact int8 error 1.09%):

| Error increase allowed | `*` | array | Booth |
|---|---|---|---|
| ≤ 0.0 | −41% (`i6x5` rounded) | −39% (`i6x5` rounded) | **−58%** (`i5x8`, 2 rows dropped, rounded) |
| ≤ 0.1 | −46% (`i7x4` rounded) | −44% (`i5`, rounded) | **−59%** (`i6x5`, 1 row dropped) |
| ≤ 0.25 | −53% (`i5x4` rounded) | −50% (`i5x4` rounded) | **−63%** (`i5x7`, 2 rows dropped) |

With power for the finalists:

| Config | Area | Power | Error rate |
|---|---|---|---|
| array `i6x5`, rounded | −39% | −34% | 1.05% |
| `*` `i6x5`, rounded | −41% | −26% | 1.05% |
| array `i5x4`, rounded | −50% | −43% | 1.20% |
| `*` `i5x4`, rounded | −52% | −38% | 1.20% |
| **Booth `i5x8`, 2 rows dropped, rounded** | **−58%** | **−40%** | **1.03%** |
| Booth `i6x5`, 1 row dropped | −59% | −42% | 1.11% |
| **Booth `i5x7`, 2 rows dropped** | **−63%** | **−47%** | **1.22%** |

![task-level, separate operand widths](img/booth_asym_task_error.png)

- **Asymmetry explains part of the earlier gap, not all of it.** At zero error increase the best non-Booth multiplier improved from −29% area (symmetric) to −39% to −41% (separate widths: 6-bit activations, 5-bit weights). Booth with dropped rows is still ahead, at −58% area and −40% power, a margin of about 17 points of area. Weights rounded by dropping Booth rows are cheaper than the same precision reached by narrowing `b` in an array.
- **Power tells a different story from area for the plain multipliers.** The synthesis tool's `*` is slightly smaller than the explicit array but draws more power (for example −26% against −34% at `i6x5`).
- **Selection caveat.** Only the 117 configs on the best five (area, layer error) layers were run at the task level, which contains fewer array and `*` configs than Booth ones (18 and 23 against 76), so a still better array or `*` config outside that set cannot be ruled out.

## Booth and separate widths on Whisper-small

The Whisper-small encoder task of [case-whisper-small.md](case-whisper-small.md) (word error rate on 278 words of test speech; exact int8 WER 1.439%, one word is 0.36 points), 22-bit accumulators so nothing overflows. A layer-level sweep of 192 configs picked 18 candidates for the whole task, run one at a time. Baseline: 4551 µm², 112.0 µW.

| Config | Area | Power | WER |
|---|---|---|---|
| array `i6x4` (6-bit activations, 4-bit weights), rounded | −44.5% | −50.8% | 1.439 |
| Booth `i6x4`, rounded | −53.7% | −53.8% | 1.439 |
| **Booth `i6x8`, 2 rows dropped, rounded** | **−55.0%** | **−54.5%** | **1.439** |
| Booth `i7x8`, 2 rows dropped, rounded | −51.5% | −50.8% | 1.439 |
| Booth `i8`, 2 rows dropped | −51.0% | −48.5% | 1.439 |
| Booth `i8`, 1 row dropped | −36.0% | −32.6% | 1.079 |
| Booth `i8` exact | −20.6% | −17.1% | 1.439 |
| Booth `i6x3`, rounded | −58.4% | −59.6% | 83.5 (fails) |
| Booth `i6x5`, 1 row dropped, not rounded | −59.3% | −60.1% | 98.9 (fails) |

![Whisper task, Booth and separate widths](img/booth_whisper_wer.png)

- **Booth with separate widths is again the best, and the gain over the earlier Whisper recipe is large.** The earlier best (symmetric 6-bit rounded operands) saved −32% area and −38% power; 6-bit activations with roughly 4-bit weights (rounded, or 8-bit weights with 2 Booth rows dropped) save −54% to −55% of both with the same WER.
- **Weights tolerate about 4 bits here, 3 bits do not.** `i6x3` fails (83.5% WER) and truncating instead of rounding fails (98.9%), as before.
- **The array catches up on power, not on area.** At 6-bit activations and 4-bit weights the array saves nearly the same power as Booth (−50.8% against −53.8%) but 9 points less area.
- **Noise is one word.** The 6-bit by 5-bit configs (array, `*` and Booth alike) read 1.799, one word worse than the 6x4 ones at 1.439, and the two configs at 1.079 are one word better; none of these is a real difference.
- **Exact Booth is smaller and draws less power than the baseline here (−17%), whereas on MNIST it drew 13% more.** The baseline `*` multiplier itself draws 112 µW on these operands against 72 µW on MNIST, so how multipliers rank on power depends on the data stream, not just the circuit.

Limits for this section: the same small speech sample, 18 hand-picked candidates after a layer-level sweep (so an even better config may exist), only the encoder's weight matmuls on the PE, and pre-layout sky130 estimates.

## Limits

- One network, one dataset (MNIST is easy), one PE, pre-layout sky130 estimates; power from the sampled layer operands.
- Booth encodes the second operand `b`. If your tensors put activations there, results will differ; swap the matmul operands.

## Next

Approximate Booth encoders (not only dropped rows), running every array and `*` config at the task level rather than only a hand-picked few, and Booth on a vision model harder than MNIST.
