# Case study: a small CIFAR-10 CNN on macdse

A harder vision task than [MNIST](case-mnist-cnn.md): colour images, a network that reaches only about 83% accuracy, and so a task where arithmetic errors are much more visible. It runs the same flow: layer-level sweep, then the whole task for the best candidates, then power for the finalists.

## Setup

- **Data:** CIFAR-10 (50,000 training and 10,000 test images). The official python-version archive `cifar-10-python.tar.gz` (170,498,071 bytes, from `cs.toronto.edu/~kriz/cifar.html`) matched its published MD5 checksum; the batches were read with a restricted unpickler, and neither the data nor the trained weights are stored in this repository.
- **Model:** `examples/train_cifar_cnn.py` (needs torch): conv3x3 3→32, pool, conv3x3 32→64, pool, conv3x3 64→128, pool, fully connected 2048→256 and 256→10, no batch norm, trained 16 epochs with flips and shifts. Float test accuracy 83.24%, error 16.76% (the numpy re-implementation reproduces this exactly). Exact int8 error on all 10,000 images: 16.79%.
- **Task:** `examples/cifar_cnn_task.py` runs all five weight layers (convolutions as im2col matmuls, K = 27, 288, 576, 2048, 256) through the PE emulator on the **first 5000 test images** (exact int8 error 17.20% on that subset; one image is 0.02 points). Activations int8 per tensor per batch, weights int8 per output channel.
- **Sweep:** 354 configs at the layer level (activation width 8 to 5, weight width 8 to 2, 0 to 2 dropped columns or rows, truncating or rounding, `*`, array and Booth, 22-bit accumulators); the 135 best by (area, layer error) through the whole task; power for 16 finalists (sky130 hd, 20 MHz, pre-layout). Baseline: 4551 µm², 87.0 µW.

## Results

| Config | Area | Power | Error rate (exact int8: 17.20%) |
|---|---|---|---|
| exact Booth, 8-bit | −21% | +1% | 17.20 |
| `*` `i6x8` (6-bit activations, 8-bit weights), rounded | −23% | −28% | 17.24 (+0.04) |
| array `i6x8`, rounded | −19% | −22% | 17.24 (+0.04) |
| Booth `i6x8`, rounded | −28% | −10% | 17.24 (+0.04) |
| `*` `i5x8`, rounded | −34% | −36% | 17.46 (+0.26) |
| array `i6x5`, rounded | −39% | −36% | 18.04 (+0.84) |
| Booth `i7x4`, rounded | −51% | −37% | 17.96 (+0.76) |
| array `i6x4`, rounded | −45% | −43% | 18.38 (+1.18) |
| Booth `i6x4`, rounded | −54% | −42% | 18.38 (+1.18) |
| array `i5x4`, rounded | −50% | −46% | 19.26 (+2.06) |
| Booth `i5x8`, 2 rows dropped, rounded | −58% | −46% | 21.04 (+3.84) |

Best area for each error budget among configs with no overflow:

| Error increase allowed | `*` | array | Booth |
|---|---|---|---|
| ≤ 0.25 | −23% | −19% | **−28%** |
| ≤ 1.0 | −46% | −39% | **−51%** |
| ≤ 2.0 | −48% | −45% | **−54%** |

![task-level: increase in error rate vs area](img/cifar_task_error.png)

## What it shows

1. **CIFAR-10 tolerates much less than MNIST or Whisper.** At about no loss (+0.04 points) the best saving is −23% to −28% area, against −55% on MNIST and Whisper at no loss. Getting to −50% costs 0.8 to 2 points of error, and 5-bit activations with 4-bit weights cost 2 points. The harder the task, the closer the arithmetic has to stay to int8.
2. **Activations matter more than weights here.** 8-bit weights with 5 or 6-bit activations stay within 0.26 points; 4-bit weights cost 0.8 to 1.2 points even with 7 or 6-bit activations. On Whisper and MNIST it was the other way round.
3. **Booth's area lead shrinks, and its power lead disappears.** Booth is still the smallest at every budget (by about 5 to 12 points of area), but at the same widths the array or the synthesis tool's `*` draws as little or less power: at `i6x8` Booth saves 10% power against 22% to 28%. Choose by area or by power, since the best multiplier differs.
4. **A near-zero baseline overflow.** The default 20-bit accumulator overflows on about 4 outputs in 10 million, enough to change the baseline's error from 17.20% to 17.30% (5 images); the report warns about it and the picks use a 22-bit accumulator.

## Limits

- 5000 of the 10,000 test images, one small network (83% accuracy, not a state-of-the-art model), pre-layout sky130 estimates for one PE. Differences under about 0.1 points are a few images.
- Only the five weight layers use the PE arithmetic; pooling, ReLU and the argmax are float.
- Power for the finalists comes from sampled layer operands, and only 16 configs were measured.

## Reproduce

```sh
python examples/train_cifar_cnn.py cifar10.npz cifar_cnn.npz --epochs 16     # needs torch
python examples/cifar_cnn_task.py export cifar_cnn.npz layers.npz
macdse sweep --workload layers.npz --liberty cells.lib --in-w 8,7,6,5 --b-w 8,7,6,5,4,3,2 --trunc 0,1,2 --acc-w 22 --round 0,1 --mul 0,1,2 --out run
macdse eval-task run --task examples/cifar_cnn_task.py:CifarCnnErrorRate --task-arg model=cifar_cnn.npz --task-arg images=5000 --fronts 5 --jobs 3
```
