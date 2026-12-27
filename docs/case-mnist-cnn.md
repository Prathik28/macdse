# Case study: a small MNIST CNN on macdse

A second model type for the tool: a convolutional network, where the matmuls are convolutions turned into matrix products (im2col) with very different shapes, and where the whole task can be run at the task level for every candidate because it is small.

## Setup

- **Model:** a CNN trained here on MNIST for 5 epochs (`examples/train_mnist_cnn.py`): conv3x3 1→16, pool, conv3x3 16→32, pool, conv3x3 32→64, fully connected 3136→128 and 128→10. Float test error 1.08% (numpy re-implementation matches the PyTorch result exactly).
- **Data:** the MNIST handwritten digits, 10,000 test images, from the public `ossci-datasets` mirror (4 files, about 11 MB, checked by their idx magic numbers and counts). The data and trained weights are not stored in this repository.
- **Quantization:** int8, activations per tensor (99.99th percentile, per batch of 1000 images), weights per output channel; pooling, ReLU and argmax in float. Exact int8 error rate: **1.09%**.
- **Matmul shapes (rows x K x outputs):** conv1 K=9, conv2 K=144, conv3 K=288, fc1 K=3136, fc2 K=128.
- **Layer-level sweep:** 697 configs on a sample of each layer's operands (`examples/mnist_cnn_task.py export`).
- **Task-level check:** the 61 configs on the first four Pareto layers of (area, layer error) were run through all five layers on all 10,000 images (`examples/mnist_cnn_task.py:MnistCnnErrorRate`), about 40 s per config. Power (sky130 hd, 20 MHz) for the picks.

## Results

Baseline: 4553 µm², 71.7 µW. One image is 0.01 points, so differences of a handful of images (0.05) are noise.

| Config | Area | Power | Error rate | Overflowing outputs |
|---|---|---|---|---|
| exact int8 products | | | 1.09% | |
| 6-bit rounded operands, 20-bit acc | −29% | −28% | 1.01% | 0 |
| 5-bit rounded operands, 18-bit acc, shift 4 | −44% | −39% | 1.11% (+0.02) | 0 |
| 4-bit rounded operands, 18-bit acc, shift 4 | −54% | −47% | 1.23% (+0.14) | 0 |
| 7-bit operands (truncated), 20-bit acc, shift 2 | −22% | −25% | 1.18% | 0 |
| 8-bit, truncate 2 columns, shift 4, rounded, 18-bit acc | −6% | −19% | 1.08% | 0 |
| 4-bit operands truncated instead of rounded | −58% | n/a | 25.6% | 0 |
| 4 or 5-bit operands with truncated multiplier columns | −60% to −69% | n/a | about 89% | 0 |

Full list: `mnist_cnn_task_report.md` and `mnist_cnn_task_results.csv`; layer-level sweep `mnist_cnn_layer_sweep.csv`; power `mnist_cnn_power.csv`.

![task-level: increase in error rate vs area](img/mnist_task_error.png)

## What it shows

1. **This CNN tolerates 4 to 5 bit operands if they are rounded.** 5-bit rounded operands keep the error rate to within two images of exact int8 at −44% area and −39% power; 4-bit rounded adds 0.14 points at −54% area and −47% power. The same rounding lesson as Whisper holds: truncating instead of rounding at 4 bits gives 25.6% error, and dropping multiplier columns at 5 bits or fewer destroys the model (about 89%).
2. **The cliff is again at a layer error of roughly 10 to 30%.** 4-bit rounded has an 8% layer-level error and works; 4-bit truncated has 33% and does not. Whisper's boundary lay between 9% and 18%. The layer-level sweep ranked the configs well against the task result (rank correlation 0.85).
3. **The default baseline overflows on this network.** The fully connected layer (K=3136) needs 21 accumulator bits, so the baseline's 20-bit accumulator overflows on 0.005% of outputs. Its error rate (1.04%) differs from exact int8 (1.09%) by five images by chance, not by being better. The tool now prints a warning in this case instead of silently treating the baseline as exact (it already measured the overflow).
4. **A different network again moved the required accumulator width** (21 bits here, 20 for the Whisper encoder, 17 for the digits MLP). The accumulator hint printed in every report is what catches it.
5. **Convolutions needed no special handling:** the im2col matrix products go through the same PE emulator, and the emulator results are exact for these configs (wrapping accumulators, rounded and truncated operands).

## Limits

- One small network and one easy dataset: MNIST is saturated, so almost everything works until the arithmetic is badly wrong. A harder dataset (CIFAR-10, ImageNet) would probably shift the cliff.
- Only the five weight layers use the PE arithmetic; pooling, ReLU and the argmax are float. Activations are quantized dynamically per batch.
- Area and power are pre-layout sky130 estimates for one PE (see the README); power for the 4-bit and 5-bit configs used the sampled layer operands as the input stream.
- Shift configs use the statistical shift model in the emulator. For the 4, 5, 6 and 7-bit rows the shift only drops bits that are already zero, so those are exact; only the 8-bit shift-4 row depends on the approximation.

## Reproduce

```sh
python examples/train_mnist_cnn.py MNIST_DIR mnist_cnn.npz            # needs torch
python examples/mnist_cnn_task.py export mnist_cnn.npz layers.npz
macdse sweep --workload layers.npz --liberty cells.lib --in-w 8,7,6,5,4 --trunc 0,2,4 --pshift 0,2,4 --acc-w 16,18,20,22 --sat 0,1 --round 0,1 --out run
macdse eval-task run --task examples/mnist_cnn_task.py:MnistCnnErrorRate --task-arg model=mnist_cnn.npz --fronts 4 --jobs 3
```
