# macdse in 15 minutes

By the end you will have run a sweep, read its report, pointed it at your own model, checked a whole task, and know the traps that cost earlier case studies the most time. Every command below was run on a fresh environment. Times are for a laptop.

## 1. Install (3 minutes)

You need Python 3.9+, [yosys](https://github.com/YosysHQ/yosys) and [Icarus Verilog](https://github.com/steveicarus/iverilog). On macOS: `brew install yosys icarus-verilog`; on Debian or Ubuntu: `sudo apt install yosys iverilog`.

```sh
git clone https://github.com/Prathik28/macdse && cd macdse
python3 -m venv .venv && . .venv/bin/activate
pip install -e . matplotlib
macdse check-tools          # yosys and iverilog must be found; "sta" (OpenSTA) is only needed for power
```

## 2. A standard-cell library (1 minute)

macdse synthesizes against any Liberty (`.lib`) file. A free one:

```sh
git clone --depth 1 https://github.com/The-OpenROAD-Project/OpenSTA /tmp/opensta
export LIB=/tmp/opensta/test/sky130hd/sky130_fd_sc_hd__tt_025C_1v80.lib
```

## 3. Your first sweep (1 minute)

The bundled workload is a small digit classifier, so nothing needs downloading:

```sh
macdse sweep --liberty $LIB --preset quick --out run1
```

It synthesizes 17 arithmetic variants of one multiply-accumulate unit (operand width, dropped partial products, accumulator width, wrap or saturate), checks each against a Python model, and scores them on the network. It prints, and writes to `run1/`:

- `results.csv`: one row per config, with area, the loss on the workload, and the checks (`rtl_mismatch` must be 0).
- `report.md`: the best config inside each loss budget, the Pareto front, what was checked, and the limits.
- `pareto.png`: loss against area, with the best configs circled.

The top of `report.md` looks like this:

```
- Loss = accuracy drop (percentage points). Configs: 17.
- Note: 3 trained network(s), 1347 test images in total: one image is 0.07 points, so loss differences of a few images are noise.
- The largest exact dot product in this workload needs 17 signed accumulator bits. ...
- Baseline (exact int8 multiplier, 20-bit wrapping accumulator): 4551 µm².

| Loss budget | Config | Area | Loss |
| ≤ 0.1 | `i8 T4 p0 a17 wrap` | -20.4% | 0.074 |
| ≤ 1.0 | `i6 T4 p0 a17 wrap` | -54.7% | 0.668 |
```

Config names read as: `i6` 6-bit activations (`i6x4` would add 4-bit weights), `T4` four partial-product columns dropped, `p0` no product shift, `a17` a 17-bit accumulator, `wrap` or `sat`, and the suffixes `rnd` (rounding instead of truncating), `bth` (radix-4 Booth multiplier) and `ex` (the synthesis tool's `*`).

## 4. Point it at your own model (5 minutes)

macdse needs the int8 operands of your model's matmuls, not the model: a `.npz` with, for each matmul, `A_<name>` of shape `[rows, K]` (input activations) and `B_<name>` of shape `[K, M]` (weights), both already quantized to the int8 range. To see the format, write the bundled example:

```sh
python examples/make_example_npz.py my.npz
macdse sweep --workload my.npz --liberty $LIB --preset quick --out run2
```

For your own PyTorch model, `examples/export_template.py` hooks every `nn.Linear`, samples its inputs and quantizes them:

```python
import sys; sys.path.insert(0, "examples")
from export_template import export_linear_layers
export_linear_layers(model, example_batch, "my_layers.npz")      # prints one line per layer
```

```sh
macdse sweep --workload my_layers.npz --liberty $LIB --out run3
```

The loss for such a workload is the error of the matmul outputs against exact int8 products, in percent. It is **not** task accuracy; use section 5 for that. Convolutions must be turned into matrix products first (see `examples/mnist_cnn_task.py`). Quantize the way you would deploy: macdse measures the arithmetic, not the quantizer.

## 5. Check a whole task (3 minutes)

Layer error is cheap but only a guide (its rank correlation with the task result ranged from 0.54 to 0.96 across the case studies). `eval-task` runs your whole task through a fast emulator of the PE for the best configs of a finished sweep. A task is a short class whose `run(matmul)` does the real work and calls `matmul(name, A, B)` wherever the hardware would do an int8 matmul; `examples/digits_task.py` is the 25-line template:

```sh
macdse eval-task run1 --task examples/digits_task.py:DigitsErrorRate --fronts 2
```

```
- Score: error rate (%) (lower is better). Exact int8 baseline: **2.079**; images 1347.

| Budget | Config | Area | Layer loss | Score | Increase |
| ≤ 0.1 | `i8 T4 p0 a17 wrap` | -20.4% | 0.07 | 2.153 | +0.074 |
```

It writes `task_results.csv`, `task_report.md` and `task_pareto.png` into the same folder, saves progress after every config, and `--append` resumes. Long runs can go on a bigger machine: pass `--names "cfgA,cfgB"` to run just the configs you care about.

## 6. Power (optional)

With [OpenSTA](https://github.com/The-OpenROAD-Project/OpenSTA) built, add `--power --sta /path/to/sta`. The mapped netlist is simulated on your operand stream and OpenSTA reports power. Power is slower, so sweep area and loss first and then measure only the finalists: `macdse sweep ... --refine run1 --power --sta ... --out run1_power`.

## Traps worth knowing

- **Accumulator width.** The report prints the width your workload needs and warns when the baseline's 20 bits are too narrow. Overflow is rare and brutal: on wav2vec 2.0 about 5 outputs in 100 million cost 11.5 points of word error rate. Size it from the whole model, not a sample of layers.
- **Activation scaling.** One scale per tensor can double a language model's perplexity because of outlier activations; one scale per row (token) fixed it. Use the scheme you will deploy.
- **Rounding.** Dropping bits by truncation instead of rounding failed on most models. Try `--round 0,1`.
- **Narrow operands are not symmetric.** `--in-w` and `--b-w` set the activation and weight widths separately, and models differ in which one limits them (see [summary](summary.md)).
- **Noise.** A small test set makes small differences meaningless; the report says how big one image or word is.
- **Estimates.** Area is yosys and abc, power is zero-delay simulation, both before layout and for one PE, not an array. Trust rankings more than absolute numbers.

## Where next

[Summary across models](summary.md) · case studies in this folder (`case-*.md`, each with exact reproduce commands) · [CONTRIBUTING](../CONTRIBUTING.md) · `macdse sweep --help`.
