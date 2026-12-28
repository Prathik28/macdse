# macdse

[![CI](https://github.com/Prathik28/macdse/actions/workflows/ci.yml/badge.svg)](https://github.com/Prathik28/macdse/actions/workflows/ci.yml) [![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

**Arithmetic design-space exploration for MAC / PE datapaths, using only open tools.**

AI accelerators spend most of their area and energy in multiply-accumulate (MAC) units, and the arithmetic inside them (multiplier precision, partial-product truncation, accumulator width, saturation) is a design choice with a large payoff. Choosing it well needs the three-way trade-off between **area, power and task quality** measured together on *your* data. macdse automates that loop:

1. it generates the PE variants (a parameterized Verilog PE plus a bit-accurate Python model),
2. synthesizes each with **yosys + abc** against **any Liberty file** for area,
3. measures task loss by running **your tensors** through the exact arithmetic of each variant,
4. optionally simulates the mapped netlist on your operand stream and gets power from **OpenSTA**,
5. checks every variant against the model (RTL and gate level), and writes a CSV, a Pareto plot and a short markdown report with the best config inside each loss budget.

It runs on a laptop; a 17-config sweep with power takes about 30 seconds on 4 cores.

![example run](docs/img/example_run.png)

## Example result

On a small quantized digit classifier (sky130 hd, typical corner, 20 MHz), narrowing the multiplier and accumulator together gave, versus an exact int8 multiplier with a 20-bit accumulator:

| Config | Area | Power | Accuracy drop |
|---|---|---|---|
| 7-bit operands, truncate 4, shifted 15-bit accumulator | −41% | −39% | 0.00 pt |
| 6-bit operands, truncate 2, 17-bit accumulator | −47% | −43% | 0.13 pt |
| 6-bit operands, truncate 4, 17-bit accumulator | −55% | −51% | 0.36 pt |

The full study, with method and limits, is in [docs/study-tinymac-pe.md](docs/study-tinymac-pe.md).

**Testing on a real model.** On Whisper-small's encoder ([docs/case-whisper-small.md](docs/case-whisper-small.md)) the digits picks fail (their accumulators overflow). A task-level check (word error rate on 278 words of test speech) showed 6-bit rounded operands with a 20-bit accumulator keep the exact-int8 WER at about −32% area and −38% power, while truncating instead of rounding, or a 19-bit accumulator on 6-bit operands, did not hold up. Sampled layers understated the accumulator width (19 bits sampled, 20 needed). A second case study ([docs/case-mnist-cnn.md](docs/case-mnist-cnn.md), a small CNN) found 5-bit rounded operands within two images of exact int8 at −44% area, and that the default baseline accumulator itself overflows on that network. Radix-4 Booth multipliers and separate operand widths are in the sweep too ([docs/case-booth.md](docs/case-booth.md)); on Whisper-small, a Booth multiplier with 6-bit activations and about 4-bit weights keeps the word error rate at about −54% area and power. A harder vision task, CIFAR-10 ([docs/case-cifar10.md](docs/case-cifar10.md)), tolerates much less (about −23% to −28% area at no loss). A language model (GPT-2 small, [docs/case-gpt2.md](docs/case-gpt2.md)) tolerates the least: only exact arithmetic is free. A second speech model, wav2vec 2.0 ([docs/case-wav2vec2.md](docs/case-wav2vec2.md)), is fragile in the opposite direction: weights must stay at 8 bits, activations can drop to 6. A protein language model (ESM-2 150M, [docs/case-esm2.md](docs/case-esm2.md)) tolerates much more weight narrowing than GPT-2. Picks are workload-specific: run the tool on your own tensors and use `eval-task` for the decision.

## Quick start

New here? [docs/tutorial.md](docs/tutorial.md) walks through it in 15 minutes, and [docs/summary.md](docs/summary.md) compares what was found across six models.

Requirements: Python 3.9+, `numpy`, [yosys](https://github.com/YosysHQ/yosys), [Icarus Verilog](https://github.com/steveicarus/iverilog); `matplotlib` for plots; [OpenSTA](https://github.com/The-OpenROAD-Project/OpenSTA) for power. Any Liberty (`.lib`) file works.

```sh
pip install -e .            # or: export PYTHONPATH=$PWD
macdse check-tools
macdse sweep --liberty path/to/cells_tt.lib --out run1                      # area + loss
macdse sweep --liberty path/to/cells_tt.lib --out run1 --power --sta /path/to/sta   # + power
```

Power is the slow step (about 15 s per config on large dot products). Sweep area and loss first, then run power on the finalists only: `macdse sweep ... --refine run1 --power --out run1_power`.

Outputs in `run1/`: `results.csv` (every config), `report.md`, `pareto.png`, `meta.json`. `macdse report run1` rebuilds the report and plot from the CSV.

Tool paths are found on `PATH`, or via `--yosys/--iverilog/--vvp/--sta`, or `MACDSE_YOSYS`, `MACDSE_IVERILOG`, `MACDSE_VVP`, `MACDSE_STA`.

### Use your own workload

```sh
python examples/make_example_npz.py my.npz       # shows the format
macdse sweep --workload my.npz --liberty cells.lib --power --out run2
```

`my.npz` holds int8 arrays `A` with shape `[N, K]` (activations, one dot product per row and column) and `B` with shape `[K, M]` (weights). For several matmuls (for example one per layer) use pairs `A_<name>` and `B_<name>`; `examples/export_whisper_small.py` shows how to export them from a real model. Loss is the RMS error of the dot-product outputs in percent of the exact outputs, averaged over the matmuls (per-matmul errors are in the CSV). That is a **layer-level** error, which is stricter than task accuracy: a 25% output error can still classify well. For task-level loss, add a workload class in `macdse/workloads.py` (it needs `evaluate`, `stream`, `loss_label`, `budgets`; the digits workload is the template).

### Choose the design points

```sh
macdse sweep ... --preset quick                          # 17 configs
macdse sweep ... --in-w 8,7,6,5 --trunc 0,2,4,6 --pshift 0,2,4 --acc-w 13,15,17,20 --sat 0,1
```

| Knob | Meaning |
|---|---|
| `--in-w` | bits kept of operand `a` (top bits of the int8), the activations in the bundled tasks |
| `--b-w` | bits kept of operand `b`, the weights; `0` (default) means the same as `--in-w`. `--in-w 8 --b-w 4,3` gives 8-bit activations with 4 or 3-bit weights. Names print as `i8x4` (a bits x b bits) |
| `--trunc` | multiplier approximation: for the array (`--mul 1`) the number of low partial-product columns dropped (with constant compensation); for Booth (`--mul 2`) the number of lowest radix-4 rows dropped |
| `--acc-w` | accumulator width |
| `--sat` | `0` wrap, `1` saturate |
| `--pshift` | right-shift each product before accumulating, so the accumulator can be narrower |
| `--round` | `1` round to nearest instead of truncating (operands, product shift); on real data truncation is biased and costs a lot of accuracy |
| `--mul` | `1` explicit Baugh-Wooley array (default), `0` the synthesis tool's `*`, `2` radix-4 Booth (exact, or with its lowest rows dropped via `--trunc`); e.g. `--mul 0,1,2` compares all three |

The baseline is always included: exact int8 multiplier, 20-bit wrapping accumulator.

## Task-level loss on large models

Layer-level error says little about whether a model still works, and running every multiply of a large network through the cycle model is far too slow. `macdse eval-task` runs the **whole task** (for example the word error rate of a speech model) on the best configs of a finished sweep, using a fast emulator instead of the cycle model:

```sh
macdse sweep --workload my.npz --liberty cells.lib --out run1                  # cheap: area + layer loss
macdse eval-task run1 --task examples/whisper_wer_task.py:WhisperEncoderWER \
    --task-arg model_dir=... --task-arg clips_dir=... --names "cfgA,cfgB"       # expensive: the real task
```

You supply a small Python class (`macdse/tasks.py`; `examples/digits_task.py` is the 25-line template) that runs your task and calls `matmul(name, A, B)` wherever the hardware would do an int8 matmul. `eval-task` gives it the exact int8 product for the baseline and the emulator for each config, then writes `task_results.csv`, `task_report.md` (best config within each score budget, and how well the cheap layer-level loss predicts the task score) and `task_pareto.png`. Results are saved after every config, and `--append` runs only the missing ones.

The emulator (`macdse/emulate.py`) uses BLAS matmuls: **exact** for operand width, rounding, array truncation and wrapping accumulators; **statistical** for the product shift; **exact sequential recomputation** for outputs that could saturate, up to a cap. It is cross-checked against the cycle model in the tests (the digits task gives identical scores through both paths). The exact status of each config is in the code, not assumed.

## How power is measured, and why it works with any library

The mapped netlist is simulated in Icarus Verilog on a cycle stream built from your operands. The simulator needs a model of every standard cell, and vendor libraries often ship none in a form open tools accept, so macdse **generates functional Verilog models directly from the Liberty `function` and `ff` groups** of the cells the netlist actually uses (`macdse/libmodel.py`). The simulation dumps a VCD and OpenSTA's `report_power` reads it. Supported cells are combinational cells and flip-flops with optional asynchronous clear/preset; latches and tri-state cells are rejected with an error. You can instead pass `--cell-models file.v`.

## What is checked

- The Verilog PE matches the Python model on random vectors, for every config (`rtl_mismatch` column); the baseline also matches the original TinyMAC PE.
- With `--power`, the synthesized netlist is simulated and compared to the model on every cycle (`gl_mismatch`). A synthesis or model-generation bug shows up as a non-zero count rather than a silent wrong number.
- Cross-validation: power from the generated models and from the official SkyWater models agree within about 1% on the same designs.
- Unit and end-to-end tests: `PYTHONPATH=. python -m unittest discover -s tests -v` (set `MACDSE_LIBERTY` to run the end-to-end test).

## Limits

- **Area** is yosys + abc, not post-route. Individual points move by 1 to 2% with abc noise.
- **Power** is zero-delay gate-level simulation with pin capacitance only: no glitch power, no wire capacitance, one corner, one clock rate. Treat absolute numbers as pre-layout estimates; relative comparisons are more reliable.
- **One PE**, not a full array; SPI, control and clock tree overhead are not included, so real percentages are smaller.
- **Quality is measured on the workload you give it.** The bundled digits network is small (UCI 8x8 digits, not MNIST); differences of a few test images are noise, and the report says how big one image is.
- The explored space is operand width, partial-product truncation, accumulator width, saturation, a product shift and rounding. Booth encoding, approximate compressors and per-layer widths are not covered yet.
- Layer-level loss is not task accuracy; use `eval-task` for the decision. Task checks are slow (about a minute per config for Whisper-small) and need enough memory for the model; run them one config at a time on a small machine.

## Roadmap

- More task plugins (a vision model, a language model); activation-by-activation matmuls inside attention.
- Other approximate multipliers; Booth radix-4 variants.
- A `labels` field in the npz format for task-level loss; per-layer settings.
- A systolic-array wrapper to include dataflow and interconnect overhead.
- Post-route area and timing through OpenROAD/OpenLane for the chosen point.
- Glitch-aware power (unit-delay or SDF-annotated simulation).

## Contributing

Issues and pull requests are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md). Release notes are in [CHANGELOG.md](CHANGELOG.md).

## License

Apache-2.0. Third-party data, models and tools, with their licenses, are listed in [THIRD_PARTY.md](THIRD_PARTY.md). `macdse/data/digits.csv.gz` is the UCI "Optical Recognition of Handwritten Digits" test set (E. Alpaydin, C. Kaynak; CC BY 4.0), as shipped with scikit-learn. `macdse/rtl/pe_ref.v` is the TinyMAC PE.
