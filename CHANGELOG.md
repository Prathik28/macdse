# Changelog

## 0.1.8 (2026-12-28)

- `THIRD_PARTY.md`: licenses of the bundled data and of every model, dataset and tool the examples use, looked up from their sources (closes the open question on the UCI digits license: CC BY 4.0).
- `docs/tutorial.md` (15-minute walkthrough, every command verified in a fresh environment) and `examples/export_template.py` (export the int8 operands of your own PyTorch model).
- `docs/summary.md` with a table and chart across the six models, regenerated from the result CSVs by `scripts/make_summary.py`.
- `scripts/check_patch.sh`: apply and check a patch or branch (authorship, AI text, private paths, secrets, large files, changelog, tests).
- `scripts/check_docs.py` (run by the tests): checks that the numbers in the case-study tables match the result CSVs, that links and images resolve, and that versions agree.

## 0.1.7 (2026-12-28)

- ESM-2 150M protein language model task and case study (`examples/esm2_np.py`, `examples/esm2_mlm_task.py`, `docs/case-esm2.md`): masked-residue perplexity with all 182 weight matmuls on the PE. A protein model tolerates weight narrowing far better than GPT-2 (7-bit weights free at -25% area; 5-bit weights +3% perplexity at -39% area and -41% power with Booth); the layer-level sweep ranked configs best here (rank correlation 0.96).
- `read_safetensors` can skip non-float tensors (`skip_other=True`).

## 0.1.6 (2026-12-27)

- wav2vec 2.0 base word-error-rate task and case study (`examples/wav2vec2_np.py`, `examples/wav2vec2_wer_task.py`, `docs/case-wav2vec2.md`): weights must stay at 8 bits while activations can drop to 6 (Booth, rounded: -26% area and -27% power at the exact-int8 WER); the default 20-bit accumulator overflows on about 5 outputs in 100 million and costs 11.5 WER points; the cheap layer-level sweep is a weaker guide on this model. Exposes the need for per-layer widths.

## 0.1.5 (2026-12-27)

- GPT-2 small perplexity task and case study (`examples/gpt2_np.py`, `examples/gpt2_ppl_task.py`, `docs/case-gpt2.md`): a language model tolerates the least of the models tried (only exact Booth is free; any lossy config costs at least 11% perplexity), and activation scaling per token rather than per tensor halves exact int8's perplexity.

## 0.1.4 (2026-12-27)

- CIFAR-10 CNN example task and case study (`examples/train_cifar_cnn.py`, `examples/cifar_cnn_task.py`, `docs/case-cifar10.md`): a harder vision task tolerates less (about -23% to -28% area at no loss, against about -55% on MNIST and Whisper); Booth keeps its area lead but not its power lead.
- Overflow percentages in task reports no longer round tiny values to 0.0000%.

## 0.1.3 (2026-12-27)

- Whisper-small word-error-rate results for Booth multipliers and separate operand widths (`docs/case-booth.md`, `docs/case-whisper-small.md`): on a Booth multiplier, 6-bit activations with about 4-bit weights keep the exact-int8 WER at about -54% area and power.

## 0.1.2 (2026-12-27)

- Separate operand widths: `--b-w` sets the bits kept of operand `b` independently of `--in-w` (operand `a`), through the RTL (`B_W`), model, emulator, synthesis and reports. Names show `i8x4`. Symmetric configs are unchanged (old CSVs load as before).
- Radix-4 Booth multipliers in the sweep (`--mul 2`): exact Booth, and an approximate variant that drops its lowest rows (`--trunc` counts rows). RTL, Python model and emulator are bit-exact with each other (tested), so Booth configs also run in task-level checks. Case study: `docs/case-booth.md` (on the MNIST CNN, exact Booth is smaller but draws more power; Booth with dropped rows reaches -57% area and -39% power at no loss of accuracy, largely through asymmetric weight precision).

## 0.1.1 (2026-12-27)

- Example task and case study for a small MNIST CNN (`examples/train_mnist_cnn.py`, `examples/mnist_cnn_task.py`, `docs/case-mnist-cnn.md`): convolutions as im2col matmuls through the same emulator.
- Reports now warn when the baseline's 20-bit accumulator is narrower than the workload needs (layer-level and task-level).

## 0.1.0 (2026-12-27)

First release.

**Sweeps**
- Parameterized PE (`macdse/rtl/pe_param.v`) and a bit-accurate Python model: operand width, partial-product truncation (Baugh-Wooley array), accumulator width, wrap or saturate, product shift, and round-to-nearest.
- `macdse sweep`: area with yosys + abc against any Liberty file; quality loss on your int8 tensors (`.npz`, one or many matmuls) or the bundled digits network; CSV, Pareto plot and markdown report with the best config inside each loss budget.
- `--power`: gate-level simulation of the mapped netlist and OpenSTA power. Cell simulation models are generated from the Liberty file, so no vendor Verilog models are needed.
- `--refine DIR` (power only for the finalists of a cheap sweep) and `--only` (run named configs).
- Every config is checked: RTL against the model, and with `--power` the synthesized netlist against the model on every cycle.

**Task-level checks**
- `macdse eval-task`: run a whole task through the PE arithmetic with a fast emulator (exact for operand width, rounding, array truncation and wrapping accumulators; statistical for the product shift; sequential recomputation for saturating outputs). A task is a small Python class (`macdse/tasks.py`).
- Per-config checkpoints, `--append`, accumulator overflow counts, and a check of how well the cheap layer-level loss predicts the task score.

**Examples and case studies**
- `examples/`: digits task, Whisper-small export and word-error-rate task (numpy encoder and decoder checked against faster-whisper).
- `docs/`: a TinyMAC PE study and a Whisper-small encoder case study (6-bit rounded operands with a 20-bit accumulator keep the exact-int8 word error rate on the test sample).

**Known limits**
- Area is yosys + abc, not post-route. Power is zero-delay gate-level simulation: no glitch power, no wire capacitance, one PE rather than an array.
- The bundled workloads are small; layer-level loss is not task accuracy.
