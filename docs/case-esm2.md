# Case study: a protein language model (ESM-2 150M) on macdse

A protein language model: the same transformer design as GPT-2, trained on protein sequences (chains of amino acids written as letters) to predict hidden residues. Researchers use what such models learn to predict protein structure, function and the effect of mutations. The score here is **masked-residue perplexity** (lower is better): hide 15% of the residues of each sequence and measure how surprised the model is by the true ones.

## Setup

- **Model:** ESM-2 150M (`facebook/esm2_t30_150M_UR50D`; 30 layers, width 640, rotary position embeddings), `model.safetensors` (595,257,706 bytes) plus `config.json` and `vocab.txt` from Hugging Face, re-implemented in numpy (`examples/esm2_np.py`). The model files are not stored in this repository.
- **Data:** 200 reviewed (Swiss-Prot) protein sequences of length 80 to 200 from the UniProt REST service (48.7 KB); the task uses the first 80, with a fixed 15% of residues masked: 1690 masked residues. Float perplexity **8.23**, masked-residue accuracy 34.3% (guessing would give 5%; perplexity 20 to 33). Swiss-Prot proteins are very likely in the model's training data, so these perplexities are optimistic.
- **Task:** `examples/esm2_mlm_task.py` runs all 182 weight matmuls (q, k, v, output, up and down projection in 30 blocks, the LM head's dense layer and the tied decoder) through the PE emulator; attention scores, norms and activations stay in float. Activations one scale per token, weights per output channel. Exact int8 perplexity **8.258** (accuracy 34.7%); one scale per tensor gives 8.876.
- **Sweep:** 314 layer-level configs (activation width 8 to 5, weight width 8 to 3, 0 to 2 dropped columns or rows, truncating or rounding, `*`, array and Booth, 22-bit accumulators); the 65 best by (area, layer error) through the whole task (about a minute each); power for 12 finalists. sky130 hd, 20 MHz, pre-layout. Baseline: 4551 µm², 123.0 µW.

## Results

Exact int8 perplexity 8.258. Increase is in perplexity points.

| Config | Area | Power | Perplexity |
|---|---|---|---|
| exact Booth, 8-bit | −20.6% | −20.3% | 8.258 (+0.00) |
| **Booth, 7-bit weights (`i8x7`)** | **−25.0%** | **−25.9%** | **8.247 (−0.01)** |
| Booth, 6-bit weights, rounded | −32.3% | −32.4% | 8.406 (+0.15) |
| `*`, 6-bit weights, rounded | −22.8% | −26.5% | 8.406 (+0.15) |
| Booth, 8-bit, 1 row dropped | −36.0% | −34.8% | 8.398 (+0.14) |
| **Booth, 5-bit weights, rounded** | **−38.9%** | **−41.1%** | **8.507 (+0.25)** |
| `*`, 5-bit weights, rounded | −33.6% | −35.0% | 8.507 (+0.25) |
| Booth, 4-bit weights, rounded | −49.6% | −49.1% | 9.315 (+1.06) |
| Booth, 7-bit activations, 8-bit weights | −24.3% | −25.8% | 8.734 (+0.48) |
| Booth, 7-bit operands, 1 row dropped | −44.0% | −44.9% | 9.052 (+0.79) |
| default baseline (20-bit accumulator) | 0 | 0 | 8.461 (+0.20) |

![task-level: increase in perplexity vs area](img/esm2_task_ppl.png)

## What it shows

1. **A protein language model tolerates much more than GPT-2.** Weights can go to 7 bits at no cost (−25% area and power) and to 5 bits for +0.25 points (3%), at −39% area and −41% power with a Booth multiplier. GPT-2 lost at least 11% from any lossy change. The tolerance is for the weights; the activations are the more sensitive operand here too (7-bit activations cost +0.48, 6-bit about +1.8), as on GPT-2 and CIFAR-10.
2. **The cheap layer-level sweep was most reliable here:** rank correlation 0.96 with the task-level increase, the highest of any model so far (0.54 on wav2vec 2.0, 0.91 on GPT-2).
3. **Outlier activations are milder than in GPT-2.** One scale per tensor costs +0.62 (8.876 against 8.258), where GPT-2's perplexity doubled.
4. **The default 20-bit accumulator costs 0.20 points** through overflows on about 5 outputs in 100 million outputs; the report flags it, and a 22-bit accumulator removes it.
5. **Booth is the smallest and lowest-power at every budget** among multipliers of the same accuracy here, by 5 to 16 points of area over `*`.

## Limits

- 80 sequences and 1690 masked residues from Swiss-Prot, which the model has probably seen in training, so absolute perplexities are optimistic; differences between configs are the point.
- Perplexity on masked residues is a proxy. It does not measure a downstream use such as structure or mutation-effect prediction.
- The 150M model only; larger ESM-2 models (up to 15B) may have stronger outliers.
- Pre-layout sky130 estimates for one PE; power from sampled layer operands.

## Reproduce

```sh
# MODEL_DIR holds model.safetensors, config.json, vocab.txt; FASTA is a protein FASTA file
python examples/esm2_mlm_task.py export MODEL_DIR FASTA layers.npz
macdse sweep --workload layers.npz --liberty cells.lib --in-w 8,7,6,5 --b-w 8,7,6,5,4,3 --trunc 0,1,2 --acc-w 22 --round 0,1 --mul 0,1,2 --out run
macdse eval-task run --task examples/esm2_mlm_task.py:Esm2MaskedPerplexity --task-arg model_dir=MODEL_DIR --task-arg fasta=FASTA --fronts 3 --jobs 2
```
