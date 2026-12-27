# Case study: GPT-2 small on macdse

A language model: the workload most accelerator effort goes to, and the least forgiving of the models tried so far. The score is perplexity on WikiText-2 text (lower is better).

## Setup

- **Model:** GPT-2 small (124M parameters), `model.safetensors` (548,105,171 bytes; SHA-256 matches the published hash) and `tokenizer.json` from `huggingface.co/openai-community/gpt2`, read with a small numpy-only safetensors reader and re-implemented in numpy (`examples/gpt2_np.py`). The model files are not stored in this repository.
- **Text:** the WikiText-2 raw test set (4,358 rows, 1.29 MB) from the Hugging Face datasets server. The task scores the first 3072 tokens as 12 independent windows of 256 tokens. This is a short context, so the perplexities are higher than the usual 1024-token figures; only the differences between configs matter. Float perplexity 44.53; a coherent greedy sample ("The capital of France is the capital of the French Republic…") confirms the numpy model works.
- **Task:** `examples/gpt2_ppl_task.py` runs all 48 weight matmuls (QKV, attention output, MLP up and down projection in 12 blocks) through the PE emulator. The output head (tied to the embeddings) and the attention score matmuls stay in float.
- **Sweep:** 314 layer-level configs (activation width 8 to 5, weight width 8 to 3, 0 to 2 dropped columns or rows, truncating or rounding, `*`, array and Booth, 22-bit accumulators); the 72 best by (area, layer error) through the whole task (about 15 s each); power for 11 finalists. sky130 hd, 20 MHz, pre-layout. Baseline: 4551 µm², 127.0 µW.

## Results

Exact int8 perplexity **44.69** (float 44.53). Increase is in perplexity points.

| Config | Area | Power | Perplexity |
|---|---|---|---|
| exact Booth, 8-bit | −20.6% | −21.3% | 44.69 (+0.00) |
| array, 8-bit | −0.7% | −9.4% | 44.69 (+0.00) |
| `*`, 8-bit, 22-bit accumulator | +6.1% | +3.9% | 44.69 (+0.00) |
| Booth `i8x7` (8-bit activations, 7-bit weights), rounded | −21.4% | −23.9% | 49.61 (+4.92) |
| Booth `i8x6`, rounded | −32.3% | −33.5% | 50.02 (+5.33) |
| `*` `i8x6`, rounded | −22.8% | −27.6% | 50.02 (+5.33) |
| Booth `i8x5`, rounded | −38.9% | −42.0% | 55.04 (+10.35) |
| Booth `i8x4`, rounded | −49.6% | −50.0% | 67.28 (+22.59) |
| `*` `i7x8` (7-bit activations), rounded | −12.0% | −18.9% | 74.92 (+30.23) |
| 8-bit activations, 6-bit weights, 2 Booth rows dropped | −63.0% | n/a | 6458 (collapses) |

![task-level: increase in perplexity vs area](img/gpt2_task_ppl.png)

## What it shows

1. **A language model tolerates the least.** The only savings with no perplexity cost are the exact-arithmetic ones: exact Booth at −21% area and −21% power. Every lossy config costs at least 4.9 points (11%). Compare −55% at no loss on MNIST and Whisper, and −23% to −28% on CIFAR-10.
2. **Activations are the bottleneck here, weights the second.** Cutting the activations to 7 bits costs 30 points; cutting the weights to 7 bits costs 4.9, to 5 bits 10, to 4 bits 23. This is the opposite order to MNIST and Whisper, where weights tolerated far less precision than activations.
3. **How activations are scaled matters more than any arithmetic choice.** With one scale per tensor (what the vision and speech tasks used), exact int8 perplexity doubles to 86.2, because GPT-2 has a few huge outlier activations. One scale per token brings it to 44.69, within 0.16 of float. The task therefore defaults to per-token scaling, which is a hardware cost on top of the multiplier arithmetic. Any other tensor-level scheme would change these numbers.
4. **The cheap layer-level sweep ranked configs well** (rank correlation 0.91 with the task-level increase), but the task check was needed to see where the line is.
5. **Booth's area and power lead holds on the lossless end:** exact Booth is 20 points smaller than the `*` baseline at the same perplexity; at 6-bit weights it is 10 points smaller than `*` with the same perplexity.

## Limits

- GPT-2 small (124M) on 3072 tokens of one dataset with a short context; larger models usually have worse outliers, so tolerances are probably tighter there.
- The output head and attention scores stay in float; a full-integer pipeline would add error.
- Activation scaling is per token and dynamic; static or per-tensor schemes behave differently (see item 3).
- Area and power are pre-layout sky130 estimates for one PE; the power stream comes from sampled layer operands.

## Reproduce

```sh
# files: model.safetensors and tokenizer.json from openai-community/gpt2 in MODEL_DIR, and a plain-text file TEXT
python examples/gpt2_ppl_task.py export MODEL_DIR TEXT layers.npz
macdse sweep --workload layers.npz --liberty cells.lib --in-w 8,7,6,5 --b-w 8,7,6,5,4,3 --trunc 0,1,2 --acc-w 22 --round 0,1 --mul 0,1,2 --out run
macdse eval-task run --task examples/gpt2_ppl_task.py:Gpt2Perplexity --task-arg model_dir=MODEL_DIR --task-arg text=TEXT --fronts 3 --jobs 2
```
