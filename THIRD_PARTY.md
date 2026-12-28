# Third-party data, models and tools

macdse itself is Apache-2.0 (see `LICENSE`). This page lists everything else it bundles or that its examples and case studies download, with the license as stated by the source. Licenses were looked up from the sources named below on 2026-12-28; they can change, and this is not legal advice. Check the source before you redistribute anything.

## Bundled in this repository

| File | What | License | Notes |
|---|---|---|---|
| `macdse/data/digits.csv.gz` | UCI "Optical Recognition of Handwritten Digits" (E. Alpaydin, C. Kaynak), the 1797-image copy shipped with scikit-learn. DOI 10.24432/C50P49 | CC BY 4.0 (stated on the dataset's UCI page) | Attribution is given here and in the README. Unmodified apart from the file format. |
| `macdse/rtl/pe_ref.v` | The processing element of the author's TinyMAC chip, used as a reference | Apache-2.0 (the author's own) | |
| `docs/whisper_clips/*.txt` | Four short passages written for this project (the text behind the synthetic speech clips) | Apache-2.0 | The audio itself, made with the macOS `say` command, is not in the repository. |

## Downloaded by the examples (not bundled)

**Models** (weights are never committed; the examples read them from a folder you provide)

| Model | Used in | License | Source |
|---|---|---|---|
| Whisper-small (CTranslate2 conversion `Systran/faster-whisper-small`) | `docs/case-whisper-small.md`, `examples/whisper_*` | MIT (original Whisper by OpenAI is MIT) | huggingface.co/Systran/faster-whisper-small |
| GPT-2 small | `docs/case-gpt2.md`, `examples/gpt2_*` | MIT | huggingface.co/openai-community/gpt2 |
| wav2vec 2.0 base 960h | `docs/case-wav2vec2.md`, `examples/wav2vec2_*` | Apache-2.0 | huggingface.co/facebook/wav2vec2-base-960h |
| ESM-2 150M | `docs/case-esm2.md`, `examples/esm2_*` | MIT | huggingface.co/facebook/esm2_t30_150M_UR50D |

**Datasets**

| Data | Used in | License | Notes |
|---|---|---|---|
| MNIST (LeCun, Cortes, Burges) | `docs/case-mnist-cnn.md`, `docs/case-booth.md` | MIT as listed on the Hugging Face dataset card `ylecun/mnist`; the original site states no license | Cite LeCun et al., 1998. |
| CIFAR-10 (Krizhevsky) | `docs/case-cifar10.md` | none stated by the authors (Hugging Face lists "unknown") | Cite Krizhevsky, "Learning Multiple Layers of Features from Tiny Images", 2009. Downloaded from the official page and checked against its published MD5. |
| WikiText-2 (Merity et al.) | `docs/case-gpt2.md` | CC BY-SA 3.0 and GFDL (Hugging Face dataset card `Salesforce/wikitext`) | Share-alike applies to redistributed copies of the text. |
| UniProt Swiss-Prot sequences | `docs/case-esm2.md` | CC BY 4.0 (UniProt "License & disclaimer" page, last modified 2024-12-18) | Cite the UniProt Consortium. |
| Synthetic speech | `docs/case-whisper-small.md`, `docs/case-wav2vec2.md` | n/a | Generated locally with the macOS `say` command from the passages above; not redistributed. |

The result CSVs in `docs/` contain only configuration names and measured numbers, no dataset content.

## External tools (run as programs, not bundled or linked)

| Tool | License |
|---|---|
| Yosys | ISC |
| Icarus Verilog | GPL-2.0 (its output is not restricted) |
| OpenSTA | GPL-3.0 |
| SkyWater sky130 PDK (the Liberty file and cell models used in the case studies; CI fetches the Liberty file from the OpenSTA repository's test directory) | Apache-2.0 |

The Nangate45 Liberty file used locally for a cross-check came from an OpenROAD platform directory and is not bundled; check its terms before redistributing it. macdse generates simulation models from whichever Liberty file you give it and does not store them.

## Python packages

`numpy` (BSD-3-Clause) is required; `matplotlib` (Matplotlib license, PSF-based) for plots. The examples also use `tokenizers` (Apache-2.0) and `faster-whisper` (MIT, mel filters only), and the training scripts use `torch` (BSD-3-Clause). The numpy re-implementations of the models were written from the published architectures, using the Hugging Face `transformers` implementations (Apache-2.0) as the reference for layer definitions; no code was copied.
