# Contributing

Thanks for helping. Bug reports, new task plugins, arithmetic variants and fixes are all useful.

## Set up

Python 3.9+ with `numpy` (and `matplotlib` for plots), plus [yosys](https://github.com/YosysHQ/yosys) and [Icarus Verilog](https://github.com/steveicarus/iverilog). OpenSTA is optional and only needed for `--power`.

```sh
git clone https://github.com/Prathik28/macdse && cd macdse
pip install -e .          # or: export PYTHONPATH=$PWD
```

## Run the tests

```sh
PYTHONPATH=. python -m unittest discover -s tests -v
```

Set `MACDSE_LIBERTY` to a Liberty file (for example a sky130 typical-corner file) to include the end-to-end sweep test, and `MACDSE_STA` to an OpenSTA binary to include the power flow.

## Checking a patch before pushing

`scripts/check_patch.sh PATCH [BASE]` applies a patch file (or checks a branch) on a scratch branch and checks authorship, AI-attribution text, private paths, secrets, large files and model weights, the changelog, and the tests, then prints PASS/WARN/FAIL. Set `EXPECTED_NAME` and `EXPECTED_EMAIL` if the author is not the default.

`python scripts/check_docs.py` (also run by the tests) checks that the numbers in the case-study tables match the result CSVs in `docs/`, that links and images resolve, and that the versions agree. If you change a result file, update the document that quotes it.

## Guidelines

- Keep the RTL, the Python model and the emulator in step: any new arithmetic option needs the same behaviour in `macdse/rtl/pe_param.v`, `macdse/model.py` and (for task runs) `macdse/emulate.py`, plus a test that compares them.
- Say what is exact and what is approximate. If a change is a statistical approximation, test and document how close it is.
- Report limits honestly in docs: small samples, pre-layout estimates and so on.
- Add a line to `CHANGELOG.md` for user-visible changes.

## Adding a task

A task is a class with a `run(matmul)` method (see `macdse/tasks.py` and `examples/digits_task.py`). If your task needs a large model, keep the model files out of the repository and document how to obtain them.
