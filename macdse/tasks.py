# SPDX-License-Identifier: Apache-2.0
"""Task-level loss: judge a PE arithmetic by what it does to a whole task
(for example the word error rate of a speech model), not just to one matmul.

A task is a Python class with a `run(matmul)` method. It performs the full task
and calls `matmul(name, A, B)` wherever the hardware would do an int8 matmul
(A [N,K] and B [K,M] already quantized to the int8 range, returned as an int64
[N,M] array of integer dot products, not scaled). `matmul` is the exact int8
product for the baseline and the fast PE emulator (macdse.emulate) for every
config, so the same task code gives both. `run` returns a dict with a `score`
(lower is better, e.g. WER in percent) and any extra numbers.

    class MyTask(macdse.tasks.Task):
        name = "my-task"
        score_label = "WER (%)"
        budgets = (0.5, 1.0, 2.0)        # allowed score increase vs exact int8
        def run(self, matmul):
            ...
            return dict(score=wer)

Load it with  --task path/to/file.py:MyTask  (and --task-arg key=value for
constructor arguments).
"""
import importlib, importlib.util, os, sys


class Task:
    name = "task"
    score_label = "score"
    budgets = (0.5, 1.0, 2.0, 5.0)

    def run(self, matmul):
        raise NotImplementedError


def load_task(spec, args=None):
    """spec: 'path/to/file.py:Class' or 'package.module:Class'."""
    if ":" not in spec:
        raise ValueError("task must look like path/to/file.py:ClassName or package.module:ClassName")
    mod, cls = spec.rsplit(":", 1)
    if mod.endswith(".py") or os.path.isfile(mod):
        sp = importlib.util.spec_from_file_location("macdse_task_" + os.path.basename(mod)[:-3], mod)
        m = importlib.util.module_from_spec(sp)
        sys.modules[sp.name] = m
        sp.loader.exec_module(m)
    else:
        m = importlib.import_module(mod)
    kwargs = dict(a.split("=", 1) for a in (args or []))
    return getattr(m, cls)(**kwargs)
