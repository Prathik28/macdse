# SPDX-License-Identifier: Apache-2.0
"""Smallest example of a macdse task: the bundled digits MLP, scored by error rate.

    macdse eval-task RUN_DIR --task examples/digits_task.py:DigitsErrorRate

A task calls `matmul(name, A, B)` wherever the hardware does an int8 matmul
and does everything else itself (here: ReLU, requantization, argmax).
"""
import numpy as np
from macdse import workloads
from macdse.tasks import Task


class DigitsErrorRate(Task):
    name = "digits-mlp error rate"
    score_label = "error rate (%)"
    budgets = (0.1, 0.3, 0.5, 1.0)

    def __init__(self, seeds="3"):
        self.models = workloads.DigitsWorkload(seeds=int(seeds)).models

    def run(self, matmul):
        wrong = total = 0
        for m in self.models:
            a1 = matmul("l1", m["xte"], m["w1"])
            h = np.clip(np.round(np.maximum(0, a1 + m["b1"]) * m["r"]), 0, 127).astype(np.int64)
            a2 = matmul("l2", h, m["w2"])
            wrong += int(((a2 + m["b2"]).argmax(1) != m["yte"]).sum())
            total += len(m["yte"])
        return dict(score=100.0 * wrong / total, images=total)
