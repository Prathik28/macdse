#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Writes example.npz in the format `macdse sweep --workload` expects.

Replace A and B with your own int8 tensors:
  A [N, K]  one row per input vector (activations, already quantized to int8)
  B [K, M]  one column per output channel (weights, already quantized to int8)
Each (row, column) pair is one K-term dot product through the PE.
Here: the first layer of the bundled digits network, to show the shape.
"""
import sys
import numpy as np
from macdse import workloads

wl = workloads.DigitsWorkload(seeds=1)
m = wl.models[0]
np.savez(sys.argv[1] if len(sys.argv) > 1 else "example.npz",
         A=m["xte"].astype(np.int8), B=m["w1"].astype(np.int8))
print("A", m["xte"].shape, "B", m["w1"].shape)
