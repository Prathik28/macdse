# SPDX-License-Identifier: Apache-2.0
"""Template: export the int8 matmul operands of your own PyTorch model for `macdse sweep`.

    from export_template import export_linear_layers
    export_linear_layers(model, example_batch, "my_layers.npz")
    # then:  macdse sweep --workload my_layers.npz --liberty cells.lib --out run

Every nn.Linear gets one entry: A_<name> [rows, K] are sampled input activations quantized to int8
(one scale per row, the scheme that worked best on the language models), B_<name> [K, M] are the
weights quantized to int8 (one scale per output channel). Convolutions are not handled here: turn them
into matrix products first (im2col, see examples/mnist_cnn_task.py). Run this on the SAME quantization
scheme you would deploy; macdse measures the arithmetic, not the quantizer.

Run this file directly for a self-contained demo with a small random network (needs torch).
"""
import numpy as np


def export_linear_layers(model, batch, out, rows=256, cols=256, seed=0, per_token=True):
    import torch
    rng = np.random.default_rng(seed)
    arrs, hooks = {}, []

    def make_hook(name):
        def hook(module, inputs, output):
            x = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).cpu().numpy().astype(np.float64)
            w = module.weight.detach().cpu().numpy().T.astype(np.float64)          # [K, M]
            sa = (np.maximum(np.abs(x).max(1, keepdims=True), 1e-12) if per_token
                  else np.percentile(np.abs(x), 99.99)) / 127
            sb = np.maximum(np.abs(w).max(0), 1e-12) / 127
            ri = rng.choice(len(x), min(rows, len(x)), replace=False)
            ci = rng.choice(w.shape[1], min(cols, w.shape[1]), replace=False)
            key = name.replace(".", "_")
            a = x[ri] / (sa[ri] if per_token else sa)
            arrs["A_" + key] = np.clip(np.round(a), -127, 127).astype(np.int8)
            arrs["B_" + key] = np.clip(np.round(w[:, ci] / sb[ci]), -127, 127).astype(np.int8)
        return hook

    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            hooks.append(module.register_forward_hook(make_hook(name or "linear")))
    model.eval()
    with torch.no_grad():
        model(batch)
    for h in hooks:
        h.remove()
    if not arrs:
        raise ValueError("the model has no nn.Linear layers")
    np.savez(out, **arrs)
    for k in sorted(arrs):
        if k.startswith("A_"):
            print(k[2:], "A", arrs[k].shape, "B", arrs["B_" + k[2:]].shape)


if __name__ == "__main__":
    import torch
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(64, 128), torch.nn.ReLU(), torch.nn.Linear(128, 64), torch.nn.ReLU(), torch.nn.Linear(64, 10))
    export_linear_layers(net, torch.randn(512, 64), "demo_layers.npz")
