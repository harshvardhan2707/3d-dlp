"""Check that paste_patches matches spatial_transform in output and gradients, and time both.

usage: python scripts/check_fast_paste.py
"""
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.util_func import paste_patches, spatial_transform

device = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(0)
n, c, p, size = 96, 4, 8, 64


def run(fast, inputs, weight):
    leaves = [t.detach().clone().requires_grad_() for t in inputs]
    if fast:
        out = paste_patches(*leaves, (size,) * 3)
    else:
        out = spatial_transform(*leaves, (n, c, size, size, size), inverse=True, padding_mode='border')
    (out * weight).sum().backward()
    return [out.detach()] + [t.grad for t in leaves]


inputs = (torch.randn(n, c, p, p, p, device=device), torch.rand(n, 3, device=device) * 2 - 1, torch.rand(n, 3, device=device) * .5 + .02)
weight = torch.randn(n, c, size, size, size, device=device)
for name, a, b in zip(('output', 'patch gradient', 'position gradient', 'scale gradient'), run(True, inputs, weight), run(False, inputs, weight)):
    gap = float((a - b).norm() / b.norm())
    print(f'{name}: relative gap {gap:.1e}')
    assert gap < 1e-3
for name, fast in (('spatial_transform', False), ('paste_patches', True)):
    for i in range(15):
        if i == 5:
            torch.cuda.synchronize() if device == 'cuda' else None
            start = time.perf_counter()
        run(fast, inputs, weight)
    torch.cuda.synchronize() if device == 'cuda' else None
    print(f'{name}: {(time.perf_counter() - start) * 100:.1f} ms forward and backward for {n} slots on {device}')
