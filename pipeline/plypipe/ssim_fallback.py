# Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
"""SSIM in plain PyTorch, standing in for the fused-ssim CUDA extension where it cannot be built.

Kaggle moved to CUDA 13 in November 2026 and fused-ssim no longer compiles against the training venv's torch cu124, so
gsplat's simple_trainer (which imports `from fused_ssim import fused_ssim` at module level) could not start there. This
module has the same call, `fused_ssim(img1, img2, padding="same", train=True)` on [B, C, H, W] images in 0..1, and
the same maths as fused-ssim and the original 3DGS: an 11x11 Gaussian window with sigma 1.5, C1 = 0.01^2,
C2 = 0.03^2, the mean of the SSIM map. "valid" crops the 5-pixel border instead of zero-padding it. It is slower than
the fused kernel (a few percent of a training step) and differentiable through autograd.
"""

from __future__ import annotations

_WIN = {}


def _window(channels: int, device, dtype):
    import torch
    key = (channels, device, dtype)
    if key not in _WIN:
        x = torch.arange(11, dtype=torch.float64) - 5
        g = torch.exp(-(x ** 2) / (2 * 1.5 ** 2))
        g = g / g.sum()
        w = (g[:, None] @ g[None, :]).to(device=device, dtype=dtype)
        _WIN[key] = w.expand(channels, 1, 11, 11).contiguous()
    return _WIN[key]


def fused_ssim(img1, img2, padding: str = "same", train: bool = True):
    import torch.nn.functional as F
    c = img1.shape[1]
    w = _window(c, img1.device, img1.dtype)
    pad = 5 if padding == "same" else 0
    conv = lambda t: F.conv2d(t, w, padding=pad, groups=c)
    mu1, mu2 = conv(img1), conv(img2)
    mu1_sq, mu2_sq, mu12 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    s1 = conv(img1 * img1) - mu1_sq
    s2 = conv(img2 * img2) - mu2_sq
    s12 = conv(img1 * img2) - mu12
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mu12 + c1) * (2 * s12 + c2)) / ((mu1_sq + mu2_sq + c1) * (s1 + s2 + c2))
    return m.mean()
