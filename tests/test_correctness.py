"""Correctness of every CUDA code path against an fp64 PyTorch reference.

Covers:
  * the fused loss + gradient path (fused_ssim(...) with requires_grad),
    'same' and 'valid' padding;
  * the per-pixel map path with an arbitrary upstream gradient
    (FusedSSIMMap), with the derivative maps stored and recomputed;
  * inference (train=False);
  * 3D, including multi-channel volumes with partial tiles.

The store/recompute and fused-loss choices are read once per process from
FUSED_SSIM_STORE_INTERMEDIATES / FUSED_SSIM_FUSED_LOSS, so the checks are run
in one subprocess per setting.

Usage: python tests/test_correctness.py
"""
import math
import os
import subprocess
import sys

import torch
import torch.nn.functional as F

C1, C2 = 0.01 ** 2, 0.03 ** 2
TOL_MAP = 2e-4      # max abs error of the SSIM map (fp32 vs fp64)
TOL_GRAD = 1e-4     # max abs gradient error relative to max |gradient|
TOL_LOSS = 1e-5     # abs error of mean(SSIM)

SHAPES_2D = [(1, 1, 1, 1), (1, 1, 37, 53), (2, 3, 129, 257), (5, 1, 100, 100),
             (3, 2, 17, 600), (1, 3, 540, 960)]
SHAPES_3D = [(1, 1, 1, 1, 1), (1, 1, 37, 53, 41), (1, 2, 20, 70, 33), (2, 3, 16, 50, 40)]

CONFIGS = [{}, {"FUSED_SSIM_STORE_INTERMEDIATES": "0"}, {"FUSED_SSIM_STORE_INTERMEDIATES": "1"},
           {"FUSED_SSIM_FUSED_LOSS": "0"}]


def gauss_1d():
    g = torch.tensor([math.exp(-(x - 5) ** 2 / (2 * 1.5 ** 2)) for x in range(11)], dtype=torch.float64)
    return g / g.sum()


def ref_map(i1, i2):
    """fp64 SSIM map with zero padding, 2D (B, C, H, W) or 3D (B, C, D, H, W)."""
    ch, nd = i1.shape[1], i1.dim() - 2
    g = gauss_1d().to(i1.device)

    def blur(x):
        for axis in range(nd):
            shape = [1] * nd
            shape[axis] = 11
            w = g.view(1, 1, *shape).expand(ch, 1, *shape)
            pad = [0] * nd
            pad[axis] = 5
            x = (F.conv2d if nd == 2 else F.conv3d)(x, w, padding=tuple(pad), groups=ch)
        return x

    mu1, mu2 = blur(i1), blur(i2)
    s1 = blur(i1 * i1) - mu1 ** 2
    s2 = blur(i2 * i2) - mu2 ** 2
    s12 = blur(i1 * i2) - mu1 * mu2
    return ((2 * mu1 * mu2 + C1) * (2 * s12 + C2)) / ((mu1 ** 2 + mu2 ** 2 + C1) * (s1 + s2 + C2))


def crop(x):
    return x[(slice(None), slice(None)) + (slice(5, -5),) * (x.dim() - 2)]


def inputs(shape, seed):
    torch.manual_seed(seed)
    i1 = torch.rand(shape, device="cuda")
    i2 = (i1 + 0.2 * torch.randn_like(i1)).clamp(0, 1)
    return i1, i2


def rel(a, b):
    return ((a.double() - b).abs().max() / b.abs().max().clamp_min(1e-30)).item()


class Checker:
    """Prints each check and remembers the failures."""

    def __init__(self):
        self.failures = []

    def expect(self, name, error, tolerance):
        passed = error <= tolerance
        print(f"  {'ok' if passed else 'FAIL':4} {name}: {error:.2e}")
        if not passed:
            self.failures.append(name)


def reference_loss(img1, img2, padding="same"):
    """fp64 mean SSIM and its gradient with respect to img1."""
    img1 = img1.double().requires_grad_(True)
    ssim_map = ref_map(img1, img2.double())
    loss = (crop(ssim_map) if padding == "valid" else ssim_map).mean()
    loss.backward()
    return loss.item(), img1.grad


def check_loss_2d(checker, img1, img2, padding):
    from fused_ssim import fused_ssim
    ref_loss, ref_grad = reference_loss(img1, img2, padding)
    name = f"{tuple(img1.shape)} {padding}"

    param = img1.clone().requires_grad_(True)
    loss = fused_ssim(param, img2, padding)
    loss.backward()
    checker.expect(f"{name} loss", abs(loss.item() - ref_loss), TOL_LOSS)
    checker.expect(f"{name} loss grad", rel(param.grad, ref_grad), TOL_GRAD)

    with torch.no_grad():
        inference = fused_ssim(img1, img2, padding, train=False)
    checker.expect(f"{name} inference", abs(inference.item() - ref_loss), TOL_LOSS)


def check_map_2d(checker, img1, img2):
    """Per-pixel SSIM map with an arbitrary upstream gradient."""
    from fused_ssim import FusedSSIMMap
    upstream = torch.randn_like(img1)
    ref_img1 = img1.double().requires_grad_(True)
    ref = ref_map(ref_img1, img2.double())
    (ref * upstream.double()).sum().backward()

    param = img1.clone().requires_grad_(True)
    ssim_map = FusedSSIMMap.apply(C1, C2, param, img2, "same", True, 2)
    (ssim_map * upstream).sum().backward()
    name = f"{tuple(img1.shape)}"
    checker.expect(f"{name} map", (ssim_map.double() - ref).abs().max().item(), TOL_MAP)
    checker.expect(f"{name} map grad", rel(param.grad, ref_img1.grad), TOL_GRAD)


def check_loss_3d(checker, img1, img2):
    from fused_ssim import fused_ssim3d
    ref_loss, ref_grad = reference_loss(img1, img2)
    param = img1.clone().requires_grad_(True)
    loss = fused_ssim3d(param, img2)
    loss.backward()
    name = f"3D {tuple(img1.shape)}"
    checker.expect(f"{name} loss", abs(loss.item() - ref_loss), TOL_LOSS)
    checker.expect(f"{name} loss grad", rel(param.grad, ref_grad), TOL_GRAD)


def worker():
    """Runs all checks with the settings of this process; returns the exit code."""
    checker = Checker()
    for shape in SHAPES_2D:
        img1, img2 = inputs(shape, seed=0)
        check_loss_2d(checker, img1, img2, "same")
        if min(shape[2:]) > 10:
            check_loss_2d(checker, img1, img2, "valid")
        check_map_2d(checker, img1, img2)
    for shape in SHAPES_3D:
        check_loss_3d(checker, *inputs(shape, seed=1))
    return 1 if checker.failures else 0


def main():
    if not torch.cuda.is_available():
        print("CUDA not available; nothing to test.")
        return 0
    print("GPU:", torch.cuda.get_device_name())
    failed = []
    for cfg in CONFIGS:
        print("config:", cfg or "default")
        r = subprocess.run([sys.executable, __file__, "--worker"], env={**os.environ, **cfg})
        if r.returncode != 0:
            failed.append(cfg)
    print("FAILED:" if failed else "all passed", *failed)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(worker() if "--worker" in sys.argv else main())
