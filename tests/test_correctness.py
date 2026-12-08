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


def worker():
    from fused_ssim import fused_ssim, fused_ssim3d, FusedSSIMMap
    failures = []

    def expect(name, err, tol):
        status = "ok" if err <= tol else "FAIL"
        print(f"  {status:4} {name}: {err:.2e}")
        if err > tol:
            failures.append(name)

    for shape in SHAPES_2D:
        i1, i2 = inputs(shape, 0)
        for padding in ("same", "valid"):
            if padding == "valid" and min(shape[2:]) <= 10:
                continue
            d1 = i1.double().requires_grad_(True)
            ref = ref_map(d1, i2.double())
            ref_loss = (crop(ref) if padding == "valid" else ref).mean()
            ref_loss.backward()

            p = i1.clone().requires_grad_(True)
            loss = fused_ssim(p, i2, padding)
            loss.backward()
            expect(f"{shape} {padding} loss", abs(loss.item() - ref_loss.item()), TOL_LOSS)
            expect(f"{shape} {padding} loss grad", rel(p.grad, d1.grad), TOL_GRAD)
            with torch.no_grad():
                inf = fused_ssim(i1, i2, padding, train=False)
            expect(f"{shape} {padding} inference", abs(inf.item() - ref_loss.item()), TOL_LOSS)

        # per-pixel map with an arbitrary upstream gradient
        g = torch.randn(shape, device="cuda")
        d1 = i1.double().requires_grad_(True)
        ref = ref_map(d1, i2.double())
        (ref * g.double()).sum().backward()
        p = i1.clone().requires_grad_(True)
        m = FusedSSIMMap.apply(C1, C2, p, i2, "same", True, 2)
        (m * g).sum().backward()
        expect(f"{shape} map", (m.double() - ref).abs().max().item(), TOL_MAP)
        expect(f"{shape} map grad", rel(p.grad, d1.grad), TOL_GRAD)

    for shape in SHAPES_3D:
        i1, i2 = inputs(shape, 1)
        d1 = i1.double().requires_grad_(True)
        ref_loss = ref_map(d1, i2.double()).mean()
        ref_loss.backward()
        p = i1.clone().requires_grad_(True)
        loss = fused_ssim3d(p, i2)
        loss.backward()
        expect(f"3D {shape} loss", abs(loss.item() - ref_loss.item()), TOL_LOSS)
        expect(f"3D {shape} loss grad", rel(p.grad, d1.grad), TOL_GRAD)

    return 1 if failures else 0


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
