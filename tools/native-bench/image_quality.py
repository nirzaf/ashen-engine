"""Compare two rendered images: pixel differences, PSNR and SSIM.

    .venv-linux/bin/python -I -B tools/native-bench/image_quality.py A.png B.png [--json]

SSIM is computed on 8-bit luma (BT.601) with an 11-pixel Gaussian window (sigma 1.5), the usual constants, as in
Wang et al. 2004. PSNR is over all colour channels at 8 bits. Uses numpy, scipy and Pillow from the engine's own
runtime.
"""
import argparse
import json
import math
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


def load(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float64)


def ssim(a, b):
    luma = lambda x: x @ np.array([0.299, 0.587, 0.114])
    x, y = luma(a), luma(b)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    blur = lambda z: gaussian_filter(z, 1.5, truncate=3.5)
    mx, my = blur(x), blur(y)
    sxx, syy, sxy = blur(x * x) - mx * mx, blur(y * y) - my * my, blur(x * y) - mx * my
    m = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
    return float(m.mean())


def compare(path_a, path_b):
    a, b = load(path_a), load(path_b)
    if a.shape != b.shape:
        return {"same_size": False, "a": list(a.shape), "b": list(b.shape)}
    d = np.abs(a - b)
    mse = float((d ** 2).mean())
    return {
        "same_size": True,
        "size": [a.shape[1], a.shape[0]],
        "identical": bool(d.max() == 0),
        "differing_pixels": int(np.count_nonzero(d.max(axis=2))),
        "max_abs": int(d.max()),
        "mean_abs": round(float(d.mean()), 6),
        "psnr_db": None if mse == 0 else round(10 * math.log10(255 ** 2 / mse), 3),
        "ssim": round(ssim(a, b), 6),
        "mean_rgb_a": [round(v, 3) for v in a.reshape(-1, 3).mean(0)],
        "mean_rgb_b": [round(v, 3) for v in b.reshape(-1, 3).mean(0)],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--json", action="store_true")
    a = p.parse_args()
    r = compare(a.a, a.b)
    print(json.dumps(r) if a.json else json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
