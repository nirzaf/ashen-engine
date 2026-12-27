"""Compare two renders of the same frame: SSIM, PSNR and a side-by-side sheet.

    .venv-linux/bin/python tools/filament/compare.py ASHEN.png FILAMENT.png --sheet out.png --label "halo, film"

SSIM is the Gaussian-window index of Wang et al. (2004) on BT.709 luma in sRGB values
(sigma 1.5, K1 0.01, K2 0.03), plus the mean over the R, G and B channels. These numbers
say how close the two pictures are, not which one looks better.
"""
import argparse, json
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter


def load(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float64)


def ssim(a, b, peak=255.0):
    c1, c2 = (0.01*peak)**2, (0.03*peak)**2
    f = lambda x: gaussian_filter(x, 1.5, truncate=3.5)
    ma, mb = f(a), f(b)
    va, vb, cov = f(a*a)-ma*ma, f(b*b)-mb*mb, f(a*b)-ma*mb
    s = ((2*ma*mb+c1)*(2*cov+c2))/((ma*ma+mb*mb+c1)*(va+vb+c2))
    return float(s.mean())


def psnr(a, b, peak=255.0):
    mse = float(((a-b)**2).mean())
    return float("inf") if mse == 0 else 10*np.log10(peak*peak/mse)


def luma(x):
    return x @ np.array([0.2126, 0.7152, 0.0722])


def measure(a, b):
    la, lb = luma(a), luma(b)
    return {"ssim_luma": round(ssim(la, lb), 4),
            "ssim_rgb": round(float(np.mean([ssim(a[..., c], b[..., c]) for c in range(3)])), 4),
            "psnr_db": round(psnr(a, b), 2),
            "mean_abs_levels": round(float(np.abs(a-b).mean()), 2),
            "luma_mean": [round(float(la.mean()), 1), round(float(lb.mean()), 1)]}


def sheet(a, b, labels, title, path):
    diff = np.clip(np.abs(a-b).mean(-1)*4, 0, 255)
    heat = np.stack([diff, diff*0.55, 255-diff], -1)*(diff[..., None] > 2) + (diff[..., None] <= 2)*20
    h, w = a.shape[:2]
    pad = 28
    img = Image.new("RGB", (w*3, h+pad), (18, 18, 18))
    for k, (pic, name) in enumerate(zip([a, b, heat], [*labels, "difference x4"])):
        img.paste(Image.fromarray(pic.clip(0, 255).astype(np.uint8)), (k*w, pad))
        ImageDraw.Draw(img).text((k*w+8, 8), name, fill=(230, 230, 230))
    if title:
        ImageDraw.Draw(img).text((w*3-8-6*len(title), 8), title, fill=(160, 160, 160))
    img.save(path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ashen")
    ap.add_argument("other")
    ap.add_argument("--sheet")
    ap.add_argument("--labels", default="Ashen OpenGL,Filament")
    ap.add_argument("--label", default="")
    a = ap.parse_args(argv)
    x, y = load(a.ashen), load(a.other)
    if x.shape != y.shape:
        raise SystemExit(f"Sizes differ: {x.shape} and {y.shape}")
    result = measure(x, y)
    if a.sheet:
        sheet(x, y, a.labels.split(","), a.label, a.sheet)
        result["sheet"] = a.sheet
    print(json.dumps(result))


if __name__ == "__main__":
    main()
