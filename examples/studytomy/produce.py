"""Render the Studytomy intro with the Ashen Linux renderer and composite titles and the logo reveal.

Run on Linux with the interpreter that ./run.sh setup installs, so the Linux renderer resolves:
  STUDYTOMY_LOGO=path/to/Logo.jpg STUDYTOMY_FONT=path/to/Inter-SemiBold.otf \
  .venv-linux/bin/python -I -B examples/studytomy/produce.py --size 4k --samples 2 --blur 2 --out takes/intro.mp4
Frames are numbered at 30 fps; --start and --end split the film between workers.
"""
import argparse
from functools import lru_cache
import os
from pathlib import Path
import sys
import time

ASHEN = Path(os.environ.get("ASHEN", Path(__file__).resolve().parents[2]))
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ASHEN / "linux"), str(ASHEN / "linux" / "lib"), str(ASHEN / "Ashen Bridge" / "Bridge"), str(ASHEN / "mac")]

import ready  # noqa: E402, F401
import gl  # noqa: E402
gl.install()
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFilter, ImageFont  # noqa: E402

from ashen_core import Renderer  # noqa: E402
from encode import write  # noqa: E402
from studio.direct import Script  # noqa: E402

FPS = 30
LOGO = Path(os.environ.get("STUDYTOMY_LOGO", HERE / "Logo.jpg"))
FONT = Path(os.environ.get("STUDYTOMY_FONT", HERE / "fonts" / "Inter-SemiBold.otf"))
ORANGE = np.array([242, 123, 31], float)
RED = np.array([213, 41, 39], float)
NAVY = np.array([1, 48, 76], float)
CUTS = (7.0, 16.0, 26.0, 36.0)
# Logo layout in the frame: 68% of the height, centred.
LOGO_HEIGHT = .68
# Rows of the logo artwork (fractions of its height) that hold each element.
BRAIN_ROWS, WORD_ROWS, TAG_ROWS = (0., .445), (.445, .86), (.86, 1.)


def smooth(x):
    x = min(max(x, 0.), 1.)
    return x * x * (3 - 2 * x)


def smoother(x):
    x = min(max(x, 0.), 1.)
    return x * x * x * (x * (6 * x - 15) + 10)


@lru_cache(None)
def logo_layers(w, h):
    """The logo scaled for this frame, split into brain, wordmark and tagline layers.

    Each layer is (rgb, alpha, x0, y0). Alpha is recovered against the logo's white
    ground, so compositing a layer over white reproduces the artwork exactly.
    """
    art = Image.open(LOGO).convert("RGB")
    lh = int(round(h * LOGO_HEIGHT))
    lw = int(round(art.width * lh / art.height))
    art = np.asarray(art.resize((lw, lh), Image.LANCZOS), float)
    x0, y0 = (w - lw) // 2, (h - lh) // 2
    alpha = np.clip(1 - art.min(axis=2) / 255., 0, 1)
    rgb = np.where(alpha[..., None] > 1e-3, (art - (1 - alpha[..., None]) * 255) / np.maximum(alpha[..., None], 1e-3), 0)
    rgb = np.clip(rgb, 0, 255)
    layers = {}
    for name, (r0, r1) in (("brain", BRAIN_ROWS), ("word", WORD_ROWS), ("tag", TAG_ROWS)):
        a = np.zeros_like(alpha)
        rows = slice(int(r0 * lh), int(r1 * lh))
        a[rows] = alpha[rows]
        layers[name] = (rgb, a, x0, y0)
    return layers


def over(frame, rgb, alpha, x0, y0, scale=1.0, dx=0., dy=0., anchor=None):
    """Alpha-composite a full-logo-sized layer onto the frame with optional scale and offset."""
    h, w = alpha.shape
    if scale != 1.0 or dx or dy:
        ax, ay = anchor if anchor else (w / 2, h / 2)
        img = Image.fromarray(np.dstack([rgb, alpha * 255]).astype(np.uint8), "RGBA")
        sw, sh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        img = img.resize((sw, sh), Image.LANCZOS)
        x0 = int(round(x0 + ax - ax * scale + dx))
        y0 = int(round(y0 + ay - ay * scale + dy))
        arr = np.asarray(img, float)
        rgb, alpha = arr[..., :3], arr[..., 3] / 255.
        h, w = alpha.shape
    fy0, fx0 = max(0, y0), max(0, x0)
    fy1, fx1 = min(frame.shape[0], y0 + h), min(frame.shape[1], x0 + w)
    if fy1 <= fy0 or fx1 <= fx0:
        return
    sub = (slice(fy0 - y0, fy1 - y0), slice(fx0 - x0, fx1 - x0))
    a = alpha[sub][..., None]
    frame[fy0:fy1, fx0:fx1] = frame[fy0:fy1, fx0:fx1] * (1 - a) + rgb[sub] * a


@lru_cache(None)
def font(size):
    return ImageFont.truetype(str(FONT), size)


@lru_cache(None)
def word_image(text, size, tracking):
    """White text with tracking on a transparent tile, plus a soft shadow tile."""
    f = font(size)
    widths = [f.getlength(c) for c in text]
    total = int(sum(widths) + tracking * (len(text) - 1)) + 8
    tile = Image.new("L", (total, int(size * 1.35)), 0)
    d = ImageDraw.Draw(tile)
    x = 4
    for c, cw in zip(text, widths):
        d.text((x, 0), c, font=f, fill=255)
        x += cw + tracking
    shadow = tile.filter(ImageFilter.GaussianBlur(size * .12))
    return np.asarray(tile, float) / 255, np.asarray(shadow, float) / 255


def put_text(frame, text, cx, cy, size, opacity, rise=0., color=(255, 255, 255), tracking=None):
    if opacity <= 0:
        return 0
    tracking = size * .04 if tracking is None else tracking
    mask, shadow = word_image(text, size, tracking)
    h, w = mask.shape
    x0, y0 = int(cx - w / 2), int(cy - h / 2 + rise)
    region = frame[y0:y0 + h, x0:x0 + w]
    region[:] = region * (1 - .55 * opacity * shadow[..., None])
    region[:] = region * (1 - opacity * mask[..., None]) + np.asarray(color, float) * opacity * mask[..., None]
    return w


def titles(frame, t):
    h, w = frame.shape[:2]
    s = h / 1080
    # Scene 3: Explore. Understand. Discover.
    if 19.8 < t < 25.8:
        words = ("Explore.", "Understand.", "Discover.")
        out = smooth((25.6 - t) / .6)
        size = int(70 * s)
        gap = 34 * s
        widths = [word_image(x, size, size * .04)[0].shape[1] for x in words]
        total = sum(widths) + gap * 2
        x = w / 2 - total / 2
        for k, (word, ww) in enumerate(zip(words, widths)):
            f = smooth((t - (20.0 + .75 * k)) / .55)
            put_text(frame, word, x + ww / 2, h * .15, size, f * out, rise=(1 - f) * 18 * s,
                     color=(255, 255, 255) if k != 2 else tuple(ORANGE))
            x += ww + gap
    # Scene 4: Personalised Learning
    if 28.2 < t < 35.2:
        f = smooth((t - 28.4) / .7) * smooth((35.0 - t) / .6)
        size = int(76 * s)
        put_text(frame, "Personalised Learning", w / 2, h * .17, size, f, rise=(1 - f) * -16 * s,
                 tracking=size * .06)
        line = smoother((t - 28.8) / .9) * smooth((35.0 - t) / .6)
        lw = int(260 * s * line)
        if lw > 2:
            y = int(h * .17 + 56 * s)
            frame[y:y + max(2, int(4 * s)), w // 2 - lw // 2:w // 2 + lw // 2] = ORANGE


@lru_cache(None)
def radial(w, h):
    y, x = np.mgrid[0:h, 0:w]
    r = np.hypot((x - w / 2) / (w / 2), (y - h / 2) / (h / 2))
    return np.clip(r / 1.4, 0, 1)[..., None]


def flash(frame, t):
    """Light bursts in brand orange and red that hide the cuts between scenes."""
    k = min(CUTS, key=lambda c: abs(c - t))
    x = (t - k) / .17
    strength = float(np.exp(-x * x))
    if strength < .01:
        return frame
    h, w = frame.shape[:2]
    r = radial(w, h)
    burst = ORANGE * (1 - r) + RED * r
    core = np.clip(1 - r * 1.6, 0, 1) * 255
    light = burst * .8 + core * .35
    return frame * (1 - .88 * strength) + light * strength


def reveal(frame, t):
    """The logo arrives in the flow: a sweep of orange light turns the scene white and the
    brain sculpture hands over to the brain symbol, then the wordmark and tagline follow."""
    if t < 49.2:
        return frame
    h, w = frame.shape[:2]
    layers = logo_layers(w, h)
    # The sweep edge moves left to right; everything behind it is pristine white.
    e = smoother((t - 49.3) / 1.25)
    edge = -.15 * w + 1.3 * w * e
    xs = np.arange(w)[None, :, None]
    white = np.clip((edge - xs) / (.05 * w), 0, 1)
    frame = frame * (1 - white) + 255 * white
    band = np.exp(-((xs - edge) / (.045 * w)) ** 2) * (1 - smooth((t - 50.5) / .3))
    glow = ORANGE * band + RED * np.exp(-((xs - edge + .06 * w) / (.05 * w)) ** 2) * .5 * (1 - smooth((t - 50.5) / .3))
    frame = np.clip(frame * (1 - .65 * band) + glow * .95, 0, 255)
    rgb, a, x0, y0 = layers["brain"]
    lw = a.shape[1]
    brain_x = x0 + lw * .5
    fb = smoother((edge - brain_x + .08 * w) / (.22 * w))
    push = 1 + .004 * max(0, t - 52.2)
    anchor = (lw / 2, a.shape[0] * .5)
    if fb > 0:
        over(frame, rgb, a * fb, x0, y0, scale=(1.05 - .05 * fb) * push, anchor=anchor)
    # Wordmark: a slanted wipe from left to right with a small rise.
    fw = smoother((t - 50.45) / 1.0)
    if fw > 0:
        rgb, a, x0, y0 = layers["word"]
        lh, lw = a.shape
        yy, xx = np.mgrid[0:lh, 0:lw]
        wipe_x = -.2 * lw + 1.45 * lw * fw
        m = np.clip((wipe_x - (xx + (yy - lh * .65) * .21)) / (.04 * lw), 0, 1)
        over(frame, rgb, a * m, x0, y0, scale=push, dy=(1 - fw) * 14 * h / 1080, anchor=anchor)
        if .02 < fw < .98 and 0 <= wipe_x <= lw:
            gx = int(x0 + wipe_x)
            band = np.exp(-((np.arange(w) - gx) / (.012 * w)) ** 2)[None, :, None]
            rows = slice(int(y0 + lh * WORD_ROWS[0]), int(y0 + lh * WORD_ROWS[1]))
            frame[rows] = np.clip(frame[rows] * (1 - .25 * band) + ORANGE * band * .3, 0, 255)
    ft = smoother((t - 51.45) / .9)
    if ft > 0:
        rgb, a, x0, y0 = layers["tag"]
        over(frame, rgb, a * ft, x0, y0, scale=push, dy=(1 - ft) * 10 * h / 1080, anchor=anchor)
    return frame


def composite(rgb, t):
    frame = np.asarray(rgb, np.float32).copy()
    titles(frame, t)
    frame = flash(frame, t)
    frame = reveal(frame, t)
    # A gentle fade in from black and a soft settle at the end.
    frame *= smooth(t / .8)
    return np.clip(frame + .5, 0, 255).astype(np.uint8)


SIZES = {"draft": (640, 360), "hd": (1280, 720), "full": (1920, 1080), "4k": (3840, 2160)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--size", default="full", choices=SIZES)
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=55 * FPS)
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--blur", type=int, default=1, help="Sub-frames per frame for a 180-degree shutter")
    p.add_argument("--quality", default="standard", choices=("standard", "high"),
                   help="high: film finish plus screen-space occlusion, reflections and bounce light")
    p.add_argument("--out", type=Path, required=True, help=".mp4 for a segment, or a folder for PNG stills")
    args = p.parse_args()
    w, h = SIZES[args.size]
    shot = Script(str(HERE / "studytomy_intro.py"))
    frames = range(args.start, args.end, args.step)
    shadow = 2048 if w >= 1920 else 1024
    started = time.perf_counter()
    high = args.quality == "high"
    options = dict(lighting="gi", gi_samples=4, subframes=max(4, args.blur), bloom=.085, detail=.16) if high else {}
    with Renderer(w, h, shadow, 1 if high else args.samples, source=shot.source, **options) as renderer:
        def draw(k):
            t = k / FPS
            if t >= 51.6:  # The logo covers the frame on white from here.
                return composite(np.full((h, w, 3), 255, np.uint8), t)
            if high:
                # One pose per subframe across a 180-degree shutter, combined by the renderer.
                n = options["subframes"]
                poses = (shot.frame(max(0., t + ((i + .5) / n - .5) * (.5 / FPS))) for i in range(n))
                return composite(renderer.submit(poses, t)().astype(np.float32), t)
            acc = None
            for i in range(args.blur):
                ts = t + (i / args.blur - .25) * (.5 / FPS) if args.blur > 1 else t
                scene, camera = shot.frame(max(0., ts))
                rgb = renderer.render(scene, camera).astype(np.float32)
                acc = rgb if acc is None else acc + rgb
            return composite(acc / args.blur, t)

        if args.out.suffix == ".mp4":
            def stream():
                for n, k in enumerate(frames):
                    yield draw(k)
                    if n % 30 == 0:
                        el = time.perf_counter() - started
                        print(f"{args.out.name}: frame {k} ({n + 1}/{len(frames)}) {el:.0f}s", flush=True)
            write(args.out, stream(), FPS, w, h)
        else:
            args.out.mkdir(parents=True, exist_ok=True)
            for k in frames:
                Image.fromarray(draw(k)).save(args.out / f"f{k:05d}.png")
    print(f"done {args.out} {len(frames)} frames in {time.perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
