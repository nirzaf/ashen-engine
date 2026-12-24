"""Build the visual regression report. See docs/render-benchmarks.md.

Run with ./run.sh script to exercise the encoder from the current checkout.
Each video's PSNR and SSIM use its own PNG originals as a reference.
"""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

import encode

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_linux import FPS, SHOTS, SIZE

W, H = SIZE
FONT = ImageFont.load_default(size=19)
SMALL = ImageFont.load_default(size=15)
BUILDS = ("before", "after")
PLAN_KEYS = ("quality", "geometry", "aperture", "focus", "lighting", "gi_samples", "shutter",
             "sampling_fps", "internal", "output", "exposure", "bloom", "detail")


def image(folder, name, i):
    with Image.open(folder / name / f"{i:03}.png") as frame:
        if frame.size != SIZE or frame.mode != "RGB":
            raise ValueError("Expected native RGB preview")
        return frame.copy()


def metadata(folder, name):
    return json.loads((folder / name / "metrics.json").read_text())


def timeline(folder):
    for name in SHOTS:
        for i, t in enumerate(metadata(folder, name)["times"]):
            yield name, i, t


def title(name, t):
    return f"{name.replace('-', ' ').title()}   /   {t:.3f} s"


def board(folder, decoded=None):
    grid = Image.new("RGB", (1200, 1040), "#13171f")
    draw = ImageDraw.Draw(grid)
    spots = [(name, count // 2) for name, (_, count, _) in SHOTS.items()]
    spots.insert(3, ("daybreak", 11))
    for tile, (name, i) in enumerate(spots):
        x, y = tile % 3 * 400, tile // 3 * 260
        frame = (image(folder, name, i) if decoded is None else
                 Image.fromarray(decoded[name, i]))
        grid.paste(frame.resize((400, 225), Image.Resampling.LANCZOS), (x, y))
        draw.text((x + 10, y + 232), title(name, metadata(folder, name)["times"][i]),
                  font=SMALL, fill="white")
    grid.save(folder / ("board.png" if decoded is None else "decoded-board.png"))


def video(folder):
    frames = (np.asarray(image(folder, name, i)) for name, i, _ in timeline(folder))
    # Both builds have the same bitrate target. The current engine also supports CRF.
    rate = encode.bitrate(W, H, FPS)
    options = {"bitrate": rate} if hasattr(encode, "encoding_plan") else {}
    begin = time.perf_counter()
    encode.write(folder / "preview.mp4", frames, FPS, W, H, **options)
    elapsed = time.perf_counter() - begin
    details = dict(bitrate=rate, elapsed=elapsed,
                   ffmpeg=subprocess.check_output([encode.ffmpeg(), "-version"], text=True).splitlines()[0])
    (folder / "encoder.json").write_text(json.dumps(details, indent=2) + "\n")


def pairs(root):
    for name, i, t in timeline(root / "before"):
        pair = Image.new("RGB", (2 * W, H + 44), "#11171f")
        draw = ImageDraw.Draw(pair)
        for k, label in enumerate(BUILDS):
            pair.paste(image(root / label, name, i), (k * W, 44))
            draw.text((k * W + 16, 11), label.upper(), font=FONT, fill=("#ffb775", "#69dbcd")[k])
            draw.text((k * W + W - 16, 21), title(name, t), anchor="rm", font=FONT, fill="white")
        if i == SHOTS[name][1] // 2:
            pair.save(root / f"{name}.png")
        if name in ("reverse", "daybreak") and i + 1 == SHOTS[name][1] // 2:
            pair.save(root / f"{name}-outgoing.png")
        # The measured original videos keep their native cadence. Hold the center
        # frames of this annotated review copy for long enough to compare detail.
        frame = np.asarray(pair)
        yield frame
        if i == SHOTS[name][1] // 2:
            for _ in range(FPS):
                yield frame


def gallery(root):
    """Keep the entire review together, usable offline without a web server."""
    cards = []
    for name, (t, _, _) in SHOTS.items():
        for offset, suffix in ([(-1, "-outgoing"), (0, "")] if name in ("reverse", "daybreak")
                               else [(0, "")]):
            label = title(name, t + offset / FPS)
            path = f"{name}{suffix}.png"
            cards.append(f'<a href="{path}"><img loading="lazy" src="{path}" '
                         f'alt="Before and after at {label}" width="{2*W}" height="{H+44}"></a>')
    page = f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Ashen Studio · Linux render comparison</title>
<style>
body {{ color:#e9eef4; background:#0a0e14; font:17px/1.55 system-ui,sans-serif;
       max-width:{2*W}px; margin:auto; padding:3vw }}
h1 {{ letter-spacing:-.035em; font-size:clamp(2rem,4vw,3.5rem); margin:0 }}
p {{ max-width:75ch; color:#b9c5d4 }}
a {{ color:#80e5d9; text-underline-offset:.2em }}
nav {{ display:flex; flex-wrap:wrap; gap:.5rem 1.5rem }}
img,video {{ display:block; width:100%; height:auto; margin:1.6rem auto }}
</style>
<h1>Ashen Studio · Linux OpenGL</h1>
<p>Baseline on the left and cinematic branch on the right. Each scene pauses for a second
at the comparison frame. The original silent {W} × {H} clips play at {FPS} fps without pauses.</p>
<nav><a href="before/preview.mp4">Before</a><a href="after/preview.mp4">After</a>
<a href="before/decoded-board.png">Decoded before</a><a href="after/decoded-board.png">Decoded after</a>
<a href="comparison.json">Measurements</a></nav>
<video controls muted playsinline preload="metadata" poster="halo.png" src="comparison.mp4">
<a href="comparison.mp4">Download the comparison movie</a></video>
<h2>Lossless frames</h2>
<p>Open a pair at native size to inspect detail. Reverse and Daybreak include both sides of the cut.</p>
{chr(10).join(cards)}
</html>
"""
    (root / "index.html").write_text(page, encoding="utf-8")


def luma(rgb):
    return .2126 * rgb[..., 0] + .7152 * rgb[..., 1] + .0722 * rgb[..., 2]


def score(rgb, ref):
    """RGB PSNR and valid-window luma SSIM with an 11-pixel Gaussian."""
    def blur(x):
        return gaussian_filter(x, sigma=1.5, radius=5)

    x, y = luma(rgb), luma(ref)
    a, b = blur(x), blur(y)
    variance = blur(x*x + y*y) - (a*a + b*b)
    covariance = blur(x*y) - a*b
    mse = float(np.mean((rgb.astype(float) - ref) ** 2))
    ssim = ((2*a*b + 2.55**2) * (2*covariance + 7.65**2)
            / ((a*a + b*b + 2.55**2) * (variance + 7.65**2)))
    return {"mse": mse, "psnr": 10 * math.log10(255**2 / mse) if mse else None,
            "ssim": float(ssim[5:-5, 5:-5].mean())}


def masks(root, name):
    """Measure exactly the same pixels in both builds and their decoded movies."""
    count = SHOTS[name][1]
    common = []
    for folder in BUILDS:
        frames = [luma(np.asarray(image(root / folder, name, i))) for i in range(count)]
        candidates = []
        for i in range(1, count - 1):
            if name in ("reverse", "daybreak") and i in (count//2-1, count//2):
                continue
            stable = np.abs(gaussian_filter(frames[i-1]-frames[i+1], 1)) < 2
            gradient = np.hypot(*np.gradient(frames[i]))
            candidates.append((i, stable & (gradient < 3), stable & (gradient >= 10)))
        if common:
            common = [(i, a & c, b & d) for (i, a, b), (_, c, d)
                      in zip(common, candidates, strict=True)]
        else:
            common = candidates
    return common


def temporal(frames, common):
    """Mean absolute second differences away from cuts in matched regions."""
    values = [luma(frame) for frame in frames]
    low, edges = [], []
    for i, flat, edge in common:
        d = np.abs(values[i] - .5 * (values[i-1] + values[i+1]))
        low.append(d[flat])
        edges.append(d[edge])

    def pooled(arrays):
        points = np.concatenate(arrays)
        return float(points.mean()) if points.size else None

    return {"flat_error": pooled(low), "edge_error": pooled(edges),
            "flat_count": sum(v.size for v in low), "edge_count": sum(v.size for v in edges)}


def decode(path, count):
    command = [encode.ffmpeg(), "-v", "error", "-i", str(path), "-an",
               "-vf", "scale=in_color_matrix=bt709:in_range=tv:out_range=pc:flags=accurate_rnd+full_chroma_int",
               "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    data = subprocess.check_output(command)
    return np.frombuffer(data, np.uint8).reshape(count, H, W, 3)


def report(folder, common):
    path = folder / "preview.mp4"
    count = sum(1 for _ in timeline(folder))
    decoded = {(name, i): frame for (name, i, _), frame in
               zip(timeline(folder), decode(path, count), strict=True)}
    board(folder, decoded)
    per_shot, comparisons, durations = {}, [], []
    for name in SHOTS:
        record = metadata(folder, name)
        source = [np.asarray(image(folder, name, i)) for i in range(len(record["times"]))]
        movie = [decoded[name, i] for i in range(len(source))]
        quality = [score(dst, src) for dst, src in zip(movie, source)]
        comparisons.extend(quality)
        durations.extend(record["frame_seconds"])
        point = dict(frames=len(source), frame_median_s=float(np.median(record["frame_seconds"])),
                     rss_mib=record["peak_rss_kib"] / 1024,
                     vram_mib=(record["peak_vram_bytes"] / 2**20 if record["peak_vram_bytes"] else None),
                     png_bytes=sum(p.stat().st_size for p in (folder / name).glob("*.png")),
                     clipped_pct=100 * float(np.mean(np.max(source, axis=3) == 255)),
                     **temporal(source, common[name]), decoded=temporal(movie, common[name]),
                     decoded_psnr=10*math.log10(255**2 / np.mean([item["mse"] for item in quality])),
                     decoded_ssim=float(np.mean([item["ssim"] for item in quality])))
        if name == "daybreak":
            # Dark wall left of the ring, where the gradient is smooth before the cut.
            for key, seq in (("png", source), ("decoded", movie)):
                roi = np.stack(seq[:len(seq)//2])[:, 60:230, 16:140]
                point[key + "_plateau_pct"] = float(np.mean((roi[:, 1:] == roi[:, :-1]).all(axis=3))) * 100
        ref = folder / "reference"
        if (ref / name / "metrics.json").is_file():
            data = metadata(ref, name)
            if (data["source_sha256"] != record["source_sha256"] or data["times"] != [record["center"]]
                    or data["shader"] != record["shader"] or data["plan"]["subframes"] != 32):
                raise ValueError(f"Unmatched {name} reference")
            for key in PLAN_KEYS:
                if data["plan"][key] != record["plan"][key]:
                    raise ValueError(f"Unmatched {name} reference setting {key}")
            point["convergence"] = score(source[len(source)//2], np.asarray(image(ref, name, 0)))
        per_shot[name] = point
    mse = np.mean([item["mse"] for item in comparisons])
    return dict(shot=per_shot, encoding=json.loads((folder / "encoder.json").read_text()),
                frame_median_s=float(np.median(durations)),
                draw_seconds=sum(durations), frames=count, fps=FPS,
                video_bytes=path.stat().st_size, decoded_psnr=10*math.log10(255**2 / mse),
                decoded_ssim=float(np.mean([item["ssim"] for item in comparisons])))


def compare(root):
    similarity = {}
    for name, (_, count, _) in SHOTS.items():
        a, b = (metadata(root / label, name) for label in BUILDS)
        for key in ("source_sha256", "times", "center"):
            if a[key] != b[key]:
                raise ValueError(f"Unmatched {name} {key}")
        if a["times"] != [a["center"] + (i - count // 2) / FPS for i in range(count)]:
            raise ValueError(f"Unexpected duration or cadence for {name}")
        for key in ("samples", "shadow_size", "GL_VERSION", "GL_RENDERER"):
            if a["device"][key] != b["device"][key]:
                raise ValueError(f"Unmatched {name} device {key}")
        for key in (*PLAN_KEYS, "subframes"):
            if a["plan"][key] != b["plan"][key]:
                raise ValueError(f"Unmatched {name} plan {key}")
        similarity[name] = score(*(np.asarray(image(root / label, name, count // 2)) for label in BUILDS))
    results = dict(comparison=similarity, brand_patches={})
    # Sample each color inside the Studytomy mark, clear of the silhouette.
    brand = [np.asarray(image(root / label, "Studytomy-brand", 1), float) for label in BUILDS]
    for color, x, y in (("red", 270, 82), ("orange", 327, 91), ("navy", 322, 125)):
        before, after = (frame[y-4:y+5, x-4:x+5] for frame in brand)
        results["brand_patches"][color] = dict(
            center=[x, y], before=before.mean(axis=(0, 1)).tolist(),
            after=after.mean(axis=(0, 1)).tolist(), mae=float(np.abs(before - after).mean()))
    common = {name: masks(root, name) for name in SHOTS}
    for label in BUILDS:
        results[label] = report(root / label, common)
    if results["before"]["encoding"]["bitrate"] != results["after"]["encoding"]["bitrate"]:
        raise ValueError("Unmatched encoder bitrate")
    (root / "comparison.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    encode.write(root / "comparison.mp4", pairs(root), FPS, 2 * W, H + 44, crf=14)
    gallery(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["board", "video", "compare"])
    parser.add_argument("directory", type=Path)
    opts = parser.parse_args()
    {"board": board, "video": video, "compare": compare}[opts.action](opts.directory)
