"""Count decoded luma codes in a finished SDR gradient movie. Needs ffmpeg and ffprobe.

./run.sh shot mac/tests/gradient.py render --size 4k --fps 24 --quality standard --codec prores
.venv-metal/bin/python mac/tests/gradient.py takes/shot-.../film.mov
"""
import argparse
import json
from pathlib import Path
from subprocess import check_output

import numpy as np


DURATION = .25


def build(s, t):
    s.camera((0, -2, 1), (0, 0, 1), 45)


POST = """
float level = floor(float(xy.x)/8.f)/(view.viewportAndFlags.x/8.f-1.f);
color = float3(uv.y < .5f ? level : uv.x*.125f);
"""


def levels(path):
    source = ["-v", "error", "-i", str(path.resolve())]
    video = json.loads(check_output(["ffprobe", *source, "-select_streams", "v:0",
                                     "-show_streams", "-of", "json"]))["streams"][0]
    w, h, fmt = video["width"], video["height"], video["pix_fmt"]
    # Extract Y at its own depth. Converting to RGB or resizing can invent intermediate levels.
    raw = check_output(["ffmpeg", *source, "-map", "0:v:0", "-frames:v", "1", "-vf",
                        f"extractplanes=y,crop=iw:32:0:{h//4}", "-pix_fmt", "+", "-f", "rawvideo", "-"])
    row = np.frombuffer(raw, "<u2" if len(raw) == 64*w else "u1").reshape(32, w)
    # One median per transform block keeps dither and compression noise from inflating the count.
    count = w//8
    codes = np.quantile(row[:, :8*count].reshape(32, count, 8), .5, axis=(0, 2), method="lower").astype(int)
    tags = [video.get(k) for k in ("color_range", "color_primaries", "color_transfer", "color_space")]
    print(path, fmt, *tags)
    print(f"{np.unique(row).size} raw levels, {np.unique(codes).size} distinct steps of {count}, "
          f"black {codes[0]:.0f}, white {codes[-1]:.0f}")
    if tags != ["tv", "bt709", "bt709", "bt709"]:
        raise SystemExit("Expected video-range BT.709 SDR")
    if np.unique(codes).size <= 256 or (np.diff(codes) < 0).any():
        raise SystemExit("Expected more than 256 ordered grey levels. Use the 4K gradient shot.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("movie", type=Path)
    levels(parser.parse_args().movie)
