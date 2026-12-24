"""Decode a Studio 4K60 Daybreak take, check timing and save the cut for review.

Run with ./run.sh script tools/verify_daybreak.py takes/shot-.../film.mp4
Requires ffprobe on PATH. Never modifies the movie or its receipt.
"""
import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

from encode import ffmpeg


def verify(movie, output, reference=None):
    info = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-threads", "1", "-select_streams", "v:0", "-show_frames",
        "-show_entries", "stream=duration_ts,time_base,width,height,avg_frame_rate,codec_name,profile,"
        "pix_fmt,color_range,color_space,color_transfer,color_primaries:frame=best_effort_timestamp",
        "-of", "json", str(movie)]))
    stream, = info["streams"]
    unit = Fraction(stream["time_base"])
    pts = [f["best_effort_timestamp"]*unit for f in info["frames"]]
    if pts != [Fraction(i,60) for i in range(60)] or stream["duration_ts"]*unit != 1:
        raise ValueError("Expected 60 consecutive frames starting at zero and exactly one second")
    if (stream["width"],stream["height"],Fraction(stream["avg_frame_rate"])) != (3840,2160,60):
        raise ValueError("Expected native 3840 x 2160 at 60 fps")
    if (stream["codec_name"],stream["profile"],stream["pix_fmt"],stream["color_range"]) != ("h264","High","yuv420p","tv"):
        raise ValueError("Expected H.264 High with limited-range YUV 4:2:0")
    if any(stream.get(field) != "bt709" for field in ("color_space","color_primaries","color_transfer")):
        raise ValueError("This check expects a BT.709 SDR movie")
    output.mkdir(parents=True,exist_ok=True)
    # Keep all 60 frames in display order. Only retain the four full-size
    # frames around the edit and a reduced frame for adjacent-frame error.
    command = [ffmpeg(), "-nostdin", "-v", "error", "-threads", "2", "-i", str(movie),
               "-vf", "scale=in_color_matrix=bt709:out_range=pc,format=rgb24", "-filter_threads","1",
               "-an", "-fps_mode", "passthrough", "-f", "rawvideo", "-"]
    review = Image.new("RGB",(1280,720))
    differences, metrics, cut = [], {}, []
    with subprocess.Popen(command,stdout=subprocess.PIPE) as proc:
        try:
            previous = None
            for i in range(60):
                rgb = np.frombuffer(proc.stdout.read(3840*2160*3), np.uint8).reshape(2160,3840,3)
                small = rgb[::8,::8].astype(np.float32)
                if previous is not None:
                    differences.append(float(np.abs(small-previous).mean()))
                previous = small
                if 28 <= i <= 31:
                    cut.append(small)
                    still = Image.fromarray(rgb)
                    review.paste(still.resize((640,360), Image.Resampling.LANCZOS),
                                 (640*(i%2),360*((i-28)//2)))
                if i in (29,30):
                    row = {"mean_rgb":small.mean((0,1)).tolist()}
                    if reference:
                        original = np.load(reference/f"{i:08d}.npy", allow_pickle=False, mmap_mode="r")
                        if original.shape != rgb.shape or original.dtype != np.uint16:
                            raise ValueError("Expected native uint16 reference RGB")
                        error = sum(float(np.square(rgb[j:j+120].astype(np.float32)
                                    -original[j:j+120].astype(np.float32)/257).sum(dtype=np.float64))
                                    for j in range(0,2160,120))
                        row["psnr_db"] = 10*math.log10(255**2*rgb.size/error) if error else None
                    metrics[i] = row
            if proc.stdout.read(1) or proc.wait():
                raise ValueError("Unexpected decoded length or FFmpeg failure")
        finally:
            if proc.poll() is None:
                proc.kill()
    review.save(output/"daybreak-cut.png")
    ratio = differences[29]/max(1.e-6,max(differences[:29]+differences[30:]))
    if ratio < 4:
        raise ValueError("Expected a single dominant cut between frames 29 and 30")
    # A large adjacent change can still hide a short dissolve. Project each
    # boundary frame onto the difference between its two neighboring shots.
    # This bound is specific to Daybreak's slowly moving cameras at 60 fps.
    a, b, c, d = cut
    delta = d-a
    energy = max(1.e-6, float((delta*delta).sum(dtype=np.float64)))
    leakage = [float((residual*delta).sum(dtype=np.float64))/energy for residual in (b-a, d-c)]
    if max(map(abs,leakage)) > .02:
        raise ValueError(f"Suspected cross-shot blending at the cut, projections {leakage}")
    report = dict(cut_projection=leakage,stream=stream, frames=len(pts), step="1/60", duration_seconds=1, bytes=movie.stat().st_size,
                  before_and_after=metrics, adjacent_rgb_mae=differences, cut_ratio=ratio)
    (output/"daybreak-verification.json").write_text(json.dumps(report,indent=2)+"\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("movie", type=Path)
    parser.add_argument("--output", type=Path, default=Path("takes/checks"))
    parser.add_argument("--reference", type=Path, help="Directory holding RGB16 frame 00000029.npy and 00000030.npy")
    args = parser.parse_args()
    print(json.dumps(verify(args.movie,args.output,args.reference)))
