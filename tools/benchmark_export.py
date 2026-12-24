"""Measure quantization on a neutral 16-bit ramp. Run ./run.sh script tools/benchmark_export.py."""
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

import encode

WIDTH, HEIGHT, FRAMES, FPS = 640, 64, 3, 60


def benchmark(folder, codec, *, force_swscale=False):
    ramp = np.linspace(0, 65535, WIDTH, dtype=np.uint16)
    rgb = np.broadcast_to(ramp[None, :, None], (HEIGHT, WIDTH, 3))
    reference = ramp.astype(float)/65535
    if codec == "hdr":
        # A neutral ramp from black to diffuse white. Compare the video to its intended PQ codes.
        rgb = rgb.astype(np.float32)/65535
        m = (reference*203/10000)**(2610/16384)
        reference = ((3424/4096 + (2413/128)*m)/(1 + (2392/128)*m))**(2523/32)
    plan = encode.encoding_plan(codec, WIDTH, HEIGHT, FPS)
    if force_swscale:
        plan["conversion"] = "swscale"
    suffix = "" if codec == "png16" else ".mov" if codec.startswith("prores") else ".mp4"
    path = folder / (codec + ("-swscale" if force_swscale else "") + suffix)
    encode.write(path, [rgb]*FRAMES, FPS, WIDTH, HEIGHT, codec, encoding=plan)
    sequence = codec == "png16"
    source = path / "%08d.png" if sequence else path
    args = [encode.ffmpeg(), "-nostdin", "-loglevel", "error", "-i", str(source), "-fps_mode", "passthrough",
            "-f", "rawvideo", "-pix_fmt", "rgb48le" if sequence else plan["pixel_format"], "-"]
    data = subprocess.check_output(args)
    if sequence:
        decoded = np.frombuffer(data, "<u2").reshape(FRAMES, HEIGHT, WIDTH, 3)
        if not np.array_equal(decoded, np.broadcast_to(rgb, decoded.shape)):
            raise ValueError("PNG values changed")
        y = decoded[..., 0]
        normalized = y/65535
    else:
        wide = codec != "h264"
        values = np.frombuffer(data, "<u2" if wide else "u1").reshape(FRAMES, -1)
        y = values[:, :HEIGHT*WIDTH].reshape(FRAMES, HEIGHT, WIDTH)
        normalized = (y.astype(float)/(4 if wide else 1) - 16)/219
    error = np.mean((normalized - reference)**2)
    return dict(conversion=plan.get("conversion", "RGB" if sequence else "swscale"),
                bytes=sum(p.stat().st_size for p in path.glob("*.png")) if sequence else path.stat().st_size,
                first_row_codes=len(np.unique(y[0, HEIGHT//2])),
                adjacent_equal_pct=round(100*float(np.mean(np.diff(y, axis=2) == 0)), 3),
                psnr_db=round(float(-10*np.log10(error)), 3) if error else "lossless")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        results = {key: benchmark(Path(work), key) for key in encode.available_codecs()}
        fallback = {key: benchmark(Path(work), key, force_swscale=True)
                    for key, data in results.items() if data["conversion"] == "zscale"}
        print(json.dumps(dict(ffmpeg=subprocess.check_output([encode.ffmpeg(), "-version"], text=True).splitlines()[0],
                              width=WIDTH, height=HEIGHT, frames=FRAMES, fps=FPS,
                              results=results, fallback=fallback), indent=2))
