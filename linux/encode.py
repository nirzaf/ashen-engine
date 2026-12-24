"""Production H.264, ProRes 422 HQ and HDR10 HEVC export for Linux through FFmpeg.

Uses libx264 High profile CRF 15 (BT.709, adaptive quantization, Lanczos chroma,
B-frames, faststart), prores_ks 422 HQ 10-bit, and libx265 Main 10 ST 2084 PQ
BT.2020 when the installed FFmpeg supports 10-bit libx265. Accepts both 8-bit
RGB8 (uint8) and 16-bit RGB16 (uint16) frame streams.
"""
import argparse
from functools import cache
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / ".build" / "linux-bin"


@cache
def ffmpeg():
    """Return the FFmpeg executable and expose it as `ffmpeg` on PATH for helpers."""
    exe = os.environ.get("ASHEN_FFMPEG")
    if not exe:
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except (ImportError, RuntimeError):
            exe = shutil.which("ffmpeg")
    if not exe or not Path(exe).is_file():
        raise RuntimeError("FFmpeg is unavailable. Rerun ./run.sh setup or install ffmpeg. The PNGs are safe.")
    exe = str(Path(exe).resolve())
    # The shared soundtrack helper looks for `ffmpeg` on PATH.
    BIN.mkdir(parents=True, exist_ok=True)
    link = BIN / "ffmpeg"
    if not link.is_symlink() or os.readlink(link) != exe:
        temporary = BIN / f".ffmpeg-{os.getpid()}"
        temporary.unlink(missing_ok=True)
        temporary.symlink_to(exe)
        os.replace(temporary, link)
    os.environ["PATH"] = f"{BIN}{os.pathsep}{os.environ.get('PATH', '')}"
    return exe


@cache
def supports_hdr():
    """True when FFmpeg's libx265 encoder supports 10-bit yuv420p10le output."""
    try:
        output = subprocess.check_output(
            [ffmpeg(), "-hide_banner", "-h", "encoder=libx265"],
            text=True, stderr=subprocess.STDOUT, timeout=10,
        )
    except (OSError, RuntimeError, subprocess.SubprocessError):
        return False
    return "yuv420p10le" in output


def bitrate(width, height, fps):
    # About 26 Mbps at 1080p30, 52 Mbps at 1080p60, capped at 150 Mbps as on Mac.
    return min(max(14 * width * height * fps // 33, 2_000_000), 150_000_000)


def command(destination, fps, width, height, codec="h264", pix_fmt="rgb24"):
    if pix_fmt not in ("rgb24", "rgb48le"):
        raise ValueError(f"Unsupported input pixel format: {pix_fmt}")
    input_args = [
        ffmpeg(), "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", pix_fmt, "-s", f"{width}x{height}",
        "-framerate", str(fps), "-i", "pipe:0", "-an", "-map_metadata", "-1",
    ]
    if codec == "hdr":
        if not supports_hdr():
            raise RuntimeError(
                "This FFmpeg lacks 10-bit libx265 for HDR10 export. "
                "Set ASHEN_FFMPEG to an FFmpeg build with 10-bit libx265 or use codec=prores/h264."
            )
        rate = bitrate(width, height, fps)
        max_kbps = max(2000, rate * 3 // 2000)
        buf_kbps = max(4000, rate * 2 // 1000)
        params = (
            "hdr-opt=1:repeat-headers=1:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:"
            "master-display=G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,1):"
            f"max-cll=1000,400:vbv-maxrate={max_kbps}:vbv-bufsize={buf_kbps}"
        )
        return input_args + [
            "-color_primaries", "bt2020", "-color_trc", "smpte2084",
            "-colorspace", "bt2020nc", "-color_range", "tv",
            "-vf", "scale=out_color_matrix=bt2020:out_range=tv:flags=accurate_rnd+full_chroma_int+lanczos,format=yuv420p10le",
            "-c:v", "libx265", "-profile:v", "main10", "-preset", "medium", "-crf", "16",
            "-tag:v", "hvc1", "-x265-params", params,
            "-movflags", "+faststart", "-f", "mp4", str(destination),
        ]
    base = input_args + [
        "-color_primaries", "bt709", "-color_trc", "bt709",
        "-colorspace", "bt709", "-color_range", "tv",
    ]
    scale = "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int+lanczos"
    if codec == "prores":
        return base + [
            "-vf", scale + ",format=yuv422p10le",
            "-c:v", "prores_ks", "-profile:v", "3", "-quant_mat", "hq",
            "-vendor", "apl0", "-f", "mov", str(destination),
        ]
    rate = bitrate(width, height, fps)
    return base + [
        "-vf", scale + ",format=yuv420p",
        "-c:v", "libx264", "-profile:v", "high", "-preset", "slow", "-crf", "15",
        "-maxrate", str(rate * 3 // 2), "-bufsize", str(rate * 2),
        "-g", str(fps * 2), "-bf", "2", "-aq-mode", "3",
        "-x264-params", "deblock=-1,-1:psy-rd=1.00,0.15:colorprim=bt709:transfer=bt709:colormatrix=bt709",
        "-movflags", "+faststart", "-f", "mp4", str(destination),
    ]


def write(destination, frames, fps, width, height, codec="h264"):
    """Encode an iterable of top-down RGB8 (uint8) or RGB16 (uint16) frames atomically."""
    destination = Path(destination)
    if os.path.lexists(destination):
        raise FileExistsError(f"Keeping existing movie at {destination}.")
    if any(type(x) is not int or x <= 0 or x % 2 for x in (width, height)):
        raise ValueError("H.264/HEVC requires positive even frame dimensions.")
    iterator = iter(frames)
    try:
        first = np.ascontiguousarray(next(iterator))
    except StopIteration:
        raise ValueError("No frames to encode") from None
    if first.shape != (height, width, 3) or first.dtype not in (np.uint8, np.uint16):
        raise ValueError("Expected RGB8 (uint8) or RGB16 (uint16) frames at the requested dimensions")
    expected_dtype = first.dtype
    pix_fmt = "rgb48le" if expected_dtype == np.uint16 else "rgb24"
    with tempfile.TemporaryDirectory(prefix=".movie-", dir=destination.parent) as staging:
        temp = Path(staging) / destination.name
        process = subprocess.Popen(command(temp, fps, width, height, codec, pix_fmt),
                                   stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        count = 0
        try:
            process.stdin.write(first.tobytes())
            count += 1
            for rgb in iterator:
                rgb = np.ascontiguousarray(rgb)
                if rgb.shape != (height, width, 3) or rgb.dtype != expected_dtype:
                    raise ValueError(f"Expected {pix_fmt} frames at the requested dimensions")
                process.stdin.write(rgb.tobytes())
                count += 1
        except BrokenPipeError:
            pass
        except BaseException:
            process.kill()
            process.wait()
            raise
        finally:
            if process.stdin:
                try:
                    process.stdin.close()
                except BrokenPipeError:
                    pass
        error = process.stderr.read().decode(errors="replace").strip()
        if process.wait() or not count or not temp.is_file() or not temp.stat().st_size:
            raise RuntimeError(f"FFmpeg could not write the movie. {error}".strip())
        # Same filesystem. Never replace a movie that appeared during encoding.
        os.link(temp, destination)
    return destination


def _plain(path: Path) -> bool:
    return path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1


def movie(directory, ordered_paths, fps, size):
    """Encode the ordered PNGs of one take as Bridge-<fps>fps.mp4."""
    directory = Path(directory).resolve(strict=True)
    if type(fps) is not int or fps not in (6, 30, 60) or not ordered_paths:
        raise ValueError("Expected a nonempty 6, 30, or 60 fps take.")
    paths = [Path(p).absolute() for p in ordered_paths]
    for path in paths:
        if path.parent.resolve() != directory or path.suffix != ".png" or not _plain(path):
            raise ValueError(f"Expected an unlinked PNG inside the take: {path}")
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate frame paths in this take.")

    def frames():
        for path in paths:
            with Image.open(path) as image:
                yield np.asarray(image.convert("RGB"))

    return write(directory / f"Bridge-{fps}fps.mp4", frames(), fps, *size)


def from_take(directory: Path) -> Path:
    """Retry an interrupted encode without repeating the render."""
    directory = directory.resolve(strict=True)
    receipt = directory / "receipt.json"
    if not _plain(receipt) or os.path.lexists(directory / "Incomplete.html"):
        raise ValueError("Choose a complete take with an unlinked receipt.json.")
    data = json.loads(receipt.read_bytes())
    if data.get("denied") != [] or not data.get("resources"):
        raise ValueError("Missing or failed resource audit.")
    mode, fps = data["mode"], data["fps"]
    if mode == "full" and fps in (30, 60):
        indices = range(8 * fps)
    elif mode == "crossing" and fps in (30, 60):
        indices = range(122 * fps // 30, 182 * fps // 30)
    elif mode == "preview" and fps == 6:
        indices = range(0, 240, 5)
    else:
        raise ValueError("Use a full, crossing, or preview take.")
    frames = data["frames"]
    paths = [directory / f"F{k:03}.png" for k in indices]
    if len(frames) != len(paths) or set(directory.glob("F*.png")) != set(paths):
        raise ValueError("Unexpected, missing, or extra frames.")
    for entry, index, path in zip(frames, indices, paths):
        if (entry["frame"] != index or entry["png"] != path.name
                or len(entry["samples"]) != (1 if mode == "preview" else 8)):
            raise ValueError(f"Receipt does not match the frame plan at {path.name}.")
    return movie(directory, paths, fps, (640, 360) if mode == "preview" else (1920, 1080))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=Path, help="A completed Bridge take containing receipt.json")
    args = parser.parse_args()
    try:
        print(from_take(args.directory))
    except (OSError, TypeError, ValueError, KeyError, RuntimeError) as exc:
        parser.exit(1, f"MP4 export failed: {exc}\n")
