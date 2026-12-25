"""Stream high-precision OpenGL and Warp frames to FFmpeg on Linux.

The launcher checks ASHEN_FFMPEG, the pinned imageio-ffmpeg build and the system PATH.
"""
from concurrent.futures import ThreadPoolExecutor
import argparse
from fractions import Fraction
from functools import cache
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
# A folder with a colon in its name cannot be on PATH.
BIN = (Path.home() / ".cache/ashen" if os.pathsep in str(ROOT) else ROOT / ".build") / "linux-bin"
CHECKPOINTS = ROOT / ".build" / "checkpoints"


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
    # lib/media.py looks for `ffmpeg` on PATH.
    BIN.mkdir(parents=True, exist_ok=True)
    link = BIN / "ffmpeg"
    if not link.is_symlink() or os.readlink(link) != exe:
        temporary = BIN / f".ffmpeg-{os.getpid()}"
        temporary.unlink(missing_ok=True)
        temporary.symlink_to(exe)
        os.replace(temporary, link)
    os.environ["PATH"] = f"{BIN}{os.pathsep}{os.environ.get('PATH', '')}"
    return exe


def bitrate(width, height, fps):
    # About 26 Mbps at 1080p30 and 52 Mbps at 1080p60, as on the Mac.
    return min(max(14 * width * height * fps // 33, 2_000_000), 80_000_000)


CODECS = {
    "h264": "H.264 High SDR MP4",
    "hevc": "HEVC Main 10 SDR MP4",
    "hdr": "HEVC Main 10 PQ BT.2020 MP4",
    "prores": "ProRes 422 SDR MOV",
    "prores_hq": "ProRes 422 HQ SDR MOV",
    "png16": "16-bit RGB SDR PNG sequence",
}

_SOFTWARE = {"h264": "libx264", "hevc": "libx265", "hdr": "libx265",
             "prores": "prores_ks", "prores_hq": "prores_ks", "png16": "png"}
_NVENC = {"h264": "h264_nvenc", "hevc": "hevc_nvenc", "hdr": "hevc_nvenc"}


@cache
def _supports(exe, implementation, pixels):
    """Probe the actual device as well as the FFmpeg build for hardware codecs."""
    base = [exe, "-nostdin", "-hide_banner", "-loglevel", "error"]
    try:
        if implementation.endswith("_nvenc"):
            args = ["-f", "rawvideo", "-pix_fmt", pixels, "-s", "256x256", "-i", "pipe:0",
                    "-frames:v", "1", "-c:v", implementation, "-f", "null", "-"]
            return subprocess.run(base + args, input=bytes(256*256*3 // (1 if pixels == "p010le" else 2)),
                                  capture_output=True, timeout=10).returncode == 0
        info = subprocess.run(base + ["-h", "encoder=" + implementation], capture_output=True, timeout=5)
        return pixels.encode() in info.stdout.split()
    except (OSError, subprocess.TimeoutExpired):
        return False


@cache
def _has_zscale(exe):
    """A full-range RGB48 ramp should span video-range 10-bit codes 64 to 940."""
    try:
        info = subprocess.run([exe, "-nostdin", "-hide_banner", "-h", "filter=zscale"],
                              capture_output=True, timeout=5)
        return b"matrixin" in info.stdout.split()
    except (OSError, subprocess.TimeoutExpired):
        return False


def _layout(codec, encoder):
    if codec == "png16":
        return "rgb48be"
    if codec.startswith("prores"):
        return "yuv422p10le"
    if codec == "h264":
        return "yuv420p"
    return "p010le" if encoder == "nvenc" else "yuv420p10le"


def available_codecs(encoder="software"):
    if encoder not in ("software", "nvenc"):
        raise ValueError("Choose software or nvenc")
    try:
        exe = ffmpeg()
    except RuntimeError:
        return {}
    methods = _NVENC if encoder == "nvenc" else _SOFTWARE
    return {key: CODECS[key] for key, method in methods.items()
            if _supports(exe, method, _layout(key, encoder))}


def encoding_plan(codec, width, height, fps, *, encoder="software", crf=None, bitrate=None):
    """Validate a Studio delivery request and record how FFmpeg will encode it."""
    if any(type(x) is not int or x <= 0 or x % 2 for x in (width, height)):
        raise ValueError("Movie export requires positive even frame dimensions")
    if type(fps) is not int or fps <= 0:
        raise ValueError("Expected a positive integer frame rate")
    if codec not in CODECS:
        raise ValueError(f"Unknown codec {codec}")
    if codec not in available_codecs(encoder):
        raise ValueError(f"{codec} unavailable with {encoder}. Check FFmpeg, driver and hardware support.")
    if crf is not None and bitrate is not None:
        raise ValueError("Choose either crf or bitrate")
    if crf is not None and (type(crf) is not int or not 1 <= crf <= 51):
        raise ValueError("Choose an integer crf from 1 to 51")
    if bitrate is not None and (type(bitrate) is not int or not 100_000 <= bitrate <= 1_000_000_000):
        raise ValueError("Choose a bitrate from 100000 to 1000000000 bits per second")
    hardware = encoder == "nvenc"
    plan = dict(codec=codec, encoder=encoder, implementation=(_NVENC if hardware else _SOFTWARE)[codec],
                pixel_format=_layout(codec, encoder),
                color_space="BT.2020 non-constant luminance, ST 2084 PQ" if codec == "hdr" else "BT.709 SDR",
                input="linear Rec.709 float" if codec == "hdr" else "full-range display RGB",
                range="full" if codec == "png16" else "limited")
    if codec not in ("h264", "png16"):
        plan["conversion"] = "zscale" if _has_zscale(ffmpeg()) else "swscale"
    if codec == "hdr":
        plan.update(reference_white_nits=203, peak_nits=1000)
    if codec in ("h264", "hevc", "hdr"):
        plan.update(profile="high" if codec == "h264" else "main10", keyframe_interval=2*fps)
        if bitrate is None:
            plan["cq" if hardware else "crf"] = crf if crf is not None else 16
        else:
            plan["bitrate"] = bitrate
    else:
        if crf is not None or bitrate is not None:
            raise ValueError("crf and bitrate apply only to H.264 and HEVC")
        if codec.startswith("prores"):
            plan["profile"] = "422 HQ" if codec == "prores_hq" else "422"
    return plan


def _command(destination, fps, width, height, plan, rgb8):
    codec = plan["codec"]
    base = [ffmpeg(), "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24" if rgb8 else "rgb48le", "-s", f"{width}x{height}",
            "-framerate", str(fps), "-i", "pipe:0", "-an", "-map_metadata", "-1"]
    if codec == "png16":
        return base + ["-vf", "format=rgb48be,setparams=range=pc:colorspace=gbr:color_primaries=bt709:color_trc=bt709",
                       "-color_range", "pc", "-color_primaries", "bt709", "-color_trc", "bt709",
                       "-c:v", "png", "-compression_level", "3",
                       "-start_number", "0", "-f", "image2", str(Path(destination) / "%08d.png")]
    # Tag the frames themselves. FFmpeg 8 can ignore transfer and primaries on the output alone.
    matrix, primaries, transfer = ("bt2020nc", "bt2020", "smpte2084") if codec == "hdr" else ("bt709",)*3
    # Preserve high precision through range conversion. Some swscale builds
    # round RGB48 white to 943 instead of 940. zscale also supports fixed,
    # ordered dither, so a held frame does not generate moving grain.
    if not rgb8 and plan.get("conversion") == "zscale":
        planar = "yuv420p10le" if plan["pixel_format"] == "p010le" else plan["pixel_format"]
        scale = (f"format=gbrp16le,zscale=matrixin=gbr:matrix={matrix}:rangein=full:range=limited:"
                 f"filter=lanczos:dither=ordered,format={planar},")
    else:
        scale = ("scale=out_color_matrix=" + ("bt2020" if codec == "hdr" else "bt709") +
                 ":out_range=tv:flags=lanczos+accurate_rnd+full_chroma_int,")
    scale += (f"setparams=range=tv:colorspace={matrix}:color_primaries={primaries}:color_trc={transfer},"
              "format=" + plan["pixel_format"])
    base += ["-vf", scale, "-c:v", plan["implementation"], "-color_range", "tv", "-colorspace", matrix,
             "-color_primaries", primaries, "-color_trc", transfer]
    if codec.startswith("prores"):
        return base + ["-profile:v", "3" if codec == "prores_hq" else "2",
                       "-vendor", "apl0", "-f", "mov", str(destination)]
    base += ["-profile:v", plan["profile"], "-g", str(plan["keyframe_interval"]), "-bf", "0"]
    if plan["encoder"] == "nvenc":
        base += ["-preset", "p5", "-rc", "vbr"]
        if "cq" in plan:
            base += ["-cq", str(plan["cq"]), "-b:v", "0"]
    else:
        base += ["-preset", "medium"]
        if "crf" in plan:
            base += ["-crf", str(plan["crf"])]
        if codec != "h264":
            base += ["-x265-params", "log-level=error"]
    if "bitrate" in plan:
        rate = plan["bitrate"]
        base += ["-b:v", str(rate), "-maxrate", str(rate*3//2), "-bufsize", str(rate*2)]
    if codec != "h264":
        base += ["-tag:v", "hvc1"]
    return base + ["-movflags", "+faststart", "-f", "mp4", str(destination)]


def supports_hdr():
    """Whether the software encoder accepts 10-bit PQ output."""
    return "hdr" in available_codecs()


def command(destination, fps, width, height, codec="h264", pix_fmt=None, plan=None, *, rgb8=True, **options):
    """FFmpeg command for a raw RGB pipe. HDR takes pre-converted PQ RGB48 here."""
    if pix_fmt is not None:
        if pix_fmt not in ("rgb24", "rgb48le"):
            raise ValueError("Expected rgb24 or rgb48le input")
        rgb8 = pix_fmt == "rgb24"
    if plan is not None:
        return _command(destination, fps, width, height, plan, rgb8)
    plan = encoding_plan(codec, width, height, fps, **options)
    if rgb8 and codec in ("hdr", "png16", "prores_hq"):
        raise ValueError(f"{codec} needs high precision input")
    if rgb8 and codec == "hevc":
        plan.update(profile="main", pixel_format="yuv420p")
    return _command(destination, fps, width, height, plan, rgb8)


def pq_rgb(linear):
    """Match Core.metal corePQ, starting in *linear* Rec.709. Bound scratch space by rows."""
    if linear.dtype not in (np.float16, np.float32):
        raise ValueError("HDR requires linear Rec.709 float16 or float32 pixels")
    out = np.empty(linear.shape, "<u2")
    wide = np.array([[.627404, .329283, .043313], [.069097, .919540, .011363],
                     [.016391, .088013, .895596]], np.float32)
    for y in range(0, len(linear), 64):
        block = np.asarray(linear[y:y+64], np.float32)
        if not np.isfinite(block).all():
            raise ValueError("HDR input contains non-finite values")
        nits = (np.maximum(block, 0) @ wide.T) * 203
        peak = np.max(nits, axis=2, keepdims=True)
        # Compress bright highlights towards 1000 nits, scaling all channels together.
        excess = np.maximum(peak-400, 0)
        nits *= (1000-600*np.exp(-excess/600))/(400+excess)
        m = (nits*.0001)**(2610/16384)
        pq = ((3424/4096 + (2413/128)*m)/(1 + (2392/128)*m))**(2523/32)
        out[y:y+64] = np.rint(pq*65535)
    return out


def _diagnostic(errors):
    """Read the final diagnostic without loading a long log into memory."""
    errors.seek(max(0, errors.tell() - 8192))
    return errors.read(8192).decode(errors="replace").strip()


def _verify(path, count, fps, width, height, codec):
    """Check the staged video packets without decoding or retaining a frame index."""
    args = [ffmpeg(), "-nostdin", "-v", "error", "-xerror", "-protocol_whitelist", "file,pipe",
            "-copyts", "-i", str(path.absolute()), "-map", "0:V:0", "-c:v", "copy", "-f", "framecrc", "-"]
    actual = 0
    step = dimensions = encoded = None
    mistimed = None
    # These encoders write one packet per frame in presentation order (no B-frames).
    with tempfile.TemporaryFile(dir=path.parent) as errors, subprocess.Popen(
            args, stdout=subprocess.PIPE, stderr=errors) as probe:
        for line in probe.stdout:
            if line.startswith(b"#tb 0:"):
                up, down = map(int, line.split()[-1].split(b"/"))
                step = down / (up * float(Fraction(str(fps))))
            elif line.startswith(b"#dimensions 0:"):
                dimensions = line.split()[-1].decode()
            elif line.startswith(b"#codec_id 0:"):
                encoded = line.split()[-1].decode()
            elif line.startswith(b"0,"):
                pts, duration = map(int, line.split(b",", 4)[2:4])
                # Allow one tick of rounding, never an entire frame.
                if mistimed is None:
                    tolerance = min(1, step/2) if step else 0
                    if (not step or duration <= 0 or abs(pts - actual*step) > tolerance
                            or abs(pts+duration - (actual+1)*step) > tolerance):
                        mistimed = actual
                actual += 1
        if probe.wait():
            raise RuntimeError(f"FFmpeg could not verify the movie. {_diagnostic(errors)}".strip())
    if actual != count:
        raise RuntimeError(f"FFmpeg wrote {actual} of {count} video frames.")
    if mistimed is not None:
        raise RuntimeError(f"Unexpected timing at video frame {mistimed}. Expected {fps} fps.")
    codec = {"hdr": "hevc", "prores_hq": "prores"}.get(codec, codec)
    if dimensions != f"{width}x{height}" or encoded != codec:
        raise RuntimeError(f"Expected {width}x{height} {codec} video, got {dimensions} {encoded}.")


def write(destination, frames, fps, width, height, codec="h264", *, encoding=None, **options):
    """Consume top-down frames on the caller's GPU thread.

    With codec=hdr the renderer supplies linear float pixels. The original direct
    write API also accepts already converted BT.2020 PQ uint16 without a plan.
    """
    destination = Path(destination)
    if os.path.lexists(destination):
        raise FileExistsError(f"Keeping existing movie at {destination}.")
    if encoding is not None and options:
        raise ValueError("Pass a plan or individual encoding options")
    plan = encoding or encoding_plan(codec, width, height, fps, **options)
    if plan["codec"] != codec:
        raise ValueError("Encoding plan does not match requested codec")
    frames = iter(frames)
    first = next(frames, None)
    if first is None:
        raise ValueError("Movie export requires at least one frame")
    rgb8 = first.dtype == np.uint8
    if rgb8 and codec != "h264":
        if encoding is not None or codec not in ("hevc", "prores"):
            raise ValueError(f"{codec} needs high precision input")
        # Compatibility with direct callers and the older eight-bit film compositor.
        if codec == "hevc":
            plan = dict(plan, profile="main", pixel_format="yuv420p")
    pq_input = codec == "hdr" and encoding is None and first.dtype == np.uint16
    if codec == "hdr" and not pq_input:
        if first.dtype not in (np.float16, np.float32):
            raise ValueError("HDR requires linear Rec.709 float16 or float32 pixels")
    elif not rgb8 and first.dtype != np.uint16:
        raise ValueError("Expected display RGB8 or RGB16 pixels")
    dtype = first.dtype
    with tempfile.TemporaryDirectory(prefix=".movie-", dir=destination.parent) as staging:
        temp = Path(staging) / destination.name
        if codec == "png16":
            temp.mkdir()
        args = command(temp, fps, width, height, codec, "rgb24" if rgb8 else "rgb48le", plan)
        # Divert diagnostics to a file. A full stderr pipe would deadlock a long render.
        with tempfile.TemporaryFile(dir=staging) as errors, subprocess.Popen(
                args, stdin=subprocess.PIPE, stderr=errors) as process:
            def send(frame):
                """Convert and pipe one frame. False once the encoder takes no more."""
                if codec == "hdr" and not pq_input:
                    frame = pq_rgb(frame)
                elif not rgb8:
                    frame = frame.astype("<u2", copy=False)
                try:
                    process.stdin.write(memoryview(frame).cast("B"))
                except BrokenPipeError:
                    return False
                return True

            count = 0
            broken = False
            try:
                with ThreadPoolExecutor(max_workers=1) as worker:
                    pending = None
                    rgb, first = first, None
                    while rgb is not None and not broken:
                        if rgb.shape != (height, width, 3) or rgb.dtype != dtype:
                            raise ValueError("Expected matching RGB frames at the requested dimensions")
                        if pending:
                            broken = not pending.result()
                        # A renderer may recycle or mutate its output buffer on the next draw.
                        pending = worker.submit(send, rgb.copy(order="C") if rgb.flags.writeable
                                                else np.ascontiguousarray(rgb))
                        count += 1
                        del rgb  # Release before requesting the next draw.
                        rgb = None if broken else next(frames, None)
                    broken = not pending.result() or broken
            except BaseException:
                process.kill()
                raise
            finally:
                # Closing buffered input after a failed draw must not mask that original error.
                try:
                    process.stdin.close()
                except BrokenPipeError:
                    broken = True
            if process.wait() or broken:
                detail = _diagnostic(errors)
                if broken and not detail:
                    detail = "The encoder stopped accepting frames early."
                raise RuntimeError(f"FFmpeg could not write the movie. {detail}".strip())
        if codec == "png16":
            if len(list(temp.glob("*.png"))) != count or os.path.lexists(destination):
                raise RuntimeError("Could not publish PNG sequence")
            temp.rename(destination)
        else:
            if not temp.is_file() or not temp.stat().st_size:
                raise RuntimeError("FFmpeg did not produce a movie")
            _verify(temp, count, fps, width, height, codec)
            # Same filesystem. Never replace a movie that appeared during encoding.
            os.link(temp, destination)
    return destination


def _checkpoint(path, draw, frames, fps, width, height, codec, plan):
    """Keep finished raw frames across interruptions, then encode *all* timestamps in order."""
    import fcntl

    report = draw.report
    key = (plan["checkpoint"], report.get("shader"), frames, fps, width, height, codec)
    cache = CHECKPOINTS / sha256(json.dumps(key).encode()).hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    if cache.is_symlink() or CHECKPOINTS.is_symlink():
        raise ValueError("Use a local checkpoint directory")
    report["resumed_frames"] = 0
    # Only Studio's high-precision paths support checkpoints. A low-precision
    # frame from another pipeline must never leak into a resumed render.
    if codec == "hdr":
        allowed = {"linear FP16": (np.float16,), "linear FP32": (np.float32,)}.get(
            plan.get("output_precision"), (np.float16, np.float32))
    else:
        allowed = (np.uint16,)

    def valid(frame):
        return (frame.shape == (height, width, 3) and frame.dtype in allowed and
                (codec != "hdr" or np.isfinite(frame).all()))

    digest_size = sha256().digest_size

    def checksum(i, frame):
        # The cache key binds these pixels to the scene, shader and render plan.
        digest = sha256(f"{cache.name}/{i}/{frame.dtype.str}".encode())
        digest.update(memoryview(frame).cast("B"))
        return digest.digest()

    def verified(saved, i, frame):
        if not valid(frame) or not frame.flags.c_contiguous:
            return False
        # open_memmap maps only the NPY array. Check the trailer separately.
        with saved.open("rb") as file:
            file.seek(frame.offset + frame.nbytes)
            expected = file.read(digest_size + 1)
        return len(expected) == digest_size and expected == checksum(i, frame)

    def sequence():
        for i in range(frames):
            saved = cache / f"{i:08d}.npy"
            if _plain(saved):
                try:
                    rgb = np.lib.format.open_memmap(saved, mode="r")
                    if verified(saved, i, rgb):
                        report["resumed_frames"] += 1
                        yield rgb
                        continue
                except (EOFError, OSError, ValueError):
                    pass   # redraw a truncated header, empty file or missing pixel data
            rgb = draw(i / fps)()
            if not valid(rgb):
                raise ValueError("Invalid checkpoint frame type, dimensions or non-finite HDR pixels")
            with tempfile.NamedTemporaryFile(dir=cache, prefix=".partial-", delete_on_close=False) as temporary:
                # Publish the pixels and checksum together under one atomic rename.
                rgb = np.ascontiguousarray(rgb)
                np.save(temporary, rgb, allow_pickle=False)
                temporary.write(checksum(i, rgb))
                # A power loss must not leave an apparently complete file with
                # an empty payload. Persist pixels before publishing the name.
                temporary.flush()
                os.fsync(temporary.fileno())
                temporary.close()
                os.replace(temporary.name, saved)
                os.fsync(lock)
            yield rgb

    # Only one writer may publish or clear a given render's checkpoint.
    lock = os.open(cache, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another process is rendering this checkpoint") from None
        for partial in cache.glob(".partial-*"):
            partial.unlink()
        result = write(path, sequence(), fps, width, height, codec, encoding=plan.get("encoding"))
        for index in range(frames):
            (cache / f"{index:08d}.npy").unlink()
        if not any(cache.iterdir()):
            cache.rmdir()
        return result
    finally:
        os.close(lock)


def stream(path, draw, frames, fps, width, height, *, hdr=False, hevc=False):
    """Draw and encode a Studio take, including old compositors without an encoding plan."""
    plan = getattr(draw, "plan", {})
    codec = plan.get("codec") or ("hdr" if hdr else "prores" if path.suffix == ".mov" else "hevc" if hevc else "h264")
    if plan.get("checkpoint"):
        return _checkpoint(path, draw, frames, fps, width, height, codec, plan)
    return write(path, (draw(i / fps)() for i in range(frames)), fps, width, height, codec,
                 encoding=plan.get("encoding"))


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
    if "mode" not in data:
        raise ValueError("This is not a Bridge take. A Studio render writes its movie itself.")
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
    parser = argparse.ArgumentParser(prog="./run.sh encode", description="Make the MP4 of a completed Ashen Bridge take from its pictures. A Studio render writes its movie itself.")
    parser.add_argument("directory", type=Path, help="A completed Bridge take containing receipt.json")
    args = parser.parse_args()
    try:
        print(from_take(args.directory))
    except (OSError, TypeError, ValueError, KeyError, RuntimeError) as exc:
        parser.exit(1, f"MP4 export failed: {exc}\n")
