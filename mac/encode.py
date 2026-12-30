"""Write movies with the encoders of the Mac: a Studio render, or one completed Ashen Bridge take."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import json
import os
from pathlib import Path

import numpy as np

from frame_rates import BRIDGE_FPS
from publish import failed, publish

LIBRARY = Path(__file__).resolve().parents[1] / ".build" / "ashen.dylib"


def stream(path, draw, frames, fps, width, height, *, hdr, hevc=False, prores4444=False):
    # The native loop consumes each contiguous RGB8, RGB16 or P010 frame before calling again.
    prores = Path(path).suffix.lower() == ".mov"
    if (prores and (hdr or hevc)) or (prores4444 and not prores):
        raise ValueError("Use MOV for ProRes and MP4 for HEVC")
    callback = ct.CFUNCTYPE(ct.c_void_p, ct.c_int)
    pixels = error = None
    ahead = deque()
    # One producer keeps the three Metal slots full while the writer takes the last picture.
    def picture(index):
        while len(ahead)<min(3,frames-index):
            ahead.append(draw((index+len(ahead))/fps))
        return np.ascontiguousarray(ahead.popleft()())

    @callback
    def get(index):
        nonlocal pixels, error
        pixels = None  # Native conversion of the previous frame finished before this callback.
        try:
            pixels = next(ready)
            if hdr:
                if pixels.shape != (height*3//2,width) or pixels.dtype != np.uint16:
                    raise ValueError("Expected P010 at the requested dimensions")
            elif prores:
                if pixels.shape != (height, width, 3) or pixels.dtype != np.uint16:
                    raise ValueError("Expected RGB16 at the requested dimensions")
            elif pixels.shape != (height, width, 3) or pixels.dtype != np.uint8:
                raise ValueError("Expected RGB8 at the requested dimensions")
            return pixels.ctypes.data
        except BaseException as exc:
            error = exc
            return None

    lib = ct.CDLL(str(LIBRARY))
    writer = (lib.ashen_video_prores if prores else lib.ashen_video_hdr if hdr else
              lib.ashen_video_hevc if hevc else lib.ashen_video_stream)
    profile = (prores4444,) if prores else ()
    writer.argtypes = [ct.c_char_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
                       ct.c_char_p, ct.c_size_t, callback]+([ct.c_int] if prores else [])
    writer.restype = ct.c_int
    reason = ct.create_string_buffer(2048)

    def write(staging):
        status = writer(os.fsencode(staging), None, frames, fps, width, height, reason, len(reason), get, *profile)
        if error: raise error
        if status: failed(status, reason)
        if not staging.stat().st_size: raise RuntimeError("Empty video")

    with ThreadPoolExecutor(1) as worker:
        ready = worker.map(picture,range(frames),buffersize=1)
        publish(path, write)


def _plain(path: Path) -> bool:
    return path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1


def movie(directory: Path, ordered_paths: list[Path], fps: int, size: tuple[int, int]) -> Path:
    """Encode ordered PNGs via VideoToolbox and atomically publish a new MP4."""
    directory = Path(directory).resolve(strict=True)
    width, height = size
    if type(fps) is not int or fps not in (6, *BRIDGE_FPS) or not ordered_paths:
        raise ValueError("Expected a nonempty 6, 30, 60 or 120 fps take.")
    if any(type(x) is not int or x <= 0 or x % 2 for x in size):
        raise ValueError("H.264 requires positive even frame dimensions.")
    destination = directory / f"Bridge-{fps}fps.mp4"
    if os.path.lexists(destination):
        raise FileExistsError(f"Keeping existing movie at {destination}.")
    paths = [Path(path).absolute() for path in ordered_paths]
    for path in paths:
        if path.parent.resolve() != directory or path.suffix != ".png" or not _plain(path):
            raise ValueError(f"Expected an unlinked PNG inside the take: {path}")
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate frame paths in this take.")
    encoder = ct.CDLL(str(LIBRARY)).ashen_video_movie
    encoder.argtypes = [ct.c_char_p, ct.POINTER(ct.c_char_p), ct.c_int, ct.c_int,
                        ct.c_int, ct.c_int, ct.POINTER(ct.c_char), ct.c_size_t]
    encoder.restype = ct.c_int
    names = (ct.c_char_p * len(paths))(*(os.fsencode(p) for p in paths))
    error = ct.create_string_buffer(2048)

    def write(temp):
        status = encoder(os.fsencode(temp), names, len(paths), fps, width, height, error, len(error))
        if status: failed(status, error)
        if not temp.stat().st_size: raise RuntimeError("The MP4 writer returned an empty file.")
    publish(destination, write)
    return destination


def from_take(directory: Path) -> Path:
    """Allow an interrupted encode to be retried without repeating the render."""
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
    if mode not in ("full", "crossing", "preview") or type(fps) is not int:
        raise ValueError("Use a full, crossing, or preview take.")
    from compare import frame_plan
    indices = frame_plan(mode, fps)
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
