"""Read, join and shrink movies and sound. A Mac needs nothing installed for it.

linux/lib/media.py has the same interface on FFmpeg.
"""
import ctypes as ct
from fractions import Fraction
from functools import cache, wraps
import importlib.util
import os
from pathlib import Path
import shutil

import numpy as np

from encode import LIBRARY
from publish import FinishTimeout, failed, publish, shrink
from studio.schema import Problem

NAMES = {"avc1":"h264", "avc3":"h264", "hvc1":"hevc", "hev1":"hevc", "av01":"av1", "vp09":"vp9", "lpcm":"pcm"}


class Info(ct.Structure):
    _fields_ = [("seconds",ct.c_double), ("fps",ct.c_double), ("frames",ct.c_longlong), ("width",ct.c_int),
                ("height",ct.c_int), ("turn",ct.c_int), ("sound",ct.c_int), ("codec",ct.c_char*32)]


NEXT = ct.CFUNCTYPE(ct.c_void_p, ct.POINTER(ct.c_int))


@cache
def native():
    lib = ct.CDLL(str(LIBRARY))
    text, real, whole, out = ct.c_char_p, ct.c_double, ct.c_int, ct.c_void_p
    error = text, ct.c_size_t
    for name, result, *args in (
            ("info", whole, text, out, *error),
            ("open", out, text, whole, *error),
            ("seek", whole, out, real, *error),
            ("next", whole, out, out, out, *error),
            ("draw", None, out, whole, whole, whole, whole, whole, whole, out),
            ("colour", None, out, whole, whole, out),
            ("close", None, out),
            ("sound", out, text, real, real, out, *error),
            ("read_sound", whole, out, out, whole, *error),
            ("close_sound", None, out),
            ("join", whole, ct.POINTER(text), whole, text, NEXT, *error),
            ("copy", whole, text, text, whole, whole, real, whole, *error),
            ("carry", whole, text, text, text, *error)):
        function = getattr(lib, "ashen_media_"+name)
        function.argtypes, function.restype = args, result
    return lib


def call(name, *args, bad=lambda status: status):
    reason = ct.create_string_buffer(1024)
    result = getattr(native(), "ashen_media_"+name)(*args, reason, len(reason))
    if bad(result): failed(result, reason)
    return result


def look(path):
    found = Info()
    call("info", os.fsencode(path), ct.byref(found))
    return found


@cache
def ffmpeg():
    source = Path(__file__).resolve().parents[1]/"linux/lib/media.py"
    spec = importlib.util.spec_from_file_location("ffmpeg_media", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def anything(function):
    """Send the few files a Mac cannot open, such as .mkv, to FFmpeg when it is there."""
    @wraps(function)
    def run(path, *args, **options):
        for file in map(Path, path if isinstance(path,(list,tuple)) else [path]):
            if not file.is_file():
                raise Problem("file", f"There is no file at {file}")
            try:
                if file.suffix.lower() in (".mkv",".webm",".avi"):
                    raise RuntimeError
                look(file)
            except RuntimeError:
                options.pop("also", None)
                if shutil.which("ffmpeg"):
                    return getattr(ffmpeg(), function.__name__)(path, *args, **options)
                raise Problem("file", f"This Mac cannot open {file.name}. Use .mp4, .mov or .m4v for a movie and .m4a, "
                                      ".mp3, .wav, .aiff or .flac for sound, or install FFmpeg") from None
        return function(path, *args, **options)
    return run


@anything
def info(path):
    found = look(path)
    name = found.codec.decode().strip().lower()
    if name.startswith("ap"):
        name = "prores4444" if name == "ap4h" else "prores"
    else:
        name = "aac" if name.startswith("aac") else NAMES.get(name, name.strip("."))
    size = (found.width,found.height)[::-1 if found.turn%2 else 1]
    fps = round(found.fps,5)
    return dict(seconds=found.seconds, width=size[0], height=size[1], fps=int(fps) if fps==int(fps) else fps,
                frames=found.frames, codec=name, sound=bool(found.sound))


@anything
def frames(path, width, height, *, at=None, fps=None, gray=False, also=None, deep=False, crop=None):
    """Yield uint8 pictures or uint16 RGB for ProRes: every frame, one per `fps` step, or those on screen at the seconds in `at`.
    While every frame goes by in gray, `also` can keep a few in colour: (width, height, {second: None}) is filled in."""
    found = look(path)
    x,y,w,h = (0,0,width,height) if crop is None else crop
    if not (0 <= x < x+w <= width and 0 <= y < y+h <= height):
        raise ValueError("Crop must lie inside the scaled frame.")
    # Undo the display rotation on the rectangle before sampling the stored picture.
    for _ in range(found.turn):
        x,y,w,h = y,width-x-w,h,w
        width,height = height,width
    start,end = ct.c_double(), ct.c_double()
    movie = call("open", os.fsencode(path), 1 if gray else 2 if deep else 0, bad=lambda handle: not handle)

    def step():
        return call("next", movie, ct.byref(start), ct.byref(end), bad=lambda status: status<0)

    def upright(image):
        return np.ascontiguousarray(np.rot90(image, -found.turn)) if found.turn else image

    def draw():
        image = np.empty((h,w) if gray else (h,w,3), np.uint16 if deep and not gray else np.uint8)
        native().ashen_media_draw(movie, width, height, x, y, w, h, image.ctypes.data)
        return upright(image)

    def colour(width, height):
        image = np.empty((width,height,3) if found.turn%2 else (height,width,3), np.uint8)
        native().ashen_media_colour(movie, image.shape[1], image.shape[0], image.ctypes.data)
        return upright(image)

    try:
        if at is None and fps is None:
            call("seek", movie, 0)
            left = sorted(also[2], reverse=True) if also else []
            while step():
                while left and left[-1]+1e-4<end.value:
                    also[2][left.pop()] = colour(*also[:2])
                yield draw()
            return
        if at is None:
            at = np.arange(int(np.ceil(found.seconds*fps-1e-6)))/fps
        reading = False
        for t in at:
            # A tenth of a millisecond forgives a time rounded just below its frame.
            t = min(max(float(t),0), found.seconds-.5/found.fps)+1e-4
            if not reading or t<start.value or t>end.value+1:
                call("seek", movie, t)
                reading = step()
            while reading and end.value<=t:
                reading = step()
            yield draw()
    finally:
        native().ashen_media_close(movie)


def _sound(path, rate, start, seconds):
    """Decode once. Another rate goes through one filter piece by piece, each with enough around it that the seams are exact."""
    own = ct.c_double()
    held = call("sound", os.fsencode(path), start, seconds, ct.byref(own), bad=lambda handle: not handle)
    ratio = Fraction(rate)/Fraction(own.value); up, down = ratio.numerator, ratio.denominator
    room = down*(10*max(up, down)//(up*down)+1); size = down*max(1, 48000//down)
    rest = np.zeros((room, 2), np.float32)
    try:
        while True:
            samples = np.empty((48000, 2), np.float32)
            n = call("read_sound", held, samples.ctypes.data, len(samples), bad=lambda n: n < 0)
            if ratio == 1:
                if n: yield samples[:n]
            else:
                from scipy.signal import resample_poly
                filtered = lambda part: resample_poly(part, up, down, axis=0, window=("kaiser",8.))[room*up//down:]
                rest = np.concatenate((rest, samples[:n]))
                while len(rest) > 2*room+size:
                    yield filtered(rest[:2*room+size])[:size*up//down]
                    rest = rest[size:]
                if n < len(samples) and len(rest) > room: yield filtered(rest)
            if n < len(samples): return
    finally:
        native().ashen_media_close_sound(held)


@anything
def sound_blocks(path, *, start=0, seconds=np.inf):
    """One second of 48 kHz stereo at a time. Only the last block may be short."""
    rest = np.empty((0, 2), np.float32)
    for samples in _sound(path, 48000, start, seconds):
        rest = np.concatenate((rest, samples)) if len(rest) else samples
        while len(rest) >= 48000:
            yield rest[:48000]
            rest = rest[48000:]
    if len(rest): yield rest


@anything
def sound(path, rate=48000, *, start=0, seconds=np.inf):
    """All of a file's sound as stereo floats, or `seconds` of it from `start`."""
    parts = list(_sound(path, rate, start, seconds))
    if len(parts) == 1:
        return parts[0]
    return np.concatenate(parts) if parts else np.empty((0, 2), np.float32)


@anything
def join(paths, dest, sound=None):
    """Put movies end to end without touching a frame. `sound` is stereo at 48 kHz, whole or in blocks."""
    blocks = iter([sound] if isinstance(sound,np.ndarray) else sound if sound is not None else ())
    held = error = None

    @NEXT
    def following(count):
        nonlocal held, error
        try:
            for block in blocks:
                held = np.ascontiguousarray(block, np.float32)
                if held.ndim!=2 or held.shape[1]!=2:
                    raise ValueError("Sound needs two channels")
                if len(held):
                    count[0] = len(held)
                    return held.ctypes.data
        except BaseException as exc:
            error = exc
        return None

    def write(staging):
        try:
            call("join", (ct.c_char_p*len(paths))(*map(os.fsencode,paths)), len(paths), os.fsencode(staging),
                 NEXT() if sound is None else following)
        except RuntimeError as exc:
            if not error or isinstance(exc, FinishTimeout): raise
        if error: raise error

    publish(dest, write)


@anything
def copy(path, dest, *, height, megabytes):
    """A smaller HEVC copy that fits in `megabytes`, with its sound."""
    turned = look(path).turn%2

    def encode(staging, wide, high, video, audio):
        size = (high,wide) if turned else (wide,high)
        call("copy", os.fsencode(path), os.fsencode(staging), *size, video, audio)

    shrink(info(path), dest, height, megabytes, encode)


@anything
def carry(paths, dest):
    """The picture of the first movie with the sound of the second, both copied as they are."""
    publish(dest, lambda staging: call("carry", *map(os.fsencode, paths), os.fsencode(staging)))
