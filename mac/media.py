"""Read, join and shrink movies and sound. A Mac needs nothing installed for it.

linux/lib/media.py has the same five functions on FFmpeg.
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
from publish import publish, shrink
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
            ("draw", None, out, whole, whole, out),
            ("colour", None, out, whole, whole, out),
            ("close", None, out),
            ("sound", out, text, real, real, out, *error),
            ("take", ct.c_longlong, out, out),
            ("join", whole, ct.POINTER(text), whole, text, NEXT, *error),
            ("copy", whole, text, text, whole, whole, real, whole, *error)):
        function = getattr(lib, "ashen_media_"+name)
        function.argtypes, function.restype = args, result
    return lib


def call(name, *args, bad=lambda status: status):
    reason = ct.create_string_buffer(1024)
    result = getattr(native(), "ashen_media_"+name)(*args, reason, len(reason))
    if bad(result):
        raise RuntimeError(reason.value.decode(errors="replace"))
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
    name = "prores" if name[:2]=="ap" else "aac" if name[:3]=="aac" else NAMES.get(name, name.strip("."))
    size = (found.width,found.height)[::-1 if found.turn%2 else 1]
    fps = round(found.fps,5)
    return dict(seconds=found.seconds, width=size[0], height=size[1], fps=int(fps) if fps==int(fps) else fps,
                frames=found.frames, codec=name, sound=bool(found.sound))


@anything
def frames(path, width, height, *, at=None, fps=None, gray=False, also=None):
    """Yield pictures as uint8 arrays: every frame, one per `fps` step, or those on screen at the seconds in `at`.
    While every frame goes by in gray, `also` can keep a few in colour: (width, height, {second: None}) is filled in."""
    found = look(path)
    w,h = (height,width) if found.turn%2 else (width,height)
    start,end = ct.c_double(), ct.c_double()
    movie = call("open", os.fsencode(path), gray, bad=lambda handle: not handle)

    def step():
        return call("next", movie, ct.byref(start), ct.byref(end), bad=lambda status: status<0)

    def upright(image):
        return np.ascontiguousarray(np.rot90(image, -found.turn)) if found.turn else image

    def draw():
        image = np.empty((h,w) if gray else (h,w,3), np.uint8)
        native().ashen_media_draw(movie, w, h, image.ctypes.data)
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


@anything
def sound(path, rate=48000, *, start=0, seconds=np.inf):
    """All of a file's sound as stereo floats, or `seconds` of it from `start`."""
    own = ct.c_double()
    held = call("sound", os.fsencode(path), start, seconds, ct.byref(own), bad=lambda handle: not handle)
    samples = np.empty((native().ashen_media_take(held,None),2), np.float32)
    native().ashen_media_take(held, samples.ctypes.data)
    if len(samples) and own.value != rate:
        from scipy.signal import resample_poly
        ratio = Fraction(rate)/Fraction(own.value)
        samples = resample_poly(samples, ratio.numerator, ratio.denominator, axis=0, window=("kaiser",8.))
    return samples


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
        finally:
            if error:
                raise error

    publish(dest, write)


@anything
def copy(path, dest, *, height, megabytes):
    """A smaller HEVC copy that fits in `megabytes`, with its sound."""
    turned = look(path).turn%2

    def encode(staging, wide, high, video, audio):
        size = (high,wide) if turned else (wide,high)
        call("copy", os.fsencode(path), os.fsencode(staging), *size, video, audio)

    shrink(info(path), dest, height, megabytes, encode)
