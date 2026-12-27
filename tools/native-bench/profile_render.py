"""Profile one Linux render and say where its time goes.

Runs linux/main.py in this process under cProfile, with every native call into the engine's C++ library
(the ``ashen_*`` symbols of .build/libashen_linux.so and the cloth library) timed on its own. Prints one JSON
object: wall time, CPU time, peak RAM, the time spent inside native C++ calls, inside the OpenGL driver
(moderngl methods), inside the encoder pipe, and the heaviest Python functions.

    .venv-linux/bin/python -I -B tools/native-bench/profile_render.py --out prof.json -- agent preview person --at 0.8
"""
import argparse
import cProfile
import ctypes
import json
import os
import pstats
import resource
import runpy
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NATIVE = defaultdict(lambda: [0, 0.0])        # name -> [calls, seconds]


class _Timed:
    """Stands in for a ctypes function: same attributes, timed calls."""

    def __init__(self, name, fn):
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_fn", fn)

    def __call__(self, *args):
        t = time.perf_counter()
        try:
            return self._fn(*args)
        finally:
            entry = NATIVE[self._name]
            entry[0] += 1
            entry[1] += time.perf_counter() - t

    def __getattr__(self, name):
        return getattr(self._fn, name)

    def __setattr__(self, name, value):
        setattr(self._fn, name, value)


def _patch_ctypes():
    original_getattr = ctypes.CDLL.__getattr__
    original_getitem = ctypes.CDLL.__getitem__
    cache = {}

    def wrap(lib, name, fn):
        if not name.startswith("ashen_"):
            return fn
        key = (id(lib), name)
        if key not in cache:
            cache[key] = _Timed(name, fn)
        return cache[key]

    def getattr_(self, name):
        return wrap(self, name, original_getattr(self, name))

    def getitem_(self, name):
        return wrap(self, name, original_getitem(self, name))

    ctypes.CDLL.__getattr__ = getattr_
    ctypes.CDLL.__getitem__ = getitem_


def _sum(stats, test):
    total, calls = 0.0, 0
    for (filename, _line, func), (cc, nc, tt, ct, _callers) in stats.stats.items():
        if test(filename, func):
            total += tt
            calls += nc
    return total, calls


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    parser.add_argument("--top", type=int, default=15)
    parser.add_argument("--no-cprofile", action="store_true",
                        help="time only the native calls: no Python profiler slowing the rest down")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    a = parser.parse_args()
    command = a.command[1:] if a.command[:1] == ["--"] else a.command
    _patch_ctypes()
    os.chdir(ROOT)
    sys.argv = ["linux/main.py", *command]
    sys.path.insert(0, str(ROOT / "linux"))
    profiler = cProfile.Profile()
    wall0, cpu0 = time.perf_counter(), time.process_time()
    status = 0
    if not a.no_cprofile:
        profiler.enable()
    try:
        runpy.run_path(str(ROOT / "linux/main.py"), run_name="__main__")
    except SystemExit as exc:
        status = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    finally:
        profiler.disable()
    wall, cpu = time.perf_counter() - wall0, time.process_time() - cpu0
    usage = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    if a.no_cprofile:
        profiler.enable(); profiler.disable()                # an empty profile keeps the report's shape
    stats = pstats.Stats(profiler)
    gl, gl_calls = _sum(stats, lambda f, fn: "mgl." in fn or "moderngl" in f or "glcontext" in fn)
    pipe, pipe_calls = _sum(stats, lambda f, fn: "of '_io.BufferedWriter'" in fn or "method 'write' of" in fn
                                                or "communicate" in fn or "method 'wait'" in fn)
    numpy_t, _ = _sum(stats, lambda f, fn: "numpy" in f or "numpy" in fn)
    scipy_t, _ = _sum(stats, lambda f, fn: "scipy" in f)
    native_total = sum(s for _, s in NATIVE.values())
    top = sorted(((tt, nc, f"{Path(f).name}:{line}:{fn}") for (f, line, fn), (cc, nc, tt, ct, _) in stats.stats.items()),
                 reverse=True)[:a.top]
    result = {
        "command": command,
        "exit": status,
        "wall_s": round(wall, 4),
        "cpu_s": round(cpu, 4),
        "cpu_utilisation": round(cpu / wall, 3) if wall else None,
        "children_cpu_s": round(children.ru_utime + children.ru_stime, 4),
        "peak_rss_mib": round(usage.ru_maxrss / 1024, 1),
        "children_peak_rss_mib": round(children.ru_maxrss / 1024, 1),
        "native_cpp_s": round(native_total, 4),
        "native_cpp_share": round(native_total / wall, 4) if wall else None,
        "native_calls": {k: {"calls": c, "seconds": round(s, 4)} for k, (c, s) in sorted(NATIVE.items())},
        "opengl_driver_s": round(gl, 4),
        "opengl_driver_share": round(gl / wall, 4) if wall else None,
        "encoder_pipe_s": round(pipe, 4),
        "numpy_s": round(numpy_t, 4),
        "scipy_s": round(scipy_t, 4),
        "top_self_time": [{"seconds": round(t, 4), "calls": n, "where": w} for t, n, w in top],
    }
    text = json.dumps(result, indent=1)
    if a.out:
        a.out.write_text(text + "\n")
    print(text, file=sys.stderr)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
