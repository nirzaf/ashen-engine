"""Run a render with two builds of the native library side by side and report where their outputs part.

The engine uses its own .build/libashen_linux.so as usual. Every call into ashen_clay, ashen_clay_take,
ashen_clay_field, ashen_clay_wear and ashen_bend is also made into a second build of the same sources (the twin),
on copies of the outputs, and the two results are compared value by value. The render itself only ever sees the
first library's results.

    # build the twin, for example with Clang:
    clang++ -std=c++17 -O3 -shared -fPIC -pthread -Wno-unknown-pragmas -Ilinux/native \
        mac/metal/Cloth.cpp mac/metal/Clay.cpp linux/native/bend.cpp linux/native/picture.cpp -o /tmp/twin.so
    TMPDIR=$(mktemp -d) .venv-linux/bin/python -I -B tools/native-bench/twin_check.py --twin /tmp/twin.so \
        --out twin.json -- agent sculpt twincheck --start man
"""
import argparse
import ctypes as ct
import json
import os
import runpy
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REPORT = defaultdict(lambda: {"calls": 0, "identical_calls": 0, "values": 0, "differing": 0, "max_abs": 0.0,
                              "max_rel": 0.0, "first_difference_call": None})
TWIN = None
STOP = 0
pending = {}


class _Stop(BaseException):
    """Ends the render early, after --stop-after calls of ashen_clay_field."""


def addr(arg):
    return ct.cast(arg, ct.c_void_p).value


def floats(arg, n):
    return np.ctypeslib.as_array(ct.cast(arg, ct.POINTER(ct.c_float)), shape=(n,)) if n else np.zeros(0, "f4")


def note(name, a, b):
    r = REPORT[name]
    r["calls"] += 1
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        r["shape_mismatch"] = [list(a.shape), list(b.shape)]
        if r["first_difference_call"] is None:
            r["first_difference_call"] = r["calls"]
        return
    if a.dtype.kind == "f":
        diff = ~((a == b) | (np.isnan(a) & np.isnan(b)))
    else:
        diff = a != b
    n = int(diff.sum())
    r["values"] += int(a.size)
    if n == 0:
        r["identical_calls"] += 1
        return
    r["differing"] += n
    if r["first_difference_call"] is None:
        r["first_difference_call"] = r["calls"]
    if a.dtype.kind == "f":
        d = np.abs(a[diff].astype(np.float64) - b[diff].astype(np.float64))
        d = d[np.isfinite(d)]
        if d.size:
            r["max_abs"] = max(r["max_abs"], float(d.max()))
            r["max_rel"] = max(r["max_rel"], float((d / np.maximum(np.abs(a[diff][np.isfinite(d)]), 1e-12)).max()))


def wrap(name, fn):
    twin = getattr(TWIN, name)

    def clay_field(*args):
        n = args[6].value if isinstance(args[6], ct.c_int64) else int(args[6])
        out = np.empty(n, "f4")
        fn(*args)
        twin(*args[:8], out.ctypes.data_as(ct.c_void_p))
        note(name, floats(args[8], n).copy(), out)
        if STOP and REPORT[name]["calls"] >= STOP:
            raise _Stop

    def clay(*args):
        fn(*args)
        mine = np.ctypeslib.as_array(ct.cast(args[8], ct.POINTER(ct.c_int64)), shape=(2,)).copy()
        theirs = np.zeros(2, "i8")
        twin(*args[:8], theirs.ctypes.data_as(ct.c_void_p))
        pending["sizes"] = (mine, theirs)
        note(name + " (sizes)", mine, theirs)

    def take(*args):
        fn(*args)
        mine, theirs = pending.pop("sizes", (None, None))
        if mine is None:
            return
        v, e = int(theirs[0]), int(theirs[1])
        p, q, s, i = np.empty(3 * v, "f4"), np.empty(3 * v, "f4"), np.empty(6 * v, "f4"), np.empty(e, "u4")
        twin(*(x.ctypes.data_as(ct.c_void_p) for x in (p, q, s, i)))
        mv, me = int(mine[0]), int(mine[1])
        note(name + " points", floats(args[0], 3 * mv).copy(), p)
        note(name + " normals", floats(args[1], 3 * mv).copy(), q)
        note(name + " corners", np.ctypeslib.as_array(ct.cast(args[3], ct.POINTER(ct.c_uint32)), shape=(me,)).copy() if me else np.zeros(0, "u4"), i)

    def wear(*args):
        n = args[1].value if isinstance(args[1], ct.c_int64) else int(args[1])
        before = floats(args[0], 3 * n).copy()
        fn(*args)
        theirs = before.copy()
        twin(theirs.ctypes.data_as(ct.c_void_p), *args[1:])
        note(name, floats(args[0], 3 * n).copy(), theirs)

    def bend(*args):
        count = int(args[5].value if hasattr(args[5], "value") else args[5])
        out_p, out_n = np.empty(3 * count, "f4"), np.empty(3 * count, "f4")
        fn(*args)
        twin(*args[:9], out_p.ctypes.data_as(ct.c_void_p), out_n.ctypes.data_as(ct.c_void_p))
        note(name + " points", floats(args[9], 3 * count).copy(), out_p)
        note(name + " normals", floats(args[10], 3 * count).copy(), out_n)

    return {"ashen_clay_field": clay_field, "ashen_clay": clay, "ashen_clay_take": take, "ashen_clay_wear": wear,
            "ashen_bend": bend}.get(name, fn)


class Proxy:
    """Stands in for a ctypes function. argtypes and restype set on it reach both libraries' functions."""

    def __init__(self, name, fn):
        object.__setattr__(self, "_fn", fn)
        object.__setattr__(self, "_call", wrap(name, fn))
        object.__setattr__(self, "_twin", getattr(TWIN, name))

    def __call__(self, *args):
        return self._call(*args)

    def __getattr__(self, name):
        return getattr(self._fn, name)

    def __setattr__(self, name, value):
        setattr(self._fn, name, value)
        setattr(self._twin, name, value)


def patch(library):
    original = ct.CDLL.__getattr__
    library = str(Path(library).resolve())

    def getattr_(self, name):
        fn = original(self, name)
        if name.startswith("ashen_") and os.path.realpath(self._name) == library:
            w = Proxy(name, fn)
            object.__setattr__(self, name, w)
            return w
        return fn

    ct.CDLL.__getattr__ = getattr_


def main():
    global TWIN, STOP
    p = argparse.ArgumentParser()
    p.add_argument("--twin", required=True)
    p.add_argument("--library", default=str(ROOT / ".build/libashen_linux.so"))
    p.add_argument("--out", type=Path)
    p.add_argument("--stop-after", type=int, default=0, help="stop after this many ashen_clay_field calls")
    p.add_argument("command", nargs=argparse.REMAINDER)
    a = p.parse_args()
    command = a.command[1:] if a.command[:1] == ["--"] else a.command
    TWIN = ct.CDLL(str(Path(a.twin).resolve()))
    STOP = a.stop_after
    patch(a.library)
    os.chdir(ROOT)
    sys.argv = ["linux/main.py", *command]
    sys.path.insert(0, str(ROOT / "linux"))
    try:
        runpy.run_path(str(ROOT / "linux/main.py"), run_name="__main__")
    except (SystemExit, _Stop):
        pass
    text = json.dumps(dict(REPORT), indent=1)
    if a.out:
        a.out.write_text(text + "\n")
    print(text, file=sys.stderr)


if __name__ == "__main__":
    main()
