"""Linux builds each part of the native library the first time it is needed."""
from pathlib import Path


def linux_build(library, name, inputs):
    """Resolve the same inputs and cache key for discovery and compilation."""
    import hashlib
    import platform
    import shutil

    root = library.parents[1]
    include = root / "linux/native"
    sources, headers = ([root / k for k in some] for some in inputs)
    key = hashlib.sha256(b"".join(k.read_bytes() for k in (*sources, *headers))).hexdigest()[:16]
    target = library.parent / f"{name}-{platform.machine()}-{key}.so"
    compiler = shutil.which("g++") or shutil.which("clang++")
    return sources, include, target, compiler


def linux_library(library, name, inputs):
    import subprocess
    import tempfile

    sources, include, target, compiler = linux_build(library, name, inputs)
    if not target.is_file():
        if not compiler:
            raise RuntimeError(f"Linux {name} needs a C++17 compiler. Install g++ or clang++ and retry")
        target.parent.mkdir(parents=True, exist_ok=True)
        # Concurrent shots must never open a partially linked library.
        with tempfile.TemporaryDirectory(dir=target.parent) as work:
            output = Path(work) / f"{name}.so"
            build = subprocess.run([compiler, "-std=c++17", "-O3", "-fPIC", "-shared", "-pthread",
                                    "-I", include, "-x", "c++", *sources, "-o", output], capture_output=True, text=True)
            if build.returncode:
                raise RuntimeError(f"Could not build Linux {name} with {compiler}. {build.stderr.strip()}")
            output.replace(target)
    return target


def arrays():
    """Install NumPy's data allocator in the launching context. New threads inherit it. Without a compiler or with a
    library from before, arrays come from NumPy alone."""
    import ctypes as ct
    import sys
    from numpy._core._multiarray_umath import _ARRAY_API
    from .machine import affordable, TEST_ROOM

    library = Path(__file__).resolve().parents[2]/".build/ashen.dylib"
    try:
        if sys.platform == "linux":
            library = linux_library(library, "arrays", (("mac/metal/Arrays.cpp",), ()))
        lib = ct.CDLL(str(library))
        lib.ashen_arrays
    except (OSError, RuntimeError, AttributeError): return None, None, lambda: None

    @ct.CFUNCTYPE(None, ct.POINTER(ct.c_size_t))
    def measure(room):
        try: room[0] = max(0, min(TEST_ROOM, affordable()))
        except Exception: room[0] = sys.maxsize

    # NumPy 2.5, __multiarray_api.h: SetHandler and the address of DefaultHandler.
    ptr, obj = ct.c_void_p, ct.py_object
    get = ct.PYFUNCTYPE(ptr, obj, ct.c_char_p)(("PyCapsule_GetPointer", ct.pythonapi))
    new = ct.PYFUNCTYPE(obj, ptr, ct.c_char_p, ptr)(("PyCapsule_New", ct.pythonapi))
    api = ct.cast(get(_ARRAY_API, None), ct.POINTER(ptr))
    original = ct.cast(api[306], ct.POINTER(obj))[0]
    lib.ashen_arrays.argtypes, lib.ashen_arrays.restype = (ptr, type(measure)), ptr
    handler = lib.ashen_arrays(get(original, b"mem_handler"), measure)
    if not handler: return None, None, lambda: None
    set_handler = ct.PYFUNCTYPE(obj, obj)(api[304])
    capsule = new(handler, b"mem_handler", None)
    set_handler(capsule)
    lib.ashen_refused.restype = ct.c_size_t
    return lib, measure, lambda: set_handler(capsule)
