"""Headless OpenGL contexts for Linux.

ModernGL picks X11 by default on Linux. Ashen renders offscreen, so this module
makes EGL the default backend for every standalone context, including the ones
the original Core and Bridge code create. EGL works on a GPU-less server through
Mesa llvmpipe and on NVIDIA, AMD or Intel GPUs through their EGL drivers.

ASHEN_GL_BACKEND=x11 restores the X11 path. ASHEN_EGL_DEVICE picks an EGL device
by index when a machine exposes several (0 by default).

On Google Colab and many GPU containers the NVIDIA EGL library is mounted but not
registered with libglvnd, so EGL quietly falls back to llvmpipe. nvidia_egl_hint()
spots that case and says how to register it (found by halthinks/ashen-engineX).
"""
from ctypes.util import find_library
import functools
import os
from pathlib import Path
import shutil

import moderngl

SOFTWARE = ("llvmpipe", "softpipe", "swiftshader", "lavapipe")
_original = moderngl.create_standalone_context


def settings():
    backend = os.environ.get("ASHEN_GL_BACKEND", "egl").strip().lower() or "egl"
    if backend not in ("egl", "x11"):
        raise SystemExit("Set ASHEN_GL_BACKEND to egl or x11.")
    result = {"backend": backend}
    if backend == "egl" and os.environ.get("ASHEN_EGL_DEVICE"):
        try:
            result["device_index"] = int(os.environ["ASHEN_EGL_DEVICE"])
        except ValueError:
            raise SystemExit("ASHEN_EGL_DEVICE should be a device number such as 0 or 1.") from None
    return result


@functools.wraps(_original)
def create_standalone_context(*args, **kwargs):
    for key, value in settings().items():
        kwargs.setdefault(key, value)
    egl = kwargs["backend"] == "egl"
    if not egl:
        del kwargs["backend"]  # glcontext only knows the name egl and uses X11 without one.
    elif "libgl" not in kwargs:
        kwargs["libgl"] = find_library("GL") or find_library("OpenGL")
    try:
        return _original(*args, **kwargs)
    except Exception as exc:
        if egl:
            raise RuntimeError(
                f"Could not create a headless OpenGL context through EGL ({exc}). "
                "For Mesa on Debian or Ubuntu run sudo apt install libgl1 libegl1 libegl-mesa0 libgl1-mesa-dri. "
                "See LINUX.md.") from exc
        raise


def install():
    """Route every standalone context through EGL. Safe to call more than once."""
    moderngl.create_standalone_context = create_standalone_context


VENDOR_FILE = "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"
NVIDIA_EGL = ("/usr/lib64-nvidia/libEGL_nvidia.so.0", "/usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.0",
              "/usr/local/nvidia/lib64/libEGL_nvidia.so.0", "/usr/lib/aarch64-linux-gnu/libEGL_nvidia.so.0")


def nvidia_egl_library():
    """Path of an NVIDIA EGL library that libglvnd has not been told about, if any."""
    if not shutil.which("nvidia-smi") or os.path.exists(VENDOR_FILE):
        return None
    for path in NVIDIA_EGL:
        if os.path.isfile(path):
            return path
    # Check common driver locations first. Do not follow directory symlinks
    # while looking for a driver installed in an alternate location.
    for directory in Path("/usr").glob("lib*"):
        for candidate in directory.rglob("libEGL_nvidia.so.0"):
            if candidate.is_file():
                return str(candidate)
    return None


def nvidia_egl_hint(renderer):
    """Advice when an NVIDIA GPU is present but rendering landed on a software rasteriser."""
    if not describe({"GL_RENDERER": renderer})[1]:
        return None
    library = nvidia_egl_library()
    if not library:
        return None
    return (f"An NVIDIA GPU is present but EGL is using {renderer}. Register its EGL driver with "
            f"`sudo linux/register-nvidia-egl.sh` (it points {VENDOR_FILE} at {library}), then run again.")


def describe(info):
    """A short device description and whether it is a software rasteriser."""
    name = info.get("GL_RENDERER", "unknown")
    return name, any(word in name.lower() for word in SOFTWARE)
