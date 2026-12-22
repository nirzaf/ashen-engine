"""Headless OpenGL contexts for Linux.

ModernGL picks X11 by default on Linux. Ashen renders offscreen, so this module
makes EGL the default backend for every standalone context, including the ones
the original Core and Bridge code create. EGL works on a GPU-less server through
Mesa llvmpipe and on NVIDIA, AMD or Intel GPUs through their EGL drivers.

ASHEN_GL_BACKEND=x11 restores the X11 path. ASHEN_EGL_DEVICE picks an EGL device
by index when a machine exposes several (0 by default).
"""
import functools
import os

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
    try:
        return _original(*args, **kwargs)
    except Exception as exc:
        if kwargs.get("backend") == "egl":
            raise RuntimeError(
                f"Could not create a headless OpenGL 3.3+ context through EGL ({exc}). "
                "Install the Mesa EGL drivers, for example: sudo apt install libegl1 libgl1-mesa-dri. "
                "See LINUX.md.") from exc
        raise


def install():
    """Route every standalone context through EGL. Safe to call more than once."""
    moderngl.create_standalone_context = create_standalone_context


def describe(info):
    """A short device description and whether it is a software rasteriser."""
    name = info.get("GL_RENDERER", "unknown")
    return name, any(word in name.lower() for word in SOFTWARE)
