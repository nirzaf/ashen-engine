"""Headless OpenGL renderer with the original Ashen Core 0.1.0rc6 scene API.

Linux adaptation of Ashen Core, copyright 2026 Nick, Apache-2.0. The scene,
geometry, output, examples and CLI modules are the verified originals; the
OpenGL renderer adds Studio lighting and off-camera secondary rays. See
docs/rendering-parity.md for differences from the Metal implementation.
"""
from pathlib import Path

# Share the verified scene, geometry, output, CLI and example modules in place.
__path__.append(str(Path(__file__).resolve().parents[3] / "Ashen Core/src/ashen_core"))

from .scene import Camera, Material, Mesh, Scene, Sun
from .geometry import box, cylinder, lathe, prism, ring, triangles
from .output import render_sequence, save_png
from .renderer import Renderer

__all__ = [
    "Camera", "Material", "Mesh", "Scene", "Sun", "Renderer",
    "box", "cylinder", "lathe", "prism", "ring", "triangles",
    "render_sequence", "save_png",
]
