"""Headless OpenGL renderer with the original Ashen Core 0.1.0rc6 scene API.

Linux adaptation of Ashen Core, copyright 2026 Nick, Apache-2.0. The scene,
geometry, output, examples and CLI modules are the verified originals; only
renderer.py is replaced with a port of the Mac Metal shaders (mac/metal/Core.metal),
so Python shots and agent scenes look the same on Linux and on the Mac.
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
