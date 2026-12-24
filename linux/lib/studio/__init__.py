"""Linux studio: the Mac shot and agent modules with OpenGL rendering and FFmpeg export.

Modules not found here (agent, schema, scene, world, sound) load unchanged from mac/studio.
"""
from pathlib import Path

__path__.append(str(Path(__file__).resolve().parents[3] / "mac" / "studio"))
