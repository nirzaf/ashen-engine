"""Linux studio: the Mac shot and agent modules with OpenGL rendering and FFmpeg export.

Modules not found here (agent, schema, scene, world, sound) load unchanged from mac/studio.
"""
from pathlib import Path
import sys

__path__.append(str(Path(__file__).resolve().parents[3] / "mac" / "studio"))

if sys.argv[0] == "-c":                                       # a helper of a film starts here and not in main.py
    from .update import use
    engine = use()
