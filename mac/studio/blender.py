"""Blender, where somebody has it: it opens kinds of files that only it knows and keeps a scene as a .blend. Ashen needs it for nothing."""
from functools import lru_cache
import os
from pathlib import Path
import shutil
import subprocess
import sys

from .render import ROOT
from .schema import Problem

SIDE = ROOT/"connect"/"blender"/"ashen.py"
READS = (".blend", ".abc", ".bvh", ".dae", ".x3d", ".svg", ".3mf")              # each if the Blender that is here has it
WRITES = (".blend", ".abc", ".fbx")


@lru_cache(1)
def found():
    """Where Blender is on this computer, if it is."""
    asked = os.environ.get("BLENDER"); rows = [asked, *(sorted(str(p) for top in (Path("/Applications"), Path.home()/"Applications") for p in top.glob("Blender*.app/Contents/MacOS/Blender"))[::-1] if sys.platform == "darwin" else ()), shutil.which("blender")]
    return next((p for p in rows if p and os.access(p, os.X_OK)), None)


def turn(source, file, sky=None):
    """Have Blender open one file and keep it as another. It opens no window and runs nothing a .blend brings along."""
    app = found()
    if not app: raise Problem("file", f"Only Blender opens {Path(source).suffix} files, and it is not on this computer")
    done = subprocess.run([app, "-b", "--factory-startup", "--disable-autoexec", "--python-exit-code", "3", "-P", str(SIDE), "--", "turn", str(Path(source).resolve()), str(Path(file).resolve()), str(sky or "")], capture_output=True, text=True, errors="replace")
    if done.returncode or not Path(file).is_file():
        said = [q for q in (done.stdout+done.stderr).splitlines() if q.startswith("ASHEN ")] or [q for q in (done.stdout+done.stderr).splitlines() if "Error" in q]; raise Problem("file", f"Blender could not do that. {said[-1].removeprefix('ASHEN ') if said else 'It said nothing about why'}")
