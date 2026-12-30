"""Linux media and fonts for the launcher and its helpers."""
import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def borrow(name, path):
    """Load a file of Ashen under a name, in place of the Mac's of that name."""
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


def install():
    from ashen_core import Renderer
    Renderer.draws_pieces = False       # Warp borrows the Mac scene but draws the whole mesh.
    borrow("media", "linux/lib/media.py")
    if sys.platform != "darwin":
        borrow("studio.letters", "linux/lib/studio/letters.py")
