"""Compare two completed Linux takes of the same Bridge shot, side by side.

Wraps the Mac fork's compare.py (adapted from Ashen Bridge rc6 compare.py,
copyright 2026 Nick, Apache-2.0) and accepts OpenGL receipts from linux/bridge.py.
"""
import importlib.util
import json
import os
from pathlib import Path

from PIL import Image

_spec = importlib.util.spec_from_file_location(
    "mac_compare", Path(__file__).resolve().parents[1] / "mac" / "compare.py")
_mac = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mac)
frame_plan, plain, PINS = _mac.frame_plan, _mac.plain, _mac.PINS


def read(folder, pins):
    """The Mac take checks, for receipts written by the Linux OpenGL renderer."""
    from reach.resources import inputs
    if os.path.lexists(folder / "Incomplete.html") or not all(
            plain(folder / file) for file in ("receipt.json", "settings.json")):
        raise ValueError(f"Missing receipt or incomplete take in {folder}.")
    receipt = json.loads((folder / "receipt.json").read_bytes())
    settings = json.loads((folder / "settings.json").read_bytes())
    if (receipt["backend"] != "OpenGL" or receipt["denied"] != []
            or receipt["scene"]["settings"] != settings or receipt["kit"] != pins["kit"]
            or receipt["pins_sha256"] != PINS or not receipt["device"]
            or sorted(receipt["resources"]) != sorted(inputs())):
        raise ValueError(f"Unverified OpenGL render or mismatched settings in {folder}.")
    indices = frame_plan(receipt["mode"], receipt["fps"])
    rows = receipt["frames"]
    names = [f"F{i:03}.png" for i in indices]
    draft = receipt["mode"] in ("preview", "still")
    size = (640, 360) if draft else (1920, 1080)
    if len(rows) != len(names) or set(folder.glob("F*.png")) != {folder / n for n in names}:
        raise ValueError(f"Incomplete or unexpected pictures in {folder}.")
    for row, index, name in zip(rows, indices, names):
        path = folder / name
        if (row["frame"] != index or row["png"] != name or not plain(path)
                or len(row["samples"]) != (1 if draft else 8)):
            raise ValueError(f"Check {path} against its receipt.")
        with Image.open(path) as image:
            if image.format != "PNG" or image.size != size:
                raise ValueError(f"Unexpected dimensions or format in {path}.")
            image.verify()
    return receipt, indices


_mac.read = read


def main(argv):
    return _mac.main(argv)
