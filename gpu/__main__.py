"""Isolated entry point. Run python -I -B gpu [--device cuda:0] core doctor."""
import argparse
from functools import partial
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mac"))


def borrow(name, path):
    """Load a module of the Linux engine in place of the Mac's of that name."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "linux" / path)
    sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


def main():
    parser = argparse.ArgumentParser(prog="python -I -B gpu", description=__doc__)
    parser.add_argument("--device", default="cuda:0", help="cuda:N, or cpu for reference testing")
    parser.add_argument("command", choices=("core", "agent", "shot"))
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    try:
        # Movies and sound go through FFmpeg here, as they do on any Linux machine, and titles use its fonts.
        borrow("media", "lib/media.py")
        if sys.platform != "darwin":
            borrow("studio.letters", "lib/studio/letters.py")
        from backend import Renderer
    except ModuleNotFoundError as exc:
        package = {"PIL": "Pillow", "warp": "warp-lang", "numpy": "numpy", "scipy": "scipy"}.get(exc.name)
        if package is None:
            raise
        message = f"Missing {package}. Install gpu/requirements.lock or gpu/requirements-cu12.lock in the selected Python environment."
        print(json.dumps(dict(error="ModuleNotFoundError", path="dependency", message=message)))
        return 1
    renderer = partial(Renderer, device=args.device)
    if args.command == "core":
        from ashen_core.cli import main as core
        return core(args.args, renderer_type=renderer)

    try:
        borrow("linux_encode", "encode.py").ffmpeg()  # puts the one in ASHEN_FFMPEG or imageio-ffmpeg on PATH
    except (RuntimeError, OSError):
        pass
    from studio.agent import main as agent
    from studio.render import TAKES
    from studio_backend import WarpStudio
    TAKES.mkdir(exist_ok=True)
    return agent(args.args, script=args.command == "shot", launcher=parser.prog,
                 backend=WarpStudio(args.device))


if __name__ == "__main__":
    raise SystemExit(main())
