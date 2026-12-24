"""Isolated entry point. Run python -I -B gpu [--device cuda:0] core doctor."""
import argparse
from functools import partial
import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mac"))
# Movies and sound go through FFmpeg here, as they do on any Linux machine.
spec = importlib.util.spec_from_file_location("media", ROOT / "linux" / "lib" / "media.py")
sys.modules["media"] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sys.modules["media"])


def main():
    parser = argparse.ArgumentParser(prog="python -I -B gpu", description=__doc__)
    parser.add_argument("--device", default="cuda:0", help="cuda:N, or cpu for reference testing")
    parser.add_argument("command", choices=("core", "agent", "shot"))
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    from backend import Renderer
    renderer = partial(Renderer, device=args.device)
    if args.command == "core":
        from ashen_core.cli import main as core
        return core(args.args, renderer_type=renderer)

    from studio.agent import main as agent
    from studio.render import TAKES
    from studio_backend import WarpStudio
    TAKES.mkdir(exist_ok=True)
    return agent(args.args, script=args.command == "shot", launcher=parser.prog,
                 backend=WarpStudio(args.device))


if __name__ == "__main__":
    raise SystemExit(main())
