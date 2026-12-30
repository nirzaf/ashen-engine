"""Isolated entry point. Run python -I -B gpu [--device cuda:0] core doctor."""
import argparse
from functools import partial
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(prog="python -I -B gpu", description=__doc__)
    parser.add_argument("--device", default="cuda:0", help="cuda:N, or cpu for reference testing")
    parser.add_argument("command", choices=("core", "agent", "shot"))
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    words = [args.command, *args.args]
    # After an update that was cut off, this file and update.py may be all there is of the new engine.
    spec = importlib.util.spec_from_file_location("studio.update", ROOT / "mac/studio/update.py")
    sys.modules[spec.name] = update = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(update)
    engine = update.bootstrap(words, sys.orig_argv)
    sys.path.insert(0, str(ROOT / "mac"))
    if words[:2] == ["agent", "listen"]:
        engine.__exit__(None, None, None)
        from studio.listen import main as listen
        return listen(args.args[1:])
    from bootstrap import borrow, install
    import ready  # noqa: F401  from here on Ashen's own code is kept ready to run
    try:
        install()
        from backend import Renderer
    except ModuleNotFoundError as exc:
        package = {"PIL": "Pillow", "warp": "warp-lang", "numpy": "numpy", "scipy": "scipy"}.get(exc.name)
        if package is None:
            raise
        message = f"Missing {package}. Install gpu/requirements.lock or gpu/requirements-cu12.lock in the selected Python environment."
        print(json.dumps(dict(error="ModuleNotFoundError", path="dependency", message=message)))
        return 1
    from studio import crew
    crew.begin.append(install)
    renderer = partial(Renderer, device=args.device)
    if args.command == "core":
        from ashen_core.cli import main as core
        return core(args.args, renderer_type=renderer)

    try:
        borrow("linux_encode", "linux/encode.py").ffmpeg()  # puts the one in ASHEN_FFMPEG or imageio-ffmpeg on PATH
    except (RuntimeError, OSError):
        pass
    from studio.agent import main as agent
    from studio.render import TAKES
    from studio_backend import WarpStudio
    TAKES.mkdir(exist_ok=True)
    if words == ["agent", "serve"]:
        engine.__exit__(None, None, None)  # Each request takes its own lock.
    return agent(args.args, script=args.command == "shot", launcher=parser.prog,
                 backend=WarpStudio(args.device))


if __name__ == "__main__":
    raise SystemExit(main())
