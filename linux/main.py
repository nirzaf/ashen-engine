"""Isolated launcher for Linux checkouts. Run via ./run.sh (or linux/run.sh)."""
import importlib.util
from pathlib import Path
import platform
import runpy
import sys

LINUX = Path(__file__).resolve().parent
ROOT = LINUX.parent
MAC = ROOT / "mac"
CORE = ROOT / "Ashen Core"
PACK = ROOT / "Ashen Bridge" / "Bridge"
GALLERY = ROOT / "takes" / "gallery"
TOOLS = ("setup", "doctor", "test", "agent", "shot", "core", "compare", "encode", "script", "gallery")


def prepare_gallery():
    """Reuse the Mac fork's editable gallery copies. Its device name patch also suits Linux."""
    spec = importlib.util.spec_from_file_location("mac_main", MAC / "main.py")
    mac = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mac)
    mac.prepare_gallery()


def execute(path, args):
    sys.argv = [str(path), *args]
    runpy.run_path(str(path), run_name="__main__")


def doctor():
    """Report the OpenGL device and render a small lit, shadowed test scene."""
    import json
    import encode
    from ashen_core.cli import main as core
    print(f"Linux {platform.machine()} · CPython {sys.version.split()[0]}", flush=True)
    status = core(["doctor"])
    import gl
    import moderngl
    ctx = moderngl.create_standalone_context(require=410)
    hint = gl.nvidia_egl_hint(ctx.info["GL_RENDERER"])
    ctx.release()
    if hint:
        print(hint, flush=True)
    try:
        print(f"FFmpeg {encode.ffmpeg()}")
    except RuntimeError as exc:
        print(json.dumps({"ffmpeg": str(exc)}))
        status = status or 1
    return status


def main(args):
    if not (sys.flags.isolated and sys.dont_write_bytecode and sys.platform == "linux"
            and sys.version_info[:3] == (3, 14, 11)):
        raise SystemExit("Launch the project using ./run.sh on Linux.")
    if not args:  # The Linux engine archive comes without the Bridge artwork.
        args = ["photo"] if PACK.is_dir() else ["agent", "preview", "start"]
    command, *rest = args
    sys.path.insert(0, str(LINUX))
    import gl
    gl.install()
    # Bridge renders with the original, verified Core package. Everything else
    # uses the Linux port of the Mac renderer layered over the same Core modules.
    if command not in TOOLS:
        sys.path[1:1] = [str(CORE / "src"), str(PACK)]
    else:
        sys.path[1:1] = [str(LINUX / "lib"), str(PACK)]
    # Shared Mac modules such as frame_rates come last, so linux/ wins on names both have.
    sys.path.append(str(MAC))
    import ready
    from studio import crew
    crew.begin.append(gl.install)
    from studio.update import use
    engine = None if args[:2] == ["agent", "serve"] else use(args)  # That one waits for questions most of the time and takes it for each.
    if command in ("agent", "shot", "doctor", "setup", "test"):
        import encode
        try:
            encode.ffmpeg()  # Puts the pinned FFmpeg on PATH for soundtracks.
        except RuntimeError:
            pass
    if command == "setup":
        status = doctor()
        if not status:
            print("Ready on Linux. Try ./run.sh agent preview start --quality film")
        return status
    if command == "doctor":
        return doctor()
    if command == "test":
        import unittest
        suite = unittest.defaultTestLoader.discover(str(LINUX / "tests"), top_level_dir=str(LINUX / "tests"))
        return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1
    if args[:2] == ["agent", "listen"]:
        from studio.listen import main as listen
        return listen(rest[1:])
    if command in ("agent", "shot"):
        from studio.agent import main as agent
        from studio.opengl import OpenGLStudio
        return agent(rest, script=command == "shot", backend=OpenGLStudio())
    if command == "core":
        from ashen_core.cli import main as core
        return core(rest)
    if command == "compare":
        from compare import main as compare
        return compare(rest)
    if command == "encode":
        return execute(LINUX / "encode.py", rest)
    if command == "script":
        if not rest or rest[0] in ("--help", "-h"):
            raise SystemExit("Usage: ./run.sh script path/to/scene.py [arguments]")
        path = Path(rest[0]).expanduser().resolve()
        if not path.is_file() or path.suffix != ".py":
            raise SystemExit(f"Expected a Python script: {path}")
        if path.parent == CORE and path.name in ("shot.py", "scene.py", "gallery.py"):
            prepare_gallery()
            path = GALLERY / path.name
        return execute(path, rest[1:])
    if command == "gallery":
        if rest and rest[0] not in ("shot", "scene"):
            raise SystemExit("Usage: ./run.sh gallery [shot|scene TAKE [--film]]")
        prepare_gallery()
        return execute(GALLERY / ((rest[0] if rest else "gallery") + ".py"), rest[1:])
    if not PACK.is_dir():
        raise SystemExit("Bridge needs the full repository with its terrain and artwork: "
                         "https://github.com/embwl0x/ashen-engine")
    from bridge import main as bridge
    return bridge(args)


if __name__ == "__main__":
    try: raise SystemExit(main(sys.argv[1:]))
    except MemoryError as exc:
        import json
        from studio.agent import failure
        print(json.dumps(failure(exc)))
        raise SystemExit(1) from None
