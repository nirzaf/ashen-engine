"""Isolated launcher for the macOS checkout. Run via ./run.sh."""
import hashlib
import os
from pathlib import Path
import runpy
import sys
import tempfile

MAC = Path(__file__).resolve().parent
ROOT = MAC.parent
CORE = ROOT / "Ashen Core"
PACK = ROOT / "Ashen Bridge" / "Bridge"
GALLERY = ROOT / "takes" / "gallery"


def prepare_gallery():
    """Install editable examples once, without writing into the release trees."""
    manifest = (CORE / "SOURCE.sha256").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != "509d57e097a1592ab73e073506407dfb40e8549590f1e5026e9066497c15fca3":
        raise SystemExit("The original Core manifest changed. Restore the verified rc6 release.")
    pins = {name: digest for digest, name in
            (line.split("  ", 1) for line in manifest.decode().splitlines())}
    GALLERY.mkdir(exist_ok=True)
    if GALLERY.resolve() != GALLERY:
        raise SystemExit("Use a local gallery folder without symbolic links.")
    for filename in ("shot.py", "scene.py", "gallery.py", "watch.py", "WHAT_CAN_I_DO.md"):
        target = GALLERY / filename
        if target.is_symlink():
            raise SystemExit(f"Choose an unlinked gallery file for {filename}.")
        old = target.read_bytes() if target.exists() else b""
        new = old  # The artist may have edited the controls here.
        if not old:
            new = (CORE / filename).read_bytes()
            if hashlib.sha256(new).hexdigest() != pins[filename]:
                raise SystemExit(f"Unexpected release file: {filename}")
            if filename in ("shot.py", "scene.py", "gallery.py"):
                new = (b"# Mac adaptation of Ashen Core rc6 by Nick. Metal device names and local links.\n"
                       + new.replace(b"GL_RENDERER", b"name")
                            .replace(b"source/WHAT_CAN_I_DO.md", b"WHAT_CAN_I_DO.md"))
        # Here the device also holds the size of the picture, which differs between the stills and the motion.
        new = new.replace(b'if r.device != info["device"]:', b'if r.device["name"] != info["device"]["name"]:')
        if new != old:  # Whole or not at all, also when two commands start at once.
            with tempfile.TemporaryDirectory(prefix=".", dir=GALLERY) as staging:
                whole = Path(staging) / filename
                whole.write_bytes(new)
                os.replace(whole, target)


def execute(path, args):
    sys.argv = [str(path), *args]
    runpy.run_path(str(path), run_name="__main__")


def main(args):
    if not (sys.flags.isolated and sys.dont_write_bytecode and sys.platform == "darwin"
            and sys.version_info[:3] == (3, 14, 11)):
        raise SystemExit("Launch the project using ./run.sh on Apple Silicon.")
    bridge_installed = PACK.is_dir()
    sys.path.insert(0, str(MAC))
    import ready
    from studio.update import use
    engine = None if args[:1] == ["closer"] or args[:2] in (["agent", "serve"], ["agent", "listen"]) else use(args)  # Those wait most of the time and must not keep an update from going in.
    if bridge_installed:
        sys.path.insert(1, str(PACK))
    if not args:
        args = ["photo"] if bridge_installed else ["agent","preview","start"]
    command, *rest = args
    if not bridge_installed and command in ("photo","still","gate","crossing","preview","full","compare","encode"):
        raise SystemExit("The original Bridge demo needs the full source with artwork. See ONBOARDING.md, step 2.")
    if command == "setup":
        print(f"Ready on Apple Silicon with CPython {sys.version.split()[0]}. Try ./run.sh agent preview start")
    elif args[:2] == ["agent", "listen"]:
        from studio.listen import main as listen
        return listen(rest[1:])
    elif command in ("agent", "shot"):
        from studio.agent import main as agent
        return agent(rest, script=command == "shot")
    elif command == "closer":
        from studio.closer import main as closer
        return closer()
    elif command == "show":
        if not rest or rest[0] in ("--help", "-h"):
            print("Usage: ./run.sh show PICTURE, FILM, SCENE or FOLDER [what it is]")
            return 0 if rest else 2
        from studio.live import show
        show(rest[0], " ".join(rest[1:]))
    elif command == "core":
        from ashen_core.cli import main as core
        return core(rest)
    elif command == "compare":
        from compare import main as compare
        return compare(rest)
    elif command == "encode":
        execute(MAC / "encode.py", rest)
    elif command == "script":
        if not rest or rest[0] in ("--help", "-h"):
            raise SystemExit("Usage: ./run.sh script path/to/scene.py [arguments]")
        path = Path(rest[0]).expanduser().resolve()
        if not path.is_file() or path.suffix != ".py":
            raise SystemExit(f"Expected a Python script: {path}")
        if path.parent == CORE and path.name in ("shot.py", "scene.py", "gallery.py"):
            prepare_gallery()
            path = GALLERY / path.name
        execute(path, rest[1:])
    elif command == "gallery":
        if rest and rest[0] not in ("shot", "scene"):
            raise SystemExit("Usage: ./run.sh gallery [shot|scene TAKE [--film]]")
        prepare_gallery()
        execute(GALLERY / ((rest[0] if rest else "gallery") + ".py"), rest[1:])
    else:
        from bridge import main as bridge
        return bridge(args or ["photo"])


if __name__ == "__main__":
    try: raise SystemExit(main(sys.argv[1:]))
    except MemoryError as exc:
        import json
        from studio.agent import failure
        print(json.dumps(failure(exc)))
        raise SystemExit(1) from None
