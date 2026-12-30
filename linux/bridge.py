"""Render the Ashen Bridge flight headless on Linux.

Linux adaptation of Bridge 0.1.0rc6 bridge.py by Nick (Copyright 2026 Nick, Apache-2.0).
Runs the original, unmodified Reach passes and GLSL shaders through the original
Ashen Core renderer on an EGL context. Adds the Mac fork's 60 fps frame plan,
take folders, receipts and MP4 export.
"""
import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
from time import perf_counter

BASE = Path(__file__).resolve().parents[1]
CORE = BASE / "Ashen Core"
BRIDGE = BASE / "Ashen Bridge"
PACK = BRIDGE / "Bridge"
MANIFESTS = {
    CORE / "SOURCE.sha256": "509d57e097a1592ab73e073506407dfb40e8549590f1e5026e9066497c15fca3",
    BRIDGE / "KIT.sha256": "df760ef1e8ad9205cdfa35c04c81431127f096693dcaf3fa61e781a5f856d9c4",
}
PINS = "64688521e57bd5c8f12ecb09271fd4b161fce00da54bcb3c04c8d8032dff3097"
PATTERN = ((-.375,-.125),(.125,-.375),(-.125,.375),(.375,.125),
           (-.438,.188),(.312,-.312),(.062,.438),(-.188,-.062))


def verify():
    def check(path, digest):
        if path.resolve() != path or not path.is_file() or path.stat().st_nlink != 1:
            raise ValueError(f"Missing or linked file: {path}")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Changed release file: {path}")

    for manifest, digest in MANIFESTS.items():
        check(manifest, digest)
        for line in manifest.read_text().splitlines():
            expected, name = line.split("  ", 1)
            check(manifest.parent / name, expected)
    check(PACK / "pins.json", PINS)
    pins = json.loads((PACK / "pins.json").read_text())
    for package, version in pins["runtime"].items():
        if package == "ashen-core":
            continue  # Loaded in place from the verified Ashen Core release tree.
        if metadata.version(package) != version:
            raise RuntimeError(f"Expected {package} {version}. Rerun ./run.sh setup.")
    return pins


class RenderAudit:
    """Record resource reads and refuse network, processes and stray files during the draw."""
    def __init__(self, scene, out):
        self.out = out
        self.inputs = set(scene.paths.values())
        self.opened = set()
        self.denied = []
        self.active = True
        self.runtime = tuple({Path(p).resolve() / "lib" for p in (sys.prefix, sys.base_prefix)})
        self.sources = (CORE / "src" / "ashen_core", PACK / "reach", Path(__file__).resolve().parent)
        sys.addaudithook(self.watch)

    def watch(self, event, args):
        if not self.active:
            return
        if event == "open" and isinstance(args[0], (str, bytes)):
            path = Path(os.fsdecode(args[0])).resolve()
            if path == Path(os.devnull):
                return
            if path.parts[1:2] in (("proc",), ("sys",)) and not (args[2] or 0) & (os.O_WRONLY | os.O_RDWR):
                return      # what the system says of itself, such as the free memory
            if (args[2] or 0) & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
                if path == self.out or (path.parent == self.out and path.suffix == ".tmp"):
                    return
            elif path in self.inputs:
                self.opened.add(path)
                return
            elif path.suffix == ".pyc" and not path.exists():
                return
            elif any(path.is_relative_to(base) for base in self.runtime) and path.suffix.lower() not in (
                    ".png", ".tif", ".jpg", ".npy", ".npz", ".mov", ".mp4", ".bin", ".pickle"):
                return
            elif path.suffix == ".py" and any(path.is_relative_to(base) for base in self.sources):
                return
            event = f"Unexpected file: {path}"
        elif not (event.startswith("socket.") or event in (
                "subprocess.Popen", "os.system", "os.exec", "os.spawn", "os.posix_spawn")):
            return
        self.denied.append(event)
        raise PermissionError(event)


def settings_for(path):
    settings = json.loads(path.read_bytes())
    def vector(a, low, high):
        return (isinstance(a, list) and len(a) == 3
                and all(type(x) in (int,float) and low <= x <= high for x in a))
    if not (isinstance(settings, dict)
            and set(settings) == {"lower_metres","sun_xyz","stone_rgb","slate_blocks"}
            and type(settings["lower_metres"]) in (int,float) and 0 <= settings["lower_metres"] <= 3
            and vector(settings["sun_xyz"], -1, 1) and settings["sun_xyz"][2] > .05
            and vector(settings["stone_rgb"], 0, 2) and type(settings["slate_blocks"]) is bool):
        raise ValueError("Check the four Bridge scene controls in your settings JSON.")
    return settings


def flight(settings, fps, draft):
    """The original Reach world with the four settings and a 30 or 60 fps sample plan."""
    import numpy as np
    from ashen_core.ordered_v1 import Sample
    from reach.passes import Reach, norm

    class Flight(Reach):
        # Direction from Bridge rc6 bridge.py, Copyright 2026 Nick, Apache-2.0.
        def textures(self):
            super().textures()
            self.sun = norm(settings["sun_xyz"])
            if settings["slate_blocks"]:
                # Slate replaces the masonry sampler. Roofs and paving keep their own bindings.
                self.maps[0] = self.tiles[0]

        def camera(self, sample):
            super().camera(sample)
            if not settings["lower_metres"]:
                return
            # Ease down over the approach and rise again after the gate. Keep roll, aim and lens.
            u = max(0., min(1., (sample.seconds-3.1)/1.45, (7.15-sample.seconds)/1.35))
            down = settings["lower_metres"]*u*u*(3-2*u)
            self.p[2] -= down
            self.vp[:,3] += self.vp[:,2]*down
            self.inv = np.linalg.inv(self.vp)

        def samples(self, k):
            if draft:
                return (Sample(k/30),)
            if not 0 <= k < 8*fps:
                raise ValueError("Outside the eight-second route")
            return tuple(Sample(max(0., min(8., (k+((i+.5)/8-.5)*.39)/fps)), x, y)
                         for i, (x, y) in enumerate(PATTERN))

    scene = Flight(stone=settings["stone_rgb"])
    scene.report.update(sun=settings["sun_xyz"], settings=settings)
    return scene


def main(argv):
    from compare import frame_plan
    import gl
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=("still","preview","photo","gate","crossing","full"))
    parser.add_argument("--fps", type=int, choices=(30,60), default=30,
                        help="Full-resolution output rate (draft preview is always 6 fps)")
    parser.add_argument("--format", choices=("mp4","webm","both","png"), default="mp4",
                        help="Movie format. Original PNGs are always kept.")
    parser.add_argument("--edit", type=Path, help="Bridge settings JSON, e.g. Lower.json or a prior settings.json")
    parser.add_argument("--require-gpu", action="store_true",
                        help="Stop instead of rendering on a software rasteriser such as llvmpipe")
    args = parser.parse_args(argv)
    if args.edit and args.mode == "gate":
        parser.error("The three reference frames use original settings only.")
    pins = verify()
    path = args.edit or PACK / "Original.json"
    if path == Path("Lower.json"):
        path = PACK / path
    settings = settings_for(path)
    draft = args.mode in ("still","preview")
    fps = 6 if draft else args.fps
    frames = frame_plan(args.mode, fps)
    size = (640,360) if draft else (1920,1080)
    sys.pycache_prefix = str(BASE / ".build/unused")
    from ashen_core import Renderer
    from ashen_core.ordered_v1 import render
    scene = flight(settings, fps, draft)
    (BASE / "takes").mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=f"{args.mode}-{fps}fps-", dir=BASE / "takes"))
    paths = [out / f"F{k:03}.png" for k in frames]
    print(f"Take {out}", flush=True)
    start = perf_counter()
    # Same targets as the original: one sample per pass, eight jittered passes per frame.
    with Renderer(*size, samples=1, shadow_size=64) as r:
        name, software = gl.describe(r.device)
        if software and args.require_gpu:
            raise SystemExit(f"{name} is a software rasteriser. Drop --require-gpu or check ASHEN_EGL_DEVICE.")
        note = " (software, expect long renders)" if software else ""
        hint = gl.nvidia_egl_hint(name)
        if hint:
            print(hint, flush=True)
        print(f"OpenGL · {name}{note} · {len(frames)} frames at {fps} fps", flush=True)
        audit = RenderAudit(scene, out)
        try:
            trace = render(r, scene, zip(frames, paths))
        finally:
            audit.active = False
        if r.ctx.error != "GL_NO_ERROR":
            raise RuntimeError(f"OpenGL error {r.ctx.error}")
    if audit.denied or len(audit.inputs) != 17 or audit.inputs != audit.opened:
        message = "Incomplete take. Resource audit failed. Keep this folder out of comparisons."
        (out / "Incomplete.html").write_text(f"<!doctype html><title>Incomplete take</title><p>{message}</p>")
        raise RuntimeError(f"{message} Denied {audit.denied}, missing {sorted(map(str, audit.inputs-audit.opened))}")
    elapsed = perf_counter() - start
    trace.update(mode=args.mode, fps=fps, scene=scene.report, kit=pins["kit"], backend="OpenGL",
                 platform=f"{os.uname().sysname} {os.uname().machine}", software_rasteriser=software,
                 manifest=pins["manifest"], pins_sha256=hashlib.sha256((PACK/"pins.json").read_bytes()).hexdigest(),
                 resources=sorted(scene.paths), denied=audit.denied, elapsed_s=elapsed,
                 draw_frames_s=sum(entry["draw_s"] for entry in trace["frames"]),
                 peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    (out / "settings.json").write_text(json.dumps(settings, indent=2))
    (out / "receipt.json").write_text(json.dumps(trace, indent=2))
    print(f"Rendered in {elapsed:.2f}s including setup and PNGs · {trace['draw_frames_s']:.2f}s drawing frames",
          flush=True)
    if args.mode in ("preview","full","crossing"):
        if args.format in ("mp4","both"):
            import encode
            start = perf_counter()
            print(encode.movie(out, paths, fps, size), flush=True)
            print(f"MP4 export took {perf_counter()-start:.2f}s", flush=True)
        if args.format in ("webm","both"):
            from watch import movie
            name = movie(out, [[p] for p in paths], fps, size)
            if not name:
                raise RuntimeError("WebM export failed. The PNGs are safe.")
            print(out / name)
    else:
        print(*paths, sep="\n")
