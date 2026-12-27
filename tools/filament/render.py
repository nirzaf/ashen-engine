"""Draw an Ashen scene through the experimental Filament prototype.

    .venv-linux/bin/python tools/filament/render.py SCENE --at 0 --size 640x360 --out takes/filament/NAME

SCENE is a name from examples/ (start, halo, glass ...) or a .json path. The scene is
exported to GLB with Ashen's own exporter (`./run.sh agent export`), which keeps the
meshes, materials, cameras and motion but leaves the sun, sky and lamps behind
(see `left_behind`). This script reads those from the scene file, with Ashen's
defaults, turns them into Filament's units and axes and runs the C++ prototype.

Ashen's renderer stays the default and is untouched; nothing here is imported by it.
"""
import argparse, json, math, os, struct, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BINARY = Path(os.environ.get("ASHEN_FILAMENT_BIN", ROOT/".build/filament/ashen_filament"))

# Ashen's defaults (Ashen Core/src/ashen_core/scene.py and mac/studio/direct.py, Stage.light).
SUN = {"direction": (-0.55, -0.55, 0.8), "power": 2.0, "color": (1.0, 0.86, 0.67)}
SKY = {"ambient": 0.39, "fog": 0.009, "horizon": (0.62, 0.69, 0.68), "zenith": (0.10, 0.23, 0.36), "softness": 0.27}

# Looks: what Filament switches on. "film" is the nearest to Ashen's Film preset: four
# subframes over a 180 degree shutter with sub-pixel jitter, bloom and contact shadows.
LOOKS = {
    "standard": dict(subframes=1, shutter=0, msaa=4, extra=[]),
    "film": dict(subframes=4, shutter=180, msaa=4, extra=["--bloom", "--ssao"]),
    "high": dict(subframes=4, shutter=180, msaa=4, extra=["--bloom", "--ssao", "--ssr"]),
}


def gltf_axes(v):
    """Ashen has z up and the front at -y; glTF has y up (mac/studio/glb.py, TURN)."""
    x, y, z = v
    return (x, z, -y)


def scene_file(name):
    p = Path(name)
    if p.suffix == ".json" and p.exists():
        return p
    q = ROOT/"examples"/f"{name}.json"
    if q.exists():
        return q
    sys.exit(f"No scene file for {name}: give examples/NAME.json or a .json path")


def export(name):
    run = subprocess.run([str(ROOT/"run.sh"), "agent", "export", str(name), "--kind", "scene"], cwd=ROOT,
                         capture_output=True, text=True)
    if run.returncode:
        sys.exit(run.stdout + run.stderr)
    return json.loads(run.stdout)


def glb_camera(path):
    data = Path(path).read_bytes()
    length = struct.unpack("<I", data[12:16])[0]
    doc = json.loads(data[20:20+length])
    cam = doc["cameras"][0]["perspective"]
    return math.degrees(cam["yfov"]), cam.get("znear", 0.05)


def light_of(scene):
    light = scene.get("light", {})
    sun = {k: light.get(k, v) for k, v in SUN.items()}
    sky = {k: light.get(k, v) for k, v in SKY.items()}
    d = sun["direction"]; n = math.sqrt(sum(c*c for c in d)) or 1
    return sun, sky, tuple(c/n for c in d)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("scene")
    ap.add_argument("--at", type=float, default=0.0)
    ap.add_argument("--size", default="640x360")
    ap.add_argument("--look", choices=sorted(LOOKS), default="film")
    ap.add_argument("--tonemap", default="ashen", help="ashen is Ashen's Film finish as a Filament tone mapper; aces, agx, filmic, neutral and linear are Filament's own")
    ap.add_argument("--backend", choices=["opengl", "vulkan"], default="opengl")
    ap.add_argument("--frames", type=int, default=1)
    ap.add_argument("--fps", type=float, default=60)
    ap.add_argument("--out", default=None)
    ap.add_argument("--glb", default=None, help="use this GLB instead of exporting the scene")
    a = ap.parse_args(argv)

    path = scene_file(a.scene)
    scene = json.loads(path.read_text())
    started = time.perf_counter()
    exported = {"file": a.glb, "left_behind": []} if a.glb else export(path)
    export_seconds = time.perf_counter() - started
    fov, near = glb_camera(exported["file"])
    sun, sky, toward = light_of(scene)
    look = LOOKS[a.look]
    out = Path(a.out or ROOT/"takes"/"filament"/f"{path.stem}-{a.look}")
    out.mkdir(parents=True, exist_ok=True)

    fmt = lambda v: ",".join(f"{c:.6g}" for c in v)
    # Filament's sun cascades cover the first `shadowFar` metres; a few times the distance to what the
    # camera looks at keeps the shadows as crisp as Ashen's 2048 px maps (a prototype heuristic).
    cam = scene.get("camera", {})
    reach = math.dist(cam.get("eye", (0, -6, 2)), cam.get("target", (0, 0, 1)))
    shadow_far = min(60.0, max(8.0, 3.0*reach))
    # Ashen lights paint with energy * cos * base, Filament with E * cos * base / pi: E = pi * power.
    cmd = [str(BINARY), "--glb", exported["file"], "--out", str(out/"frame"), "--backend", a.backend,
           "--size", a.size, "--time", str(a.at), "--frames", str(a.frames), "--fps", str(a.fps),
           "--subframes", str(look["subframes"]), "--shutter", str(look["shutter"]), "--msaa", str(look["msaa"]),
           "--sun", fmt(gltf_axes(toward)), "--sun-color", fmt(sun["color"]), "--sun-lux", f"{math.pi*sun['power']:.6g}",
           "--sun-disk", str(sky["softness"]), "--shadow-far", f"{shadow_far:.3g}", "--shadows", "vsm", "--horizon", fmt(sky["horizon"]), "--zenith", fmt(sky["zenith"]),
           "--ambient", str(sky["ambient"]), "--fog", str(sky["fog"]), "--fov", f"{fov:.6g}", "--near", str(near), "--tonemap", a.tonemap,
           *look["extra"]]
    run = subprocess.run(cmd, capture_output=True, text=True)
    if run.returncode:
        sys.exit(run.stderr or run.stdout)
    timing = json.loads(run.stdout.strip().splitlines()[-1])
    from PIL import Image
    files = []
    for ppm in sorted(out.glob("frame*.ppm")):
        png = ppm.with_suffix(".png")
        Image.open(ppm).save(png)
        ppm.unlink()
        files.append(str(png))
    receipt = {"scene": str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path), "at": a.at, "size": a.size,
               "look": a.look, "tonemap": a.tonemap, "backend": a.backend, "files": files, "glb": exported["file"],
               "left_behind": exported.get("left_behind", []), "export_seconds": round(export_seconds, 3),
               "filament": timing, "command": cmd}
    (out/"receipt.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
