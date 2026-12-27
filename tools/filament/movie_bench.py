"""Time a short movie with both renderers and record peak memory.

    .venv-linux/bin/python tools/filament/movie_bench.py halo --size 640x360 --fps 30 --seconds 3

Each renderer runs in a child process of its own, so its peak resident memory (ru_maxrss of
that child) is its own. Ashen's time includes MP4 encoding with FFmpeg; Filament's writes PNG
frames only, so the comparison favours Filament by the encoding time (reported by Ashen's receipt).
"""
import argparse, json, resource, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def measured(cmd):
    """Run cmd in a fresh child of a fresh Python, so RUSAGE_CHILDREN covers that one process tree."""
    probe = ("import json,resource,subprocess,sys,time;t=time.perf_counter();"
             "r=subprocess.run(sys.argv[1:],capture_output=True,text=True);"
             "print(json.dumps({'code':r.returncode,'seconds':time.perf_counter()-t,"
             "'peak_mb':resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss/1024,'out':r.stdout[-20000:],'err':r.stderr[-4000:]}))")
    r = subprocess.run([sys.executable, "-c", probe, *map(str, cmd)], cwd=ROOT, capture_output=True, text=True)
    return json.loads(r.stdout)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--size", default="640x360")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--seconds", type=float, default=3)
    ap.add_argument("--backend", default="opengl")
    ap.add_argument("--skip-ashen", action="store_true")
    a = ap.parse_args(argv)
    frames = int(round(a.fps*a.seconds))
    result = {"scene": a.scene, "size": a.size, "fps": a.fps, "frames": frames, "backend": a.backend}
    if not a.skip_ashen:
        ash = measured(["./run.sh", "agent", "render", a.scene, "--size", a.size, "--fps", str(a.fps), "--quality", "film"])
        if ash["code"]:
            raise SystemExit(ash["err"] or ash["out"])
        take = json.loads(ash["out"].strip().splitlines()[-1])
        result["ashen"] = {"seconds": round(ash["seconds"], 2), "peak_mb": round(ash["peak_mb"]),
                           "elapsed": take.get("elapsed"), "file": take.get("file"),
                           "timing": take.get("timing") or take.get("seconds")}
    out = ROOT/"takes"/"filament-eval"/f"movie-{a.scene}-{a.size}-{a.backend}"
    fil = measured([sys.executable, "tools/filament/render.py", a.scene, "--at", "0", "--size", a.size, "--look", "film",
                    "--frames", frames, "--fps", a.fps, "--backend", a.backend,
                    "--glb", ROOT/"takes"/"exports"/f"{a.scene}.glb", "--out", out])
    if fil["code"]:
        raise SystemExit(fil["err"] or fil["out"])
    rec = json.loads(fil["out"].strip().splitlines()[-1])
    result["filament"] = {"seconds": round(fil["seconds"], 2), "peak_mb": round(fil["peak_mb"]), **rec["filament"]}
    print(json.dumps(result))


if __name__ == "__main__":
    main()
