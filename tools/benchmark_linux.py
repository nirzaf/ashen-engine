"""Render matched Linux Studio shots in a checked-out tree via ./run.sh script.

This executes trusted Python from examples/. Review the shots first.
Use a new output directory per build. See docs/render-benchmarks.md.
"""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import threading
import time

import numpy as np
from PIL import Image
from studio.direct import Script
from studio.quality import resolve
from studio.render import Drawing
from studio.scene import Shot


FPS = 24
SIZE = (640, 360)
# Central timestamp in seconds, duration in frames, aperture in mm.
SHOTS = {
    "halo": (1.5, 12, 0),
    "glass": (.8, 12, 0),
    "reverse": (1.2, 12, 6),
    "daybreak": (.5, 24, 0),
    "escapement": (1.5, 6, 4),
    "crossing": (1.5, 4, 0),
    "afterglow": (1.5, 4, 0),
    "Studytomy-particles": (4., 3, 0),
    "Studytomy-book": (22., 3, 0),
    "Studytomy-brain": (43., 3, 0),
    "Studytomy-brand": (49., 3, 0),
}


def gpu_usage(stop, samples):
    """Sample this PID's graphics allocations. Never guess from total VRAM use."""
    class Process(ctypes.Structure):
        _fields_ = [("pid", ctypes.c_uint), ("bytes", ctypes.c_ulonglong),
                    ("gpu_instance", ctypes.c_uint), ("compute_instance", ctypes.c_uint)]
    try:
        lib = ctypes.CDLL("libnvidia-ml.so.1")
        read = lib.nvmlDeviceGetGraphicsRunningProcesses_v3
        if lib.nvmlInit_v2():
            return
    except (OSError, AttributeError):
        return
    try:
        n = ctypes.c_uint()
        if lib.nvmlDeviceGetCount_v2(ctypes.byref(n)):
            return
        devices = []
        for i in range(n.value):
            dev = ctypes.c_void_p()
            if not lib.nvmlDeviceGetHandleByIndex_v2(i, ctypes.byref(dev)):
                devices.append(dev)
        procs = (Process * 128)()
        while not stop.wait(.02):
            for dev in devices:
                count = ctypes.c_uint(len(procs))
                if not read(dev, ctypes.byref(count), procs):
                    for p in procs[:count.value]:
                        if p.pid == os.getpid() and p.bytes < 2**63:
                            samples.append(p.bytes)
    finally:
        lib.nvmlShutdown()


def cool(at):
    """Optional NVIDIA laptop cooldown between frames. Excluded from draw time."""
    if at is None:
        return
    high = at
    while True:
        readings = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"], text=True)
        if max(map(int, readings.splitlines())) < high:
            return
        # A wider gap lets a laptop idle down after an OpenGL burst.
        high = at - 5
        time.sleep(2)


def capture(name, out, reference=False, cool_at=None):
    cool(cool_at)
    at, length, aperture = SHOTS[name]
    path = Path("examples") / (name + ".json")
    if not path.exists():
        source = "studytomy/studytomy_intro" if name.startswith("Studytomy") else name
        path = Path("examples") / (source + ".py")
        shot = Script(path)
    else:
        data = json.loads(path.read_bytes())
        data["objects"] = dict(sorted(data["objects"].items()))  # Same order as Studio's CLI
        shot = Shot(data)
    opts = dict(quality="high", aperture=aperture, subframes=8 if aperture else 4)
    times = [at + (i - length // 2) / FPS for i in range(length)]
    if reference:
        opts["subframes"] = 32
        times = [at]
    plan, settings = resolve(opts, "preview", "draft", *SIZE, len(times), FPS)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metrics.json").exists():
        raise FileExistsError(f"Keeping completed capture in {out}")
    # The checkout may be a work in progress at the same HEAD as the baseline.
    source_files = ["linux/core.glsl", "linux/lib/ashen_core/renderer.py",
                    "linux/lib/studio/quality.py", "mac/studio/render.py"]
    report = dict(engine_sha256={key: hashlib.sha256(Path(key).read_bytes()).hexdigest()
                                 for key in source_files},
                  source=str(path), source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  platform=platform.platform(), python=platform.python_version(),
                  git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  times=times, center=at, plan=plan)
    durations, vram = [], []
    stop = threading.Event()
    sampler = threading.Thread(target=gpu_usage, args=(stop, vram), daemon=True)
    sampler.start()
    try:
        with Drawing(shot, plan, settings, SIZE, "draft", action="preview", report=report) as draw:
            for i, t in enumerate(times):
                cool(cool_at)
                begin = time.perf_counter()
                rgb = draw(t)()
                durations.append(time.perf_counter() - begin)
                if rgb.shape != (SIZE[1], SIZE[0], 3) or rgb.dtype != np.uint8:
                    raise ValueError("Expected a native RGB8 Studio preview")
                Image.fromarray(rgb).save(out / f"{i:03}.png")
            report["device"] = draw.renderer.device
    finally:
        stop.set()
        sampler.join()
    report.pop("framing", None)
    report.update(frame_seconds=durations, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  peak_vram_bytes=max(vram, default=None), samples_nvml=len(vram))
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{name} {len(times)} frames, median {np.median(durations):.3f}s, peak VRAM {report['peak_vram_bytes']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--shot", choices=SHOTS)
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--cool-at", type=int, help="Pause between frames at this GPU temperature (°C, needs nvidia-smi)")
    args = parser.parse_args()
    if args.shot:
        if args.cool_at is not None and not 50 <= args.cool_at <= 90:
            parser.error("--cool-at expects 50 to 90 degrees Celsius")
        capture(args.shot, args.directory / args.shot, args.reference, args.cool_at)
    else:
        for shot_name in SHOTS:
            subprocess.run(["./run.sh", "script", __file__, str(args.directory), "--shot", shot_name,
                            *(["--reference"] if args.reference else []),
                            *(["--cool-at", str(args.cool_at)] if args.cool_at is not None else [])], check=True)
