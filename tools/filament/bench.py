"""Side-by-side evaluation: Ashen OpenGL against the Filament prototype on the same frames.

    .venv-linux/bin/python tools/filament/bench.py [--size 640x360] [--repeat 3]

For each scene it renders Ashen's Film preview, the Filament prototype with Ashen's levels
(Ashen's Film curve as a Filament tone mapper) and with Filament's own ACES curve, compares them with SSIM and PSNR,
writes side-by-side sheets and stores everything in docs/performance/results/filament-*.
Times are wall-clock medians over --repeat runs on whatever machine runs this.
"""
import argparse, csv, json, statistics, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
SCENES = [("start", 0.0), ("halo", 1.5), ("glass", 0.8), ("person", 0.0)]


def run(cmd, **kw):
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, **kw)
    if r.returncode:
        raise SystemExit(f"{' '.join(map(str, cmd))}\n{r.stdout}\n{r.stderr}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="640x360")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--scenes", default=",".join(s for s, _ in SCENES))
    ap.add_argument("--backend", default="opengl")
    a = ap.parse_args(argv)
    want = a.scenes.split(",")
    out = ROOT/"takes"/"filament-eval"/a.size
    pics = ROOT/"docs"/"performance"/"filament"
    res = ROOT/"docs"/"performance"/"results"
    for d in (out, pics, res):
        d.mkdir(parents=True, exist_ok=True)
    rows = []
    for scene, at in SCENES:
        if scene not in want:
            continue
        ashen_t, ashen_in, fil = [], [], {"ashen": [], "aces": []}
        for k in range(a.repeat):
            t0 = time.perf_counter()
            p = run(["./run.sh", "agent", "preview", scene, "--at", str(at), "--size", a.size, "--quality", "film"])
            ashen_t.append(time.perf_counter() - t0)
            ashen_in.append(p["elapsed"])
            ashen_png = out/f"{scene}-ashen-film.png"
            Path(p["file"]).replace(ashen_png) if k == a.repeat-1 else None
            for tm in fil:
                t0 = time.perf_counter()
                f = run([PY, "tools/filament/render.py", scene, "--at", str(at), "--size", a.size, "--look", "film",
                         "--tonemap", tm, "--backend", a.backend, "--glb", str(ROOT/"takes"/"exports"/f"{scene}.glb"),
                         "--out", str(out/f"{scene}-filament-{tm}")])
                fil[tm].append((time.perf_counter() - t0, f["filament"]))
        row = {"scene": scene, "at": at, "size": a.size, "backend": a.backend,
               "ashen_film_wall_s": round(statistics.median(ashen_t), 3), "ashen_film_elapsed_s": round(statistics.median(ashen_in), 3), "ashen_plan": {k: p["plan"][k] for k in ("subframes", "effective_msaa", "lighting", "device")}}
        for tm, runs in fil.items():
            png = out/f"{scene}-filament-{tm}"/"frame0000.png"
            m = run([PY, "tools/filament/compare.py", str(ashen_png), str(png), "--sheet", str(pics/f"{scene}-{tm}-{a.size}.webp"),
                     "--labels", f"Ashen Film (OpenGL),Filament 1.82 ({tm})", "--label", f"{scene} @ {at}s, {a.size}"])
            row[f"filament_{tm}_wall_s"] = round(statistics.median(r[0] for r in runs), 3)
            row[f"filament_{tm}_draw_s"] = round(statistics.median(r[1]["draw_seconds"] for r in runs), 3)
            row[f"filament_{tm}_startup_s"] = round(statistics.median(r[1]["total_seconds"] - r[1]["draw_seconds"] for r in runs), 3)
            row[f"vs_{tm}"] = m
        rows.append(row)
        print(json.dumps(row), flush=True)
    tag = f"{a.size}-{a.backend}"
    (res/f"filament-{tag}.json").write_text(json.dumps(rows, indent=2))
    with open(res/f"filament-{tag}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["scene", "at", "size", "ashen_film_wall_s", "ashen_film_elapsed_s", "filament_ashen_wall_s", "filament_ashen_draw_s",
                    "filament_aces_wall_s", "ssim_luma_ashen_curve", "psnr_ashen_curve_db", "ssim_luma_aces", "psnr_aces_db"])
        for r in rows:
            w.writerow([r["scene"], r["at"], r["size"], r["ashen_film_wall_s"], r["ashen_film_elapsed_s"], r["filament_ashen_wall_s"],
                        r["filament_ashen_draw_s"], r["filament_aces_wall_s"], r["vs_ashen"]["ssim_luma"],
                        r["vs_ashen"]["psnr_db"], r["vs_aces"]["ssim_luma"], r["vs_aces"]["psnr_db"]])


if __name__ == "__main__":
    main()
