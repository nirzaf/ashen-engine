"""End-to-end renders with the native library built by each compiler, through ./run.sh and ASHEN_CXX.

For each compiler choice the library is rebuilt exactly as a user would get it (ASHEN_CXX=clang ./run.sh ...),
then each case runs --runs times after one warm-up. Wall time, CPU time and peak RAM are measured per run, in a
separate process each. The images of the last run of every compiler are compared with the default build's
(pixel difference, PSNR, SSIM), and every run is compared with the first run of its own compiler to show
whether a render repeats exactly.

    .venv-linux/bin/python -I -B tools/native-bench/bench_end_to_end.py --out docs/performance/results/end-to-end
"""
import argparse
import csv
import json
import os
import resource
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from image_quality import compare  # noqa: E402

CASES = {
    # Sculpting a figure: meshes clay strokes (ashen_clay, ashen_clay_field, ashen_clay_wear) and renders a sheet.
    "sculpt_man": lambda tag: ["agent", "sculpt", f"e2e-{tag}", "--start", "man"],
    # The same with nothing kept from before: every part is meshed again (sculpted parts are kept under $TMPDIR).
    "sculpt_man_cold": lambda tag: ["agent", "sculpt", f"e2e-{tag}", "--start", "man"],
    # A windblown banner: steps cloth natively (ashen_cloth) for 2.5 s of motion, then renders one frame.
    "cloth_banner": lambda tag: ["shot", "examples/standard.py", "preview", "--at", "2.5"],
    # A built-in scene that uses no native code: a control, which no compiler should change.
    "control_halo": lambda tag: ["agent", "preview", "halo", "--at", "0.8"],
}
MEASURE = ("import json,resource,subprocess,sys,time;t=time.perf_counter();"
           "r=subprocess.run(sys.argv[1:],capture_output=True,text=True);w=time.perf_counter()-t;"
           "u=resource.getrusage(resource.RUSAGE_CHILDREN);"
           "print(json.dumps({'wall':w,'cpu':u.ru_utime+u.ru_stime,'rss_kib':u.ru_maxrss,'code':r.returncode,"
           "'out':r.stdout[-20000:],'err':r.stderr[-3000:]}))")


def picture(stdout):
    """The image a command made, from the JSON it printed."""
    for line in reversed(stdout.strip().splitlines()):
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            continue
        for key in ("look", "file", "path", "preview", "image", "output"):
            value = data.get(key) if isinstance(data, dict) else None
            if isinstance(value, str) and value.endswith(".png"):
                return Path(value)
    return None


def run(command, env, cold=False):
    if cold:
        import tempfile
        env = {**env, "TMPDIR": tempfile.mkdtemp(prefix="ashen-cold-")}
    try:
        return _run(command, env)
    finally:
        if cold:
            shutil.rmtree(env["TMPDIR"], ignore_errors=True)


def _run(command, env):
    r = subprocess.run([sys.executable, "-c", MEASURE, "./run.sh", *command], cwd=ROOT, env=env,
                       capture_output=True, text=True)
    return json.loads(r.stdout)


def stats(v):
    s = sorted(v)
    return {"median": round(statistics.median(s), 4), "p95": round(s[max(0, -(-95 * len(s) // 100) - 1)], 4),
            "min": round(s[0], 4), "max": round(s[-1], 4),
            "stdev": round(statistics.stdev(s), 4) if len(s) > 1 else 0.0,
            "cv": round(statistics.stdev(s) / statistics.mean(s), 4) if len(s) > 1 else 0.0,
            "samples": [round(x, 4) for x in v]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "docs/performance/results/end-to-end")
    p.add_argument("--compilers", nargs="*", default=["default", "clang"])
    p.add_argument("--cases", nargs="*", default=list(CASES))
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--keep", type=Path, help="copy the last image of each compiler and case here")
    a = p.parse_args()
    result = {"runs": a.runs, "cases": {}, "compilers": {}}
    images = {}
    for compiler in a.compilers:
        env = dict(os.environ)
        if compiler == "default":
            env.pop("ASHEN_CXX", None)
        else:
            env["ASHEN_CXX"] = compiler
        t = time.perf_counter()
        warm = subprocess.run(["./run.sh", "agent", "capabilities"], cwd=ROOT, env=env, capture_output=True, text=True)
        result["compilers"][compiler] = {
            "setup_and_build_s": round(time.perf_counter() - t, 3),
            "built_with": (ROOT / ".build/linux-compiler.used").read_text().strip()
            if (ROOT / ".build/linux-compiler.used").exists() else "unrecorded (default build)",
            "setup_stderr": warm.stderr[-1500:]}
        for case in a.cases:
            entry = result["cases"].setdefault(case, {})
            runs, first = [], None
            for i in range(a.runs + 1):
                tag = f"{compiler}-{i}"
                shutil.rmtree(ROOT / f"takes/sculptures/e2e-{tag}", ignore_errors=True)
                m = run(CASES[case](tag), env, cold=case.endswith("_cold"))
                if m["code"]:
                    entry[compiler] = {"error": m["err"]}
                    break
                image = picture(m["out"])
                if i == 0:
                    first = image
                else:
                    runs.append(m)
                last = image
                if i and image and first:
                    m["repeat"] = compare(first, image)
            else:
                entry[compiler] = {
                    "wall_s": stats([m["wall"] for m in runs]),
                    "cpu_s": stats([m["cpu"] for m in runs]),
                    "cpu_utilisation": round(statistics.median(m["cpu"] / m["wall"] for m in runs), 3),
                    "peak_rss_mib": stats([m["rss_kib"] / 1024 for m in runs]),
                    "repeats_exactly": all(m.get("repeat", {}).get("identical", False) for m in runs),
                    "repeat_worst": min((m["repeat"] for m in runs if "repeat" in m),
                                        key=lambda r: r.get("ssim", 1), default=None),
                }
                keep = (a.keep or ROOT / ".build/e2e-images").resolve()
                keep.mkdir(parents=True, exist_ok=True)
                if last:
                    shutil.copy(last, keep / f"{case}-{compiler}.png")
                    images[(case, compiler)] = keep / f"{case}-{compiler}.png"
                    entry[compiler]["image"] = os.path.relpath(keep / f"{case}-{compiler}.png", ROOT)
                # One more run that times each native call (no Python profiler, so nothing else slows down).
                prof = ROOT / f".build/e2e-native-{case}-{compiler}.json"
                shutil.rmtree(ROOT / f"takes/sculptures/e2e-{compiler}-native", ignore_errors=True)
                import tempfile
                cold = tempfile.mkdtemp(prefix="ashen-cold-") if case.endswith("_cold") else None
                subprocess.run([sys.executable, "-I", "-B", str(ROOT / "tools/native-bench/profile_render.py"),
                                "--no-cprofile", "--out", str(prof), "--", *CASES[case](f"{compiler}-native")],
                               cwd=ROOT, env={**env, **({"TMPDIR": cold} if cold else {})}, capture_output=True, text=True)
                if cold:
                    shutil.rmtree(cold, ignore_errors=True)
                shutil.rmtree(ROOT / f"takes/sculptures/e2e-{compiler}-native", ignore_errors=True)
                if prof.exists():
                    n = json.loads(prof.read_text())
                    entry[compiler]["native_profile"] = {k: n[k] for k in ("wall_s", "native_cpp_s", "native_cpp_share", "native_calls")}
            for i in range(a.runs + 1):
                shutil.rmtree(ROOT / f"takes/sculptures/e2e-{compiler}-{i}", ignore_errors=True)
            print(json.dumps({case: {compiler: entry.get(compiler, {}).get("wall_s", entry.get(compiler))}}), flush=True)
    for case in a.cases:
        ref = images.get((case, a.compilers[0]))
        for compiler in a.compilers[1:]:
            other = images.get((case, compiler))
            if ref and other and "wall_s" in result["cases"][case].get(compiler, {}):
                result["cases"][case][compiler]["versus_" + a.compilers[0]] = compare(ref, other)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps(result, indent=1) + "\n")
    with a.out.with_suffix(".csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "compiler", "metric", "median", "p95", "stdev", "cv", "n"])
        for case, per in result["cases"].items():
            for compiler, e in per.items():
                for metric in ("wall_s", "cpu_s", "peak_rss_mib"):
                    if metric in e:
                        s = e[metric]
                        w.writerow([case, compiler, metric, s["median"], s["p95"], s["stdev"], s["cv"], len(s["samples"])])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
