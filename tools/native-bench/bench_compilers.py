#!/usr/bin/env python3
"""Compare C++ compilers on the engine's own native sources.

Builds the Linux native library sources (the four files linux/run.sh compiles) with each compiler that is found,
then measures build time, binary size, start-up, run time, peak memory and output equality, using the harness in
native_bench.cpp. Writes machine-readable results next to the given output prefix (.json and .csv).

    python3 tools/native-bench/bench_compilers.py --out docs/performance/results/compilers
    python3 tools/native-bench/bench_compilers.py --compilers gcc clang --runs 5 --iterations 7

Only the Python standard library is needed. FTLC is used when `ftlc` is on PATH (or --ftlc PATH); it cannot build
the shared library the engine loads, so for FTLC only the standalone harness is built and timed, and the
shared-library build is recorded as unsupported with its error message.
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIB_SOURCES = ["mac/metal/Cloth.cpp", "mac/metal/Clay.cpp", "linux/native/bend.cpp", "linux/native/picture.cpp"]
HARNESS = "tools/native-bench/native_bench.cpp"
# The flags linux/run.sh uses for .build/libashen_linux.so, without -shared/-fPIC for executables.
BASE = ["-std=c++17", "-O3", "-pthread", "-Wno-unknown-pragmas", "-Ilinux/native"]
SHARED = ["-shared", "-fPIC"]


def which(name, override=None):
    if override:
        return override if Path(override).is_file() else None
    return shutil.which(name)


def version(cxx):
    try:
        out = subprocess.run([cxx, "--version"], capture_output=True, text=True, timeout=30)
        return (out.stdout or out.stderr).strip().splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        return "unknown"


def stats(values):
    v = sorted(values)
    if not v:
        return {}
    p95 = v[min(len(v) - 1, max(0, int(-(-0.95 * len(v) // 1)) - 1))]
    return {"median": round(statistics.median(v), 4), "p95": round(p95, 4), "min": round(v[0], 4),
            "max": round(v[-1], 4), "stdev": round(statistics.stdev(v), 4) if len(v) > 1 else 0.0,
            "cv": round(statistics.stdev(v) / statistics.mean(v), 4) if len(v) > 1 and statistics.mean(v) else 0.0,
            "n": len(v), "samples": [round(x, 4) for x in values]}


def timed(cmd, env=None, cwd=ROOT):
    t = time.perf_counter()
    r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    return time.perf_counter() - t, r


def child_run(cmd, env=None):
    """Run a command, returning wall seconds, the CPU seconds and peak RSS (KiB) of that child alone."""
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    t = time.perf_counter()
    r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    wall = time.perf_counter() - t
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = (after.ru_utime - before.ru_utime) + (after.ru_stime - before.ru_stime)
    # ru_maxrss of children is the largest of any child so far; harness runs are ordered largest-last per build.
    return wall, cpu, after.ru_maxrss, r


def compiler_env(kind, cache):
    env = dict(os.environ)
    if kind == "ftlc":
        env["FTLC_CACHE_DIR"] = str(cache)       # a fresh cache: a clean build is really clean
    return env


def build_variants(compilers, args):
    """(label, kind, cxx, extra flags) for every build to measure."""
    out = []
    for kind, cxx in compilers.items():
        if kind == "ftlc":
            # FTLC targets Haswell (AVX2) by default; GCC and Clang target baseline x86-64.
            out.append(("ftlc", kind, cxx, ["-march=x86-64"] if platform.machine() == "x86_64" else []))
            if platform.machine() == "x86_64" and not args.no_v3:
                out.append(("ftlc-haswell", kind, cxx, []))
        else:
            out.append((kind, kind, cxx, []))
            if platform.machine() == "x86_64" and args.haswell_all:
                out.append((f"{kind}-haswell", kind, cxx, ["-march=haswell"]))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=ROOT / "docs/performance/results/compilers")
    p.add_argument("--compilers", nargs="*", default=["gcc", "clang", "ftlc"])
    p.add_argument("--ftlc", help="path to an ftlc binary (default: ftlc on PATH)")
    p.add_argument("--runs", type=int, default=5, help="measured clean builds per compiler (after one warm-up)")
    p.add_argument("--iterations", type=int, default=7, help="measured runs of each workload (after warm-up)")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--no-v3", action="store_true", help="skip FTLC's own default target (Haswell, AVX2)")
    p.add_argument("--haswell-all", action="store_true",
                   help="also build GCC and Clang with -march=haswell (their FMA contraction changes results)")
    args = p.parse_args()

    found = {}
    for kind in args.compilers:
        exe = {"gcc": which("g++"), "clang": which("clang++"), "ftlc": which("ftlc", args.ftlc)}.get(kind)
        if exe:
            found[kind] = exe
        else:
            print(f"skip {kind}: not found", file=sys.stderr)
    work = Path(tempfile.mkdtemp(prefix="ashen-compilers-"))
    sources = [HARNESS, *LIB_SOURCES]
    result = {
        "host": {"machine": platform.machine(), "system": platform.platform(), "cpus": os.cpu_count(),
                 "cpu_model": next((l.split(":", 1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
                                    if l.startswith("model name")), platform.processor()) if Path("/proc/cpuinfo").exists() else platform.processor(),
                 "python": platform.python_version()},
        "settings": {"flags": BASE, "shared_flags": SHARED, "runs": args.runs, "iterations": args.iterations,
                     "warmup": args.warmup, "scale": args.scale, "sources": sources},
        "compilers": {k: {"path": v, "version": version(v)} for k, v in found.items()},
        "builds": {},
    }
    reference = None
    for label, kind, cxx, extra in build_variants(found, args):
        print(f"== {label}", file=sys.stderr)
        b = {"compiler": kind, "extra_flags": extra}
        exe = work / f"bench-{label}"
        # Clean build of the harness executable (identical sources and flags for every compiler).
        times = []
        for i in range(args.runs + 1):
            cache = Path(tempfile.mkdtemp(dir=work))
            exe.unlink(missing_ok=True)
            dt, r = timed([cxx, *BASE, *extra, *sources, "-o", str(exe)], env=compiler_env(kind, cache))
            if r.returncode:
                b["error"] = (r.stderr or r.stdout).strip()[-2000:]
                break
            if i:
                times.append(dt)
        if "error" in b:
            result["builds"][label] = b
            continue
        b["clean_build_s"] = stats(times)
        # The production artifact: the shared library the engine loads.
        so = work / f"lib-{label}.so"
        dt, r = timed([cxx, *BASE, *extra, *SHARED, *LIB_SOURCES, "-o", str(so)], env=compiler_env(kind, Path(tempfile.mkdtemp(dir=work))))
        if r.returncode:
            b["shared_library"] = {"supported": False, "error": (r.stderr or r.stdout).strip()[-500:]}
        else:
            stimes = [dt]
            for _ in range(args.runs - 1):
                so.unlink(missing_ok=True)
                dt, r = timed([cxx, *BASE, *extra, *SHARED, *LIB_SOURCES, "-o", str(so)], env=compiler_env(kind, Path(tempfile.mkdtemp(dir=work))))
                stimes.append(dt)
            b["shared_library"] = {"supported": True, "clean_build_s": stats(stimes), "bytes": so.stat().st_size}
        # Incremental: objects per file, then one file changed, recompiled and relinked.
        objdir = work / f"obj-{label}"
        objdir.mkdir(exist_ok=True)
        cache = Path(tempfile.mkdtemp(dir=work))
        env = compiler_env(kind, cache)
        objs, ok = [], True
        for s in sources:
            o = objdir / (Path(s).stem + ".o")
            _, r = timed([cxx, *BASE, *extra, "-c", s, "-o", str(o)], env=env)
            ok &= r.returncode == 0
            objs.append(str(o))
        if ok:
            changed = objdir / "picture.cpp"
            changed.write_text((ROOT / "linux/native/picture.cpp").read_text() + "\n// changed\n")
            inc = []
            for i in range(args.runs):
                changed.write_text((ROOT / "linux/native/picture.cpp").read_text() + f"\n// changed {i}\n")
                t0 = time.perf_counter()
                _, r1 = timed([cxx, *BASE, *extra, "-Ilinux/native", "-c", str(changed), "-o", str(objdir / "picture.o")], env=env)
                _, r2 = timed([cxx, *BASE, *extra, *objs, "-o", str(objdir / "linked")], env=env)
                inc.append(time.perf_counter() - t0)
                ok &= r1.returncode == 0 and r2.returncode == 0
            b["incremental_build_s"] = stats(inc) if ok else {"error": (r1.stderr + r2.stderr)[-500:]}
        b["harness_bytes"] = exe.stat().st_size
        stripped = work / f"bench-{label}.stripped"
        shutil.copy(exe, stripped)
        if shutil.which("strip") and subprocess.run(["strip", str(stripped)], capture_output=True).returncode == 0:
            b["harness_stripped_bytes"] = stripped.stat().st_size
        b["static"] = "statically linked" in subprocess.run(["file", str(exe)], capture_output=True, text=True).stdout \
            if shutil.which("file") else None
        # Start-up: run the program with a workload name that matches nothing.
        starts = []
        for _ in range(20):
            dt, r = timed([str(exe), "--only", "none"])
            starts.append(dt * 1000)
        b["startup_ms"] = stats(starts[5:])
        # Run time of each workload, and its outputs for value comparison.
        dump = work / f"dump-{label}"
        dump.mkdir(exist_ok=True)
        wall, cpu, rss, r = child_run([str(exe), "--iterations", str(args.iterations), "--warmup", str(args.warmup),
                                       "--scale", str(args.scale), "--dump", str(dump)])
        if r.returncode:
            b["run_error"] = r.stderr[-2000:]
            result["builds"][label] = b
            continue
        b["harness_wall_s"] = round(wall, 3)
        b["harness_cpu_s"] = round(cpu, 3)
        b["harness_cpu_utilisation"] = round(cpu / wall, 3)
        b["peak_rss_kib_so_far"] = rss
        b["workloads"] = {j["workload"]: j for j in map(json.loads, r.stdout.splitlines())}
        b["outputs"] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(dump.glob("*.bin"))}
        b["dump_dir"] = str(dump)
        if reference is None and kind == "gcc" and not extra:
            reference = label
        result["builds"][label] = b

    # Peak memory per build, measured alone (ru_maxrss of children only ever grows).
    for label, b in result["builds"].items():
        exe = work / f"bench-{label}"
        if "workloads" not in b:
            continue
        code = ("import resource,subprocess,sys;subprocess.run(sys.argv[1:],capture_output=True);"
                "print(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)")
        r = subprocess.run([sys.executable, "-c", code, str(exe), "--iterations", "1", "--warmup", "0",
                            "--scale", str(args.scale)], capture_output=True, text=True)
        unit = 1024 * 1024 if sys.platform == "darwin" else 1024     # macOS reports bytes, Linux KiB
        b["peak_rss_mib"] = round(int(r.stdout.strip()) / unit, 1) if r.returncode == 0 and r.stdout.strip() else None
        b.pop("peak_rss_kib_so_far", None)

    # Value comparison against the reference build (GCC, default target: what ships today).
    if reference:
        ref = Path(result["builds"][reference]["dump_dir"])
        cmp = ROOT / "tools/native-bench/compare_outputs.py"
        for label, b in result["builds"].items():
            if "dump_dir" not in b:
                continue
            r = subprocess.run([sys.executable, str(cmp), "--json", str(ref), b["dump_dir"]], capture_output=True, text=True)
            b["versus_reference"] = json.loads(r.stdout) if r.returncode == 0 else {"error": r.stderr[-500:]}
        result["reference"] = reference

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for b in result["builds"].values():
        b.pop("dump_dir", None)
    args.out.with_suffix(".json").write_text(json.dumps(result, indent=1) + "\n")
    with args.out.with_suffix(".csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["build", "compiler", "flags", "metric", "median", "p95", "stdev", "n", "unit"])
        for label, b in result["builds"].items():
            flags = " ".join(BASE + b["extra_flags"])
            def row(metric, s, unit):
                if s and "median" in s:
                    w.writerow([label, b["compiler"], flags, metric, s["median"], s["p95"], s["stdev"], s["n"], unit])
            row("clean_build_harness", b.get("clean_build_s"), "s")
            sl = b.get("shared_library", {})
            row("clean_build_shared_library", sl.get("clean_build_s"), "s")
            row("incremental_build", b.get("incremental_build_s"), "s")
            row("startup", b.get("startup_ms"), "ms")
            for name, j in b.get("workloads", {}).items():
                w.writerow([label, b["compiler"], flags, f"run_{name}", j["median_ms"], j["p95_ms"], j["stdev_ms"], j["iterations"], "ms"])
            for key, unit in (("harness_bytes", "bytes"), ("harness_stripped_bytes", "bytes"), ("peak_rss_mib", "MiB")):
                if b.get(key) is not None:
                    w.writerow([label, b["compiler"], flags, key, b[key], "", "", 1, unit])
            if sl.get("bytes"):
                w.writerow([label, b["compiler"], flags, "shared_library_bytes", sl["bytes"], "", "", 1, "bytes"])
    print(json.dumps({k: {w: v["median_ms"] for w, v in b.get("workloads", {}).items()} for k, b in result["builds"].items()}, indent=1))
    shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
