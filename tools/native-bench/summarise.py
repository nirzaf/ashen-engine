#!/usr/bin/env python3
"""Turn bench_compilers.py JSON results into a Markdown table (for CI summaries and the docs).

    python3 tools/native-bench/summarise.py docs/performance/results/compilers.json
"""
import json
import sys
from pathlib import Path


def kib(n):
    return f"{n / 1024:.1f} KiB" if n else "n/a"


def end_to_end(d):
    print("| Case | Build | Wall s (median / p95 / CV) | CPU s | CPU use | Peak RAM MiB | Native C++ s (share) | Repeats exactly | Same as default |")
    print("|---|---|---|---|---|---|---|---|---|")
    for case, per in d["cases"].items():
        for build, e in per.items():
            if "wall_s" not in e:
                print(f"| {case} | {build} | failed | | | | | | |")
                continue
            n = e.get("native_profile") or {}
            same = e.get("versus_default")
            same = "reference" if same is None else ("pixel-identical" if same.get("identical") else
                                                     f"SSIM {same.get('ssim')}, PSNR {same.get('psnr_db')} dB")
            w = e["wall_s"]
            print(f"| {case} | {build} | {w['median']:.2f} / {w['p95']:.2f} / {w['cv']:.3f} | {e['cpu_s']['median']:.2f} | "
                  f"{e['cpu_utilisation']:.2f} | {e['peak_rss_mib']['median']:.0f} | "
                  f"{n.get('native_cpp_s', 0):.2f} ({100 * (n.get('native_cpp_share') or 0):.0f}%) | "
                  f"{'yes' if e['repeats_exactly'] else 'no'} | {same} |")
    print()


def main(paths):
    for path in paths:
        d = json.loads(Path(path).read_text())
        if "cases" in d:
            end_to_end(d)
            continue
        host = d["host"]
        print(f"### {Path(path).stem}: {host['machine']}, {host.get('cpu_model', '')}, {host['cpus']} CPUs\n")
        builds = d["builds"]
        names = list(builds)
        print("| Metric | " + " | ".join(names) + " |")
        print("|---|" + "---|" * len(names))

        def row(label, get):
            cells = []
            for n in names:
                try:
                    cells.append(get(builds[n]))
                except (KeyError, TypeError):
                    cells.append("n/a")
            print(f"| {label} | " + " | ".join(cells) + " |")

        row("Compiler", lambda b: d["compilers"][b["compiler"]]["version"].replace("|", "/"))
        row("Clean build, harness (s, median)", lambda b: f"{b['clean_build_s']['median']:.3f}")
        row("Clean build, shared library (s)", lambda b: f"{b['shared_library']['clean_build_s']['median']:.3f}"
            if b["shared_library"]["supported"] else "unsupported")
        row("Incremental build (s)", lambda b: f"{b['incremental_build_s']['median']:.3f}")
        row("Shared library size", lambda b: kib(b["shared_library"].get("bytes")))
        row("Harness size (stripped)", lambda b: kib(b.get("harness_stripped_bytes") or b.get("harness_bytes")))
        row("Start-up (ms)", lambda b: f"{b['startup_ms']['median']:.1f}")
        row("Peak RAM (MiB)", lambda b: f"{b['peak_rss_mib']}")
        workloads = next((list(b["workloads"]) for b in builds.values() if "workloads" in b), [])
        for w in workloads:
            row(f"{w} (ms, median / p95)", lambda b, w=w: f"{b['workloads'][w]['median_ms']:.1f} / {b['workloads'][w]['p95_ms']:.1f}")
        row("Outputs equal to reference", lambda b: "yes" if all(v.get("identical") for v in b["versus_reference"].values())
            else "no: " + ", ".join(f"{k} (PSNR {v.get('psnr_db')} dB)" for k, v in b["versus_reference"].items() if not v.get("identical")))
        print()


if __name__ == "__main__":
    main(sys.argv[1:])
