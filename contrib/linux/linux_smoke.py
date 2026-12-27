#!/usr/bin/env python3
"""Minimal community-tested Linux smoke-test runner for Ashen Core.

Lives in contrib/linux/ so Ashen Core/ stays completely unmodified for
Windows verification and SOURCE.sha256 checks.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
CORE_DIR = REPO_ROOT / "Ashen Core"


def main() -> None:
    if not (CORE_DIR / "src" / "ashen_core").is_dir():
        raise SystemExit(
            f"Could not locate Ashen Core at {CORE_DIR}. "
            "Run this script from contrib/linux/ inside a checkout of ashen-engine."
        )

    parser = argparse.ArgumentParser(description="Verify Ashen Core rendering & tests on Linux.")
    parser.add_argument("--output-dir", default="/tmp/ashen-linux-smoke", help="Directory for test PNG output")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    src = str(CORE_DIR / "src")
    env["PYTHONPATH"] = f"{src}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src

    print("=== Device info ===")
    subprocess.run(
        [
            sys.executable, "-c",
            "from ashen_core import Renderer\n"
            "with Renderer(640, 360) as r:\n"
            "    print(r.device)",
        ],
        env=env, check=True,
    )

    print("=== Unit & shadow receiver tests ===")
    subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"], cwd=CORE_DIR, env=env, check=True)

    print("=== Ordered tests ===")
    subprocess.run([sys.executable, "-m", "unittest", "test_ordered.py", "-v"], cwd=CORE_DIR, env=env, check=True)

    still = out_dir / "linux-meridian.png"
    print(f"=== Sample render: {still} ===")
    subprocess.run(
        [sys.executable, "-m", "ashen_core", "render", "meridian", "--time", "2.5", "--output", str(still)],
        env=env, check=True,
    )
    print(f"SMOKE_OK: {still} ({still.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
