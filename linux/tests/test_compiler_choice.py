"""ASHEN_CXX chooses the compiler for the native library, and every choice falls back to the default safely.

Also checks that the native code gives the same numbers whichever supported compiler built it, using the
benchmark harness in tools/native-bench at a small size. See docs/performance/ftlc-evaluation.md.
"""
import json
import os
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from studio import cloth

ROOT = Path(__file__).resolve().parents[2]
FAKE_FTLC = "#!/bin/sh\necho \"ftlc: error: '-shared': FTLC does not support shared libraries (it writes static executables)\" >&2\nexit 2\n"
# The functions of linux/run.sh that choose, key and build, run on their own in a scratch folder.
BUILD = r'''
set -euo pipefail
eval "$(sed -n '/^library=/,/^lock=/p' "$ROOT/linux/run.sh" | sed '$d')"
library=.build/libashen_linux.so
fresh=.build/fresh
mkdir -p "$fresh"
build
built && echo built
cat .build/linux-compiler.key
'''


def fake(folder, name, text=FAKE_FTLC):
    path = Path(folder) / name
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


@unittest.skipUnless(shutil.which("g++") or shutil.which("clang++"), "needs g++ or clang++")
class CompilerChoice(unittest.TestCase):
    def scratch(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        for part in ("linux", "mac"):
            (tmp / part).symlink_to(ROOT / part)
        (tmp / ".build").mkdir()
        return tmp

    def run_build(self, folder, env):
        return subprocess.run(["bash", "-c", BUILD], cwd=folder, capture_output=True, text=True,
                              env={**os.environ, "ROOT": str(ROOT), **env})

    def test_default_key_is_unchanged(self):
        # Existing installations must not rebuild: with no choice the key is the one linux/run.sh always wrote.
        folder = self.scratch()
        env = {k: v for k, v in os.environ.items() if k != "ASHEN_CXX"}
        r = subprocess.run(["bash", "-c", BUILD], cwd=folder, capture_output=True, text=True, env={**env, "ROOT": str(ROOT)})
        self.assertEqual(r.returncode, 0, r.stderr)
        sources = ["mac/metal/Cloth.cpp", "mac/metal/Clay.cpp", "linux/native/bend.cpp", "linux/native/picture.cpp",
                   "linux/native/simd/simd.h", "linux/native/dispatch/dispatch.h"]
        legacy = subprocess.run(["bash", "-c", "flags=(-std=c++17 -O3 -shared -fPIC -pthread -Wno-unknown-pragmas -Ilinux/native);"
                                 "printf '%s\\n' \"${flags[@]}\" \"$(sha256sum " + " ".join(sources) + ")\" | sha256sum"],
                                cwd=folder, capture_output=True, text=True).stdout
        self.assertIn("built", r.stdout)
        self.assertEqual(r.stdout.splitlines()[-1], legacy.strip())

    def test_ftlc_falls_back_to_the_default(self):
        folder = self.scratch()
        bin_dir = folder / "bin"
        bin_dir.mkdir()
        fake(bin_dir, "ftlc")
        r = self.run_build(folder, {"ASHEN_CXX": "ftlc", "PATH": f"{bin_dir}:{os.environ['PATH']}"})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("could not build the shared library", r.stderr)
        self.assertIn("does not support shared libraries", r.stderr)
        self.assertTrue((folder / ".build/libashen_linux.so").is_file())
        used = (folder / ".build/linux-compiler.used").read_text()
        self.assertNotIn("ftlc", used.lower())
        # The choice is part of the key, so going back to the default rebuilds once.
        default = self.run_build(self.scratch(), {})
        self.assertNotEqual(r.stdout.splitlines()[-1], default.stdout.splitlines()[-1])

    def test_missing_choice_falls_back(self):
        r = self.run_build(self.scratch(), {"ASHEN_CXX": "no-such-compiler-here"})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("was not found", r.stderr)

    @unittest.skipUnless(shutil.which("clang++"), "needs clang++")
    def test_clang_by_name(self):
        folder = self.scratch()
        r = self.run_build(folder, {"ASHEN_CXX": "clang"})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("clang", (folder / ".build/linux-compiler.used").read_text().lower())

    def test_cloth_falls_back_from_ftlc(self):
        folder = self.scratch()
        bin_dir = folder / "bin"
        bin_dir.mkdir()
        fake(bin_dir, "ftlc")
        path = f"{bin_dir}:{os.environ['PATH']}"
        with mock.patch.object(cloth, "LIBRARY", folder / ".build/libashen_linux.so"), \
                mock.patch.dict(os.environ, {"ASHEN_CXX": "ftlc", "PATH": path}):
            self.assertEqual(cloth.linux_status(), {"status": "build_on_use", "compiler": "ftlc"})
            library = cloth._linux_library()
            self.assertTrue(library.is_file())
            self.assertEqual(cloth.linux_status()["status"], "cached")
        with mock.patch.object(cloth, "LIBRARY", folder / ".build/libashen_linux.so"), \
                mock.patch.dict(os.environ, {"ASHEN_CXX": ""}):
            self.assertNotEqual(cloth._linux_build()[2], library)  # the default has its own cache entry


@unittest.skipUnless(shutil.which("g++"), "needs g++")
@unittest.skipUnless((ROOT / "tools/native-bench/native_bench.cpp").is_file(), "the benchmark harness is not in this copy")
@unittest.skipUnless(os.uname().machine in ("x86_64", "amd64"), "x86-64 only: on arm64 GCC fuses multiply-adds by default")
class SameNumbersFromEveryCompiler(unittest.TestCase):
    """The harness's synthetic workloads must give the same bits from GCC and Clang on baseline x86-64 (no fused
    multiply-add to contract into, no fast-math). A real sculpture can still differ under Clang's default
    floating-point model: see docs/performance/ftlc-benchmarks.md#why-clangs-sculpture-differs."""

    def build_and_run(self, cxx, folder, extra=()):
        exe = folder / Path(cxx).name
        sources = ["tools/native-bench/native_bench.cpp", "mac/metal/Cloth.cpp", "mac/metal/Clay.cpp",
                   "linux/native/bend.cpp", "linux/native/picture.cpp"]
        b = subprocess.run([cxx, "-std=c++17", "-O3", "-pthread", "-Wno-unknown-pragmas", "-Ilinux/native", *extra,
                            *sources, "-o", str(exe)], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(b.returncode, 0, b.stderr)
        r = subprocess.run([str(exe), "--iterations", "1", "--warmup", "1", "--scale", "0.05"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        return {j["workload"]: j["checksum"] for j in map(json.loads, r.stdout.splitlines())}

    def test_clang_matches_gcc_bit_for_bit(self):
        if not shutil.which("clang++"):
            self.skipTest("needs clang++")
        with tempfile.TemporaryDirectory() as tmp:
            gcc = self.build_and_run(shutil.which("g++"), Path(tmp))
            clang = self.build_and_run(shutil.which("clang++"), Path(tmp))
        self.assertEqual(set(gcc), {"cloth", "bend", "picture_fill", "picture_sharpen", "clay_mesh", "clay_field"})
        self.assertEqual(gcc, clang)

    def test_ftlc_matches_where_it_can(self):
        ftlc = shutil.which("ftlc")
        if not ftlc:
            self.skipTest("ftlc is not on PATH")
        with tempfile.TemporaryDirectory() as tmp:
            gcc = self.build_and_run(shutil.which("g++"), Path(tmp))
            other = self.build_and_run(ftlc, Path(tmp), ["-march=x86-64"] if os.uname().machine == "x86_64" else [])
        self.assertEqual(gcc, other)


if __name__ == "__main__":
    unittest.main()
