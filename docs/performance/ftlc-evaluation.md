# FTLC evaluation for Ashen Engine

**Verdict: REJECT** for the engine as it is built today, with a note to look again if FTLC gains shared libraries.

- FTLC writes static executables only. It refuses `-shared` and `dlopen` returns null in its programs, while the Linux
  engine loads all of its native C++ as shared libraries through `ctypes` (`.build/libashen_linux.so` and the cloth
  library). It cannot build what the engine runs.
- On the same source, FTLC compiles about 50 times faster than GCC (0.13 s against 6.66 s for the native sources) but
  the code it makes runs slower in three of six measured workloads: cloth 56% slower, skeletal bending 40% slower,
  edge sharpening 123% slower. It is about 10% faster in two (clay distance field, picture fill) and level in one.
- The engine's native code is a small part of render time. The built-in scenes profiled call no native code at all.
  It matters for cloth (25% of a cloth shot) and for sculpting a figure from nothing (37% of 140 s).
- As a side finding, Clang, the other supported compiler, is not a safe swap either: it makes no render faster, and
  its default floating-point model changes a freshly sculpted figure slightly (SSIM 0.965 against GCC's sheet).

All numbers here come from runs on 27 December 2026, in this workspace and on GitHub's runners; the full tables are in
[ftlc-benchmarks.md](ftlc-benchmarks.md), the raw results in [results/](results/).

## What FTLC is

[FTLC](https://github.com/rysana-os/ftlc) ("Faster Than Light Compiler", by Rysana, Inc.) is a new C23 and C++23
compiler with its own C and C++ runtime libraries, shipped as one static binary.

| | Finding | Source |
| --- | --- | --- |
| Version evaluated | 0.4.26, tag `1f1750f`, released 2026-12-27 02:44 UTC | git tag, `src/version.h` |
| Maturity | First release 0.4.22 on 2026-12-25; five releases in two days, changelog "various bug fixes" | `docs/changes.md` |
| Licence | MIT with a runtime exception (compiled programs carry no notice); some math routines Apache-2.0 WITH LLVM-exception. Compatible with the engine's Apache-2.0. "FTLC" is a trademark. | `LICENSE`, `readme.md` |
| Binaries | x86-64 Linux (stable, needs AVX2 and BMI2), arm64 Linux and Apple-silicon macOS (experimental). Windows and WASI only by building from source. | `docs/install.md`, `docs/targets/` |
| Output | One executable: static on Linux. No shared libraries, `dlopen` returns null, no prebuilt `.o`/`.a`/`.so` can be linked. | `docs/differences.md` |
| Languages | C and C++ only. No Objective-C++ (`#import` is an error), no CUDA. | tried on `mac/metal/Core.mm` |
| Missing | OpenMP, sanitizers other than UBSan, `ifunc`, PIE on Linux; its own `std::` ABI (`sizeof(std::string)` is 24) | `docs/differences.md` |
| Numerics | `-ffast-math` has no effect. No fused multiply-add contraction was seen. Math results "can differ from glibc's in the last digit". | docs, and the output checks below |

The release binary was downloaded from the GitHub release and checked against the SHA-256 in the tagged source tree's
`checksums.txt` (`35bc9b77…9a61c`). The official site `rysana.com` and the install script `ftlc.sh` could not be reached
from this workspace (blocked by its network policy), so the documentation was read from the tagged source tree instead.
[`tools/native-bench/install-ftlc.sh`](../../tools/native-bench/install-ftlc.sh) installs the same pinned, checksummed
binary into a folder of its own.

## Where the engine's time goes

The engine's native C++ lives in four files: `mac/metal/Cloth.cpp` and `mac/metal/Clay.cpp` (shared with the Mac),
`linux/native/bend.cpp` and `linux/native/picture.cpp`. `linux/run.sh` compiles them with
`g++ -std=c++17 -O3 -shared -fPIC` into `.build/libashen_linux.so`; `mac/studio/cloth.py` compiles the cloth solver
again on first use. Python loads both with `ctypes`. The Mac builds its Metal glue (`.mm`) with Apple's clang, and the
NVIDIA backend compiles its kernels through NVIDIA Warp, so neither could use FTLC.

[`tools/native-bench/profile_render.py`](../../tools/native-bench/profile_render.py) runs a render with every `ashen_*`
native call timed:

| Render (llvmpipe, 4 CPUs) | Wall | Native C++ | Share | OpenGL driver share |
| --- | --- | --- | --- | --- |
| Previews of `windwalk`, `arrival`, `pickup`, `dialogue`, `person`, `halo`, `glass` | 4.8–15 s | 0 calls | 0% | 36–88% |
| `shot examples/standard.py preview --at 2.5` (cloth banner) | 6.6 s | 1.63 s, 421 `ashen_cloth` calls | 25% | 67% |
| `agent sculpt NAME --start man`, nothing kept from before | 138.8 s | 51.5 s: `ashen_clay` 27.7, `ashen_clay_field` 18.4, `ashen_clay_wear` 5.2, `ashen_bend` 0.2 | 37% | — |
| The same, with its meshes kept from an earlier run | 42.3 s (median) | 0.6 s | 1% | — |

So for ordinary films, rendering is shader work in the OpenGL driver (on this machine, llvmpipe running on the CPU) and
encoding in FFmpeg. No compiler choice for the engine's C++ can change those. The C++ matters for cloth and for
sculpting only.

## What was compared

[`tools/native-bench/native_bench.cpp`](../../tools/native-bench/native_bench.cpp) links the same four library sources,
unchanged, into one executable with seeded inputs sized like real shots: a 64×64 cloth sheet stepped for 12 frames, a
160,000-point skinned figure with hanging locks, a 512×384 picture fill, a 1024×1024 edge sharpen, a sculpture meshed,
and its distance field sampled at 400,000 points. Because FTLC cannot make the shared library, an executable is the only
form all three compilers can build, so it is the fair basis. Every build prints a checksum of every output and writes the
raw values, compared value by value against GCC's.

[`tools/native-bench/bench_compilers.py`](../../tools/native-bench/bench_compilers.py) builds it with each compiler
(5 measured clean builds after a warm-up, FTLC with an empty cache each time), times incremental rebuilds, start-up and
7 runs of each workload after 2 warm-ups, and records peak RAM and sizes. Flags are the engine's own: `-std=c++17 -O3
-pthread`, no fast-math. FTLC targets Haswell (AVX2) by default while GCC and Clang target baseline x86-64, so FTLC was
measured both ways; `-march=x86-64` is the like-for-like comparison and the one a portable build would need.

## Results in brief

| | GCC 13.3 (today) | Clang 18.1 | FTLC 0.4.26 |
| --- | --- | --- | --- |
| Builds the engine's shared library | yes, 5.46 s | yes, 4.70 s | **no** |
| Clean build, same executable | 6.66 s | 6.08 s | 0.13 s |
| Incremental rebuild (one file) | 1.83 s | 1.14 s | 0.15 s |
| Size | 180.5 KiB library | 139.3 KiB library (−23%) | 277.2 KiB static executable |
| Cloth | 96.0 ms | 95.5 ms | 149.4 ms (+56%) |
| Skeletal bending | 12.3 ms | 15.0 ms (+22%) | 17.2 ms (+40%) |
| Picture fill | 54.0 ms | 57.3 ms | 49.2 ms (−9%) |
| Edge sharpening | 47.9 ms | 49.6 ms | 106.7 ms (+123%) |
| Clay meshing | 27.3 ms | 15.8 ms (−42%) | 27.1 ms |
| Clay distance field | 49.9 ms | 44.6 ms (−11%) | 44.4 ms (−11%) |
| Outputs equal to GCC's | — | bit for bit here; not on a real sculpture (below) | all but one value of edge sharpening (1 of 1,048,576 differs by 3×10⁻⁸; PSNR 209.7 dB) |

Medians; the p95 values and spreads are in [ftlc-benchmarks.md](ftlc-benchmarks.md).

Whole renders, with the library built by GCC (today) and by Clang through `ASHEN_CXX=clang ./run.sh` (5 runs after a
warm-up; FTLC cannot take part):

| Render | GCC | Clang | Pictures |
| --- | --- | --- | --- |
| Sculpt a figure from nothing | 140.1 s, 3,853 MiB | 143.9 s (+2.7%), 3,945 MiB | differ: SSIM 0.9649, PSNR 30.8 dB, sub-pixel edge shifts |
| Cloth banner (421 cloth steps, one frame) | 6.67 s | 6.68 s | pixel-identical |
| `halo` preview (no native code, control) | 9.77 s | 9.83 s | pixel-identical |

The sculpture difference was traced to Clang's default floating-point model: with a second library answering every
native call alongside the first, Clang `-O1` and above give slightly different clay distances (at most 1.2×10⁻⁴) on the
real strokes, Clang `-O0` and Clang `-ffp-model=strict` match GCC exactly, and so does GCC at any level. Details in
[ftlc-benchmarks.md](ftlc-benchmarks.md#why-clangs-sculpture-differs).

## Against the acceptance criteria

| Criterion | FTLC | Clang (an existing supported toolchain) |
| --- | --- | --- |
| ≥15% faster end-to-end rendering | No: cannot be used by the renderer | No: from 2.7% slower to 2.0% faster across the four render cases |
| ≥25% faster targeted CPU operations | No: slower in 3 of 6, at most 11% faster | Clay meshing 42% faster in the harness, but 8% on the real sculpture |
| ≥20% lower peak memory | No: 42.7 MiB against 30.4 MiB for the harness | No: 2% more when sculpting |
| ≥50% faster native compilation | Yes (98% faster), but only for an executable the engine cannot load | No: 14% faster |
| ≥20% smaller native binaries | No: 40% larger than GCC's stripped executable (static, no symbol table) | Yes: library 23% smaller |
| No regression elsewhere | Fails: 40–123% slower in three workloads | Skeletal bending 22% slower |
| No visible degradation, SSIM ≥ 0.999, PSNR ≥ 50 dB | n/a | Fails on a fresh sculpture (0.965, 30.8 dB); cloth and control identical |
| No new mandatory dependency | Would need a second process and a pipe protocol for every native call | none |

FTLC's one clear win, compile speed, is a compilation-only gain worth about five seconds once per install or source
change, and it applies to a build the engine cannot use. Making it usable would mean turning each native call into a
message to a separate FTLC-built program, copying every vertex buffer both ways, to run code that is mostly slower.
That is not justified by any measurement here.

## Decision

- **FTLC: REJECT.** Incompatible with the engine's shared-library design, slower at run time on the workloads that
  matter, and two days old. Revisit if a later release can build shared libraries (`ftlc -shared` stops failing) and its
  code generation catches up on the cloth, bending and sharpening loops; `.github/workflows/native-compilers.yml` makes
  that check one click.
- **GCC stays the default.** Clang remains possible as an opt-in (`ASHEN_CXX=clang`) and gives a 23% smaller
  library, but it makes no whole render faster, bending is slower with it, and its default floating-point model changes
  freshly sculpted figures slightly. It is not promoted, and the docs warn against it where exact repeats matter.
- No native optimisation met the bar for promotion, so the supported implementation is unchanged.

## Choosing a compiler (optional)

`ASHEN_CXX` picks the compiler for the native library. It is read by `linux/run.sh` and by the cloth solver.

| `ASHEN_CXX` | Builds with |
| --- | --- |
| unset, `auto` or `default` | g++, else clang++: exactly as before. Existing builds are not rebuilt. |
| `gcc` | g++ |
| `clang` | clang++ (sculptures come out very slightly different: see above) |
| `ftlc` | tries FTLC, which cannot build a shared library, says so, and builds with the default compiler |
| a path or command name | that compiler |

A choice that is missing or fails falls back to the default with a note on the terminal. Changing the choice rebuilds
the library once on the next command; the compiler that built it is recorded in `.build/linux-compiler.used`.

```sh
ASHEN_CXX=clang ./run.sh agent capabilities   # rebuild with Clang
cat .build/linux-compiler.used
```

### Roll back

```sh
unset ASHEN_CXX                       # or ASHEN_CXX=default
./run.sh agent capabilities           # rebuilds once with the default compiler
rm -rf ~/.local/opt/ftlc-0.4.26 ~/.cache/ftlc   # remove a benchmark-only FTLC install
```

Nothing in the engine depends on FTLC. Deleting this branch, or the two `ASHEN_CXX` blocks in `linux/run.sh` and
`mac/studio/cloth.py`, returns the build to what it was.

## Reproduce

```sh
./run.sh setup                                             # the engine's own runtime
tools/native-bench/install-ftlc.sh ~/.local/opt/ftlc-0.4.26 && export PATH=~/.local/opt/ftlc-0.4.26/bin:$PATH
python3 tools/native-bench/bench_compilers.py --out docs/performance/results/compilers
.venv-linux/bin/python -I -B tools/native-bench/bench_end_to_end.py --out docs/performance/results/end-to-end \
    --keep docs/performance/renders        # add --cases sculpt_man_cold for the from-nothing sculpt
TMPDIR=$(mktemp -d) .venv-linux/bin/python -I -B tools/native-bench/profile_render.py --no-cprofile -- agent sculpt test --start man
TMPDIR=$(mktemp -d) .venv-linux/bin/python -I -B tools/native-bench/twin_check.py --twin /tmp/twin.so -- agent sculpt twin --start man
python3 tools/native-bench/summarise.py docs/performance/results/compilers.json
./run.sh test                                               # includes linux/tests/test_compiler_choice.py
```

## What was not verified

- **Platforms.** The timings and quality checks ran on one x86-64 Linux VM (4 vCPUs of an Intel Xeon at 2.1 GHz, AVX-512, 15 GiB RAM,
  Ubuntu 24.04, Mesa llvmpipe, no GPU). Linux arm64, macOS, Windows, NVIDIA GPUs and the Metal
  and CUDA backends were not timed here, and Windows, a real NVIDIA GPU and an M4 Pro were not tested anywhere. The new `Native compilers` workflow builds and compares on x86-64 Linux, arm64
  Linux and macOS 15 runners, with FTLC's experimental arm64 binaries. Its x86-64 (AMD EPYC) and arm64 Linux jobs
  passed and showed FTLC's code slower than GCC's in every workload on both
  ([tables](ftlc-benchmarks.md#on-githubs-runners)), and so did its macOS 15 job on Apple silicon (not an M4 Pro).
  The full Render checks passed on this branch on x86-64 Linux, arm64 Linux, macOS and the Warp CPU job (run
  52098083610). Those runs check that nothing broke; they did not time renders per compiler.
- **GPU utilisation** could not be measured: there is no GPU. The OpenGL driver share above is CPU time in llvmpipe.
- **Encoding and 4K or 60 fps output** were not benchmarked per compiler, because the encoder is FFmpeg and no native
  engine code runs per frame in those paths; the compiler choice cannot reach them.
- **Representative inputs.** The harness inputs are synthetic, and they missed the Clang difference that the real
  sculpture showed; the end-to-end runs use the engine's own scenes and sculpture.
- **`-ffp-model=strict` for Clang** was shown to match GCC's numbers but was not timed.
