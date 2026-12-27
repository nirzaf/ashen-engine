# FTLC benchmarks

Measurements behind [ftlc-evaluation.md](ftlc-evaluation.md). Raw results: [results/compilers.json](results/compilers.json)
and [.csv](results/compilers.csv) for the compilers, [results/end-to-end.json](results/end-to-end.json),
[results/end-to-end-cold.json](results/end-to-end-cold.json) and their `.csv` files for whole renders. Every number
below is copied from those files.

## Machine

| | |
| --- | --- |
| CPU | Intel Xeon @ 2.10 GHz, 4 vCPUs (AVX2, BMI2, AVX-512), cloud VM |
| Memory | 15 GiB |
| OS | Ubuntu 24.04.5 LTS, Linux 6.18 |
| OpenGL | Mesa 25.2.8 llvmpipe (LLVM 20.1.2, 256-bit), software rendering on the CPU; no GPU |
| Engine runtime | CPython 3.14.11, numpy 2.5.4, moderngl 5.13.0 (`./run.sh setup` from `linux.lock`) |
| Compilers | GCC 13.3.0 (Ubuntu), Clang 18.1.3 (Ubuntu), FTLC 0.4.26 (x64-linux release binary) |
| Engine commit | `05bb971` (main), plus this branch's tooling |

Other jobs on the VM were stopped while timing. Spread is reported as p95 and the coefficient of variation (CV).

## The metrics asked for

"Existing" is what `linux/run.sh` builds today: `g++ -std=c++17 -O3 -shared -fPIC` of the four native sources.
Build and size rows for GCC, Clang and FTLC use the benchmark executable (the four sources plus the harness), because
that is the only form FTLC can build. Render rows use whole engine commands with the library built by each compiler.
FTLC has no render rows because the engine cannot load anything FTLC makes.

| Metric | Existing (GCC library) | GCC | Clang | FTLC |
|--------|----------|-----|-------|------|
| Clean build time | 5.46 s | 6.66 s | 6.08 s (library 4.70 s) | 0.13 s (cannot build the library) |
| Incremental build time | full rebuild, 5.46 s | 1.83 s | 1.14 s | 0.15 s |
| Binary size | 180.5 KiB library | 198.4 KiB stripped | 158.9 KiB stripped (library 139.3 KiB) | 277.2 KiB static, no symbols |
| Startup latency (process start, ms) | n/a (loaded by Python) | 40.2 | 45.0 | 52.4 |
| Scene loading time | not separable: see note 1 | | | |
| Frame render time (`halo` preview, 1280×720, no native code) | 9.77 s | same build | 9.83 s | n/a |
| Total rendering time, cloth shot | 6.67 s | same build | 6.68 s | n/a |
| Total rendering time, sculpting (meshes kept, note 4) | 42.33 s | same build | 41.49 s | n/a |
| Total rendering time, sculpting (nothing kept) | 140.09 s | same build | 143.85 s (+2.7%) | n/a |
| Peak RAM, sculpting (nothing kept) | 3,853 MiB | same build | 3,945 MiB | n/a |
| Peak RAM, harness | n/a | 30.4 MiB | 30.4 MiB | 42.7 MiB |
| CPU utilisation (cores busy): sculpting nothing kept / cloth shot | 2.48 / 2.22 | same build | 2.48 / 2.23 | n/a (harness: 2.27, GCC 2.09) |
| GPU utilisation | not measurable: no GPU (note 2) | | | |
| Encoding time | not affected: note 3 | | | |

1. Scene loading is not a separate phase the engine reports; for the scenes measured it is inside the total time, and
   it calls no native code except in sculpting.
2. With llvmpipe the "GPU" work is CPU time in the OpenGL driver: 36–88% of a preview's wall time.
3. Movies are encoded by FFmpeg (`imageio-ffmpeg` 7.0.2 or NVENC), a separate program; no engine C++ runs in it.
4. Sculpted parts are kept under `$TMPDIR` and read back while their strokes are unchanged. In the "meshes kept" runs
   the Clang build read back meshes the GCC build had made, so those runs time everything but meshing and say nothing
   about Clang's meshing. The "nothing kept" rows are the ones that test it.

## Native code, same sources, three compilers

`python3 tools/native-bench/bench_compilers.py`: 5 measured clean builds after one warm-up; 7 measured runs of each
workload after 2 warm-ups; `-std=c++17 -O3 -pthread`, no fast-math. `ftlc` is FTLC with `-march=x86-64` (the same
baseline target as GCC and Clang); `ftlc-haswell` is FTLC's own default target (AVX2).

| Metric | gcc | clang | ftlc | ftlc-haswell |
|---|---|---|---|---|
| Clean build, harness (s, median) | 6.659 | 6.076 | 0.130 | 0.113 |
| Clean build, p95 / CV | 7.063 / 0.035 | 6.856 / 0.076 | 0.138 / 0.048 | 0.120 / 0.034 |
| Clean build, shared library (s) | 5.463 | 4.705 | unsupported | unsupported |
| Clean build with 4 parallel jobs, 3 runs (s) | 2.80–2.92 | 2.52–2.94 | — | — |
| Incremental build (s) | 1.829 | 1.144 | 0.151 | 0.147 |
| Shared library size | 180.5 KiB | 139.3 KiB | n/a | n/a |
| Harness size (stripped) | 198.4 KiB | 158.9 KiB | 277.2 KiB | 243.2 KiB |
| Start-up (ms) | 40.2 | 45.0 | 52.4 | 65.6 |
| Peak RAM (MiB) | 30.4 | 30.4 | 42.7 | 42.7 |
| cloth (ms, median / p95) | 96.0 / 101.7 | 95.5 / 96.1 | 149.4 / 176.8 | 141.1 / 231.0 |
| bend (ms, median / p95) | 12.3 / 13.9 | 15.0 / 15.4 | 17.2 / 19.0 | 18.0 / 29.6 |
| picture_fill (ms, median / p95) | 54.0 / 57.7 | 57.3 / 61.1 | 49.2 / 52.7 | 53.5 / 62.9 |
| picture_sharpen (ms, median / p95) | 47.9 / 51.0 | 49.6 / 53.7 | 106.7 / 107.8 | 86.5 / 90.5 |
| clay_mesh (ms, median / p95) | 27.3 / 27.5 | 15.8 / 17.0 | 27.1 / 28.3 | 28.0 / 28.7 |
| clay_field (ms, median / p95) | 49.9 / 50.7 | 44.6 / 45.8 | 44.4 / 50.2 | 41.4 / 41.9 |
| Outputs equal to GCC's | — | yes, bit for bit | all but 1 value (PSNR 209.73 dB) | all but 1 value (PSNR 209.73 dB) |

FTLC's compile time was checked separately: with an empty cache, `--time` reports 177 ms of work (parse 35%,
optimise and generate code 45%), 0.19 s wall and 0.30 s CPU; with `-j 1` it takes 0.29 s and writes the same bytes.
Its cache folder stayed empty, so nothing was reused.

### Output differences

The harness writes every output buffer and `tools/native-bench/compare_outputs.py` compares them value by value.

- **Clang** matches GCC in every bit of every output on these synthetic inputs, but not on a real sculpture: see
  [why Clang's sculpture differs](#why-clangs-sculpture-differs).
- **FTLC** matches GCC in every bit except one value of 1,048,576 in edge sharpening, 3×10⁻⁸ apart (one unit in the last
  place, PSNR 209.73 dB). Its `expf` gave the same bits as glibc's for every float in [−60, 0], and it did not reorder a
  float reduction it vectorised, so its arithmetic follows the source closely.
- **GCC and Clang with `-march=haswell`** fuse multiply-adds and change results slightly everywhere (clay mesh points by
  up to 0.06, PSNR 72 dB). That is why no build here enables wider targets.
- While building these checks, a harness bug was found and fixed: the first version passed three floats a dot to
  `ashen_picture_fill`, which reads four, so it read past the buffer and gave different results under each compiler's
  allocator. Only the corrected harness was used for the numbers above.

## On GitHub's runners

The `Native compilers` workflow ran the same benchmark (3 clean builds, 5 runs of each workload, inputs at half size)
on GitHub's runners, run 52095867637 at commit `6673662`. Tables copied from the job logs:
[x86-64 Linux](results/ci-ubuntu-24.04.md), [arm64 Linux](results/ci-ubuntu-24.04-arm.md).

| Workload (ms, median) | x86-64 GCC | x86-64 Clang | x86-64 FTLC | arm64 GCC | arm64 Clang | arm64 FTLC (experimental) |
| --- | --- | --- | --- | --- | --- | --- |
| Clean build, harness (s) | 5.494 | 4.876 | 0.131 | 6.717 | 5.743 | 0.088 |
| cloth | 44.5 | 43.7 | 83.9 | 41.7 | 43.5 | 70.4 |
| bend | 9.1 | 10.4 | 12.3 | 5.4 | 6.6 | 8.9 |
| picture_fill | 32.1 | 34.1 | 34.1 | 23.0 | 22.9 | 25.8 |
| picture_sharpen | 37.6 | 35.5 | 52.5 | 24.1 | 26.6 | 30.1 |
| clay_mesh | 23.0 | 18.0 | 26.3 | 12.6 | 14.0 | 17.7 |
| clay_field | 17.7 | 16.8 | 19.1 | 14.2 | 13.3 | 14.8 |

On the AMD EPYC x86-64 runner and on arm64, FTLC's code is slower than GCC's in every workload. On arm64 the three
compilers' outputs all differ from one another (GCC fuses multiply-adds there by default; cloth differs most, PSNR
about 45 dB), so the bit-for-bit test runs on x86-64 only.

On macOS 15 (Apple silicon, 3 CPUs; run 52098089697, [table](results/ci-macos-15.md)) FTLC's experimental binary built
the harness in 0.141 s against Apple Clang 17's 7.361 s, and again ran slower in every workload: cloth 85.3 ms against
64.2 ms, bending 13.6 against 7.0, picture fill 52.4 against 48.3, sharpening 42.4 against 23.7, clay meshing 29.2
against 22.1, clay field 26.8 against 19.9. On macOS too it writes no shared library or dylib, and the Mac engine's
Metal glue is Objective-C++, which FTLC does not read.

## End to end

`.venv-linux/bin/python -I -B tools/native-bench/bench_end_to_end.py`: the library rebuilt through `./run.sh` with
`ASHEN_CXX` unset (GCC) and `ASHEN_CXX=clang`; 5 measured runs of each case after one warm-up, each in its own process;
one extra run per case with every native call timed. "Nothing kept" points `TMPDIR` at an empty folder each run, so
every sculpted part is meshed again.

| Case | Build | Wall s (median / p95 / CV) | CPU s | CPU use | Peak RAM MiB | Native C++ s (share) | Repeats exactly | Same as default |
|---|---|---|---|---|---|---|---|---|
| sculpt_man | default | 42.33 / 43.58 / 0.017 | 98.39 | 2.33 | 2490 | 0.62 (1%) | yes | reference |
| sculpt_man | clang | 41.49 / 42.86 / 0.021 | 97.52 | 2.34 | 2457 | 0.65 (1%) | yes | pixel-identical |
| cloth_banner | default | 6.67 / 6.98 / 0.026 | 14.78 | 2.22 | 571 | 1.61 (25%) | yes | reference |
| cloth_banner | clang | 6.68 / 6.69 / 0.018 | 14.76 | 2.23 | 571 | 1.68 (26%) | yes | pixel-identical |
| control_halo | default | 9.77 / 9.91 / 0.008 | 30.52 | 3.14 | 653 | 0.00 (0%) | yes | reference |
| control_halo | clang | 9.83 / 9.97 / 0.016 | 30.65 | 3.12 | 659 | 0.00 (0%) | yes | pixel-identical |

| Case | Build | Wall s (median / p95 / CV) | CPU s | CPU use | Peak RAM MiB | Native C++ s (share) | Repeats exactly | Same as default |
|---|---|---|---|---|---|---|---|---|
| sculpt_man_cold | default | 140.09 / 142.95 / 0.011 | 347.29 | 2.48 | 3853 | 51.48 (37%) | yes | reference |
| sculpt_man_cold | clang | 143.85 / 149.22 / 0.041 | 359.95 | 2.48 | 3945 | 49.42 (36%) | yes | SSIM 0.964863, PSNR 30.835 dB |

Native calls in the timed extra runs (seconds):

| Call | GCC, nothing kept | Clang, nothing kept | GCC, cloth shot | Clang, cloth shot |
| --- | --- | --- | --- | --- |
| `ashen_clay` (meshing, 9 calls) | 27.73 | 25.43 | | |
| `ashen_clay_field` (1,988 calls) | 18.37 | 18.38 | | |
| `ashen_clay_wear` (2 calls) | 5.15 | 5.37 | | |
| `ashen_bend` (9 calls) | 0.17 | 0.17 | | |
| `ashen_cloth` (421 calls) | | | 1.61 | 1.68 |
| All native | 51.48 of 138.77 s | 49.42 of 138.76 s | 1.61 of 6.60 s | 1.68 of 6.74 s |

Clang's meshing is 8% faster on the real sculpture, far less than the 42% of the synthetic one, and the whole sculpt
is no faster: the medians differ by 2.7% in GCC's favour with Clang's spread (CV 0.041) covering it.

### Why Clang's sculpture differs

The cloth and control renders are pixel-identical between the builds and repeat exactly. The sculpture made from
nothing with Clang does not match GCC's: 12.3% of the sheet's pixels differ, 1.0% by more than 16 levels, all along
edges and outlines, from sub-pixel shifts of the surface ([difference ×4](renders/sculpt_man_cold-difference-x4.png)).
SSIM is 0.9649 and PSNR 30.8 dB, below the 0.999 and 50 dB targets, though side by side the two sheets look the same.

[`tools/native-bench/twin_check.py`](../../tools/native-bench/twin_check.py) ran the sculpt on the GCC library with a
second build answering every native call alongside, compared value by value
([results/twin-check.json](results/twin-check.json)):

- A second GCC build agrees on every value of every call (the check itself is sound).
- Clang `-O3` gives different distances in 1,782 of 1,988 `ashen_clay_field` calls (1.47 million of 11.8 million values,
  at most 1.2×10⁻⁴ apart). Meshing then places vertices differently in all 9 parts and two parts get a few vertices more
  or fewer (1,462,089 against 1,462,083 points in one). `ashen_clay_wear` and `ashen_bend` agree exactly.
- Over the first three distance calls, Clang at `-O0` agrees with GCC, and Clang at `-O1`, `-O2` and `-O3` does not,
  with or without vectorising, builtins, inlining or multiply-add contraction. `-ffp-model=strict` makes Clang `-O3`
  agree with GCC exactly. GCC itself gives the same values at `-O0` and `-O3`.

So Clang's default floating-point model lets its optimiser change results on the sculpting code's real inputs, which
the harness's simpler strokes did not reach. GCC's default does not. This is one more reason GCC stays the default; a
Clang build that must match would need `-ffp-model=strict`, which was not timed.

Every render repeated exactly, run to run, within each build. The reference renders are in [renders/](renders/):
`*-default.png` from GCC, `*-clang.png` from Clang.

## Scenes covered

| Asked for | Covered by | Native code used? |
| --- | --- | --- |
| Simple 3D animation, multiple animated objects, cinematic camera | `halo` preview (33 objects, moving camera) and six other built-in previews | No |
| Complex multipart sculpture, high-polygon geometry | `agent sculpt … --start man` (clay meshing of every part, skinning) | Yes: `ashen_clay*`, `ashen_bend` |
| Particle effects, cloth | `examples/standard.py` banner (421 cloth steps) | Yes: `ashen_cloth` |
| Lighting and shadows, transparency and reflections | `halo`, `glass` previews | No |
| Text and typography | not run per compiler: letters are shaped by HarfBuzz and meshed in Python | No |
| 1080p and 4K, 30 and 60 fps | not run per compiler: frame size and rate change GPU and encoder work only | No |

## Profiling, for reference

Under `cProfile`, the first ever sculpt of `man` on this machine took 149.7 s, of which 52.3 s was native C++
(`ashen_clay` 27.4 s, `ashen_clay_field` 19.0 s, `ashen_clay_wear` 5.6 s, `ashen_bend` 0.2 s); the profiler slows the
Python parts, so the share is overstated, which is why the end-to-end table uses runs without it. The built-in previews
spent 36–88% of their time in OpenGL driver calls, mainly `VertexArray.render` and `Context.copy_framebuffer`.
