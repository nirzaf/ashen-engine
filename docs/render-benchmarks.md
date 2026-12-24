# Linux visual regression

Two snapshots of Ashen Studio's OpenGL renderer drew the same 86 frames from the same eight example files. The baseline is `112474f` from the fork's main branch. The second set uses the cinematic Linux branch. No reference frames from a Mac or Windows machine were available in this comparison.

## Hardware and capture settings

- Ubuntu 26.10, Linux 7.3.0-15-generic, Intel Core i5-1135G7, NVIDIA GeForce MX330 (2 GiB), NVIDIA 580.196.07, headless EGL, OpenGL 4.1.
- Python 3.14.11, ModernGL 5.13.0, glcontext 3.1.0, NumPy 2.5.4, Pillow 13.0.0, SciPy 1.18.1, imageio-ffmpeg 0.6.0, FFmpeg 7.0.2.
- High preset, screen-space GI, four GI samples, one sample per pixel per subframe, 1,024-pixel shadow cascades, 180° shutter at 24 fps, four subframes. Reverse uses a 6 mm aperture and Escapement uses 4 mm, both with eight subframes. Native internal and output resolution is 640 × 360. No resizing is applied to measured images.
- The harness draws via Studio's preview path to obtain matched RGB8 images from both builds. PNGs preserve those pixels losslessly. Each build's encoder receives its own original frames at a common target of 2,345,890 bit/s for H.264 High, BT.709, 4:2:0. The clips are silent and run for 86/24 seconds. These tests cover preview quantization and SDR distribution. The [high-precision export tests](professional-export.md) cover RGB16 and floating-point inputs separately.

## Reading the numbers

Time is the median wall time per frame from pose evaluation through GPU readback, including the first draw and excluding startup and PNG writing. Each shot runs in its own process. Memory uses the process high-water RSS and the largest per-process GPU graphics allocation observed by NVML at roughly 20 ms intervals. Shorter spikes can escape sampling. Other jobs shared this laptop and CPU clocks dropped below 500 MHz. A host restart interrupted the baseline, so the final nine Studytomy frames were drawn later from the same unmodified baseline in a detached worktree. GPU cooldowns take place between frames and do not count towards draw time. The results describe these runs and do not establish a speedup.

Comparisons between builds use the center frame of each interval, including the incoming shot at each cut. The scores quantify change. Higher similarity to an older shader cannot establish physical accuracy. PSNR uses RGB mean squared error and a peak of 255. SSIM uses BT.709 luma weights, an 11 × 11 Gaussian window, σ = 1.5, constants 0.01 and 0.03, and excludes the five-pixel border. Video scores are measured by decoding every frame in presentation order with FFmpeg, converting limited-range BT.709 back to full-range RGB and comparing with its own source PNG. The video PSNR uses pooled RGB error and SSIM averages frame scores.

For temporal error, split at each camera cut. For each remaining triple of frames, measure the mean absolute deviation from the average of the preceding and following luma values. Use a common mask for both builds and their decoded frames. A pixel qualifies only when its blurred neighbors differ by less than two code levels in both sets of PNGs. Count flat areas where both luma gradients are below 3 separately from edges where both reach at least 10. Changes in real motion, moving highlights and deliberate shader grain also affect this proxy. Each Studytomy interval contributes only one triple. Clipping counts the percentage of pixels with at least one channel at 255. As a gradient banding proxy, count identical adjacent RGB values down the dark wall left of Daybreak's ring, columns 16–139 and rows 60–229 before the cut. Added grain can reduce plateaus without adding detail.

## Reproduce

Review the Python examples and the two benchmark scripts before executing them. From the feature checkout, use a detached worktree at `112474f` for the baseline. Pass the paths of the current harness scripts when running the older engine. Set `OUT` to a fresh absolute directory and `BASE` to the absolute baseline checkout path. Run `./run.sh setup` in each tree first, or reuse an environment with the same lock file.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
ROOT=$PWD
OUT="$ROOT/takes/benchmark"
BASE=/path/to/baseline
(cd "$BASE" && ./run.sh script "$ROOT/tools/benchmark_linux.py" "$OUT/before")
./run.sh script tools/benchmark_linux.py "$OUT/after"
(cd "$BASE" && ./run.sh script "$ROOT/tools/benchmark_linux.py" "$OUT/before/reference" --shot halo --reference)
./run.sh script tools/benchmark_linux.py "$OUT/after/reference" --shot halo --reference
for build in before after; do
    ./run.sh script tools/benchmark_report.py board "$OUT/$build"
done
```

Review both `board.png` sheets. Then encode the two reels and create the comparison.

```sh
(cd "$BASE" && ./run.sh script "$ROOT/tools/benchmark_report.py" video "$OUT/before")
./run.sh script tools/benchmark_report.py video "$OUT/after"
./run.sh script tools/benchmark_report.py compare "$OUT"
```

Open `index.html` in the output directory to review the matched PNGs, labeled movie and decoded boards. The directory also contains two original preview movies, raw per-frame times, shader and source hashes, device data and `comparison.json`. Each annotated scene holds the matched center frame for an extra second so fine differences can be inspected. Use the two original preview movies for uninterrupted playback. Local renders stay in `takes/`.

To redraw one fixture only, pass `--shot halo` or another name from `tools/benchmark_linux.py`. To compare sampling convergence, repeat that draw with `--reference` in the build's `reference/` subdirectory before running the comparison. This draws its center frame with 32 subframes. On a laptop with NVIDIA tooling, add `--cool-at 80` to a capture command to pause between frames when the GPU reaches 80 °C.
