# Linux visual regression

Two snapshots of Ashen Studio's OpenGL renderer drew the same 86 frames from the same eight example files. The baseline is `112474f` from the fork's main branch. The second set uses the cinematic Linux renderer at `965619e`. Both captures precede the Studio Figures sync at `9a4c20b`, which changes shared character geometry. For an exact repeat use the original two commits and the current benchmark scripts. No reference frames from a Mac or Windows machine were available in this comparison.

**The timing differences cannot establish a speedup.** Early baseline captures shared the machine with other jobs, and CPU clock rates sometimes dropped below 500 MHz. The second run used one CPU core and deliberate GPU cooldowns after several shaders had already run. These differences matter especially for Halo and Glass.

## What changed on screen

- **Halo and Glass.** Halo's center sphere is darker, with a tighter white highlight and distinct blue and amber reflections. The bottle cap in Glass shows a clearer metallic gradient. At four subframes both scenes show more grain along reflected edges on the floor. This is visible in the lossless frames and persists in the movies.
- **Focus and cuts.** Reverse holds the figure and cup in the outgoing view and cuts to the hand at 1.2 seconds. Daybreak moves from the ring to the clouds at 0.5 seconds. The adjacent frames show separate views without a visible blend. The fine wire stays visible and the faint points of light soften in the decoded Daybreak frame.
- **Mechanical and character shots.** Escapement's gears have brighter rims and stronger shadows on the face. The measured variation in flat areas increased slightly. The walking silhouette and water reflections in Crossing remain distinct. Afterglow's skin, eyes and background lights changed very little at this resolution.
- **Studytomy.** At 4 seconds the glowing orange sphere became dark with a small, bright center. The book and orbiting objects still read clearly at 22 seconds. Reflections on the sculpture and the skyline behind it are much brighter at 43 seconds, and that skyline remains prominent behind the mark at 49 seconds. Review these changes before using the new lighting on an existing production.

The pooled temporal error fell in flat areas and on edges, with individual exceptions. The fraction of clipped pixels rose slightly. H.264 preserved the major lighting changes but increased repeated pixel values on the Daybreak wall in both builds. These measurements cover High with screen-space GI. They do not establish Cinema, Master or CUDA image quality.

## Hardware and capture settings

- Ubuntu 26.10, Linux 7.3.0-15-generic, Intel Core i5-1135G7, NVIDIA GeForce MX330 (2 GiB), NVIDIA 580.196.07, headless EGL, OpenGL 4.1.
- Python 3.14.11, ModernGL 5.13.0, glcontext 3.1.0, NumPy 2.5.4, Pillow 13.0.0, SciPy 1.18.1, imageio-ffmpeg 0.6.0, FFmpeg 7.0.2.
- High preset, screen-space GI, four GI samples, one sample per pixel per subframe, 1,024-pixel shadow cascades, 180° shutter at 24 fps, four subframes. Reverse uses a 6 mm aperture and Escapement uses 4 mm, both with eight subframes. Native internal and output resolution is 640 × 360. No resizing is applied to measured images.
- The harness draws via Studio's preview path to obtain matched RGB8 images from both builds. PNGs preserve those pixels losslessly. Each build's encoder receives its own original frames at a common target of 2,345,890 bit/s for H.264 High, BT.709, 4:2:0. The clips are silent and run for 86/24 seconds. These tests cover preview quantization and SDR distribution. The [high-precision export tests](professional-export.md) cover RGB16 and floating-point inputs separately.

## Run totals

| Measure | Before | After |
| --- | ---: | ---: |
| Median seconds per frame | 1.589 | 0.258 |
| Total draw time, s | 325.8 | 45.3 |
| Peak RSS, MiB | 656.4 | 676.0 |
| Peak sampled VRAM, MiB | 278.0 | 278.0 |
| Total PNG bytes | 20,116,070 | 20,397,096 |
| H.264 bytes | 1,265,888 | 1,256,323 |
| H.264 encode from PNG, s | 3.53 | 3.89 |
| Decoded H.264 PSNR, dB | 36.27 | 36.51 |
| Decoded H.264 SSIM | 0.9880 | 0.9874 |
| Clipped PNG pixels, % | 0.002 | 0.003 |
| PNG temporal error, flat | 0.432 | 0.398 |
| PNG temporal error, edge | 4.524 | 4.270 |
| Decoded temporal error, flat | 0.521 | 0.508 |
| Decoded temporal error, edge | 4.565 | 4.410 |
| Daybreak PNG plateau, % | 29.65 | 29.30 |
| Daybreak H.264 plateau, % | 60.93 | 59.44 |

## Matched intervals

The arrows run from baseline to cinematic. Each interval shows the center time in seconds. The lossless scores compare the two center PNGs. The video scores compare each decoded interval with its own PNGs.

| Scene | Time | Frames | Median s/frame | RSS MiB | VRAM MiB | Video PSNR dB | Video SSIM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Halo | 1.5 | 12 | 1.44 → 0.26 | 361 → 327 | 162 → 162 | 29.93 → 30.18 | 0.9843 → 0.9805 |
| Glass | 0.8 | 12 | 1.18 → 0.18 | 322 → 290 | 184 → 184 | 45.17 → 45.10 | 0.9924 → 0.9920 |
| Reverse | 1.2 | 12 | 9.98 → 1.53 | 627 → 540 | 221 → 221 | 43.80 → 43.92 | 0.9919 → 0.9920 |
| Daybreak | 0.5 | 24 | 0.45 → 0.18 | 384 → 338 | 157 → 157 | 41.30 → 41.40 | 0.9920 → 0.9920 |
| Escapement | 1.5 | 6 | 1.56 → 0.35 | 342 → 379 | 143 → 187 | 36.01 → 36.38 | 0.9895 → 0.9895 |
| Crossing | 1.5 | 4 | 13.87 → 2.00 | 656 → 676 | 278 → 278 | 39.45 → 39.43 | 0.9906 → 0.9904 |
| Afterglow | 1.5 | 4 | 6.59 → 0.69 | 450 → 461 | 172 → 172 | 40.85 → 40.81 | 0.9725 → 0.9722 |
| Studytomy Particles | 4 | 3 | 1.78 → 0.19 | 318 → 303 | 141 → 137 | 34.37 → 35.60 | 0.9765 → 0.9756 |
| Studytomy Book | 22 | 3 | 2.06 → 0.39 | 357 → 294 | 154 → 154 | 34.43 → 35.33 | 0.9784 → 0.9781 |
| Studytomy Brain | 43 | 3 | 2.42 → 0.47 | 337 → 322 | 164 → 164 | 38.55 → 37.10 | 0.9806 → 0.9811 |
| Studytomy Brand | 49 | 3 | 2.35 → 0.40 | 323 → 348 | 164 → 181 | 37.11 → 36.78 | 0.9797 → 0.9797 |

| Scene | PNG PSNR dB | PNG SSIM | Flat error | Edge error | Clipped pixels % |
| --- | ---: | ---: | ---: | ---: | ---: |
| Halo | 20.31 | 0.8925 | 0.394 → 0.374 | 5.506 → 5.231 | 0.000 → 0.006 |
| Glass | 32.00 | 0.9829 | 0.299 → 0.198 | 0.630 → 0.416 | 0.000 → 0.000 |
| Reverse | 44.84 | 0.9977 | 0.264 → 0.194 | 13.977 → 13.840 | 0.000 → 0.000 |
| Daybreak | 47.92 | 0.9986 | 0.401 → 0.393 | 5.080 → 4.942 | 0.000 → 0.000 |
| Escapement | 28.34 | 0.9560 | 0.780 → 0.835 | 11.244 → 11.080 | 0.000 → 0.000 |
| Crossing | 31.39 | 0.9825 | 0.216 → 0.215 | 9.639 → 9.594 | 0.012 → 0.016 |
| Afterglow | 49.85 | 0.9997 | 1.392 → 1.392 | 5.011 → 5.012 | 0.000 → 0.000 |
| Studytomy Particles | 28.97 | 0.9829 | 1.003 → 0.981 | 44.240 → 40.484 | 0.030 → 0.024 |
| Studytomy Book | 28.49 | 0.9651 | 0.946 → 0.945 | 5.265 → 5.212 | 0.014 → 0.018 |
| Studytomy Brain | 20.30 | 0.8776 | 0.872 → 0.872 | 0.998 → 0.990 | 0.005 → 0.007 |
| Studytomy Brand | 20.45 | 0.9283 | 0.908 → 0.911 | 3.313 → 3.344 | 0.000 → 0.007 |

## Halo sample convergence

For the 1.5 s center frame, each build also rendered its own 32-subframe High reference with the same scene, camera, shutter and resolution. The comparisons below measure the difference between four and 32 subframes within each build. The 32-subframe render can still contain noise.

| Build | PSNR dB | SSIM |
| --- | ---: | ---: |
| Before | 32.07 | 0.9848 |
| After | 30.87 | 0.9732 |

The new four-subframe render was farther from its own reference. In shots with bright reflections like Halo, check additional subframes before settling on a delivery setting.

## Studytomy colors

These samples use 9 × 9 patches inside the mark at 49 seconds. Coordinates are measured from the upper-left pixel at (0, 0). The table gives mean RGB values and mean absolute per-channel error in 8-bit levels. Bright reflections elsewhere in the shot can change independently.

| Color | Center | Before RGB | After RGB | Error |
| --- | --- | --- | --- | ---: |
| Red | (270, 82) | 107.68, 32.90, 40.15 | 110.10, 35.51, 42.40 | 2.654 |
| Orange | (327, 91) | 167.09, 72.85, 27.83 | 166.58, 72.60, 27.67 | 0.362 |
| Navy | (322, 125) | 4.14, 36.75, 59.37 | 3.44, 36.35, 59.25 | 0.407 |

## Reading the numbers

Time is the median wall time per frame from pose evaluation through GPU readback, including the first draw and excluding startup and PNG writing. Each shot runs in its own process. Memory uses the process high-water RSS and the largest per-process GPU graphics allocation observed by NVML at roughly 20 ms intervals. Shorter spikes can escape sampling. A host restart interrupted the baseline, so the final nine Studytomy frames were drawn later from the same unmodified baseline in a detached worktree. The timing excludes cooldowns between frames.

Comparisons between builds use the center frame of each interval, including the incoming shot at each cut. The scores quantify change. Higher similarity to an older shader cannot establish physical accuracy. PSNR uses RGB mean squared error and a peak of 255. SSIM uses BT.709 luma weights, an 11 × 11 Gaussian window, σ = 1.5, constants 0.01 and 0.03, and excludes the five-pixel border. Video scores are measured by decoding every frame in presentation order with FFmpeg, converting limited-range BT.709 back to full-range RGB and comparing with its own source PNG. The video PSNR uses pooled RGB error and SSIM averages frame scores.

For temporal error, split at each camera cut. For each remaining triple of frames, measure the mean absolute deviation from the average of the preceding and following luma values. Use a common mask for both builds and their decoded frames. A pixel qualifies only when the blurred preceding and following frames differ by less than two code levels there in both PNG sequences. Count flat areas where both luma gradients are below 3 separately from edges where both reach at least 10. The run totals weight each interval by its count of qualifying pixels. Changes in real motion, moving highlights and deliberate shader grain also affect this proxy. Each Studytomy interval contributes only one triple.

Clipping counts the percentage of pixels with at least one channel at 255. As a gradient banding proxy, count identical adjacent RGB values down the dark wall left of Daybreak's ring, columns 16–139 and rows 60–229 before the cut. Added grain can reduce plateaus without adding detail.

## Optional light filter

After the two runs, I checked the optional OpenGL filter on the same High center frames. With the filter disabled both images matched the earlier pixels exactly. Use `./run.sh agent preview glass --at 0.8 --size draft --quality high --fps 24 --denoise 1` and repeat with `--denoise 0`. For Halo, use 1.5 seconds. The default is zero.

In the floor region (zero-based columns 419–605 and rows 282–332), I averaged each pixel's three 8-bit channels, then measured the mean absolute difference from the average of its left and right neighbors, excluding the outer columns. With full filtering, this local horizontal contrast fell from 1.210 to 0.642 for Glass and 2.458 to 2.161 for Halo. Average brightness went from 129.02 to 129.10 and 73.23 to 73.86 respectively. This measure includes real detail as well as noise. The Glass floor looks smoother, but the filter also softens fine reflections in Halo. Review moving highlights before choosing a strength.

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

FFprobe verified all three movies as silent, limited-range BT.709 H.264 High in 4:2:0 at 24 fps, with every decoded frame timestamp within one microsecond of its frame index divided by 24. The two originals have 86 frames each at 640 × 360 for 3.583 seconds. The side-by-side movie has 350 frames at 1280 × 404 for 14.583 seconds including the holds and label strip.

To redraw one fixture only, pass `--shot halo` or another name from `tools/benchmark_linux.py`. To compare sampling convergence, repeat that draw with `--reference` in the build's `reference/` subdirectory before running the comparison. This draws its center frame with 32 subframes. On a laptop with NVIDIA tooling, add `--cool-at 80` to a capture command to pause between frames when the GPU reaches 80 °C.
