# Linux renderer investigation

## Baseline on `f878f31`

Debian 13 ARM64 in OrbStack on an Apple M4 Pro, 12 logical CPUs. Headless EGL used llvmpipe (LLVM 19.1.7, 128 bits), OpenGL 4.5 core, Mesa 25.0.7-2+deb13u1. The launcher installed CPython 3.14.11 with [linux.lock](../linux.lock) and FFmpeg 7.0.2. The compiler was GCC 14.2.0.

I ran the [Linux CI commands](../.github/workflows/checks.yml) in the checkout and tested the extracted archive. Setup changed 1,416 shadow pixels. Both suites passed 246 of 247 tests. The same glTF mask test failed in both and in isolation. The packaged launcher's refusal to render Bridge without its assets was expected.

All twelve built-in previews, all quality checks, the three Python shots, the two movies and the Bridge still completed. Wall times include startup and shader compilation where needed. The full-size Halo previews at 0.8 s took 5.55 s in Standard, 6.58 s in Film and 4.91 s in High. Start ProRes took 24.94 s and Keyfall with impacts took 7.63 s. These measurements describe this machine only.

## glTF mask coverage · [PR #13](https://github.com/nirzaf/ashen-engine/pull/13)

On the same driver, a cutout panel at exactly the cutoff lost a diagonal of pixels. Slightly below the cutoff it left a line in an empty frame. Centroid interpolation on a partially covered triangle changed even a constant opacity. The shader now normalises the weights using alpha and its complement. The ray pass uses the same cutoff rule, honours the base map transform and sampler and keeps material and vertex opacity when the map is absent.

| Fixture | Original frame | Corrected frame | Pixels differing from the equivalent reference |
| --- | --- | --- | --- |
| 4× MSAA, opacity 0.5 at cutoff 0.5 | ![Diagonal gap](mask-msaa-before.png) | ![Continuous panel](mask-msaa-after.png) | 130 → 0 of 192 × 108 |
| Ray shadow, map alpha 102/255 at cutoff 0.4 | ![Speckled shadow](mask-shadow-before.png) | ![Solid shadow](mask-shadow-after.png) | 287 → 0 of 160 × 90 |
| GLB, horizontally flipped mask | ![Detached shadow](mask-transform-before.png) | ![Shadow against panel](mask-transform-after.png) | 12,296 → 0 of 320 × 180 |

The first two references are a binary half panel and an opaque panel. The third reverses the texture pixels instead of the coordinates. A GLB with opacity 0.25 and no base image went from 15,433 differing pixels to zero against an empty mask. The just-below case at 0.49999 went from 89 to zero. Each comparison uses its own build's reference. Normalising the coordinates also changed five edge pixels of the MSAA reference itself (mean absolute RGB change 0.00098 of 255).

The [import test](../linux/tests/test_models.py) and [ray tests](../linux/tests/test_linux.py) exercise these boundaries. The three timed 4× MSAA draws took 12.8, 13.7 and 14.5 ms before and 14.9, 13.6 and 13.6 ms after. The gain is correctness.

All 249 tests passed in the revised checkout. Meridian at 2.5 s measured 0.1300 of 255 against rc6 on both builds. The 22 CI previews and Python shots, Bridge still, 640 × 360 Meridian, Standard Start, Film Person, High and Cinema Halo and Master Glass were byte-identical across builds. Both movies had identical decoded video and Keyfall had identical decoded audio. Two [ARM64](https://github.com/nirzaf/ashen-engine/actions/runs/51874896262/job/160380445018) [jobs](https://github.com/nirzaf/ashen-engine/actions/runs/51883414015/job/160407882037) reached the 30-minute ceiling during movie checks. The ARM64 job now allows 40 minutes for the full workload.

## Other leads checked on main

| Lead | Status and evidence |
| --- | --- |
| Model import, sculpting and single-picture figures | Working here. Imported a red triangular OBJ, exported a GLB and brought it back. Inspected both four-view sheets, `agent sculpt traveler` and `agent bring fox`. The shipped README's blanket Mac requirement is stale. [PR #9](https://github.com/nirzaf/ashen-engine/pull/9) covers that text. |
| Whole pictures | Reproduced the Mac-only error with `agent bring citadel` and `agent bring examples/places/citadel/picture.png --kind place`. The native library lacks fill and sharpening. [PR #9](https://github.com/nirzaf/ashen-engine/pull/9) already covers this path. The picture-tone changes in [PR #12](https://github.com/nirzaf/ashen-engine/pull/12) were outside this comparison. |
| Solid text | Already implemented. Inspected `examples/solid-letters.json` in High and `examples/titles.py` at 4 s in Film, both 480 × 270. No change needed. |
| Multiple photographs | The flattening guard rejected a mesh marked as wearing projected photographs. Vision detection and optical flow (`ashen_picture_notice`, `ashen_picture_moved`) and Metal projection remain unavailable. No complete multi-view import verified. |
| Film and watch | `agent film lightkeeper --wait 15` failed on shot night with “Expected a positive integer frame rate”. [PR #10](https://github.com/nirzaf/ashen-engine/pull/10) covers the rate conversion. Both CI movies decoded fully and `agent watch` read 96 silent ProRes frames and 29 H.264 frames with AAC at 24 fps. |
| Spoken dialogue | The dialogue example with the example mix required a macOS voice even on a dry run. See [PR #11](https://github.com/nirzaf/ashen-engine/pull/11). |
| Halo grain | High at 1.5 s, 320 × 180, 24 fps. RGB RMS differences to 32 subframes were 10.72, 6.58 and 4.27 at 4, 8 and 16 subframes. Full denoising at four raised RMS to 10.91. No default change justified. |
| Film cost | Profiled one 24-subframe Film preview of Start at 320 × 180. Of 1.37 s profiled, GL draws accounted for 0.409 s and framebuffer copies 0.154 s. This single frame provides no evidence for a speed change. |
| Optics and hardware | Ray masks still lack distant mip selection. Nested glass, shader-displaced secondary geometry and fine emitters remain open. No matched Metal, Windows, physical GPU, NVENC or HDR display comparison. |

The linked picture, film and speech PRs are separate from this change. Their results are not counted as passes here.
