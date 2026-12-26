# Linux renderer backlog

What has been checked on the Linux OpenGL renderer, what changed and what is still open. Each entry says whether it was verified (with the command and the result) or is only a lead from reading the code. Takes, renders and logs stay local.

## Baseline

Measured on `df31054`, the merge of the upstream and fork main branches. Main has since moved to `f878f31`, which adds checkpoint checksums for resumed exports and changes no render.

- Ubuntu 24.04 cloud VM, Intel Xeon at 2.10 GHz with 4 cores, 15 GiB, no GPU.
- Mesa 25.2.8 llvmpipe (LLVM 20.1.2, 256 bits), OpenGL 4.5 core, 4× MSAA.
- CPython 3.14.11 and the packages in `linux.lock`, g++ 13, FFmpeg 7.0.2 from imageio-ffmpeg.
- `./run.sh setup` passed its shadow check (1,416 changed pixels). `./run.sh test` ran 245 tests in 968 s, all passing.
- Every command of the Linux CI job passed. Wall times including start-up: Meridian 640 × 360 4.3 s, the twelve built-in previews 3.9 to 18.3 s, Halo at full size 15.9 s (Standard), 19.4 s (Film) and 14.1 s (High), Observatory 28.7 s, Astra 23.3 s, Meadow 51.3 s, the ProRes draft movie of `start` 67.5 s, Keyfall with impacts 23.1 s and the Bridge still 21.3 s.

No test failed before any change.

## Done

| Item | Status | Evidence |
| --- | --- | --- |
| Places from a picture | Fixed, pull request 9 (`linux/picture-places`) | `./run.sh agent bring citadel` failed on `df31054` with "Pictures become places on a Mac" and now builds, sheets and renders. `linux/tests/test_places.py` has five tests that fail on `df31054` and pass with the change. Eleven unrelated previews at 480 × 270 matched byte for byte. |
| Films with `agent film` | Fixed, pull request 10 (`linux/film-frame-rate`), stacked on 9 | `./run.sh agent film lightkeeper` stopped on `f878f31` at its first shot with "Expected a positive integer frame rate". A film samples each shot at its rate over the shot's speed, a float such as 30.0, and the Linux preset check sent that float to the encoder's whole-number check. The film now draws. The first four of its 13 pieces decode with their full frame counts and show the lighthouse and the keeper. `test_film_shots_draw_at_any_speed` fails on `f878f31` for speeds 1, 0.5 and 0.7 and passes with the change. |
| Spoken dialogue | Added, pull request 11 (`linux/spoken-dialogue`), stacked on 10 | Dialogue needed the Mac's `say`, so the dialogue example and the foley request in AGENTS.md stopped on Linux with "Use macOS with an installed speech voice". `linux/lib/studio/dialogue.py` reads lines with eSpeak NG, an optional system program like FriBidi, and keeps the Mac's fitting, ducking and room code. Both requests now render. `linux/tests/test_dialogue.py` has four tests that fail on `f878f31` with espeak-ng installed and pass with the change. CI installs espeak-ng so they run there. |
| Shadows of pictures that keep their own light | Fixed, pull request `linux/picture-tones`, stacked on 11 | A place, and a figure from one picture, is read from an sRGB texture but the finish ends in a 2.2 power, so dark tones came out too light: 8 became 17 and 20 became 27. The shader now gives such a picture in the finish's terms before undoing the tone curve. On a test place with bands from 8 to 230, Standard now matches every band exactly and Film within 1 level below 200, against up to 9 levels before. The citadel seen from its camera went from 6.0 to 2.1 levels from its picture at 960 × 540 in Standard. Eleven unrelated previews matched byte for byte. The fox's darkest parts moved by up to 7 levels. The Metal shader has the same two steps and was not changed, since it could not be checked here. |
| glTF cutouts across MSAA, shadows and reflections | Fixed, pull request 13 (`linux/mask-coverage`) | On `f878f31` the glTF mask test failed: an opaque half-panel cracked along its diagonal under 4× MSAA, a panel just below the cutoff left a line, and traced shadows ignored the base-map transform and textureless masks. Pixels differing from each fixture's reference went from 130, 89, 287, 12,296 and 15,433 to zero. Unrelated previews, movies and the Bridge still were byte-identical. Measured on Debian 13 ARM64; details in the section below. |

## Rejected or out of reach here

| Candidate | Why |
| --- | --- |
| Figures textured from several photographs | Needs Apple's Vision for the figure masks and optical flow (`ashen_picture_notice`, `ashen_picture_moved`) and Metal texture projection. There is no portable replacement in the repository and none could be verified here. The Linux build now says it needs a Mac instead of failing with a message about places. |
| Halo grain at four subframes | Measured Halo in High at 1.5 s, 320 × 180, against a 96-subframe frame: RMS error 8.9, 6.7, 4.5 and 3.3 levels at 4, 8, 16 and 32 subframes, which is the expected fall with the square root of the samples. Lens, shutter and GI samples already use an interleaved gradient with an R2 sequence. Nothing pointed to a sampling defect. The older build in the benchmark was not compared here. |
| Quality and denoise defaults | On `df31054` the wavelet pass is built only when `denoise > 0`, and a preset leaves `aperture` as `None` so the scene opens its own lens. Both fine. |
| Additional hardware in `QUALITY.md` | Needs Metal and Windows machines, NVENC, an HDR display and AMD or Intel EGL. None was available. |

## Open leads

- **Film speed on a CPU.** A draft of the Lightkeeper keeper shot took 16 s a frame at 1280 × 720 with four subframes, while other work shared the CPU. A profile of one such frame put 45 of 47 s in drawing, flushed at the framebuffer copies. A 1280 × 720 4× MSAA copy alone takes 20 ms, so llvmpipe shading is the cost, not posing, flattening or the copies. The Mac's swept exposure, which poses only the two ends of a shutter, would not help this case.

## Investigation from pull request 13 (ARM64, on `f878f31`)

Written before pull requests 9 to 12 merged, so it calls them open. Kept as recorded.

### Baseline on `f878f31`

Debian 13 ARM64 in OrbStack on an Apple M4 Pro, 12 logical CPUs. Headless EGL used llvmpipe (LLVM 19.1.7, 128 bits), OpenGL 4.5 core, Mesa 25.0.7-2+deb13u1. The launcher installed CPython 3.14.11 with [linux.lock](../linux.lock) and FFmpeg 7.0.2. The compiler was GCC 14.2.0.

I ran the [Linux CI commands](../.github/workflows/checks.yml) in the checkout and tested the extracted archive. Setup changed 1,416 shadow pixels. Both suites passed 246 of 247 tests. The same glTF mask test failed in both and in isolation. The packaged launcher's refusal to render Bridge without its assets was expected.

All twelve built-in previews, all quality checks, the three Python shots, the two movies and the Bridge still completed. Wall times include startup and shader compilation where needed. The full-size Halo previews at 0.8 s took 5.55 s in Standard, 6.58 s in Film and 4.91 s in High. Start ProRes took 24.94 s and Keyfall with impacts took 7.63 s. These measurements describe this machine only.

### glTF mask coverage · [PR #13](https://github.com/nirzaf/ashen-engine/pull/13)

On the same driver, a cutout panel at exactly the cutoff lost a diagonal of pixels. Slightly below the cutoff it left a line in an empty frame. Centroid interpolation on a partially covered triangle changed even a constant opacity. The shader now normalises the weights using alpha and its complement. The ray pass uses the same cutoff rule, honours the base map transform and sampler and keeps material and vertex opacity when the map is absent.

| Fixture | Original frame | Corrected frame | Pixels differing from the equivalent reference |
| --- | --- | --- | --- |
| 4× MSAA, opacity 0.5 at cutoff 0.5 | ![Diagonal gap](mask-msaa-before.png) | ![Continuous panel](mask-msaa-after.png) | 130 → 0 of 192 × 108 |
| Ray shadow, map alpha 102/255 at cutoff 0.4 | ![Speckled shadow](mask-shadow-before.png) | ![Solid shadow](mask-shadow-after.png) | 287 → 0 of 160 × 90 |
| GLB, horizontally flipped mask | ![Detached shadow](mask-transform-before.png) | ![Shadow against panel](mask-transform-after.png) | 12,296 → 0 of 320 × 180 |

The first two references are a binary half panel and an opaque panel. The third reverses the texture pixels instead of the coordinates. A GLB with opacity 0.25 and no base image went from 15,433 differing pixels to zero against an empty mask. The just-below case at 0.49999 went from 89 to zero. Each comparison uses its own build's reference. Normalising the coordinates also changed five edge pixels of the MSAA reference itself (mean absolute RGB change 0.00098 of 255).

The [import test](../linux/tests/test_models.py) and [ray tests](../linux/tests/test_linux.py) exercise these boundaries. The three timed 4× MSAA draws took 12.8, 13.7 and 14.5 ms before and 14.9, 13.6 and 13.6 ms after. The gain is correctness.

All 249 tests passed in the revised checkout. Meridian at 2.5 s measured 0.1300 of 255 against rc6 on both builds. The 22 CI previews and Python shots, Bridge still, 640 × 360 Meridian, Standard Start, Film Person, High and Cinema Halo and Master Glass were byte-identical across builds. Both movies had identical decoded video and Keyfall had identical decoded audio. Two [ARM64](https://github.com/nirzaf/ashen-engine/actions/runs/51874896262/job/160380445018) [jobs](https://github.com/nirzaf/ashen-engine/actions/runs/51883414015/job/160407882037) reached the 30-minute ceiling during movie checks. The ARM64 job now allows 40 minutes for the full workload.

### Other leads checked on main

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
