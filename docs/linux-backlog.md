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

## Rejected or out of reach here

| Candidate | Why |
| --- | --- |
| Figures textured from several photographs | Needs Apple's Vision for the figure masks and optical flow (`ashen_picture_notice`, `ashen_picture_moved`) and Metal texture projection. There is no portable replacement in the repository and none could be verified here. The Linux build now says it needs a Mac instead of failing with a message about places. |
| Halo grain at four subframes | Measured Halo in High at 1.5 s, 320 × 180, against a 96-subframe frame: RMS error 8.9, 6.7, 4.5 and 3.3 levels at 4, 8, 16 and 32 subframes, which is the expected fall with the square root of the samples. Lens, shutter and GI samples already use an interleaved gradient with an R2 sequence. Nothing pointed to a sampling defect. The older build in the benchmark was not compared here. |
| Quality and denoise defaults | On `df31054` the wavelet pass is built only when `denoise > 0`, and a preset leaves `aperture` as `None` so the scene opens its own lens. Both fine. |
| Additional hardware in `QUALITY.md` | Needs Metal and Windows machines, NVENC, an HDR display and AMD or Intel EGL. None was available. |

## Open leads

- **Film speed on a CPU.** A draft of the Lightkeeper keeper shot took 16 s a frame at 1280 × 720 with four subframes, while other work shared the CPU. A profile of one such frame put 45 of 47 s in drawing, flushed at the framebuffer copies. A 1280 × 720 4× MSAA copy alone takes 20 ms, so llvmpipe shading is the cost, not posing, flattening or the copies. The Mac's swept exposure, which poses only the two ends of a shutter, would not help this case.

