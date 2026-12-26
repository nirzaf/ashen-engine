# Linux renderer backlog

What has been checked on the Linux OpenGL renderer, what changed and what is still open. Each entry says whether it was verified (with the command and the result) or is only a lead from reading the code. Takes, renders and logs stay local.

## Baseline

Measured on `df31054`, the merge of the upstream and fork main branches.

- Ubuntu 24.04 cloud VM, Intel Xeon at 2.10 GHz with 4 cores, 15 GiB, no GPU.
- Mesa 25.2.8 llvmpipe (LLVM 20.1.2, 256 bits), OpenGL 4.5 core, 4× MSAA.
- CPython 3.14.11 and the packages in `linux.lock`, g++ 13, FFmpeg 7.0.2 from imageio-ffmpeg.
- `./run.sh setup` passed its shadow check (1,416 changed pixels). `./run.sh test` ran 245 tests in 968 s, all passing.
- Every command of the Linux CI job passed. Wall times including start-up: Meridian 640 × 360 4.3 s, the twelve built-in previews 3.9 to 18.3 s, Halo at full size 15.9 s (Standard), 19.4 s (Film) and 14.1 s (High), Observatory 28.7 s, Astra 23.3 s, Meadow 51.3 s, the ProRes draft movie of `start` 67.5 s, Keyfall with impacts 23.1 s and the Bridge still 21.3 s.

No test failed before any change.

## Done

| Item | Status | Evidence |
| --- | --- | --- |
| Places from a picture | Fixed, pull request `linux/picture-places` | `./run.sh agent bring citadel` failed on `df31054` with "Pictures become places on a Mac" and now builds, sheets and renders. `linux/tests/test_places.py` has five tests that fail on `df31054` and pass with the change. Eleven unrelated previews at 480 × 270 matched byte for byte. |

## Rejected or out of reach here

| Candidate | Why |
| --- | --- |
| Figures textured from several photographs | Needs Apple's Vision for the figure masks and optical flow (`ashen_picture_notice`, `ashen_picture_moved`) and Metal texture projection. There is no portable replacement in the repository and none could be verified here. The Linux build now says it needs a Mac instead of failing with a message about places. |
| Additional hardware in `QUALITY.md` | Needs Metal and Windows machines, NVENC, an HDR display and AMD or Intel EGL. None was available. |

## Open leads

- **Unlit pictures lift dark tones.** A place, and any surface that keeps its picture's own light, is read from an sRGB texture and written out with a 2.2 power curve. Dark pixels come out about 7 of 255 levels lighter, for example 20 becomes 27, while mid-tones match. Measured on Linux only. The Metal source has the same two steps, so the Mac probably shows it too. Unverified there, and a fix would change shared output.
- **Halo grain at four subframes.** `docs/render-benchmarks.md` reports Halo farther from its 32-subframe reference than an older build. Not yet reproduced here.
- **Film subframes on a CPU.** A finished film draws 24 subframes a frame. Not yet profiled here.
- **Quality and denoise defaults.** An earlier merge attempt saw the wavelet denoise pass run with `denoise=0` at one size and a preset aperture override a scene's aperture. Not yet checked on `df31054`.
