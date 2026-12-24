# Running Ashen on Linux

Linux renders headless through OpenGL and EGL. No display, desktop session or GPU is needed: on a server without a GPU, Mesa's llvmpipe rasteriser draws every frame on the CPU. A GPU with an EGL driver (NVIDIA, AMD or Intel) is used when present. The same `./run.sh` commands as on the Mac produce the same take folders: PNGs, an MP4, `settings.json` and `receipt.json`.

## Set up

You need x86_64 or aarch64 Linux with glibc 2.28 or newer, [uv](https://docs.astral.sh/uv/), internet access for the first launch and the Mesa EGL libraries:

```sh
sudo apt install libegl1 libgl1-mesa-dri          # Debian, Ubuntu
sudo dnf install mesa-libEGL mesa-dri-drivers      # Fedora
```

Then, from the repository root:

```sh
./run.sh setup
./run.sh photo
./run.sh full --fps 60
```

On Linux `./run.sh` hands over to [linux/run.sh](linux/run.sh). The launcher creates `.python/`, `.venv-linux/`, `.build/` and `takes/` locally. It installs CPython 3.14.11 and the hash-locked packages in [linux.lock](linux.lock): the versions pinned by the original Bridge kit (Pillow, NumPy, SciPy, ModernGL and glcontext) plus imageio-ffmpeg, which bundles the FFmpeg used for MP4 export. `./run.sh setup` and `./run.sh doctor` print the OpenGL device and render a small shadowed test scene. `./run.sh test` runs the Linux checks.

On aarch64 the launcher builds ModernGL and glcontext from their pinned source releases. Install a C/C++ toolchain and the OpenGL and X11 development headers first. On Debian or Ubuntu, run `sudo apt install build-essential libgl-dev libx11-dev`. The managed Python provides its own headers.

| Setting | Effect |
| --- | --- |
| `ASHEN_GL_BACKEND=x11` | Use the X display in `DISPLAY` instead of EGL |
| `ASHEN_EGL_DEVICE=1` | Pick another EGL device when a machine exposes several |
| `ASHEN_FFMPEG=/usr/bin/ffmpeg` | Use your own FFmpeg (it needs libx264) |

### NVIDIA GPUs on Google Colab and in containers

Colab and many GPU containers mount NVIDIA's EGL library without registering it with libglvnd, so EGL quietly falls back to llvmpipe on the CPU. `./run.sh doctor` and the Bridge launcher print a hint when they see an NVIDIA GPU next to a software rasteriser. Run `sudo linux/register-nvidia-egl.sh` once to write `/usr/share/glvnd/egl_vendor.d/10_nvidia.json`, then check `./run.sh doctor` names the GPU. Thanks to [halthinks/ashen-engineX](https://github.com/halthinks/ashen-engineX) for finding this.

## Bridge

Every Bridge mode from the [Mac guide](MAC.md#bridge) works: `photo`, `gate`, `crossing`, `full`, `full --fps 60`, `still` and `preview`, with `--edit Lower.json`, `--format mp4|webm|both|png`, `./run.sh compare OLD NEW` and `./run.sh encode takes/NAME`.

Linux runs the original Reach passes and GLSL shaders from `Ashen Bridge/` through the original Core renderer, unchanged, so a Linux take shows the original OpenGL look rather than the Mac's Metal re-implementation. [linux/bridge.py](linux/bridge.py) adds the Mac fork's 60 fps frame plan, the four scene settings, the release checks, the resource audit and the receipt. Full-size modes draw 1920 × 1080 with eight jittered passes per frame. The original release refuses software rasterisers because its takes were matched to one GPU. The Linux launcher allows llvmpipe and records it in the receipt (`software_rasteriser`). Pass `--require-gpu` to stop instead.

## Shots, agent scenes and Core

```sh
./run.sh shot examples/observatory.py board
./run.sh shot examples/observatory.py render --size 4k --fps 60
./run.sh agent preview start
./run.sh core render meridian --time 2.5 --output takes/meridian.png
./run.sh gallery scene "Take 2" --film
```

Python shots, the data-only agent and MCP server, Core scenes, `./run.sh script` and the gallery behave as described in [STUDIO.md](STUDIO.md) and [AGENTS.md](AGENTS.md). They render with [linux/core.glsl](linux/core.glsl), an OpenGL 4.1 port of the Mac's `Core.metal` with temporally stable stars and clouds, emission, tags, reflections, screen-space glass refraction, brushed metal, volumetric smoke, up to 16 capsule/point room lamps, area lights and shader hooks. The Meridian House regression test checks that the mean absolute difference from the original rc6 render stays below 0.5 on an 8-bit channel scale. Movies are exported via FFmpeg from 16-bit RGB streams as H.264 MP4 (High profile, CRF 15, BT.709, adaptive quantization, Lanczos chroma, B-frames, faststart), ProRes 422 HQ 10-bit MOV (`--codec prores`), or HDR10 HEVC Main 10 ST 2084 PQ BT.2020 MP4 (`--codec hdr`) when FFmpeg includes 10-bit `libx265`. A shot's `score(t)` is mixed in as AAC.

The launcher translates a subset of Metal in `COMMON`, `SKY`, `MOVE`, `MATERIAL`, `SURFACE` and `POST` hooks to GLSL. The translation handles the vector and matrix types, `constexpr`, `saturate`, `f` and `h` literal suffixes, scalar vector and array initialisers, `in.field` and `image.read`. It cannot translate everything Metal allows, such as comparisons between whole vectors. If a hook fails to compile, the error names the line. Add a `GLSL_COMMON`, `GLSL_SKY`, `GLSL_MOVE`, `GLSL_MATERIAL`, `GLSL_SURFACE` or `GLSL_POST` string to the shot with a GLSL version of that hook. Linux uses it and the Mac ignores it. In GLSL hooks write `vec3` and `fragIn.tag`, and read the frame with `imageRead(uvec2)`.

## Quality

Shots and agent scenes take `--quality standard`, `film`, `quick`, `high`, `cinema` or `master` (4K defaults to `film`).

| Quality | What it adds |
| --- | --- |
| `standard` | The plain raster pass (matches rc6 Meridian House) |
| `film` | 4 subframes for antialiasing and 180° shutter motion, bloom, local detail, smooth alpha-blended volumetric smoke, area/lamp lighting, brushed metal, living shaders, footprint-filtered stars/clouds/waves, triangular dither and exposure in linear light. |
| `quick` | Fast screen-space GI draft (2 rays) rendered at 50% per axis with GPU edge-adaptive Lanczos-2 spatial upscaling |
| `high` | Film plus 2-pass edge-stopping à-trous denoised screen-space ambient occlusion, contact shadows, reflections, two-interface dispersing glass refraction and 1-bounce GI (4 rays) |
| `cinema` | High with 8 subframes, 8 diffuse rays and 2-bounce GI relight |
| `master` | 16 subframes, 16 diffuse rays, 2-bounce GI relight and 10-bit HDR10 HEVC (or ProRes 422 HQ if FFmpeg lacks 10-bit `libx265`) |

```sh
./run.sh agent preview glass --quality cinema --size hd --at 1.0
./run.sh shot examples/observatory.py render --size full --quality cinema
./run.sh agent render daybreak --quality master --size full --fps 60
./run.sh agent preview person --quality film --aperture 40 --focus 3
```

`--subframes`, `--shutter`, `--aperture`, `--focus`, `--bloom`, `--detail` and `--exposure` work as on the Mac, including `scene.focus_m` focus pulls. `--lighting reflections` or `--lighting gi` with `--gi-samples N` choose the denoised screen-space passes directly. Screen-space passes use what is on screen with a 1024 × 512 equirectangular sky panorama fallback for reflections and refractions that miss the viewport. Rough surfaces read a blurred copy of the lit mip chain and pass through a 2-pass edge-stopping à-trous wavelet denoiser, keeping noise low and mirror reflections sharp. Static geometry, GPU VBOs/VAOs, shadow maps and sky panoramas are cached across subframes and static frames. Shot hooks keep working; `MATERIAL` supports `clear` and `unlit`, `SURFACE` supports `mark`, and a surface whose colour a `SURFACE` hook replaces preserves the hook's delta through the screen-space passes.

## Render times

Measured on 22 December 2026 in a 4-core x86_64 cloud VM without a GPU (Mesa 25.2.8 llvmpipe, 15 GB memory). A machine with a GPU is far faster.

| Render | Frames | Time |
| --- | ---: | ---: |
| `./run.sh core render meridian --width 1920 --height 1080` | 1 | 1.3 s |
| `./run.sh shot examples/observatory.py --size full --samples 4` | 1 | 2.8 s |
| `./run.sh shot examples/observatory.py render --size draft --fps 24` with score | 144 | 48.3 s |
| `./run.sh still` | 1 | 13.2 s (1.2 s drawing) |
| `./run.sh preview` | 48 | 57.2 s (41.1 s drawing) |
| `./run.sh photo` | 1 | 48.8 s (36.1 s drawing) |

Bridge setup (terrain, visibility and shadow maps) takes about 12 seconds per take. At the photo's 36 seconds per 1080p frame, `./run.sh full` would take about 2.4 hours and `./run.sh full --fps 60` about 4.8 hours on this VM. Peak memory for the photo was 1.3 GB.

## What differs from the Mac

- Bridge uses the original OpenGL renderer, not the Mac's Metal port, so lighting and effects follow the original rc6 release.
- Export uses FFmpeg (`libx264` CRF 15, `prores_ks` 422 HQ 10-bit, and `libx265` Main 10 HDR10 PQ when available) instead of VideoToolbox.
- `linux/run.sh` builds `.build/libashen_linux.so` from `mac/metal/Cloth.cpp`, `mac/metal/Clay.cpp` and `linux/native/bend.cpp` (requiring `g++` or `clang++`). This enables `studio.cloth` (including [Standard](examples/standard.py)), [bringing in pictures](PICTURES.md), [sculpting](SCULPTING.md) and multi-threaded skeletal bone deformation on Linux.
- Standard quality draws generated characters with plain matte materials. Film, high, cinema and master include full `living` shaders (skin/lips with pores and bump, refracted cornea/iris eyes, Marschner hair strands with camera-facing ribbon widening, and woven cloth).
- Glass uses two-interface screen-space refraction with subtle chromatic dispersion and TIR fallback in `high`/`cinema`/`master` rather than multi-bounce ray-traced caustics. Area lights and up to 16 capsule/point room lamps render analytically with soft PCF shadows. Smoke renders via a smooth alpha-blended pass with depth-fade so low subframe counts remain clean without stipple grain. Lens blur needs `--aperture` with film or higher quality.
- `--scale quality` (75%) and `--scale performance` (50%, used by `quick`) upscale on the GPU via an edge-adaptive Lanczos-2 filter with neighborhood anti-ringing clamping and mild contrast-adaptive sharpening.
- The MCP server identifies itself as `ashen-opengl`. Check device, sample counts, HDR support, scales and presets with `./run.sh agent capabilities`. Ray-traced hardware BVH lighting and Apple MetalFX remain macOS Metal only; `cinema`/`master` provide 2-bounce denoised screen-space GI and `quick` provides GPU spatial upscaling.
- Plan a movie without rendering frames with `./run.sh agent render start --size 4k --fps 60 --dry-run`.
- For Core scenes and shots on an NVIDIA CUDA worker there is also the separate Warp backend in [gpu/README.md](gpu/README.md). It does not render Bridge.
- Windows keeps the original guide in [WINDOWS.md](WINDOWS.md).
