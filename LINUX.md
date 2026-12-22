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

On aarch64, ModernGL and glcontext publish no wheels, so the launcher builds those two from their pinned source releases. That needs a C compiler and the Python headers that uv provides. The aarch64 path has not been tested on hardware yet.

| Setting | Effect |
| --- | --- |
| `ASHEN_GL_BACKEND=x11` | Use the X display in `DISPLAY` instead of EGL |
| `ASHEN_EGL_DEVICE=1` | Pick another EGL device when a machine exposes several |
| `ASHEN_FFMPEG=/usr/bin/ffmpeg` | Use your own FFmpeg (it needs libx264) |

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

Python shots, the data-only agent and MCP server, Core scenes, `./run.sh script` and the gallery behave as described in [STUDIO.md](STUDIO.md) and [AGENTS.md](AGENTS.md). They render with [linux/core.glsl](linux/core.glsl), an OpenGL port of the Mac's `Core.metal` with the same clouds, stars, emission, tags, reflections and shader hooks. On Meridian House it matches the original rc6 Core renderer to within one pixel. Movies are H.264 MP4 (High profile, BT.709, the Mac bit rates) or ProRes 422 with `--codec prores`, written by FFmpeg. A shot's `score(t)` is mixed in as AAC.

Quality plans follow the Mac where OpenGL can: `standard` and `film` work, including subframes, shutter motion, lens blur (`aperture`, `focus`), `bloom`, `detail` and `exposure`, all combined in linear light by the same film finishing as `Core.metal`. Ray-traced reflections and GI (`lighting`, `quick`, `cinema`, `master`), MetalFX scaling (`scale`) and HDR export (`codec=hdr`) need Metal, so `./run.sh agent capabilities` reports them as unavailable and the agent explains which option to drop. Generated characters (`s.person`, `agent board person`) render with the Mac's skin, hair and eye shading.

Shots written for the Mac keep working: their Metal `COMMON`, `SKY`, `SURFACE` and `POST` strings are translated to GLSL. The translation handles the vector and matrix types, `saturate`, `f` and `h` literal suffixes, scalar vector initialisers, `in.field` and `image.read`. Brace-initialised `constexpr` arrays become GLSL array constructors. It cannot translate everything Metal allows, such as comparisons between whole vectors. If a hook fails to compile, the error names the line. Add a `GLSL_SKY`, `GLSL_SURFACE`, `GLSL_POST` or `GLSL_COMMON` string to the shot with a GLSL version of that hook. Linux uses it and the Mac ignores it. In GLSL hooks write `vec3` and `fragIn.tag`, and read the frame with `imageRead(uvec2)`.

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
- Export uses FFmpeg and libx264 instead of VideoToolbox. Files carry the same codec, profile, colour tags and keyframe interval.
- The MCP server still reports its name as `ashen-metal`, and some agent help text mentions Metal, because those modules are shared with the Mac unchanged.
- Windows keeps the original guide in [WINDOWS.md](WINDOWS.md).
