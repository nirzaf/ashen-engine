# Running Ashen on Linux

Linux renders headless through OpenGL and EGL. No display, desktop session or GPU is needed: on a server without a GPU, Mesa's llvmpipe rasteriser draws every frame on the CPU. A GPU with an EGL driver (NVIDIA, AMD or Intel) is used when present. The same `./run.sh` commands as on the Mac produce the same take folders: PNGs, an MP4, `settings.json` and `receipt.json`.

[Cinematic rendering](docs/cinematic-rendering-guide.md) · [Release notes](docs/release-notes.md) · [Compatibility](docs/rendering-parity.md)

## Set up

You need x86_64 or aarch64 Linux with glibc 2.28 or newer, [uv](https://docs.astral.sh/uv/), a C++17 compiler, internet access for the first launch and the Mesa EGL libraries.

```sh
sudo apt install libegl1 libgl1-mesa-dri g++          # Debian, Ubuntu
sudo dnf install mesa-libEGL mesa-dri-drivers gcc-c++      # Fedora
```

The cinematic presets and precision controls below require this checkout. The upstream [Studio Figures Linux archive](https://github.com/embwl0x/ashen-engine/releases/download/studio-figures/Ashen-Linux-Engine.tar.gz) predates these features. From the repository root, run

```sh
./run.sh setup
./run.sh agent preview start --quality film
```

On Linux `./run.sh` hands over to [linux/run.sh](linux/run.sh). The launcher creates `.python/`, `.venv-linux/`, `.build/` and `takes/` locally. It installs CPython 3.14.11 and the hash-locked packages in [linux.lock](linux.lock): the versions pinned by the original Bridge kit (Pillow, NumPy, SciPy, ModernGL and glcontext) plus imageio-ffmpeg, which bundles the FFmpeg used for MP4 export. `./run.sh setup` and `./run.sh doctor` print the OpenGL device and render a small shadowed test scene. `./run.sh test` runs the Linux checks.

On aarch64 the launcher builds ModernGL and glcontext from their pinned source releases. Install a C/C++ toolchain and the OpenGL and X11 development headers first. On Debian or Ubuntu, run `sudo apt install build-essential libgl-dev libx11-dev`. The managed Python provides its own headers.

| Setting | Effect |
| --- | --- |
| `ASHEN_GL_BACKEND=x11` | Use the X display in `DISPLAY` instead of EGL |
| `ASHEN_EGL_DEVICE=1` | Pick another EGL device when a machine exposes several |
| `ASHEN_FFMPEG=/usr/bin/ffmpeg` | Use your own FFmpeg (it needs libx264, and libx265 for HEVC and small copies) |

### NVIDIA GPUs on Google Colab and in containers

Colab and many GPU containers mount NVIDIA's EGL library without registering it with libglvnd, so EGL quietly falls back to llvmpipe on the CPU. `./run.sh doctor` and the Bridge launcher print a hint when they see an NVIDIA GPU next to a software rasteriser. Run `sudo linux/register-nvidia-egl.sh` once to write `/usr/share/glvnd/egl_vendor.d/10_nvidia.json`, then check `./run.sh doctor` names the GPU. Thanks to [halthinks/ashen-engineX](https://github.com/halthinks/ashen-engineX) for finding this.

## Bridge

Bridge needs the full repository. Every mode from the [Mac guide](MAC.md#bridge) works: `photo`, `gate`, `crossing`, `full`, `full --fps 60`, `still` and `preview`, with `--edit Lower.json`, `--format mp4|webm|both|png`, `./run.sh compare OLD NEW` and `./run.sh encode takes/NAME`.

Linux runs the original Reach passes and GLSL shaders from `Ashen Bridge/` through the original Core renderer, unchanged, so a Linux take shows the original OpenGL look rather than the Mac's Metal re-implementation. [linux/bridge.py](linux/bridge.py) adds the Mac fork's 60 fps frame plan, the four scene settings, the release checks, the resource audit and the receipt. Full-size modes draw 1920 × 1080 with eight jittered passes per frame. The original release refuses software rasterisers because its takes were matched to one GPU. The Linux launcher allows llvmpipe and records it in the receipt (`software_rasteriser`). Pass `--require-gpu` to stop instead.

## Shots, agent scenes and Core

```sh
./run.sh shot examples/observatory.py board
./run.sh shot examples/observatory.py render --size 4k --fps 60
./run.sh agent preview start
./run.sh core render meridian --time 2.5 --output takes/meridian.png
./run.sh gallery scene "Take 2" --film
```

Python shots, data-only agent scenes and MCP use the shared Studio timeline. The [OpenGL host](linux/lib/ashen_core/renderer.py) supplies the Linux [GLSL shaders](linux/core.glsl). Plain Core scenes keep the rc6 shading and shadow response. The Meridian regression compares two real renders against a limit of 0.5 mean absolute channel levels out of 255. Studio adds lamps, beams in dusty air, glass, brushing, character surfaces, pictures, smoke and custom hooks. See [render evidence](QUALITY.md) and the [platform comparison](docs/rendering-parity.md).

Movie export accepts H.264 High, HEVC Main 10 SDR or PQ, ProRes 422 and ProRes 422 HQ. Use `--codec png16` for a silent RGB16 image sequence. A supported FFmpeg build is required. Check `./run.sh agent capabilities` for separate software and NVENC probes. The [delivery guide](docs/professional-export.md) covers quality, bitrate, HDR, gradients and restarting an interrupted export.

The launcher translates a subset of Metal in `COMMON`, `SKY`, `MOVE`, `MATERIAL`, `SURFACE` and `POST` hooks to GLSL. The translation handles the vector and matrix types, `constexpr`, `saturate`, `f` and `h` literal suffixes, scalar vector and array initialisers, `in.field` and `image.read`. It cannot translate everything Metal allows, such as comparisons between whole vectors. If a hook fails to compile, the error names the line. Add a `GLSL_SKY`, `GLSL_MOVE`, `GLSL_MATERIAL`, `GLSL_SURFACE`, `GLSL_POST` or `GLSL_COMMON` string to the shot with a GLSL version of that hook. Linux uses it and the Mac ignores it. In GLSL hooks write `vec3` and `fragIn.tag`, and read the frame with `imageRead(uvec2)`.

## Films and titles

```sh
./run.sh agent film lightkeeper
./run.sh agent watch movie.mp4
```

[Films](FILMS.md) are made as on the Mac: the same list of shots, answers, sheet and `--stop`. A finished film draws 24 subframes a frame, which takes long without a GPU. Put `"look": {"subframes": 8}` in `film.json` for about a third of the time.

Titles use the fonts in `/usr/share/fonts`, `/usr/local/share/fonts`, `~/.local/share/fonts` and `~/.fonts`, by name. A name close to one you have is an error that lists the close ones. A font with nothing like it here, such as Futura from a film made on a Mac, is replaced by a plain one such as Liberation Sans or DejaVu Sans, and a line on stderr says so (for a film, in `pieces/log.txt`). A computer with no fonts uses the one Pillow carries, which has English letters only. Arabic, Hebrew and Indic titles need FriBidi: `sudo apt install libfribidi0`.

## Quality

OpenGL defaults to Film, including 4K. All presets except Quick default to native resolution. Use a small size for drafts and increase the size after reviewing a moving section. The [cinematic guide](docs/cinematic-rendering-guide.md) covers sampling, focus, materials and memory. See the [matched benchmark](docs/render-benchmarks.md) for measurements.

| Preset | Lighting | Default sampling |
| --- | --- | --- |
| `draft` | Raster with 512 px sun cascades | One pose and one sample |
| `standard` | Raster | One pose, usually 4× MSAA |
| `film` | Raster with linear accumulation, bloom and local detail | Four poses, 180° shutter |
| `quick` | Screen-space GI, edge-adaptive upscaling from 50% | One pose, one sample and two GI samples |
| `high` | Screen-space reflections, contact occlusion and GI | Four poses, 180° shutter, four GI samples |
| `cinema` | World-space rays via a triangle BVH | Four poses, 0° shutter, eight GI samples |
| `master` | World-space rays with two diffuse bounces | Eight poses, 0° shutter, 24 GI samples |

```sh
./run.sh agent preview halo --at 1.5 --quality high
./run.sh agent preview reverse --at 1.2 --quality film --aperture 10
./run.sh agent preview glass --at 0.8 --quality cinema --size 640x360
./run.sh agent render daybreak --size 4k --fps 60 --dry-run
./run.sh agent render daybreak --size 4k --fps 60 --quality film --codec h264 --resume
```

Use `--scale native` for full-size rendering or `--scale quality` and `--scale performance` for GPU Lanczos-2 upscaling from 75% or 50% per axis. The plan reports both resolutions. Screen GI uses a second lighting pass when `--gi-samples` reaches eight. Reflections, occlusion and indirect light use a two-pass edge-aware filter. The `--denoise` option adds filtering along grazing surfaces.

Use `--lighting reflections` or `gi` for screen-space passes and `--lighting ray` for traced reflections and indirect light. All three use a single depth and normal per pixel. Anti-aliasing comes from jittered subframes. An explicit MSAA value above one in these modes is an error. Check the plan for effective sampling. Use `--shutter 180` to add motion blur to Cinema and Master. A positive `--aperture` enables lens sampling. Leave `--focus` unset to follow animated scene focus.

## Earlier release timings

These measurements predate the cinematic changes. Measured on 22 December 2026 in a 4-core x86_64 cloud VM without a GPU (Mesa 25.2.8 llvmpipe, 15 GB memory). A machine with a GPU is far faster.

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
- Export uses FFmpeg. Cinema and Master prefer PQ when the software or selected hardware encoder supports it. Use an explicit codec for a fixed format. Preview images are SDR.
- High sees only visible pixels. Cinema and Master include off-camera triangles. Their secondary rays see base mesh geometry and materials. Their shadow and bounce rays pass through binary paint cutouts using bilinear alpha at the original texture resolution. Fine masks may shimmer at a distance. The BVH adds 48 bytes per masked triangle and about 4 bytes per shared mask pixel before row padding. Soft gauze, texture color, shader deformation, nested glass and scattering in smoke have limitations.
- OpenGL traces the direct key in Ray mode. Primary local lamp shadows use maps. A spotlight takes one map and other lamps take six. The atlas holds 48. In a crowded scene the lights take turns across subframes. Use `--subframes 24` or higher and check weaker lamps for missing shadows.
- Letters that stand in the scene, `s.text` and the shape `text`, need the Mac. Use `s.title`, or a picture of the words with `s.picture`.
- `./run.sh agent film` and `watch` work as on the Mac. The [NVIDIA backend](gpu/README.md) draws single shots only.
- Linux OpenGL supports [picture figures](PICTURES.md), [3D models](MODELS.md) and [sculptures](SCULPTING.md). Multi-view meshes with projected textures still require Metal. Wardrobe, skin, hair, lips and eyes have specialized materials. Smoke uses alpha blending with depth fading in deferred modes.
- The launcher compiles cloth, sculpting and skeletal deformation into `.build/libashen_linux.so` with g++ or clang++. Preview [Standard](examples/standard.py) with `./run.sh shot examples/standard.py preview --at 2.5 --size draft`. Swarms become ordinary triangles with a limit of 8 million per scene.
- The MCP server identifies itself as `ashen-opengl`. Use `./run.sh agent capabilities` to check the device, codec probes and presets. MetalFX remains specific to Metal.
- Plan a movie without rendering frames with `./run.sh agent render start --size 4k --fps 60 --dry-run`.
- For Core scenes and shots on an NVIDIA CUDA worker there is also the separate Warp backend in [gpu/README.md](gpu/README.md). It does not render Bridge.
- Windows keeps the original guide in [WINDOWS.md](https://github.com/embwl0x/ashen-engine/blob/main/WINDOWS.md).

## Who made it

[nirzaf](https://github.com/nirzaf) brought Ashen to Linux and NVIDIA CUDA ([pull request 3](https://github.com/embwl0x/ashen-engine/pull/3)) and added Film and High quality ([4](https://github.com/embwl0x/ashen-engine/pull/4)). [qxp1X](https://github.com/qxp1X) made movies keep their color tags with FFmpeg 8 ([5](https://github.com/embwl0x/ashen-engine/pull/5)) and got X11 displays working ([6](https://github.com/embwl0x/ashen-engine/pull/6)). To help, read the [contributing guide](CONTRIBUTING.md).
