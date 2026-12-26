# Running Ashen on Linux

Linux renders headless through OpenGL and EGL. No display, desktop session or GPU is needed: on a server without a GPU, Mesa's llvmpipe rasteriser draws every frame on the CPU. A GPU with an EGL driver (NVIDIA, AMD or Intel) is used when present. The same `./run.sh` commands as on the Mac produce the same take folders: PNGs, an MP4, `settings.json` and `receipt.json`.

[Cinematic rendering](docs/cinematic-rendering-guide.md) · [Release notes](docs/release-notes.md) · [Compatibility](docs/rendering-parity.md)

## Set up

You need x86_64 or aarch64 Linux with glibc 2.28 or newer, [uv](https://docs.astral.sh/uv/), a C++17 compiler, internet access for the first launch and the Mesa EGL libraries.

```sh
sudo apt install libegl1 libgl1-mesa-dri g++          # Debian, Ubuntu
sudo dnf install mesa-libEGL mesa-dri-drivers gcc-c++      # Fedora
```

The cinematic presets and precision controls below require this checkout. The upstream [Linux engine](https://github.com/embwl0x/ashen-engine/releases/latest/download/Ashen-Linux-Engine.tar.gz) does not include them. From the repository root, run

```sh
./run.sh setup
./run.sh agent preview start --quality film
```

On Linux `./run.sh` hands over to [linux/run.sh](linux/run.sh). The launcher creates `.venv-linux/`, `.build/` and `takes/` locally. You can move or rename the folder. A second one uses what the first has downloaded and needs no internet. After an interrupted setup, run the same command again. It installs CPython 3.14.11 and the hash-locked packages in [linux.lock](linux.lock): the versions pinned by the original Bridge kit (Pillow, NumPy, SciPy, ModernGL and glcontext) plus imageio-ffmpeg, which bundles the FFmpeg used for MP4 export. `./run.sh setup` and `./run.sh doctor` print the OpenGL device and render a small shadowed test scene. `./run.sh test` runs the Linux checks. `./run.sh update` gets the newest release and keeps takes and your own files. [More about updates](ONBOARDING.md#stay-up-to-date).

On aarch64 the launcher builds ModernGL and glcontext from their pinned source releases. Install a C/C++ toolchain and the OpenGL and X11 development headers first. On Debian or Ubuntu, run `sudo apt install build-essential libgl-dev libx11-dev`. The managed Python provides its own headers.

### Cloth and strands

Install a C++17 compiler for shots that use `studio.cloth` (`sudo apt install g++` on Debian or Ubuntu, `sudo dnf install gcc-c++` on Fedora). Try [Standard](examples/standard.py), a windblown banner above a field of stones.

```sh
./run.sh shot examples/standard.py preview --quality film --size 320x180 --at 2.2
```

The `cloth.status` field in `./run.sh agent capabilities` reports `cached` for an existing solver or `build_on_use` when a compiler is on PATH. For `compiler_required`, install the compiler above. For `source_unavailable`, check that `mac/metal/Cloth.cpp` and `linux/native/simd/simd.h` are readable. This check does not compile or load the solver.

The first cloth step builds the CPU solver in `.build/` with `g++` or `clang++`. Later runs reuse it until the solver, vector header or CPU architecture changes. Other shots need no extra setup. The Linux test suite exercises the build and needs the compiler.

### Environment variables

| Setting | Effect |
| --- | --- |
| `ASHEN_GL_BACKEND=x11` | Use the X display in `DISPLAY` instead of EGL |
| `ASHEN_EGL_DEVICE=1` | Pick another EGL device when a machine exposes several |
| `ASHEN_FFMPEG=/usr/bin/ffmpeg` | Use your own FFmpeg (it needs libx264, and libx265 for HEVC and small copies) |

### NVIDIA GPUs on Google Colab and in containers

Colab and many GPU containers mount NVIDIA's EGL library without registering it with libglvnd, so EGL quietly falls back to llvmpipe on the CPU. `./run.sh doctor` and the Bridge launcher print a hint when they see an NVIDIA GPU next to a software rasteriser. Run `sudo linux/register-nvidia-egl.sh` once to write `/usr/share/glvnd/egl_vendor.d/10_nvidia.json`, then check `./run.sh doctor` names the GPU. Thanks to [halthinks/ashen-engineX](https://github.com/halthinks/ashen-engineX) for finding this.

## Bridge

Bridge needs the full repository. Every mode from the [Mac guide](MAC.md#bridge) works: `photo`, `gate`, `crossing` and `full` at 30 fps or with `--fps 60`, and the small drafts `still` and `preview`, which are always 6 fps. Add `--edit Lower.json` or `--format mp4|webm|both|png`. `./run.sh compare OLD NEW` and `./run.sh encode takes/NAME` work too.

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

## Import a model

Use [the model workflow](MODELS.md) with a local GLB, glTF, FBX, OBJ, STL or PLY file. Keep its textures beside it.

```sh
./run.sh agent bring robot.glb
```

Check the returned sheet and use the revision in `scene` for a preview with `--quality film`. Use the returned model name in JSON or `s.model`. To correct a model's scale, run `./run.sh agent bring robot --height 1.8` with its name and height in metres. Use the local CLI to read files and change import settings. MCP and agent call can use saved names.

OpenGL draws base color, roughness, metallic, occlusion, normal and glow maps. Skinning and shape changes run on the CPU before upload. Large animated meshes can be expensive, especially with many subframes. Each pose expands to triangles and shares the eight-million-triangle limit with the rest of the scene.

## Films and titles

```sh
./run.sh agent film lightkeeper
./run.sh agent watch movie.mp4
```

[Films](FILMS.md) are made as on the Mac: the same list of shots, answers, sheet and `--stop`. A finished film draws 24 subframes a frame, which takes long without a GPU. Put `"look": {"subframes": 8}` in `film.json` for about a third of the time.

Titles use the fonts in `/usr/share/fonts`, `/usr/local/share/fonts`, `~/.local/share/fonts` and `~/.fonts`, by name. A name close to one you have is an error that lists the close ones. A font with nothing like it here, such as Futura from a film made on a Mac, is replaced by a plain one such as Liberation Sans or DejaVu Sans, and a line on stderr says so (for a film, in `pieces/log.txt`). A computer with no fonts uses the one Pillow carries, which has English letters only. For Arabic and Hebrew titles, the engine orders each line before adding letter spacing. Arabic letters in the same word and font stay joined. Arabic, Hebrew and Indic titles need FriBidi: `sudo apt install libfribidi0`.

### Solid letters

Use the JSON shape `text` or Python's `s.text` for letters that stand in the scene, catch light and cast shadows. Use `s.title` for a flat caption.

```sh
./run.sh agent preview examples/solid-letters.json --quality high --size 480x270
./run.sh shot examples/titles.py preview --quality film --size 480x270 --at 4
```

Edit `objects.type.text` in [Solid letters](examples/solid-letters.json). Capitals stand on the baseline facing −Y. The depth, bevel and spacing are fractions of capital height. [Titles](examples/titles.py) uses `letters=True` to animate each shaped cluster around its own center.

The launcher installs pinned HarfBuzz Python bindings and Shapely. Solid letters use outline fonts from the same folders as titles. Fonts and line widths can differ from the Mac. For mixed writing directions, install FriBidi (`sudo apt install libfribidi0` on Debian or Ubuntu). Each line takes its direction from the first strong character. Numbers keep their reading order and the objects returned by `s.text(..., letters=True)` stay in source order. Without FriBidi, use separate objects for different directions. Set `bevel` to zero to reduce triangle count or keep thin strokes sharp.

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

Use `--scale native` for full-size rendering or `--scale quality` and `--scale performance` for GPU Lanczos-2 upscaling from 75% or 50% per axis. The plan reports both resolutions. Screen GI uses a second lighting pass when `--gi-samples` reaches eight. The `--denoise` option adds a two-step edge-aware filter to reflections, occlusion and indirect light.

For a named subject such as `"focus": "hero"` or `"focus": "auto"`, leave out `--aperture` to let the scene adjust the lens as the subject moves. A Python shot can pass a point or a placed object to `s.camera(..., focus=...)` too. Lens blur needs at least two subframes. Use `--aperture 0` for a pinhole, a positive diameter to fix the opening, or add `--focus` in metres to fix the distance too. For a changing lens the receipt's device values describe the last sample.

`--subframes`, `--shutter`, `--aperture`, `--focus`, `--bloom`, `--detail` and `--exposure` work as on the Mac. `--lighting reflections` or `--lighting gi` with `--gi-samples N` choose the screen-space passes directly. On a Mac the same names trace rays. Here `--lighting ray`, which Cinema and Master choose, does that, and these two can only use what is on screen: a reflection of something off-screen or hidden behind another object falls back to the sky, and a bounce only comes from visible surfaces. Rough surfaces spread what they show as on the Mac, reading a blurred copy of the image to keep the noise low. Paint mirrors nothing until its material has some `reflection`. A `SURFACE` hook works on the finished color, as on the Mac: a color it sets outright stays exact, and a tint or glow is applied over the occlusion and reflections. Glass looks the same in high as in film. It bends the picture behind it using the measured depth of the mesh, so use closed shapes with outward normals. The material’s `thickness` controls absorption independently of that depth.

With raster lighting, `--samples` requests 1, 2 or 4 spatial samples per pixel. The driver can round up, for example from 2 to 4 on Mesa llvmpipe. Check `device.samples` in the receipt for the actual count. Deferred lighting uses one depth and normal per pixel, whatever `--samples` asks for. Increase `--subframes` to smooth edges in those modes.

Use `--lighting reflections` or `gi` for screen-space passes and `--lighting ray` for traced reflections and indirect light. All three use a single depth and normal per pixel. Anti-aliasing comes from jittered subframes. An explicit MSAA value above one in these modes is an error. Check the plan for effective sampling. Use `--shutter 180` to add motion blur to Cinema and Master. A positive `--aperture` enables lens sampling. Leave `--focus` unset to follow animated scene focus.

## Earlier release timings

These measurements predate the cinematic changes. Measured on 22 December 2026 in a 4-core x86_64 cloud VM without a GPU (Mesa 25.2.8 llvmpipe, 15 GB memory). A machine with a GPU is far faster.

| Render | Frames | Time |
| --- | ---: | ---: |
| `./run.sh core render meridian --width 1920 --height 1080 --output takes/meridian-1080.png` | 1 | 1.3 s |
| `./run.sh shot examples/observatory.py --size full --samples 4` | 1 | 2.8 s |
| `./run.sh shot examples/observatory.py render --size draft --fps 24` with score | 144 | 48.3 s |
| `./run.sh still` | 1 | 13.2 s (1.2 s drawing) |
| `./run.sh preview` | 48 | 57.2 s (41.1 s drawing) |
| `./run.sh photo` | 1 | 48.8 s (36.1 s drawing) |

Bridge setup (terrain, visibility and shadow maps) takes about 12 seconds per take. At the photo's 36 seconds per 1080p frame, `./run.sh full` would take about 2.4 hours and `./run.sh full --fps 60` about 4.8 hours on this VM. Peak memory for the photo was 1.3 GB.

## What differs from the Mac

- Bridge uses the original OpenGL renderer, not the Mac's Metal port, so lighting and effects follow the original rc6 release.
- Export uses FFmpeg instead of VideoToolbox. Cinema and Master prefer PQ when the software or selected hardware encoder supports it. Use an explicit codec for a fixed format. Preview images are SDR.
- Cinema and Master include off-camera triangles. Their secondary rays see base mesh geometry and materials. Textures, shader deformation, nested glass and scattering in smoke have limitations. Shadow and bounce rays respect binary cutouts, including glTF material and vertex opacity without a base texture. A mask uses its base map transform, repeat, mirror or clamp mode on each axis and nearest or linear magnification filter. Rays sample the original resolution, so fine masks may shimmer at a distance. The BVH adds 48 bytes per masked triangle and about 4 bytes per shared mask pixel before row padding. Soft gauze stays solid to these rays. OpenGL traces the direct key in Ray mode, and local lamp shadows use maps.
- In the other presets metal, mirrors and clear glass show what is in the picture. Where a ray leaves the picture or passes behind something, they show the sky, or below the horizon the colour at the picture's lower edge. Where that edge looks down on empty space, they show the sky there too. The Mac traces rays through the whole scene. Glass seen through glass is left out.
- Set sun power to zero or its colour to black to remove the disk and halo from the sky and reflections. The disk takes the colour of its light. It fades below a power of one and keeps its brightness above that, while direct light grows stronger.
- Lamp shadows come from shadow maps instead of rays. A spotlight takes one map and any other lamp six, and 48 fit at a time. When a scene needs more, the lamps take turns, several times in each frame, so use `--subframes 24` or more for many bulbs. With the built-in shader, above-average lights can use spare maps to stay on every turn. Changing the active set during an exposure can still affect lights that take turns. The weakest lamps that get no turn cast no shadow. Spread a spotlight up to 120 degrees to keep it at one map. The sun shines through glass in its colour, as on the Mac. Lamps shine through clear glass without taking its colour.
- High uses screen-space passes, so mirrors, glass and lit rooms look different from the Mac's traced rays. Metal and mirrors there also reflect clouds, stars and a custom sky. Smoke, lamp bulbs and anything with `traced=False` show in metal and glass in high. In standard and film they show through glass but not in metal, as on the Mac.
- `./run.sh agent film` and `watch` work as on the Mac. Spoken dialogue reads each line with eSpeak NG instead of the Mac's `say`. Install it with `sudo apt install espeak-ng` or `sudo dnf install espeak-ng`, check `sound.dialogue` in `./run.sh agent capabilities`, and give voices by the names [SOUND.md](SOUND.md#dialogue-and-room-sound) lists for Linux. The [NVIDIA backend](gpu/README.md) draws single shots only.
- Linux OpenGL supports [picture figures](PICTURES.md), [places from a picture](PICTURES.md#a-whole-picture-as-a-place), [3D models](MODELS.md) and [sculptures](SCULPTING.md). Figures made from several photographs still require Metal. A place is built here with the same painting of hidden parts as on the Mac, compiled into `.build/libashen_linux.so`. The Mac also finds people and things in the picture by itself with Apple's Vision, which Linux lacks, so `./run.sh agent bring PICTURE` starts with no outlines here. Draw round each thing that stands in front, as the first step asks. The places that come with Ashen, such as `citadel`, already have theirs. Hanging hair and cloth on a figure follow the same motion as on the Mac. Smoke uses alpha blending with depth fading in deferred modes.
- The launcher compiles sculpting and skeletal deformation into `.build/libashen_linux.so` with g++ or clang++. The cloth solver is compiled on its first use. Preview [Standard](examples/standard.py) with `./run.sh shot examples/standard.py preview --at 2.5 --size draft`. Swarms become ordinary triangles, up to 8 million in a scene.
- Look for `"models": true` in `./run.sh agent capabilities` for imports and `cloth.status` for the solver. [Saving a scene](MODELS.md#open-it-somewhere-else) as `.glb` or `.usdz` works here too.
- The MCP server identifies itself as `ashen-opengl`. MetalFX remains specific to Metal.
- Plan a movie without rendering frames with `./run.sh agent render start --size 4k --fps 60 --dry-run`.
- For Core scenes and shots on an NVIDIA CUDA worker there is also the separate Warp backend in [gpu/README.md](gpu/README.md). It does not render Bridge.
- Windows keeps the original guide in [WINDOWS.md](https://github.com/embwl0x/ashen-engine/blob/main/WINDOWS.md).

## Who made it

[nirzaf](https://github.com/nirzaf) brought Ashen to Linux and NVIDIA CUDA ([pull request 3](https://github.com/embwl0x/ashen-engine/pull/3)) and added Film and High quality ([4](https://github.com/embwl0x/ashen-engine/pull/4)), then [much more](https://github.com/embwl0x/ashen-engine/pulls?q=is%3Apr+author%3Anirzaf+is%3Amerged): 3D models, solid letters, cloth, steadier lamps and faster drawing. [qxp1X](https://github.com/qxp1X) made movies keep their color tags with FFmpeg 8 ([5](https://github.com/embwl0x/ashen-engine/pull/5)) and got X11 displays working ([6](https://github.com/embwl0x/ashen-engine/pull/6)). To help, read the [contributing guide](CONTRIBUTING.md).
