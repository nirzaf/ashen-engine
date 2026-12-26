# Running Ashen on Linux

Linux renders headless through OpenGL and EGL. No display, desktop session or GPU is needed: on a server without a GPU, Mesa's llvmpipe rasteriser draws every frame on the CPU. A GPU with an EGL driver (NVIDIA, AMD or Intel) is used when present. The same `./run.sh` commands as on the Mac produce the same take folders: PNGs, an MP4, `settings.json` and `receipt.json`.

## Set up

You need x86_64 or aarch64 Linux with glibc 2.28 or newer, [uv](https://docs.astral.sh/uv/), internet access for the first launch and the Mesa EGL libraries:

```sh
sudo apt install libegl1 libgl1-mesa-dri          # Debian, Ubuntu
sudo dnf install mesa-libEGL mesa-dri-drivers      # Fedora
```

Download the [Linux engine](https://github.com/embwl0x/ashen-engine/releases/latest/download/Ashen-Linux-Engine.tar.gz), 12 MB, or clone the full repository for the original Bridge flight:

```sh
curl -fL https://github.com/embwl0x/ashen-engine/releases/latest/download/Ashen-Linux-Engine.tar.gz | tar xz
cd ashen-engine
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

Python shots, the data-only agent and MCP server, Core scenes, `./run.sh script` and the gallery behave as described in [STUDIO.md](STUDIO.md) and [AGENTS.md](AGENTS.md). They render with [linux/core.glsl](linux/core.glsl), an OpenGL translation of the Mac's `Core.metal`: the same light, clouds, skin, glass tint, brushed metal, up to 64 lamps, beams in dusty air, wet floors, pictures, smoke and shader hooks. Example stills drawn with both renderers at 640 × 360 differ by under 1.5 levels of 255 on average in standard and film. Scenes full of metal, glass and mirrors differ by 2 to 6, for the reasons [below](#what-differs-from-the-mac). The Meridian House test checks that the mean absolute difference from the original rc6 render stays below 3 on the same scale, most of it in metal that now mirrors the scene. Movies are H.264 MP4 (High profile, BT.709, the Mac bit rates), HEVC with `--codec hevc` or ProRes 422 with `--codec prores`, written by FFmpeg. Sound goes in as AAC, and `agent score` works on finished movies.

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

Shots and agent scenes take `--quality standard`, `film` or `high`. Film is the default.

The times are from before lamp shadows and metal that mirrors the scene, which add to them.

| Quality | What it adds | 1080p `halo` frame, 4 cores, no GPU |
| --- | --- | ---: |
| `standard` | One pass with the Mac's standard shading | 1.7 s |
| `film` | Four subframes for antialiasing and 180° shutter motion, bloom, local detail and exposure in linear light. This is the Mac's film look. | 5.7 s |
| `high` | Film plus screen-space lighting: ambient occlusion in corners and under objects, reflections of what is on screen, and light collected from the sky and nearby surfaces | 10.6 s |

```sh
./run.sh agent preview halo --quality high
./run.sh shot examples/observatory.py render --size full --quality high
./run.sh agent preview person --quality film --aperture 40 --focus 3
```

For a named subject such as `"focus": "hero"` or `"focus": "auto"`, leave out `--aperture` to let the scene adjust the lens as the subject moves. A Python shot can pass a point or a placed object to `s.camera(..., focus=...)` too. Lens blur needs at least two subframes. Use `--aperture 0` for a pinhole, a positive diameter to fix the opening, or add `--focus` in metres to fix the distance too. For a changing lens the receipt's device values describe the last sample.

`--subframes`, `--shutter`, `--aperture`, `--focus`, `--bloom`, `--detail` and `--exposure` work as on the Mac. `--lighting reflections` or `--lighting gi` with `--gi-samples N` choose the screen-space passes directly. On a Mac the same names trace rays. Here they can only use what is on screen: a reflection of something off-screen or hidden behind another object falls back to the sky, and a bounce only comes from visible surfaces. Rough surfaces spread what they show as on the Mac, reading a blurred copy of the image to keep the noise low. Paint mirrors nothing until its material has some `reflection`. A `SURFACE` hook works on the finished color, as on the Mac: a color it sets outright stays exact, and a tint or glow is applied over the occlusion and reflections. Glass looks the same in high as in film. It bends the picture behind it using the measured depth of the mesh, so use closed shapes with outward normals. The material’s `thickness` controls absorption independently of that depth.

With raster lighting, `--samples` requests 1, 2 or 4 spatial samples per pixel. The driver can round up, for example from 2 to 4 on Mesa llvmpipe. Check `device.samples` in the receipt for the actual count. High and Reflections use one depth and normal per pixel. Increase `--subframes` to smooth edges in those modes.

## Render times

Measured on 22 December 2026 in a 4-core x86_64 cloud VM without a GPU (Mesa 25.2.8 llvmpipe, 15 GB memory). A machine with a GPU is far faster.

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
- Export uses FFmpeg with libx264 and libx265 instead of VideoToolbox. Files carry the same codec, profile, colour tags and keyframe interval.
- Metal, mirrors and clear glass show what is in the picture. Where a ray leaves the picture or passes behind something, they show the sky, or below the horizon the colour at the picture's lower edge. Where that edge looks down on empty space, they show the sky there too. The Mac traces rays through the whole scene. Glass seen through glass is left out.
- Set sun power to zero or its colour to black to remove the disk and halo from the sky and reflections. The disk takes the colour of its light. It fades below a power of one and keeps its brightness above that, while direct light grows stronger.
- Lamp shadows come from shadow maps instead of rays. A spotlight takes one map and any other lamp six, and 48 fit at a time. When a scene needs more, the lamps take turns, several times in each frame, so use `--subframes 24` or more for many bulbs. With the built-in shader, above-average lights can use spare maps to stay on every turn. Changing the active set during an exposure can still affect lights that take turns. The weakest lamps that get no turn cast no shadow. Spread a spotlight up to 120 degrees to keep it at one map. The sun shines through glass in its colour, as on the Mac. Lamps shine through clear glass without taking its colour.
- High stands in for cinema with screen-space passes, so mirrors, glass and lit rooms look different from the Mac's traced rays. Metal and mirrors there also reflect clouds, stars and a custom sky. Smoke, lamp bulbs and anything with `traced=False` show in metal and glass in high. In standard and film they show through glass but not in metal, as on the Mac.
- `./run.sh agent film` and `watch` work as on the Mac. The [NVIDIA backend](gpu/README.md) draws single shots only.
- [A whole picture becomes a place](PICTURES.md#a-whole-picture-as-a-place) here as on the Mac, with the same painting of hidden parts, compiled with g++ or clang++ on first use into `.build/`. The Mac also finds people and things in the picture by itself with Apple's Vision, which Linux lacks, so `./run.sh agent bring PICTURE` starts with no outlines here. Draw round each thing that stands in front, as the first step asks. The places that come with Ashen, such as `citadel`, already have theirs. [Turning a picture into a figure](PICTURES.md) and [sculpting](SCULPTING.md) still need the Mac. [Saving a scene](MODELS.md#open-it-somewhere-else) as `.glb` or `.usdz` does not. A place built on a Mac with the same version of Ashen draws here once its folder is copied to `takes/places`, with `life` 0 if something in it moves. Things you add to it throw no shadow on it here.
- Swarms become ordinary triangles, up to 8 million in a scene.
- Check `./run.sh agent capabilities` before importing a [3D model](MODELS.md) or running a cloth shot such as [Standard](examples/standard.py). Look for `"models": true` for imports, `"places": true` for places from a picture and `cloth.status` for the solver. If the corresponding field is absent, that feature is unavailable in this Linux build.
- The MCP server identifies itself as `ashen-opengl`. Check the device and sample counts with `./run.sh agent capabilities`. Studio renders SDR at native resolution with the standard, film and high presets and `--geometry auto` or `--geometry original`. Ray-traced lighting, the cinema and master presets, HDR and MetalFX are Metal only; high is the closest Linux setting.
- Plan a movie without rendering frames with `./run.sh agent render start --size 4k --fps 60 --dry-run`.
- For Core scenes and shots on an NVIDIA CUDA worker there is also the separate Warp backend in [gpu/README.md](gpu/README.md). It does not render Bridge.
- Windows keeps the original guide in [WINDOWS.md](https://github.com/embwl0x/ashen-engine/blob/main/WINDOWS.md).

## Who made it

[nirzaf](https://github.com/nirzaf) brought Ashen to Linux and NVIDIA CUDA ([pull request 3](https://github.com/embwl0x/ashen-engine/pull/3)) and added Film and High quality ([4](https://github.com/embwl0x/ashen-engine/pull/4)), then [much more](https://github.com/embwl0x/ashen-engine/pulls?q=is%3Apr+author%3Anirzaf+is%3Amerged): 3D models, solid letters, cloth, steadier lamps and faster drawing. [qxp1X](https://github.com/qxp1X) made movies keep their color tags with FFmpeg 8 ([5](https://github.com/embwl0x/ashen-engine/pull/5)) and got X11 displays working ([6](https://github.com/embwl0x/ashen-engine/pull/6)). To help, read the [contributing guide](CONTRIBUTING.md).
