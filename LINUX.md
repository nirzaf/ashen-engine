# Running Ashen on Linux

Ashen draws through OpenGL and EGL without a display. With no usable GPU driver, Mesa llvmpipe can draw on the CPU. Check the device before committing to a long film. [Optional CUDA](gpu/README.md) covers a smaller set of shots.

[Cinematic rendering](docs/cinematic-rendering-guide.md) · [Release notes](docs/release-notes.md) · [Compatibility](docs/rendering-parity.md)

## Set up

Use x86_64 or ARM64 Linux with glibc 2.28 or newer, [uv](https://docs.astral.sh/uv/getting-started/installation/) and internet at setup. Install what’s missing.

| Need | Debian or Ubuntu | Fedora |
| --- | --- | --- |
| GL, EGL and Mesa | `sudo apt install libgl1 libegl1 libegl-mesa0 libgl1-mesa-dri` | `sudo dnf install libglvnd-glx mesa-libEGL mesa-dri-drivers` |
| ARM64 builds of ModernGL and glcontext | `sudo apt install build-essential libgl-dev libx11-dev` | `sudo dnf install gcc-c++ libglvnd-devel libX11-devel` |
| C++17 for dressed people, cloth, sculpture or turning pictures into places | `sudo apt install g++` | `sudo dnf install gcc-c++` |
| Spoken dialogue | `sudo apt install espeak-ng` | `sudo dnf install espeak-ng` |

Already have the engine? Work in its folder and skip the download. For the original Bridge flight clone the [full repository](https://github.com/embwl0x/ashen-engine). Otherwise extract the [Linux engine](https://github.com/embwl0x/ashen-engine/releases/latest/download/Ashen-Linux-Engine.tar.gz) in a fresh folder.

```sh
folder="$(mktemp -d ./Ashen.XXXXXXXX)" &&
curl -fL https://github.com/embwl0x/ashen-engine/releases/latest/download/Ashen-Linux-Engine.tar.gz -o "$folder/engine.tar.gz" &&
tar xzf "$folder/engine.tar.gz" -C "$folder" &&
cd "$folder/ashen-engine"
```

From the folder containing `run.sh`, run

```sh
./run.sh setup
./run.sh agent capabilities
./run.sh agent preview start --size draft
```

The [launcher](linux/run.sh) installs CPython 3.14.11 and [locked packages](linux.lock) including FFmpeg in `.venv-linux/`. Repeat setup after an interruption. Setup and `./run.sh doctor` report the device and check shadows. Open the preview at `file`, read `receipt` and [make the film](AGENTS.md#first-picture). Keep `takes/` with this folder. [Updates](ONBOARDING.md#stay-up-to-date)

### Cloth and strands

Check `cloth.status` and `sculpting.status` in capabilities. Each solver builds in `.build/` on first use with g++ or clang++. Expect `build_on_use` or `cached`. For `compiler_required` install the compiler above. For `source_unavailable` check the files in [NATIVE](mac/studio/cloth.py). After reviewing [Standard](examples/standard.py), try `./run.sh shot examples/standard.py preview --size 320x180 --at 2.2`.

### Pictures, sculptures and voices

- Check `places`, then try `./run.sh agent bring citadel`. For your own [place](PICTURES.md#a-whole-picture-as-a-place), run `./run.sh agent bring PICTURE --kind place`. Outline foreground objects by hand. Linux lacks Apple's Vision. Filling hidden areas needs a compiler even if `places` is true.
- To turn one drawing or photo of a figure on a plain backdrop into a [figure that walks](PICTURES.md#one-command-repeated), try `./run.sh agent bring fox`, then `./run.sh agent bring PICTURE`. It needs the compiler above and no other download. The joints and the shape are worked out on the CPU. The sheet takes a minute or two and about 2 GB of memory. On the CPU a film can take hours, so begin with `--size draft --quality standard --fps 24`. A figure from [several sides](PICTURES.md#a-person-from-several-pictures) needs a Mac.
- To [sculpt](SCULPTING.md) here try `./run.sh agent sculpt NAME --start traveler`. Open `look`, read `do` and review `next`. To [export](MODELS.md#open-it-somewhere-else) try `./run.sh agent export NAME --format glb`. Read `left_behind`.
- For a [spoken line](PERFORMANCE.md), check `sound.dialogue` and `espeak-ng --voices`. Run `./run.sh agent render dialogue --mix @examples/dialogue.mix.json`. Set the voice in the mix and match mouth keys in the scene.

### Environment variables

| Setting | Effect |
| --- | --- |
| `ASHEN_GL_BACKEND=x11` | Use the X display in `DISPLAY` instead of EGL |
| `ASHEN_EGL_DEVICE=1` | Pick another EGL device when a machine exposes several |
| `ASHEN_FFMPEG=/usr/bin/ffmpeg` | Use your own FFmpeg (it needs libx264, and libx265 for HEVC and small copies) |

### Draw on another device

When a card is too full or fails, close other programs that use it, or draw somewhere else:

1. `./run.sh doctor` names the device in use.
2. With several GPUs try `ASHEN_EGL_DEVICE=1 ./run.sh doctor`, then 2 and so on, until it names the one you want.
3. To draw on the CPU run `LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe ./run.sh doctor`. It should name llvmpipe. If it still names an NVIDIA card, add `__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json`.
4. Put the same settings before your own command, such as `ASHEN_EGL_DEVICE=1 ./run.sh agent bring PICTURE`. The CPU gives the same scene and is much slower.

### NVIDIA GPUs on Google Colab and in containers

Colab and many GPU containers mount NVIDIA's EGL library without registering it with libglvnd, so EGL quietly falls back to llvmpipe on the CPU. `./run.sh doctor` and the Bridge launcher print a hint when they see an NVIDIA GPU next to a software rasteriser. Run `sudo linux/register-nvidia-egl.sh` once to write `/usr/share/glvnd/egl_vendor.d/10_nvidia.json`, then check `./run.sh doctor` names the GPU. Thanks to [halthinks/ashen-engineX](https://github.com/halthinks/ashen-engineX) for finding this.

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
For Python, review the script and imports before running. For JSON use [the launcher or MCP](STUDIO.md#one-json-request). Studio writes a new take with `scene.json` or `shot.py`, `receipt.json` and the requested output. FFmpeg encodes H.264 MP4, HEVC MP4 (`--codec hevc`) or ProRes MOV (`--codec prores`). For [audio](SOUND.md) deliver the returned `file`. Use `./run.sh agent score MOVIE` to rescore.

The launcher translates a subset of Metal in `COMMON`, `SKY`, `MOVE`, `MATERIAL`, `SURFACE` and `POST` hooks to GLSL. The translation handles the vector and matrix types, `constexpr`, `saturate`, `f` and `h` literal suffixes, scalar vector and array initialisers, `in.field` and `image.read`. It cannot translate everything Metal allows, such as comparisons between whole vectors. If a hook fails to compile, the error names the line. Add a `GLSL_SKY`, `GLSL_MOVE`, `GLSL_MATERIAL`, `GLSL_SURFACE`, `GLSL_POST` or `GLSL_COMMON` string to the shot with a GLSL version of that hook. Linux uses it and the Mac ignores it. In GLSL hooks write `vec3` and `fragIn.tag`, and read the frame with `imageRead(uvec2)`.

### Plants and cover

Try `./run.sh agent board growth`. OpenGL uses the same [plants and cover](STUDIO.md#plants-and-cover) as Metal. Both cut the leaf outlines in the picture and its shadows and move them with the wind. Keep groves small here as OpenGL expands the triangles of each copy.

[Land](STUDIO.md#land) can carry woods and streets. Try `./run.sh agent preview examples/inlet.json --size draft`. OpenGL also draws [fire, waves and weather](STUDIO.md#fire-water-and-weather).

### City, flight and pieces

[Daylight](STUDIO.md#daylight) uses the same sky rows, bodies and layers on OpenGL. The first body casts shadows. OpenGL estimates light in shade from the open sky.

Start with [Metropolis](examples/metropolis.json) at street level. For a town, adapt [Harbour](examples/harbour.py). Names are starting settings. Try `./run.sh agent describe town harbour` and change the row. Set `snow` for tracks or `wet` for reflections. In Python use `s.city(seed=4, wet=True)`. OpenGL draws the reflected view at half width and height. For the NVIDIA Warp backend use the small tower tile with `count` or `scale`.

```sh
./run.sh agent preview metropolis --size draft --at .8
./run.sh agent board flight --fps 24
./run.sh agent render beacon --size draft --fps 24 --impacts
./run.sh agent describe s.city,s.fly,object.build,object.break
```

[Flight](examples/flight.json) banks around a moving pillar. [Beacon](examples/beacon.json) assembles and breaks on cue. OpenGL poses each shutter sample separately, so [one name can replace another](examples/sunburst.py) during a frame. Before packing a moving swarm without shadows it drops copies outside both the picture and its reflection. Frozen geometry and shots with a `MOVE` hook keep every copy.

## Import a model

Use [the model workflow](MODELS.md) with a local GLB, glTF, FBX, OBJ, STL, PLY or USD file. Keep its textures beside it. For a single GLB model leave out `--kind`.

```sh
./run.sh agent bring robot.glb
```

Check `models` in capabilities. Open `look`, resolve `missing` textures with `change` and check `notes`. When ready, use the revision in `scene` for a preview with `--quality film`. Use the returned model name in JSON or `s.model`. To correct a model's scale, run `./run.sh agent bring robot --height 1.8` with its name and height in metres. Use the local CLI to read files and change import settings. Use saved model names in scenes over MCP or `agent call`.

OpenGL draws base colour, roughness, metallic, occlusion, normal and glow maps. glTF maps can have separate UV sets (0–7), transforms, wrapping and filters. [Mesh instances](MODELS.md) share geometry and follow animated nodes. Check `notes` for unsupported attributes. Skinning and shape changes run on the CPU before upload. Large animated meshes can be expensive, especially with many subframes. Each pose counts against the [geometry budget](#what-differs-from-the-mac).

For a whole scene follow `world` if offered or run `./run.sh agent bring FILE --kind scene`. [Connect](CONNECT.md) also takes scenes out and keeps edits in step. On Linux, bricks, bark and windows drawn by the shader leave in plain colours.

## Films and titles

Review the Python shots in [Lightkeeper](examples/lightkeeper/film.json) first. Run `./run.sh agent film lightkeeper`. Follow `next` while drawing. Open `look` and check `found` if present. Review any existing movie with `./run.sh agent watch MOVIE`.

[Films](FILMS.md) use the same shot list, sheet and `--stop` as on the Mac. At full size Film starts at 24 subframes per frame. This can be slow without a GPU. Put `"look": {"subframes": 8}` in `film.json` for fewer samples. Review the draft, then use `./run.sh agent film lightkeeper --final` for the finished example.

Titles use the fonts in `/usr/share/fonts`, `/usr/local/share/fonts`, `~/.local/share/fonts` and `~/.fonts`, by name. A name close to one you have is an error that lists the close ones. A font with nothing like it here, such as Futura from a film made on a Mac, is replaced by a plain one such as Liberation Sans or DejaVu Sans, and a line on stderr says so (for a film, in `pieces/log.txt`). Pillow provides a limited fallback for flat titles. For Arabic and Hebrew titles, the engine orders each line before adding letter spacing. Arabic letters in the same word and font stay joined. For mixed directions or joining scripts install FriBidi with `sudo apt install libfribidi0` on Debian or Ubuntu.

### Solid letters

Use the JSON shape `text` or Python's `s.text` for letters that stand in the scene, catch light and cast shadows. Use `s.title` for a flat caption.

```sh
./run.sh agent preview examples/solid-letters.json --quality high --size 480x270
./run.sh shot examples/titles.py preview --quality film --size 480x270 --at 4
```

Edit `objects.type.text` in [Solid letters](examples/solid-letters.json). Capitals stand on the baseline facing −Y. The depth, bevel and spacing are fractions of capital height. [Titles](examples/titles.py) uses `letters=True` to animate each shaped cluster around its own center.

The launcher installs pinned HarfBuzz Python bindings and Shapely. Solid letters use outline fonts from the same folders as titles. A shop sign in a script that no font here has, such as 茶 without a Japanese font, stays a lit board, and a line on stderr says which letter is missing. `sudo apt install fonts-noto-cjk` brings Chinese, Japanese and Korean. Fonts and line widths can differ from the Mac. Each line takes its direction from the first strong character. Numbers keep their reading order and the objects returned by `s.text(..., letters=True)` stay in source order. Without FriBidi, use separate objects for different directions. Set `bevel` to zero to reduce triangle count or keep thin strokes sharp.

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

```sh
./run.sh agent preview portrait.json --quality high --lifelike
```

A Mac traces light through skin and into eyes instead, and has no such option.

Metal, eyes, skin and polished leather look flat under an even sky, because there is nothing in it to mirror. `light.panels` puts soft boxes and black flags around the scene that only shiny things see:

```json
"light": {"panels": [
  {"toward": [0, -1, 0], "size": [360, 180], "color": "#8a8a8e", "power": 0.6},
  {"toward": [-0.1, -1, 0.2], "size": [18, 13], "power": 60},
  {"toward": [-1, -0.3, 0], "size": [14, 80], "color": "#f4f8ff", "power": 4},
  {"toward": [0, 0, -1], "size": [180, 180], "color": "#202022"}
]}
```

Use up to 16 panels. `turn` rotates one in degrees. `toward` is the direction from the scene to the middle of the panel and `size` its width and height in degrees. `[360, 180]` goes all the way round and `[180, 180]` covers one half, such as the ground. A later panel covers those before it. Panels light nothing and never show in the picture, so keep the lamps and put a panel where each soft box would stand. A small bright one makes the spark in an eye and a large dim one a soft sheen on steel. With panels, metal also mirrors them from below instead of taking the bottom of the picture for the ground. They count as far away and do not move with the camera. Without panels every picture stays as it was. A Mac ignores them.

With raster lighting, `--samples` requests 1, 2 or 4 spatial samples per pixel. The default is 1 for draft or at least 12 subframes, otherwise 4. The driver can round up, for example from 2 to 4 on Mesa llvmpipe. Check `device.samples` in the receipt for the actual count. High and Reflections use one depth and normal per pixel. Increase `--subframes` to smooth edges in those modes.

## Bridge

Only the full repository has the artwork. Use `./run.sh photo` for the arch or `./run.sh full --fps 60` for the eight-second flight. [Linux Bridge](linux/bridge.py) uses the original OpenGL passes. Full-size modes draw 1920 × 1080 with eight samples at 30 or 60 fps. Draft `still` and `preview` use 6 fps. Add `--require-gpu` to reject software rendering. See [Bridge controls](MAC.md#bridge) for edits, formats, comparison and encoding.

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

[nirzaf](https://github.com/nirzaf) brought Ashen to Linux and NVIDIA CUDA ([pull request 3](https://github.com/embwl0x/ashen-engine/pull/3)) and added Film and High quality ([4](https://github.com/embwl0x/ashen-engine/pull/4)), then [much more](https://github.com/embwl0x/ashen-engine/pulls?q=is%3Apr+author%3Anirzaf+is%3Amerged): 3D models, solid letters, cloth, [places from pictures](https://github.com/embwl0x/ashen-engine/pull/50), spoken dialogue, steadier lamps and faster drawing. [qxp1X](https://github.com/qxp1X) made movies keep their color tags with FFmpeg 8 ([5](https://github.com/embwl0x/ashen-engine/pull/5)) and got X11 displays working ([6](https://github.com/embwl0x/ashen-engine/pull/6)). [ptyll](https://github.com/ptyll) brought sculpting to Linux ([52](https://github.com/embwl0x/ashen-engine/pull/52)) and made the color of a stroke stay on that stroke ([53](https://github.com/embwl0x/ashen-engine/pull/53)). To help, read the [contributing guide](CONTRIBUTING.md).
