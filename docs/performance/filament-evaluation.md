# Google Filament as an optional Ashen renderer

**Verdict: DEFER.** Keep Ashen's own renderers as they are. Look at Filament again only if Ashen needs an interactive,
real-time viewer, or a GPU path for quick drafts where Ashen's look is not required.

The bar was set by the project owner: video quality comes before rendering speed. On Ashen's own scenes Filament does
not reach Ashen's Film output:

- **Polished metal stops mirroring the scene.** Ashen's chrome orb in `halo` shows the rings and the platform around it;
  in Filament it shows only the sky, because Filament reflects an environment map, plus whatever is on screen when
  screen-space reflections are on. The lake in `start` loses its mirror image of the orb and the clouds for the same
  reason. Metal and glass that show "real surroundings" are what Ashen's guide promises in every preset.
- **Ashen's own surfaces don't travel.** The GLB route drops the sun, sky, lamps, clouds, mirror finishes, brushed metal,
  skin and hair shading, and people who move (a person is frozen as it stands at the start). The glass bottle loses its
  green body and reads as frosted. Getting these back means rewriting Ashen's shading as Filament materials, which is a
  second renderer to maintain, not "reduced maintenance of custom shaders".
- **What it does well is speed and steadiness.** With Ashen's Film sampling copied (4 subframes, 180° shutter, 4× MSAA),
  a 90-frame `halo` movie took **129 s against Ashen's 365 s** on this CPU-only machine, with **333 MB against 632 MB**
  peak memory, and its specular edges sparkle less. Filament draws fewer effects in that time, so this is not a like-for-like
  speed-up.

| Same frame, 640×360, Film sampling | SSIM to Ashen Film | Ashen's own Standard vs Film, for scale |
| --- | ---: | ---: |
| `person` (a walking figure, plain room) | 0.976 | 0.993 |
| `glass` (bottle, window) | 0.903 | 0.957 |
| `halo` (metal, glowing rings) | 0.817 | 0.922 |
| `start` (gold orb over a mirror lake) | 0.774 | 0.991 |

SSIM says how close the two pictures are, not which is better. The pictures under
[Side by side](#side-by-side) show what the differences are.

Everything here was measured on 27 December 2026 in a 4-CPU Intel Xeon cloud VM with no GPU (Mesa 25.2.8 llvmpipe and
lavapipe). Nothing was measured on a GPU or a Mac. The prototype is on branch `experimental/filament-backend`, which is
not merged and changes no engine file.

## What Filament is, checked

Version evaluated: **v1.82.0** (source tag and Linux and web release assets). Facts below come from the tagged source tree
(`README.md`, `LICENSE`, `CMakeLists.txt`, `libs/gltfio`) and from running it. The project website could not be reached
from this workspace, so the documentation sources in the tree were used instead.

| Claim in the write-up | Checked | Evidence |
| --- | --- | --- |
| Google, C++, Apache 2.0, commercial use allowed | Yes | `LICENSE` is Apache-2.0; README |
| Real-time physically based rendering | Yes | Clustered forward renderer, Cook-Torrance specular, Lambert diffuse (README) |
| Windows, Linux, macOS, Android, iOS, Web | Yes | Release v1.82.0 has assets for all six; the Linux one ran here (see the glibc note) |
| C++, Java and JavaScript APIs | Yes | README; the web release ships `filament.js`, `filament.wasm`, `filament.d.ts` |
| glTF 2.0 and GLB | Yes | Ran with Ashen's exported GLB files; README lists the supported extensions |
| OpenGL, OpenGL ES, Vulkan, Metal, WebGPU, WebGL 2 on the listed platforms | Matches README | OpenGL ES 3.2 on EGL and Vulkan on lavapipe ran here; Metal, WebGPU and WebGL were not run |
| HDR, metal/roughness, clear coat, cloth/sheen, IBL, cascaded shadows, SSAO, SSR, refraction | Yes, as listed | README; SSAO, SSR, cascades, IBL and transmission ran in the prototype |
| Depth of field, bloom, lens flare, colour grading, tone mappers, fog, TAA/FXAA/MSAA, physical camera, dynamic resolution | Yes, as listed | README; bloom, tone mappers, fog, MSAA ran |
| "Glass transparency and refraction" | Screen-space only | Refraction reads the picture behind the glass; no traced paths, no nested glass |
| 21,000+ GitHub stars | Not checked | The GitHub API was not reachable from here |
| Rendering-sample pictures | Exist | `docs/images/samples/` in the tree; README calls `example_ssr.jpg` "Screen-space refraction" |
| Suitability ratings and the comparison with Three.js, UE5, Cycles | Opinion | Not tested; "native path tracing ❌" and "built-in animation editor ❌" for Filament are correct |

What the write-up does not mention and Ashen needs: **Filament has no motion blur** (the prototype averages subframes
itself), **no ray tracing or global illumination** beyond the environment map and screen-space passes, **no volumetric
light** (Ashen's beams in dusty air and smoke), and **no planar mirrors**.

### Two findings from running it

- **The Linux release can't run on most current distributions.** The v1.82.0 `filament-v1.82.0-linux.tgz` tools need
  glibc 2.43 (`GLIBC_2.43 not found` on Ubuntu 24.04, glibc 2.39), and its OpenGL backend there is GLX only, which needs an
  X display. Ashen supports glibc 2.28 and renders on EGL with no display. Headless EGL needs a source build with
  `FILAMENT_SUPPORTS_EGL_ON_LINUX=ON`, which also needs the GLES headers. That build took about an hour of four cores here,
  with clang and libc++ (Filament does not support GCC without an experimental flag). Ashen builds its native code with
  g++ today.
- **gltfio 1.82.0 applies glTF emissive strength twice.** `libs/gltfio/src/AssetLoader.cpp` multiplies `emissiveFactor`
  by `KHR_materials_emissive_strength` and also sets the ubershader's `emissiveStrength`, which
  `libs/gltfio/materials/base.mat.in` multiplies in again, so glow comes out strength² times the colour (25× instead of 5×
  for `halo`'s fire rings). The prototype resets `emissiveStrength` to 1 after loading. This is worth reporting upstream.

### Licence

Filament is Apache-2.0, the same as Ashen's own code (`LICENSE`, `Ashen Core/LICENSE.txt`), so the two can be combined.
Ashen's artwork keeps its separate CC-BY-4.0 terms and is unaffected. The libraries the prototype links are permissive:
meshoptimizer, cgltf, smol-v, robin-map and vkmemalloc (MIT), draco, basisu and SPIRV-Cross (Apache-2.0), zstd (BSD),
zlib, and stb (public domain or MIT). If Ashen ever ships Filament binaries, it must carry Filament's `LICENSE` and the
notices of those libraries; building on the user's machine, as Ashen does for cloth, avoids redistributing binaries.

## What Ashen draws that Filament would have to match

| Ashen (Linux OpenGL Film) | Filament 1.82 | In the prototype |
| --- | --- | --- |
| Sun with soft disk and shadow maps, ambient from a fixed sky hemisphere, sky gradient for reflections | Sun light, cascaded shadows (PCF, VSM, PCSS), IBL with separate SH irradiance and reflection cubemap | Mapped exactly: sun at π × power lux with exposure 1, irradiance SH from Ashen's ambient hemisphere, reflections and background from Ashen's sky gradient |
| Film finish: shoulder above 0.34, then a 2.2 power | Custom tone mappers allowed | Ported as `AshenFilmToneMapper` (`--tonemap ashen`) |
| Four poses over a 180° shutter, jittered | TAA, no motion blur | Subframes at shutter times with sub-pixel offsets, averaged in linear light |
| Metal and glass show the scene (screen passes, planar mirrors; rays in Cinema and Master) | Environment map plus screen-space reflections and refraction | SSR in the `high` look; off-screen and hidden things are missing |
| Procedural clouds and stars | Skybox from a cubemap | Not drawn |
| Lamps, beams in air, smoke | Point and spot lights; no volumetrics | Lamps are not exported to GLB, so not drawn |
| Skin, eyes, hair, cloth and brushed metal shading | Standard, sheen, clear coat, subsurface (approximate) | Plain glTF materials from the export |
| People and cloth re-made every frame | Skinning and morph targets | A person exported to GLB is frozen in its first pose |
| Fog `mix(horizon, colour, exp(-fog × distance))` | Height fog | Density matched, falloff set near zero |

## The prototype

```sh
tools/filament/build.sh                       # Filament 1.82.0 from source (checksummed), then the prototype
./run.sh agent export halo --kind scene       # Ashen's own GLB exporter
.venv-linux/bin/python tools/filament/render.py halo --at 1.5 --size 640x360 --look film
.venv-linux/bin/python tools/filament/bench.py --size 640x360 --repeat 3
.venv-linux/bin/python tools/filament/movie_bench.py halo --size 640x360 --fps 30 --seconds 3
```

- [`tools/filament/ashen_filament.cpp`](../../tools/filament/ashen_filament.cpp) opens Filament with a headless swap chain
  on EGL (`--backend opengl`) or Vulkan, loads the GLB with gltfio, builds the sun and sky from the command line, draws
  each frame as several subframes and writes PPM frames and one line of timings.
- [`tools/filament/render.py`](../../tools/filament/render.py) exports the scene with Ashen's exporter, reads the light from
  the scene file with Ashen's defaults, turns it into Filament's units and axes and writes PNGs and a receipt.
- [`tools/filament/compare.py`](../../tools/filament/compare.py) computes SSIM (Gaussian window, luma and RGB) and PSNR and
  draws the side-by-side sheets; [`bench.py`](../../tools/filament/bench.py) and
  [`movie_bench.py`](../../tools/filament/movie_bench.py) produce the files in [`results/`](results/).
- [`tools/filament/build.sh`](../../tools/filament/build.sh) downloads the v1.82.0 source tarball from GitHub, checks its
  SHA-256 (`820ee296…84da67`), builds the needed Filament libraries with EGL and links the prototype (7.3 MB executable).

The Linux release tarball's SHA-256 was recorded (`3812b82e…bb49b5`) but could not be checked against an upstream
checksum, because Filament's releases publish none and the release page was not reachable here.

The `film` look is the nearest to Ashen's Film preset: 4 subframes, 180° shutter, 4× MSAA, bloom, SSAO with contact
shadows, VSM shadows with cascades over three times the camera distance. `high` adds SSR. A frame of `halo` drawn
through Vulkan on lavapipe matched the OpenGL frame (SSIM 0.994, PSNR 38.7 dB).

## Side by side

Ashen Film on the left, Filament with Ashen's tone curve in the middle, the difference ×4 on the right. Sheets with
Filament's ACES curve are next to these (`*-aces-640x360.webp`).

![start](filament/start-ashen-640x360.webp)
![halo](filament/halo-ashen-640x360.webp)
![glass](filament/glass-ashen-640x360.webp)
![person](filament/person-ashen-640x360.webp)

1080p crops: the chrome orb, and the figure's face and jacket.

![halo crop](filament/halo-1080-crop.webp)
![person crop](filament/person-1080-crop.webp)

Frame 45 of the 90-frame movie, with motion blur on both sides:

![halo movie frame](filament/halo-movie-frame45.webp)

## Numbers

Stills: median of 3 runs at 640×360, one run at 1920×1080. Ashen's time is the `elapsed` its preview reports (drawing
the frame, including scene build); Filament's draw time is the 4 subframes alone, and its start-up is the rest of the
process (engine, GLB load, about 1.5 s of IBL prefiltering on the CPU). Exporting the GLB is extra: 0.1–0.5 s for the
shape scenes, 30 s for `person`. Shader compilation is cached by Mesa across runs on both sides.

| Scene | Size | Ashen Film | Filament draw | Filament start-up | SSIM (Ashen curve) | PSNR | SSIM (ACES) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| start @ 0 s | 640×360 | 1.09 s | 0.54 s | 1.67 s | 0.774 | 20.2 dB | 0.738 |
| halo @ 1.5 s | 640×360 | 4.44 s | 1.45 s | 1.62 s | 0.817 | 20.7 dB | 0.572 |
| glass @ 0.8 s | 640×360 | 1.89 s | 0.97 s | 1.56 s | 0.903 | 21.5 dB | 0.799 |
| person @ 0 s | 640×360 | 2.17 s | 1.19 s | 1.96 s | 0.976 | 28.3 dB | 0.967 |
| halo @ 1.5 s | 1920×1080 | 14.81 s | 5.26 s | 1.91 s | 0.860 | 21.0 dB | 0.591 |
| person @ 0 s | 1920×1080 | 4.09 s | 3.21 s | 2.13 s | 0.980 | 28.1 dB | 0.970 |

Movie, `halo`, 90 frames at 30 fps, 640×360, Film sampling:

| | Wall time | Per frame | Peak memory |
| --- | ---: | ---: | ---: |
| Ashen (`agent render`, H.264 MP4 included) | 365 s | 4.06 s | 632 MB |
| Filament prototype (PNG frames, GLB already exported) | 129 s | 1.43 s | 333 MB |

Frame 45 of the two movies: SSIM 0.815, PSNR 20.7 dB. Raw data: [results/filament-640x360-opengl.json](results/filament-640x360-opengl.json),
[results/filament-1920x1080-opengl.json](results/filament-1920x1080-opengl.json),
[results/filament-movie-halo-640x360.json](results/filament-movie-halo-640x360.json),
[results/filament-vulkan-halo-640x360.json](results/filament-vulkan-halo-640x360.json),
[results/filament-ashen-self-640x360.json](results/filament-ashen-self-640x360.json).

## If Ashen takes it up later

Keep the current renderer the default; Filament would only run when asked (`--renderer filament`, recorded in the
receipt), for JSON scenes, and refuse what it can't draw: Python shots and shader hooks, Cinema and Master, lamps, smoke
and beams, places from pictures.

1. **Hand it meshes, not GLB files.** A small C library loaded with `ctypes`, like `.build/libashen_linux.so`, that takes
   the triangles `mac/studio/flatten.py` already makes for each subframe. That keeps people and cloth moving and avoids the
   export's losses and its 30 s for a figure.
2. **Port the look as Filament materials.** Ashen's skin, hair, brushed metal, mirror coat and glass would need `matc`
   materials with custom shading; clouds and stars a procedural skybox material; lamps become point and spot lights.
3. **Build on first use, pinned.** Like the cloth solver: checksummed source, clang and libc++, about an hour the first
   time, cached in `.build/`. Or ship prebuilt libraries per platform, with Filament's notices.
4. **Measure on GPUs before deciding.** The cases where Filament could pay off, NVIDIA through Vulkan and Apple silicon
   through Metal, could not be run here.

Even with all four, Filament's reflections stay screen-space and environment-map, so `cinema` and `master`, and the
off-screen mirrors of the other presets, would still need Ashen's own path.

## Interactive 3D for a web learning platform

For Studytomy-style lessons (turn, zoom and explore a model in the browser) Filament's web build fits: the v1.82.0 web
release is `filament.wasm` 4.5 MB (1.8 MB gzipped) plus `filament.js` 0.28 MB and TypeScript types, loads glTF/GLB,
and renders with WebGL 2. Ashen's `./run.sh agent export NAME` already writes GLB files it could show. Three.js and
`<model-viewer>` are the usual alternatives for the same job and were not compared here, so the choice there is open. Nothing
was built for Studytomy or Newsis.lk.

## What was not verified

- Any GPU: NVIDIA, AMD or Intel through OpenGL or Vulkan, and Apple silicon through Metal. All timings are CPU
  rasterisers, where Filament's advantage may be larger or smaller than on a GPU.
- The macOS, Windows, Android, iOS and WebGPU builds, and 4K output.
- Filament's TAA, depth of field, lens flare and its own colour grading beyond the tone curve.
- Whether a closer port (custom materials, per-frame meshes) would close the gap; the numbers above are for Ashen's
  GLB export with glTF materials.
