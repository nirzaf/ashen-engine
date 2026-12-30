# Ashen Core and Studio on NVIDIA GPUs

Use [NVIDIA Warp](https://pypi.org/project/warp-lang/1.20.1/) for native-resolution triangle rays without a window server. The same kernels also run on an explicitly selected CPU. For custom GLSL hooks or Bridge use the [Linux OpenGL launcher](../LINUX.md).

Use Warp for single shots with plain geometry. For a detailed city, imported model, sculpture, solid letters, picture, weather, volumes, waves, multiple suns or moons, layered mist, custom shaders or a [film of several shots](../FILMS.md), choose [Linux OpenGL](../LINUX.md) or Mac Metal. Figures made from pictures need one of those two as well. Bridge needs the full repository and the platform launcher.

## Setup on a Linux worker

The [Linux engine package](../LINUX.md#set-up) includes this backend. From the checkout root, use CPython 3.14 and a driver compatible with the installed Warp wheel. Run `nvidia-smi` on the worker first. For movie export, install FFmpeg with libx264 and/or prores_ks on PATH, or name its file in `ASHEN_FFMPEG`. The checkout needs writable `takes/` and the user needs a writable Warp kernel cache.

The default lock uses the CUDA 13 distribution. For a Linux x86-64 CUDA 12 worker, substitute `gpu/requirements-cu12.lock` in the install command. The latter pins NVIDIA's CUDA 12 wheel and was exercised on a driver 570 RTX 4090. Use a fresh environment when switching wheels. The lock files constrain the platform and Python version by wheel hash.

```sh
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install --only-binary=:all: --require-hashes -r gpu/requirements.lock
python -m pip check
python -I -B gpu core doctor
python -I -B gpu agent capabilities
python -I -B gpu/test_backend.py
```

The default lock uses CUDA 13. For CUDA 12 on Linux x86-64 use `gpu/requirements-cu12.lock` in a fresh environment. Use the CUDA 12 wheel for older architectures such as the sm_61 MX330. The lock files constrain platform and Python version by wheel hash.

The first render compiles the kernels. Check that the doctor returns `passed: true`, a CUDA device name and a positive number of changed shadow pixels. The default is `cuda:0`. Choose a second visible card with `python -I -B gpu --device cuda:1 core doctor`. An unavailable CUDA device is an error. To test on CPU, add `--device cpu` before `core`, `agent` or `shot`, or run `python -I -B gpu/test_backend.py --device cpu`.
After an interrupted update the GPU launcher checks for unfinished work before loading the renderer.

The first render compiles the kernels. Check that the doctor returns `passed: true`, a CUDA device name and a `shadow_changed_pixels` count above eight. The default is `cuda:0`. Use `python -I -B gpu --device cuda:1 core doctor` for a second visible card. If CUDA is missing, the command fails. To test the same kernel on a CPU explicitly, add `--device cpu` before `core`, `agent` or `shot`, or run `python -I -B gpu/test_backend.py --device cpu`.

## Choose a look

```sh
python -I -B gpu agent preview glass --at 0.8 --quality high --size draft
python -I -B gpu agent preview halo --at 1.5 --quality cinema --aperture 8
python -I -B gpu agent board reverse --quality film --fps 60
python -I -B gpu agent render daybreak --size 4k --fps 60 --dry-run
python -I -B gpu agent render daybreak --quality high --size full --codec hevc --crf 16 --resume
python -I -B gpu core render colonnade --output colonnade.png
```

| Preset | Shutter samples | Specular or transmission depth | Diffuse paths per primary sample | Default movie |
| --- | ---: | ---: | ---: | --- |
| Draft | 1 | Core planar mirror | 0 | H.264 SDR |
| Standard | 1 | Core planar mirror | 0 | H.264 SDR |
| Film | 4 at 180° | 3 | 0 | H.264 SDR |
| High | 4 at 180° | 4 | 4 × 1 bounce | H.264 SDR |
| Cinema | 4 at 0° | 5 | 8 × 1 bounce | HEVC PQ if available |
| Master | 8 at 0° | 6 | 24 × 2 bounces | HEVC PQ if available |

Standard is the default below 4K. Film is automatic at 4K. Draft traces one primary ray per pixel. Standard normally traces four, or one at draft size. Other presets normally use one jittered primary ray per shutter sample. `--samples 1|2|4` selects spatial samples. Warp has no raster MSAA stage. Effective MSAA is one in receipts. All presets use full output resolution.

Use `--lighting direct|reflections|gi` to override lighting. The advanced ray kernel supports anisotropic GGX highlights, Fresnel reflection, traced glass with an index of 1.5, thickness-limited absorption, emissive geometry, area keys and up to 64 local lamps. A finite light samples a different position on each shutter step. Skin, eyes, hair, fabric, smoke shells and water use approximations. Film samples the sky at fixed cloud strata and filters star cores by pixel size.

* `--subframes` selects 1–128 full poses and `--shutter` selects 0–360°. Add `--shutter 180` to Cinema or Master for motion blur. The shared timeline bounds samples at cuts, without history blending. An open aperture in mm defaults to eight samples. Explicit focus in metres takes priority over the animated scene focus, then camera target distance. The renderer reads focus at every shutter sample.
* `--ray-depth` controls 1–12 specular or glass segments beyond the primary hit. With GI, use `--gi-samples` from 1 to 64 and `--bounces` from 1 to 4. Diffuse paths gather incident light, including emissive hits. `--adaptive 0.05` lets paths stop after at least four samples once estimated luminance error is low enough. Zero uses the entire requested count. `--denoise` blends in a spatial, color-aware filter from 0 to 1.
* `--tone-map classic|aces` selects the SDR response. Exposure is in stops. `--bloom` and `--detail` run on the linear image. HDR skips SDR tone mapping. Static pixel dither follows the SDR curve.
* The CLI, JSON requests, trusted Python shots and MCP share these render settings. MCP uses underscores, for example `ray_depth`. Inspect with `python -I -B gpu agent describe render`. Only the local CLI executes scripts. Review a trusted [Python shot](../STUDIO.md#python-shots) before executing `python -I -B gpu shot path/to/shot.py preview`.

## Memory and delivery

The CPU assembles world-space triangles once per changing pose. Warp builds a linear bounding volume hierarchy (BVH) on CUDA, or a surface-area hierarchy on CPU. Static Studio scenes keep geometry and acceleration data on the device across shutter samples and frames. Compatible moving geometry reuses allocations and refits the hierarchy. A separate caster BVH is necessary only for a subset. Warp caches compiled kernels. Intermediate light and film accumulation stay FP32 on the selected device.

`--memory-mb` sets an estimated device working-set budget in MiB. CUDA also checks 90% of the free memory reported at renderer creation. The estimate includes frame buffers, geometry and acceleration scratch space. Driver, compiler and host allocations are separate. A job over budget stops with a size estimate. Lower resolution or simplify geometry explicitly. The decision is made when the renderer sees a pose, so a dry run cannot confirm that a scene fits.

Previews are RGB8. Studio exports SDR through RGB16 and HDR through scene-linear FP32. The shared [Linux encoder](../linux/encode.py) converts HDR to BT.2020 PQ, takes an asynchronous frame copy for FFmpeg and checks the requested encoder. Choose `h264`, `hevc` (Main 10 SDR), `prores`, `prores_hq`, `hdr` or `png16`. Capabilities list available software and NVENC encoders separately. Use `--encoder nvenc` only for supported combinations. Choose `--crf` or `--bitrate` in bits per second for H.264 and HEVC.

For local JSON movies, use `--resume` on the first run and repeat the identical command after interruption. Keep scene inputs, assets and rendering code unchanged. Completed raw frames remain in `.build/checkpoints/` until successful export. Budget six bytes per pixel per frame for SDR or twelve for HDR, plus filesystem overhead. Studio writes a new take with settings and a receipt. Look at `plan` for effective settings and fallback reasons, and `device` for estimated memory, geometry packs, refits and reuses.

## Scope

The simple direct-light Core path retains its earlier appearance, including plain generated materials and one optional water reflection. Use Film or higher for Studio optics and lamps. Ray shadows have no shadow-map resolution. A single inside/outside state tracks glass, so nested media and caustics remain approximate. The reflection component at a glass boundary uses the sky. GI clamps bright path outliers, which can reduce energy from small high-intensity emitters. Lamp shafts and smoke are approximations. Denoising can soften texture and the appearance differs from Metal and OpenGL.

The Warp backend does not render Bridge, textured geometry, Metal or GLSL shot hooks, MetalFX or [whole films](../FILMS.md). Use the corresponding native launcher. Check a short take on each cloud or consumer device before scheduling a long render. Compilation alone does not verify image quality, usable memory or throughput.

## Reusing geometry

When Studio marks a shot's geometry and materials as static, Warp keeps the meshes, normals and materials on the selected device while the camera and lighting change. Changing shadow mode or switching to a different scene releases the previous cache. Closing the renderer releases it too. Ordinary Core scenes and changing poses are packed on every frame.

For material tracks on plain Studio meshes, Warp can keep the geometry and refresh just the material rows. This requires identical read-only position and normal arrays, placement, draw order and shadow membership. A change to any of these rebuilds the scene. A swarm can animate per-copy colors, emission and finish while its read-only source mesh and each copy’s placement and normal transform stay fixed. The renderer snapshots 21 floats per copy for these comparisons and rebuilds when the count changes. Indexed meshes and meshes with per-vertex materials use the full packing path when their scene is animated.

## Validation scope

| GPU | CUDA target | Evidence |
| --- | --- | --- |
| GeForce MX330 | sm_61 | Linux driver 580.196.07 with the CUDA 12 wheel. Doctor, renderer tests and a 320 × 180 camera move passed. |
| GeForce RTX 4090 | sm_89 | Doctor, renderer tests, 4K preview and movie export passed. |
| GeForce RTX 5090 | sm_120 | Kernels compiled only. |
| A100 | sm_80 | Kernels compiled only. |
| H100 | sm_90 | Kernels compiled only. |

Linux CUDA checks at `965619e` used a 2 GiB GeForce MX330 (sm_61), CPython 3.14.11 and Warp 1.20.1+cu12. Core doctor passed with 2,024 changed shadow pixels. All 23 tests passed on `cuda:0` in 1.501 s with compiled kernels.

```sh
python -I -B gpu --device cuda:0 agent preview glass --at 0.8 --quality high --size 320x180
python -I -B gpu --device cuda:0 core doctor
python -I -B gpu/test_backend.py --device cuda:0
```

The High preview took 36.501 s including first compilation. Its receipt recorded 34,140 triangles, four subframes, three BVH refits, four GI samples per primary ray, depth four and no fallback. In the earlier CPU Standard preview at the same camera, time and size, the bottle was opaque. The CUDA preview shows the window bars through tinted glass and a floor reflection. Fine grain remains visible on the cap and floor. The changed preset and device make this a visual comparison only. CUDA 4K throughput, NVENC and sustained thermals remain unverified.

On Ubuntu 24.04, [the CPU job for b36052e](https://github.com/nirzaf/ashen-engine/actions/runs/51660609517/job/159688642336) passed 23 tests with the pinned environment. The tests cover per-pose focus, refits, glass absorption, lamps, GI, FP32 highlights, RGB16 output, memory rejection, dependency failures, movie colour and matched Python and MCP plans. The job also rendered a person preview and a 29-frame Keyfall movie.

Earlier Standard-only checks covered the RTX 4090 (sm_89, driver 570) on Daytona Spot hardware, including doctor, renderer tests, 4K preview and movie export. Older kernels compiled for the RTX 5090 (sm_120), A100 (sm_80) and H100 (sm_90). Those checks do not establish support or performance for the new film kernel.
