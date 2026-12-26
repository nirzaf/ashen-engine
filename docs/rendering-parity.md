# Renderer comparison

The original [Windows rc6 kits](../WINDOWS.md) define the Core and Bridge reference. [Metal Studio](../STUDIO.md) defines the advanced shot workflow. This matrix compares source behavior. A feature listed as implemented can still need a compatible driver, encoder or device. The [verification record](#verification-record) separates observed results from code review. No matched Windows and Mac hardware captures were available for a visual parity claim.

**I** means implemented, **P** partial or approximate, **H** requires a hardware or external encoder probe, and **—** absent in that backend. A combination such as **P/H** describes both constraints.

| Capability | Windows rc6 | macOS Metal | Linux OpenGL | Linux Warp / CUDA |
| --- | --- | --- | --- | --- |
| Original Core scenes | I, reference | I, port | I, rc6 compatibility for plain Core | P, translated materials |
| Figures textured from several photographs | — | I, Metal texture projection | —, rejected | —, rejected |
| Single-picture figures and sculpting | — | I | P, native Linux deformation and shading | — |
| Places from one picture | — | I, Vision finds the outlines | I, outlines drawn by hand | not checked |
| Original Bridge flight | I, reference | I, port | I, unchanged original GL route | — |
| Studio JSON, Python, MCP | — | I | I | P, single shots |
| Metal and GLSL shot hooks | P, original GLSL | I, Metal | P, native GLSL and a Metal subset | —, rejected |
| Character response, hair, eyes, cloth shading | — | I | I, analytical | P, analytical |
| Metalness, roughness, Fresnel | P, original specular | I | I, GGX in deferred lighting | I, advanced kernel |
| Brush, thickness and absorption | — | I | P, mode dependent | P, advanced kernel |
| Off-camera reflections | P, planar | H, Metal rays | I, Ray or planar | I, triangle rays |
| Refraction and internal paths | — | H, traced | P, screen or traced | P, traced |
| Soft key, lamps and emission | P, original key | I | I, maps and sampled rays | P, advanced kernel |
| Shadows beyond the view | I, maps | I, maps and rays | I, maps and rays | I, caster BVH |
| Indirect transport | — | H, sampled GI | P, 1–2 screen or 1–4 world bounces | I, 1–4 diffuse bounces |
| Water and reflected detail | I, planar | I | I, planar and filtered ripples | P, one plane and ray response |
| Fog, dusty beams, smoke, sky | P, kit effects | I | I, analytic and sampled | P, approximations |
| Jitter, lens, focus tracks and cuts | P, Bridge jitter | I | I | I |
| Film, Cinema and Master | — | H, ray presets need Metal support | I, GLSL traversal | H, device support or explicit CPU |
| Draft and High | — | —, separate Quick preset | I | I |
| Native resolution | I | I | I | I |
| Quick preview | — | H, MetalFX | I, spatial upscaling | — |
| MetalFX | — | H | — | — |
| Linear accumulation | P, kit specific | I | I, FP16 surfaces and FP32 sum | I, FP32 |
| Classic SDR and fitted ACES option | P, original output | P, native curve | I | I |
| H.264, HEVC, ProRes | P, original workflow | H, native writers | H, FFmpeg | H, FFmpeg |
| ProRes HQ, RGB16 PNG sequences | — | — in Studio codec list | H | H |
| PQ HEVC with BT.2020 tags | — | H | H | H |
| NVIDIA NVENC | — in kit | — | H | H |
| Up to 120 fps in Studio | — | I | I | I |
| Reuse of static scene data | P | I | I, packed geometry and BVH | I, GPU buffers and refits |
| Adaptive GI and optional denoising | — | P, native filtering | P, edge-aware filter | I, variance stop and spatial filter |
| Estimated allocation budget | — | P, geometry limits | P, base targets and mesh storage | P, estimate plus free CUDA memory |
| Resume an interrupted JSON movie | — | — for single shots | I, local raw checkpoints | I, local raw checkpoints |
| Multi-shot films, titles and fades | — | I | I, SDR compositing | — |

## What to compare

* **Original compatibility.** The [Linux GL host](../linux/lib/ashen_core/renderer.py) detects unmodified Core materials without Studio attributes. The reference pass uses the original light and water response. Bridge continues to run from the kit. Studio shading should be judged against matched Studio frames, separately from this compatibility test.
* **Geometry and lighting.** [Metal](../mac/metal/Core.metal) and its [host](../mac/ashen_core/renderer.py) use native acceleration structures where available. [OpenGL](../linux/core.glsl) uses primary raster visibility, screen-space passes for High and [stackless triangle traversal](../linux/lib/ashen_core/bvh.py) for Cinema and Master. [Warp](../gpu/backend.py) uses its mesh intersection API for primary and secondary rays. Neither Linux implementation assumes RT cores.
* **Surface limits.** GL secondary rays use the triangles packed by [flatten](../mac/studio/flatten.py) with averaged base paint, per-vertex normals, emission and material parameters. They test binary alpha masks at level zero with the base map transform and sampler. They miss GPU-only displacement, color texture detail, soft opacity, hook-defined appearance and participating smoke. GL primary local lamps use shadow maps with a 48-map budget. The key and secondary transport use ray visibility in Ray mode. Screen-space reflections can disappear at edges. Neither Linux path solves nested dielectrics, dispersive caustics or full volumetric multiple scattering. Small emitters and low sample counts can leave grain.
* **Sampling.** The [shared timeline](../mac/studio/render.py) bounds shutter samples at cuts. [Metal presets](../mac/studio/quality.py), [GL presets](../linux/lib/studio/quality.py) and [Warp presets](../gpu/studio_backend.py) resolve backend-specific methods. Sample counts expressed as primary rays, raster MSAA, shutter poses and GI rays have distinct costs. Check the effective plan before comparing times.
* **Delivery.** [Metal encoding](../mac/metal/Encode.mm) and the shared [Linux writer](../linux/encode.py) use different codecs and conversion implementations. [Warp video](../gpu/video.py) delegates to that writer. A tagged HDR file still needs calibrated display review. The filmic curve is an approximation. The SDR paths preserve the engine’s display-referred response.

## Verification record

| Environment | Evidence | Scope |
| --- | --- | --- |
| Original rc6 OpenGL on Linux | [Meridian test](../linux/tests/test_linux.py) launches the untouched Core in a separate interpreter at 2.5 s and 320 × 180 | Mean absolute error under 0.5 of 255. This is a same-driver comparison, independent of Windows-specific behavior. |
| Mesa software GL on Linux | [x86-64](https://github.com/nirzaf/ashen-engine/actions/runs/51663139365/job/159697041909) and [ARM64](https://github.com/nirzaf/ashen-engine/actions/runs/51663139365/job/159697041866) | Unit checks cover hidden emitters, focus, deterministic frames, accumulation, titles, encoding and rejection of unsupported requests. |
| Mesa software GL delivery | [Decoded 4K60 check](https://github.com/nirzaf/ashen-engine/actions/runs/51661917331/job/159693005081) | One second of H.264 High Daybreak, small PNG16 and PQ exports and Cinema and Master stills. |
| NVIDIA EGL | [Matched fixtures](render-benchmarks.md) | Decoded the [one-second 4K60 Film take](professional-export.md#daybreak-cut-and-timing) and inspected its cut. SSIM to an older build measures change. |
| NVIDIA Warp on CUDA | [MX330 validation](../gpu/README.md#validation-scope) with Warp 1.20.1+cu12 | CUDA doctor, 23 tests and a High Glass preview. Cloud cards, CUDA 13 kernels on newer devices and sustained production loads remain unmeasured. |
| Warp on CPU | [23 tests and two Studio renders](https://github.com/nirzaf/ashen-engine/actions/runs/51663139365/job/159697041800) | Same kernel source as CUDA. CPU timings do not predict CUDA performance. |
| Software FFmpeg | [Gradient, color and timing results](professional-export.md) | Includes silence through the muxer. No NVENC measurement here. |

Use [QUALITY.md](../QUALITY.md) for the current evidence and remaining checks. The [rendering guide](cinematic-rendering-guide.md) shows how to reproduce a shot.
