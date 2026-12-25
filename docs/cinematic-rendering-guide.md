# Cinematic rendering on Linux

Start with the [Linux checkout](../LINUX.md) or a [Warp worker](../gpu/README.md). Film is the default on OpenGL and at 4K on Warp. For fast blocking use both a small frame and Draft. A named size and a quality preset are independent.

```sh
./run.sh doctor
./run.sh agent capabilities
./run.sh agent preview halo --at 1.5 --size draft --quality draft
./run.sh agent preview halo --at 1.5 --quality high
./run.sh agent preview halo --at 1.5 --quality cinema --size 640x360
./run.sh agent board daybreak --fps 60 --quality film
./run.sh agent render daybreak --size 4k --fps 60 --dry-run
./run.sh agent render daybreak --size 4k --fps 60 --quality film --codec h264 --resume
```

Review the board and the cut before committing to a longer shot. The commands above create silent takes. The CLI prints the file and receipt paths. For Daybreak, run `./run.sh script tools/verify_daybreak.py takes/shot-.../film.mp4` with ffprobe on PATH. It checks decoded presentation timestamps, dimensions, color tags, duration and the location of the biggest change. Inspect `takes/checks/daybreak-cut.png` for blending. The upper row shows frames 28 and 29, the lower row 30 and 31, numbered from zero.

## Choose the lighting

| Preset | OpenGL lighting | Warp lighting | Default shutter | When to use it |
| --- | --- | --- | --- | --- |
| Draft | Raster, 512 px sun cascades, 1 sample | Direct, 1 primary sample | 1 pose | Layout |
| Standard | Raster, usually 4× MSAA | Direct, usually 4 primary samples | 1 pose | Existing shots |
| Film | Raster, linear accumulation | Reflections and transmission | 4 poses at 180° | Movement, fine edges and custom surfaces |
| Quick | Screen GI at 50% per axis, spatial upscaling | Unavailable | 1 pose | Fast lighting previews |
| High | Screen reflections, AO, 4 GI samples | World rays, 4 GI samples | 4 poses at 180° | Materials and contact shadows |
| Cinema | Triangle rays, 8 GI samples, 1 bounce | Triangle rays, 8 GI samples, 1 bounce | 4 poses at 0° | Glass and objects outside the frame |
| Master | Triangle rays, 24 GI samples, 2 bounces | Triangle rays, 24 GI samples, 2 bounces | 8 poses at 0° | Final lighting checks and delivery |

Linux delivers the requested dimensions. On OpenGL, `--scale quality` or `--scale performance` draws internally at 75% or 50% on each axis and upscales before the final grade. Quick uses performance scaling by default. Other presets default to native size. Screen GI relights the scene for a second bounce at eight or more GI samples. A preset supplies defaults. An explicit control changes that part of the preset. Inspect `plan.lighting`, `plan.samples`, `plan.effective_msaa`, `plan.subframes`, `plan.scene_samples` and `plan.encoding` together. A dry run resolves the device and encoder. Actual allocation, shader compilation and scene-specific costs are checked during rendering. The receipt adds elapsed time and device counters.

OpenGL accepts `--lighting raster|reflections|gi|ray`. The two screen modes use one visible depth and normal per pixel. They can miss a reflection behind a surface or outside the view. High smooths indirect light over nearby pixels with similar normals, depth and roughness. Deferred passes including Ray use one raster sample and jitter the view between subframes. Explicit `--samples 2` or `4` in these passes is an error. Increase subframes for smoother silhouettes.

For grain on a receding floor try `--denoise 0.5` with High, Cinema or Master. OpenGL gives extra weight to nearby lighting samples along the same surface and less to depth breaks, changes in roughness and different normals. A strength of 1 can soften a reflection. Zero keeps the original edge-aware resolve. Raster lighting does not have a deferred light buffer to filter.

Ray keeps raster visibility and traces secondary rays through a triangle hierarchy stored in a floating-point texture. This needs OpenGL 4.1 and can be expensive on a software rasterizer. Rays can see off-camera geometry, sample the key and encounter emissive surfaces. Indirect sampling can miss small emitters. Add a finite lamp to light a room predictably. Reflections of a custom surface read the base mesh material. Keep deformation and detailed texture work on the visible surface in mind when reviewing a mirror. See the [backend comparison](rendering-parity.md) for limitations.

```sh
./run.sh agent preview glass --at 0.8 --quality cinema --size 640x360 \
  --subframes 12 --shutter 90 --gi-samples 8 --ray-depth 4 --bounces 2
./run.sh agent preview reverse --at 1.2 --quality film --aperture 12 --subframes 16
./run.sh shot examples/escapement.py preview --quality film --at 1 --aperture 8
./run.sh agent render halo --size full --quality master --shutter 180 --codec prores_hq --dry-run
```

Warp uses `--lighting direct|reflections|gi`. The primary spatial sample count is independent of raster MSAA. Use `--adaptive 0.05` to stop low-variance GI paths early and try `--denoise 0.2` on a noisy frame. Compare fine lines and moving highlights with both set to zero. See [Warp tuning](../gpu/README.md) for memory, drivers and supported scenes.

## Camera and motion

The shutter duration is the angle divided by 360 and then by the playback rate. At 60 fps a 180° shutter covers 1/120 s. Use 0° to isolate spatial aliasing, and add `--shutter 180` to Cinema or Master for motion blur. Each subframe gets a pose and a subpixel offset. The timeline limits shutter samples to the active shot. No previous frame is fed back into the next frame.

Set `--aperture` in millimeters. A positive setting overrides the scene. With zero or no setting, a named subject or `"focus": "auto"` can open the lens per pose, otherwise it stays a pinhole. A positive aperture defaults to eight poses when a count is omitted. Focus is in meters. Each shutter sample uses the explicit override first, then that pose’s scene focus, then the eye-to-target distance. To see a focus pull, leave `--focus` unset. Use the [Reverse example](../examples/reverse.json) to check the focus track and cut. A Python shot can set focus in `s.camera`. Keep focus distances finite and positive.

## Controls and cost

| Option | Range or meaning |
| --- | --- |
| `--size`, `--fps` | Named sizes or exact pixels, supported rates through 120 fps. Check `frame_rates` in capabilities. |
| `--subframes`, `--shutter` | 1–128 and 0–360°. Lens blur and nonzero motion blur need at least two poses. |
| `--samples` | 1, 2 or 4 where supported. Check the device and lighting mode. |
| `--gi-samples`, `--bounces` | 1–64 samples for GI. World GI supports 1–4 diffuse bounces. |
| `--ray-depth` | 1–6 on GL Ray, 1–12 on Warp reflections or GI. |
| `--shadow-size` | 64–8192 texels per side of a GL sun cascade. Actual device texture limits also apply. |
| `--exposure` | −6 to +6 stops. |
| `--bloom`, `--detail` | 0–1. Zero disables the respective operation. |
| `--tone-map` | Classic SDR or `aces` for a fitted filmic response. The latter is an artistic curve, separate from an ACES color-management workflow. |
| `--memory-mb` | Working estimate in MiB. GL checks base targets, uploaded triangles and the ray hierarchy. Reserve extra for mirrors, lamps, pictures, driver allocations, host arrays and the encoder. |

At 4K60, Film evaluates 240 poses per second of movie. Master defaults to 480, each with additional paths. First check at reduced size, then review a short moving section at delivery size. Increase the shadow size only for shadow-map artifacts. For costly geometry compare `--geometry original` with automatic refinement and check `geometry.budget_limited` in the receipt.

## Color and output

Film accumulates in linear light. On GL the working surfaces are FP16 with FP32 summation. Warp keeps FP32 buffers. The SDR path applies exposure, bloom, local contrast, the selected response and fixed spatial dither. Compare flat colors in a lossless frame with Classic and detail and bloom disabled before grading a logo. A scene’s POST hook can change the final appearance. Use OpenGL for GLSL hooks, including the [Studytomy intro](../examples/studytomy/studytomy_intro.py).

Choose `--codec png16` to check RGB16, `prores_hq` for an SDR editing master or `hdr` for HEVC Main 10 BT.2020 PQ. Cinema and Master prefer HDR for movies when available. Choose an explicit codec to lock the format. An explicit SDR curve needs SDR output. Check `fallback_reasons` for automatic choices. The [delivery guide](professional-export.md) covers probes, bitrate, NVENC, color conversion, sequences and restart storage.

## One scene through the API

The JSON CLI and MCP share fields with the shot planner. For example, pipe this request to the local CLI.

```sh
printf '%s\n' '{"action":"render","scene":"halo","quality":"cinema","ray_depth":3,"bounces":2,"size":"640x360","fps":24,"codec":"hevc","dry_run":true}' | ./run.sh agent call
```

For MCP pass the same fields without `action` to `ashen_render`. For a trusted script pass the corresponding flags to `./run.sh shot FILE.py render`. Only a local JSON render accepts `--resume`. Use the same scene, external assets, engine build and arguments when resuming. The writer checks the layout and [checksum](professional-export.md#resume-a-local-scene) of each saved frame and re-encodes valid frames in presentation order. It redraws damaged or unverified frames. A successful run removes the saved pixels.
