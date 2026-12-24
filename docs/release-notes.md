# Linux cinematic rendering

Unreleased changes on `feature/linux-cinematic`, started at `112474f` and synced through Studio Figures at `9a4c20b`. Use the [rendering guide](cinematic-rendering-guide.md) and [backend comparison](rendering-parity.md) to choose a renderer. The original rc6 kits and Metal kernels match the synchronized main branch.

## Picture and motion

* OpenGL adds Draft, Cinema and Master. High keeps screen lighting. Cinema and Master trace secondary rays against scene triangles, including off-camera geometry and emissive objects. The key can cast soft ray shadows. The number of diffuse bounces and the specular path depth are independent.
* High and the traced modes share a revised material response for polished and rough metal, brushed finishes, skin, eyes, fibers and cloth. Sampling patterns repeat on a held frame. Edge-aware filtering preserves separation across depth and normal changes. Apply optional `--denoise` to smooth grain on grazing surfaces. Check reflections and exposure again on existing High shots, especially dark metals.
* Each shutter pose resolves focus using the override, the animated scene value or the camera target distance in that order. OpenGL and Warp also follow the per-pose aperture for a named subject or automatic focus. The timeline bounds samples at the current camera cut. Lens and motion samples share an exposure. Cinema and Master start at a zero-degree shutter to keep still detail. Choose a positive shutter angle for motion blur.
* Plain Core renders follow the original rc6 material response. The stricter Meridian check compares against an actual render from the original kit. The Linux Bridge launcher still uses the original rendering code.

## NVIDIA workers

Warp adds Film, High, Cinema and Master, sampled indirect light, configurable path depth, adaptive GI, spatial noise reduction and FP32 accumulation. Unchanged geometry stays on the device. Compatible moving meshes refit their acceleration structure. Device and geometry estimates help identify memory-heavy scenes. The [worker guide](../gpu/README.md) covers optional CUDA 12 and 13 installations, CPU validation and unsupported shots.

## Color and delivery

Linux Studio sends high-precision SDR or linear HDR frames to FFmpeg. Choose H.264 High, HEVC Main 10, ProRes 422 or HQ, BT.2020 PQ HEVC or lossless PNG16 sequences. Use `--crf` or `--bitrate` for H.264 and HEVC. An explicit `--encoder nvenc` needs a successful encoder probe. One background write can overlap rendering. A local JSON movie can keep raw frame checkpoints with `--resume`. See [codec measurements and disk requirements](professional-export.md).

## Compatibility

* Existing Studio scenes, hooks and commands keep their formats. An unsupported explicit request now produces a field error where possible. OpenGL deferred modes use one depth sample. Remove `--samples 4` for High or use `--samples 1` and increase `--subframes`. Warp reports primary rays separately from MSAA.
* Film is the 4K Linux default. Warp keeps Standard for smaller jobs. OpenGL Quick uses spatial upscaling from half size. Other modes default to native size. Select a smaller size for testing, or Draft to lower sampling cost.
* Cinema and Master prefer HDR when available. Select an explicit SDR codec when delivery requires it. Existing SDR workflows can use the Classic response. The optional ACES-inspired curve affects SDR. The HDR path bypasses it.
* Single-shot PNG sequences have no audio track. HDR compositing is limited to supported hard cuts. OpenGL retains partial Metal hook translation and accepts native GLSL. Warp rejects custom shader hooks. MetalFX and the Mac’s import tools remain platform-specific.

The [quality checklist](../QUALITY.md) and [benchmark report](render-benchmarks.md) distinguish measured results from implementation coverage. Review complex glass, high-contrast animated highlights and custom surfaces on the target device before long exports.
