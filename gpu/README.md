# Ashen Core on NVIDIA GPUs

Run Core 0.1.0rc6 scenes, Python shots or the data-only Studio tools on a CUDA worker. The backend uses [NVIDIA Warp](https://pypi.org/project/warp-lang/1.20.1/) and runs without a desktop or window server. The existing Mac launcher, Bridge and both upstream release trees remain separate.

## Setup on a Linux worker

From the checkout root, use CPython 3.14 and a driver compatible with the installed Warp wheel. Run `nvidia-smi` on the worker first. For movie export, install FFmpeg with libx264 and/or prores_ks on PATH. The checkout needs writable `takes/` and the user needs a writable Warp kernel cache.

```sh
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install --only-binary=:all: --require-hashes -r gpu/requirements.lock
python -m pip check
python -I -B gpu core doctor
python -I -B gpu/test_backend.py
```

The default lock uses the CUDA 13 distribution. For a Linux x86-64 CUDA 12 worker, substitute `gpu/requirements-cu12.lock` in the install command. The latter pins NVIDIA's CUDA 12 wheel and was exercised on a driver 570 RTX 4090. Use a fresh environment when switching wheels. The lock files constrain the platform and Python version by wheel hash.

The first render compiles the kernels. Check that the doctor returns `passed: true`, a CUDA device name and a positive number of changed shadow pixels. The default is `cuda:0`. Use `python -I -B gpu --device cuda:1 core doctor` for a second visible card. If CUDA is missing, the command fails. To test the same kernel on a CPU explicitly, add `--device cpu` before `core`, `agent` or `shot`, or run `python -I -B gpu/test_backend.py --device cpu`.

## Render

```sh
python -I -B gpu agent capabilities
python -I -B gpu agent preview start --at 0.75
python -I -B gpu agent board start
python -I -B gpu agent render start --size 4k --samples 4 --fps 60
python -I -B gpu core render colonnade --output colonnade.png
```

Studio writes a new directory per take. Its JSON receipt records the device, samples, shader hash, dimensions, timing and output path. Use `--codec prores` for an editing copy. FFmpeg encodes on the CPU, so cards without an onboard video encoder can export movies. On a preemptible worker, keep source assets and completed frames off the worker. For resumable ranges of a built-in scene, use `core sequence --help` and select a distinct directory per range. Copy the outputs and check them before stopping an ephemeral worker.

For a trusted local [Python shot](../STUDIO.md#python-shots), use `python -I -B gpu shot takes/my_shot.py board`. The same command with `render --size 4k --fps 60` exports the shot and includes its optional Python score. Local Python files can execute arbitrary code. The MCP stdio command `python -I -B gpu agent serve` only exposes the data tools.

## What runs where

1. The shared Python scene code builds world-space triangles, normals, material parameters and a shadow-caster subset each frame. The camera supplies perspective, clipping and the viewing basis.
2. Warp builds a triangle acceleration structure on the selected device. The ray kernel evaluates direct light, shadow visibility, material highlights, procedural sky, fog and one planar reflection. Choose 1, 2 or 4 spatial samples per pixel. Ray shadows ignore the Metal shadow-map resolution.
3. The renderer returns RGB8 to Studio for image output or streaming through FFmpeg. A higher sample count can soften jagged edges. Detail and realism still depend on geometry, animation, lighting and the shader.

Use the standard SDR preset at all sizes, including 4K. The CLI and MCP expose samples and geometry options for this backend. Use the [Linux OpenGL backend](../LINUX.md#quality) for Film and High, or the Mac launcher for Film, Cinema, Master, MetalFX and HDR. This backend implements its own shading. Metal-specific `COMMON`, `SKY`, `MOVE`, `MATERIAL`, `SURFACE` and `POST` hooks require the Mac or Linux OpenGL launcher. The two renderers can produce different images. Generated characters get plain matte materials, glass draws as a solid surface, area lights fall back to the sun direction, and lamps, smoke and focus are left out. Bridge is outside the CUDA port. Pictures, letters, models, sculptures and [whole films](../FILMS.md) need the Mac, and pictures and films also draw with the Linux OpenGL launcher.

## Validation scope

| GPU | CUDA target | Evidence |
| --- | --- | --- |
| GeForce RTX 4090 | sm_89 | Daytona Spot hardware. Doctor, renderer tests, 4K preview and movie export passed. |
| GeForce RTX 5090 | sm_120 | Kernels compiled. Hardware run pending. |
| A100 | sm_80 | Kernels compiled. Hardware run pending. |
| H100 | sm_90 | Kernels compiled. Hardware run pending. |

For other cloud workers, use the doctor and test suite on the actual device. Architecture compilation alone cannot verify driver compatibility, image quality, available memory or throughput.
