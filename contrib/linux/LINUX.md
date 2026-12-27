# Community-Tested Linux Support (Ashen Core)

> **Status:** Community-tested, not yet officially supported or cross-machine verified by the maintainer.

All Linux helper files live under `contrib/linux/` at the repository root so `Ashen Core/` remains completely untouched (zero added or modified files) for Windows verification and `SOURCE.sha256` integrity checks.

## Quick Linux Run (From Repository Root)

```bash
python3 -m venv .venv-linux
source .venv-linux/bin/activate
pip install -r contrib/linux/linux-requirements.txt

python3 contrib/linux/linux_smoke.py --output-dir /tmp/ashen-linux-smoke
# Headless (no active X11 display):
xvfb-run -a python3 contrib/linux/linux_smoke.py --output-dir /tmp/ashen-linux-smoke
```

> **Python 3.14 users:** You can install the exact upstream pins from `Ashen Core/pyproject.toml` (`numpy==2.5.4`, `moderngl==5.13.0`, `glcontext==3.1.0`, `Pillow==13.0.0`) instead of the Python 3.12 pins in `contrib/linux/linux-requirements.txt`.

Render a still or sequence directly (with `PYTHONDONTWRITEBYTECODE=1` to keep `Ashen Core/` free of `__pycache__` files):

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="Ashen Core/src" python3 -m ashen_core render meridian --time 2.5 --output meridian.png
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="Ashen Core/src" python3 -m ashen_core sequence meridian --frames 120 --fps 24 --width 1280 --height 720 --output frames/
```

## Community-Tested Environments & Results

### 1. Ubuntu 24.04 x86_64 · Python 3.12 (PR author)

| Component | Value |
| --- | --- |
| OS | Ubuntu Linux 24.04 x86_64 |
| Python | 3.12 |
| Graphics Device | Mesa Intel(R) Iris(R) Xe Graphics (TGL GT2) |
| OpenGL Version | `4.6 (Core Profile) Mesa 25.2.8-0ubuntu0.24.04.2` |
| Max Texture / Samples | `16384` / `16` |
| Pinned Dependencies | `numpy==1.26.4`, `moderngl==5.13.0`, `glcontext==3.1.0`, `Pillow==13.0.0` |

Observed results (clean checkout with files under `contrib/linux/`):
- `xvfb-run -a python3 contrib/linux/linux_smoke.py` (exact pinned `linux-requirements.txt`, Mesa `llvmpipe` OpenGL 4.5 headless): `12/12` unit & shadow receiver tests `ok` (`1.555s`), `3/3` ordered tests `ok` (`0.303s`), `meridian` sample still rendered cleanly (`552,357` bytes).
- `Ashen Core/SOURCE.sha256`: `93/93` `OK` with zero extra or modified files in `Ashen Core/`.
- Earlier interactive run (Intel Iris Xe OpenGL 4.6): `12/12` + `3/3` `ok`, and 120-frame `meridian` sequence (`1280×720`, 24 fps) rendered in `~58s` (`~0.48s/frame`), encoded to a `1,949,336`-byte H.264 MP4 (`5.000s`, `ffmpeg -v error -xerror` `DECODE_OK`).

### 2. Omarchy (Arch-based) · Python 3.14.10 (independent report by `@mewset`)

- Hardware / driver: Intel Iris Xe (TGL GT2), Mesa 26.3.1, OpenGL 4.6
- Dependencies: exact `Ashen Core/pyproject.toml` pins (`numpy==2.5.4`, `moderngl==5.13.0`, `glcontext==3.1.0`, `Pillow==13.0.0`)
- Unmodified `main`: `12/12` tests and `3/3` ordered tests pass, `meridian` still renders at `1280×720`
- Bridge rc6 (with `scipy 1.18.1`, via custom launcher skipping Windows integrity audit): 240-frame `1920×1080` full flight in ~6 minutes with no OpenGL errors; frame 143 byte-identical across two runs (not yet compared against a Windows render).

## What Was Not Tested Here

- Windows-specific launcher/setup (`safe_setup.py`, `recover_python.ps1`, `windows-*.lock`)
- `test_first_shot.py` Windows kit integrity assertions
- Cross-OS pixel comparison against a Windows reference render
