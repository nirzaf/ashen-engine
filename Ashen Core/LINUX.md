# Ashen Core on Linux

Core renders on Linux without changes to the renderer, shaders or scenes. The only difference is how the offscreen OpenGL context is created. On Windows, moderngl opens a hidden window. On Linux that needs an X display, so Core asks for an EGL context instead. EGL works on a desktop, on a headless server, in a container and on Mesa's software rasteriser (llvmpipe) when there is no GPU at all.

These steps are for developers and CI. The Windows kit, its launcher and its source checks are unchanged. SOURCE.sha256 describes the Windows release, so an edited checkout fails `test_first_shot` by design, as CONTRIBUTING.md explains.

## Requirements

- CPython 3.14.10 or later in the 3.14 line, 64-bit, on x86_64 or aarch64.
- An EGL driver with OpenGL 3.3 core, depth textures and four samples. Any recent Mesa qualifies, as do NVIDIA's drivers. On Debian or Ubuntu: `sudo apt-get install libegl1 libgl1-mesa-dri`.
- On aarch64 only: a C compiler and the `libgl-dev` and `libx11-dev` headers, because moderngl and glcontext publish no wheels there.

## Set up

Use a fresh virtual environment inside a copy of the Core folder. windows-build.lock holds only pure-Python wheels (pip, packaging, setuptools, wheel), so it installs unchanged on Linux.

~~~sh
python3.14 -m venv .venv
.venv/bin/python -m pip install --require-hashes -r windows-build.lock
.venv/bin/python -m pip install --require-hashes --only-binary numpy,pillow -r linux-runtime.lock
.venv/bin/python -m pip install --no-deps --no-build-isolation -e .
.venv/bin/ashen doctor
~~~

`ashen doctor` prints the device and `"passed": true`. With no GPU it reports `llvmpipe`.

## Render

~~~sh
.venv/bin/ashen render meridian --output meridian.png
.venv/bin/ashen sequence meridian --frames 48 --output frames
.venv/bin/python -m unittest discover -s tests
~~~

## Choosing the context

| Variable | Effect |
|:--|:--|
| `ASHEN_GL_BACKEND=x11` | Use moderngl's default X11 context, as before this change. Needs a running display. |
| `ASHEN_EGL_DEVICE=1` | Pick an EGL device by index, for machines with more than one GPU. |

Without a usable driver, Core stops with a short message that names the backend and the packages to install.
