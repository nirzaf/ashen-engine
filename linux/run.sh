#!/bin/bash
# Headless Linux renderer for Ashen. ./run.sh forwards here on Linux.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1-}" in
    -h|--help|help)
        cat <<'HELP'
Ashen for Linux (headless OpenGL through EGL)

  ./run.sh setup                             Install locally and check the OpenGL device
  ./run.sh doctor                            Show the OpenGL device and test shadows
  ./run.sh photo                             Render the arch at full resolution
  ./run.sh full --fps 60 --format mp4        Render an eight-second flight
  ./run.sh preview                           Render a small draft
  ./run.sh compare OLD NEW                   Compare two folders under takes/
  ./run.sh encode takes/NAME                 Make an MP4 from a completed take

Bridge modes include still, preview, photo, gate, crossing and full.
Use ./run.sh full --help for the available camera and output options.

  ./run.sh shot examples/observatory.py       Preview a trusted Python shot
  ./run.sh shot examples/observatory.py render --size 4k --fps 60
  ./run.sh agent guide                       JSON scene and command guide
  ./run.sh agent preview start               Render a data-only scene
  ./run.sh agent capabilities                Probe GL, software codecs and NVENC
  ./run.sh agent preview halo --quality high --at 1.5
  ./run.sh agent render daybreak --size 4k --fps 60 --quality film --codec h264 --resume
  ./run.sh agent serve                       Local MCP over stdio

  ./run.sh core render meridian --output takes/meridian.png
  ./run.sh core sequence mobile --frames 24 --fps 24 --output takes/mobile
  ./run.sh script path/to/my_scene.py
  ./run.sh gallery shot "Take 1"
  ./run.sh gallery scene "Take 2" --film

ASHEN_GL_BACKEND=x11 uses an X display instead of EGL. ASHEN_EGL_DEVICE=N picks
an EGL device. ASHEN_FFMPEG=/path/to/ffmpeg replaces the bundled FFmpeg.
Quality presets: draft, standard, film (default), quick, high, cinema and master.
Movie and sequence codecs: h264, hevc, prores, prores_hq, hdr and png16.
Each take gets its own folder. Paths start at the checkout root. See LINUX.md.
HELP
        exit 0
        ;;
esac
if [[ "$(uname -s)" != "Linux" ]]; then
    echo "linux/run.sh runs on Linux. On a Mac use ./run.sh." >&2
    exit 1
fi
machine=$(uname -m)
case "$machine" in
    x86_64|amd64) binary=(--only-binary :all:) ;;
    aarch64|arm64)
        # moderngl and glcontext ship no aarch64 wheels. Build only those two from
        # their hash-pinned source releases. This needs a C compiler and Python headers.
        binary=(--only-binary pillow --only-binary numpy --only-binary scipy --only-binary imageio-ffmpeg) ;;
    *)
        echo "Ashen for Linux supports x86_64 and aarch64, not $machine." >&2
        exit 1 ;;
esac

env_dir=.venv-linux
python="$env_dir/bin/python"
if [[ ! -x "$python" ]] || ! cmp -s linux.lock "$env_dir/installed.lock"; then
    export PATH="$PATH:$HOME/.local/bin:$HOME/.cargo/bin"
    if ! command -v uv >/dev/null; then
        echo "Install uv from https://docs.astral.sh/uv/ and run this command again." >&2
        exit 1
    fi
    export UV_PYTHON_INSTALL_DIR="$PWD/.python"
    if [[ ! -x "$python" ]]; then
        if [[ -e "$env_dir" ]]; then
            echo "$env_dir is incomplete. Move it aside before retrying setup." >&2
            exit 1
        fi
        # A fixed uv release knows this exact Python even with an older host uv.
        uv tool run --from uv==0.14.0 uv venv --managed-python --python 3.14.11 "$env_dir"
    fi
    uv pip install --python "$python" "${binary[@]}" --require-hashes -r linux.lock
    cp linux.lock "$env_dir/installed.lock"
fi

mkdir -p .build takes
library=.build/libashen_linux.so
sources=(mac/metal/Cloth.cpp mac/metal/Clay.cpp linux/native/bend.cpp)
headers=(linux/native/simd/simd.h linux/native/dispatch/dispatch.h)
flags=(-std=c++17 -O3 -shared -fPIC -pthread -Wno-unknown-pragmas -Ilinux/native)
key=$(printf '%s\n' "${flags[@]}" "$(sha256sum "${sources[@]}" "${headers[@]}")" | sha256sum)
if [[ ! -f "$library" || ! -f .build/linux-compiler.key || "$key" != "$(cat .build/linux-compiler.key)" ]]; then
    cxx=$(command -v g++ || command -v clang++ || true)
    if [[ -z "$cxx" ]]; then
        echo "Install g++ or clang++ to build the native Linux cloth, sculpt and skeletal library." >&2
        exit 1
    fi
    echo "Building the native Linux cloth/sculpt/skeletal library…" >&2
    temporary=$(mktemp -d "$PWD/.build/compile.XXXXXXXX")
    trap 'rm -f "$temporary/libashen_linux.so"; rmdir "$temporary"' EXIT
    "$cxx" "${flags[@]}" "${sources[@]}" -o "$temporary/libashen_linux.so"
    mv "$temporary/libashen_linux.so" "$library"
    rmdir "$temporary"
    trap - EXIT
    printf '%s\n' "$key" > .build/linux-compiler.key
fi
exec "$python" -I -B linux/main.py "$@"
