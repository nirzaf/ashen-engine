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
  ./run.sh update                            Get the newest Ashen. Takes and your own files stay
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
        binary=(--only-binary pillow --only-binary numpy --only-binary scipy --only-binary imageio-ffmpeg
                --only-binary uharfbuzz --only-binary shapely) ;;
    *)
        echo "Ashen for Linux supports x86_64 and aarch64, not $machine." >&2
        exit 1 ;;
esac

env_dir=.venv-linux
library=.build/libashen_linux.so
sources=(mac/metal/Cloth.cpp mac/metal/Clay.cpp linux/native/bend.cpp linux/native/picture.cpp)
headers=(linux/native/simd/simd.h linux/native/dispatch/dispatch.h)
flags=(-std=c++17 -O3 -shared -fPIC -pthread -Wno-unknown-pragmas -Ilinux/native)
# ASHEN_CXX picks the compiler for the native library: auto or default (g++, else clang++, as always), gcc,
# clang, ftlc, or a compiler's path. A choice that is missing or cannot build the shared library falls back to
# the default with a note. FTLC writes static executables only, so it always falls back here; see
# docs/performance/ftlc-evaluation.md.
chosen_compiler() {
    case "${ASHEN_CXX:-auto}" in
        auto|default) ;;
        gcc|g++) command -v g++ || true ;;
        clang|clang++) command -v clang++ || true ;;
        *) command -v "$ASHEN_CXX" || true ;;
    esac
}
native_key() {
    local choice=
    [[ "${ASHEN_CXX:-auto}" == auto || "${ASHEN_CXX:-}" == default ]] || choice="compiler=$ASHEN_CXX"
    printf '%s\n' "${flags[@]}" ${choice:+"$choice"} "$(sha256sum "${sources[@]}" "${headers[@]}")" | sha256sum
}
built() {
    [[ -f "$library" && "$(native_key)" == "$(cat .build/linux-compiler.key 2>/dev/null)" ]]
}
build() {
    local cxx default temporary errors
    default=$(command -v g++ || command -v clang++ || true)
    cxx=$(chosen_compiler)
    temporary="$PWD/$fresh/libashen_linux.so"
    errors="$PWD/$fresh/compiler.log"
    if [[ -z "$cxx" && "${ASHEN_CXX:-auto}" != auto && "$ASHEN_CXX" != default ]]; then
        echo "ASHEN_CXX=$ASHEN_CXX was not found. Using the default compiler." >&2
    fi
    if [[ -z "$cxx" && -z "$default" ]]; then
        echo "Install g++ or clang++ to build the native Linux cloth, sculpt and skeletal library." >&2
        return 1
    fi
    echo "Building the native Linux cloth/sculpt/skeletal library…" >&2
    if [[ -n "$cxx" ]] && ! "$cxx" "${flags[@]}" "${sources[@]}" -o "$temporary" 2>"$errors"; then
        echo "ASHEN_CXX=$ASHEN_CXX could not build the shared library: $(grep -m1 -i error "$errors" || head -n1 "$errors")" >&2
        [[ -n "$default" ]] || return 1
        echo "Building with ${default##*/} instead." >&2
        cxx=
    elif [[ -n "$cxx" ]]; then
        cat "$errors" >&2
    fi
    if [[ -z "$cxx" ]]; then
        cxx=$default
        "$cxx" "${flags[@]}" "${sources[@]}" -o "$temporary"
    fi
    mv "$temporary" "$library"
    "$cxx" --version 2>/dev/null | head -n1 > .build/linux-compiler.used || true
    native_key > .build/linux-compiler.key
}
lock=linux.lock
source mac/setup.sh
[[ $command != update ]] || exec "$python" -I -B mac/studio/update.py "${@:2}"
exec "$python" -I -B linux/main.py "$@"
