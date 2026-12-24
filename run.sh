#!/bin/bash
# Build the Apple Silicon renderer locally. The installed app runs offline.
set -euo pipefail
cd "$(dirname "$0")"
# Linux uses the headless OpenGL renderer in linux/. See LINUX.md.
if [[ "$(uname -s)" == "Linux" ]]; then
    exec ./linux/run.sh "$@"
fi
case "${1-}" in
    -h|--help|help)
        cat <<'HELP'
Ashen for Apple Silicon

  ./run.sh setup                             Install locally and build the Metal library
  ./run.sh agent preview start               Render a data-only scene

Optional Bridge demo (requires the full repository with artwork)
  ./run.sh photo                             Render the arch at full resolution
  ./run.sh full --fps 60 --format mp4        Render an eight-second flight
  ./run.sh preview                           Render a small draft
  ./run.sh compare OLD NEW                   Compare two folders under takes/
  ./run.sh encode takes/NAME                 Make an MP4 from a completed take

Bridge modes include still, preview, photo, gate, crossing and full.
Use ./run.sh full --help for the available camera and output options.

Studio, sound and Core
  ./run.sh shot examples/observatory.py       Preview a trusted Python shot
  ./run.sh shot examples/observatory.py render --size 4k --fps 60
  ./run.sh agent render halo --quality film --size 4k --fps 60
  ./run.sh agent render halo --fps 120       Sample 120 frames per second at full HD
  ./run.sh agent render halo --soundtrack auto
  ./run.sh agent score /path/to/movie.mp4    Add sound without rendering the picture again
  ./run.sh agent sound 3 --cue 1:reveal       Make a 48 kHz stereo WAV
  ./run.sh agent capabilities                Check local render features
  ./run.sh agent describe [ACTION [FIELD]]   List actions or read just the schema you need
  ./run.sh agent describe person             Show body, motion and face controls
  ./run.sh agent describe material transmission
  ./run.sh agent board reverse --quality film
  ./run.sh agent render keyfall --impacts
  ./run.sh agent render dialogue --mix @examples/dialogue.mix.json
  ./run.sh agent call                        Read one JSON request on stdin, write one JSON result
  ./run.sh agent preview halo --quality cinema
  ./run.sh agent film lightkeeper            Make a whole film from a list of shots, with sound and titles
  ./run.sh agent watch movie.mp4             See a whole movie in one picture, with what stands out
  ./run.sh agent bring robot.glb             Bring in a 3D model with its pictures, bones and clips
  ./run.sh agent bring fox                   Turn a drawing or photo into a figure that moves
  ./run.sh agent sculpt sam --start person   Make a person, a creature or anything from scratch
  ./run.sh agent guide                       JSON scene and command guide
  ./run.sh agent board person                Direct a built-in animated character
  ./run.sh agent serve                       Local MCP over stdio

  ./run.sh core render meridian --output takes/meridian.png
  ./run.sh core sequence mobile --frames 24 --fps 24 --output takes/mobile
  ./run.sh script path/to/my_scene.py
  ./run.sh gallery shot "Take 1"
  ./run.sh gallery scene "Take 2" --film

Use a new name for each take. Relative paths start at the checkout root.
HELP
        exit 0
        ;;
esac
if [[ "$(uname -sm)" != "Darwin arm64" ]]; then
    echo "Use a native Apple Silicon terminal on macOS. Disable Rosetta for your terminal." >&2
    exit 1
fi

env_dir=.venv-metal
python="$env_dir/bin/python"
if [[ ! -x "$python" ]] || ! cmp -s mac-arm64.lock "$env_dir/installed.lock"; then
    export PATH="$PATH:$HOME/.local/bin:/opt/homebrew/bin"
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
        # A fixed uv release knows this exact arm64 Python even with older host uv.
        uv tool run --from uv==0.14.0 uv venv --managed-python --python 3.14.11 "$env_dir"
    fi
    uv pip install --python "$python" --only-binary :all: --require-hashes -r mac-arm64.lock
    cp mac-arm64.lock "$env_dir/installed.lock"
fi

mkdir -p .build takes
library=.build/ashen.dylib
# Include the compiler flags and the complete list of source files in the key.
# Metal shading language source is compiled at runtime by the system Metal API.
sources=(mac/metal/*.mm mac/metal/*.cpp)
flags=(-std=c++17 -O3 -fobjc-arc -dynamiclib -framework Metal -weak_framework MetalFX -framework Foundation
       -framework Accelerate -framework QuartzCore -framework AVFoundation -framework CoreMedia -framework CoreVideo
       -framework VideoToolbox -framework ImageIO -framework CoreGraphics -framework CoreText -framework CoreFoundation -framework Vision)
shopt -s nullglob
inputs=("${sources[@]}" mac/metal/*.h mac/metal/*.hpp)
key=$(printf '%s\n' "${flags[@]}" "$(shasum -a 256 "${inputs[@]}")" | shasum -a 256)
if [[ ! -f "$library" || ! -f .build/compiler.key || "$key" != "$(cat .build/compiler.key)" ]]; then
    if ! xcrun --find clang++ >/dev/null 2>&1; then
        echo "Install Apple Command Line Tools with xcode-select --install, then try again." >&2
        exit 1
    fi
    echo "Building the native Metal renderer…" >&2
    temporary=$(mktemp -d "$PWD/.build/compile.XXXXXXXX")
    trap 'rm -f "$temporary/ashen.dylib"; rmdir "$temporary"' EXIT
    xcrun clang++ "${flags[@]}" "${sources[@]}" -o "$temporary/ashen.dylib"
    mv "$temporary/ashen.dylib" "$library"
    rmdir "$temporary"
    trap - EXIT
    printf '%s\n' "$key" > .build/compiler.key
fi
exec "$python" -I -B mac/main.py "$@"
