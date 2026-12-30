#!/bin/bash
# Build the Apple Silicon renderer locally. The installed app runs offline.
set -euo pipefail
cd "$(dirname "$0")"
# What this says is another word after each update. A command that notices one begins again.
ASHEN_STARTED=
{ read -r ASHEN_STARTED < .build/engine.lock; } 2>/dev/null || true
export ASHEN_STARTED
# An update that was cut off is finished first, by the Python it brings or the one it has not yet replaced. One that is
# still at work may take that Python away while it starts.
if [[ -f .ashen-next/.ashen-update ]]; then
    for try in 1 2 3 4 5; do
        for python in {.ashen-next/,}.python/cpython/bin/python3.14 .venv-{metal,linux}/bin/python; do
            if [[ -x $python ]]; then break; fi
        done
        "$python" -I -B mac/studio/update.py --finish 3>&2 2>/dev/null >&3 && exec "$BASH" run.sh "$@"
        if [[ $? == 3 ]]; then exit 1; fi
        sleep .3
    done
    echo "An update of this folder was cut off and no Python here can finish it. Open the Ashen app, which can." >&2
    exit 1
fi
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
  ./run.sh app                               Watch every take while it is being drawn, in a Mac app
  ./run.sh show FILE                         Show the person at that app a picture, film, scene or folder
  ./run.sh agent listen                      Wait until the person at that app says something
  ./run.sh update                            Get the newest Ashen. Takes and your own files stay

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
  ./run.sh agent export sam                  Save it as a file for Blender, a game engine or an iPhone
  ./run.sh agent link city                   Work on a scene here and in Blender or Godot at once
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

if [[ "${1-}" == "app" ]]; then
    shift
    # The engine that came with the app has it already. It stays behind whatever the user is doing.
    if [[ $# == 0 && -f .ashen-app ]] && open $([[ -t 1 ]] || echo -g) -b io.github.embwl0x.ashen "$PWD" 2>/dev/null; then exit; fi
    exec ./mac/app/build.sh "$@"
fi

library=.build/ashen.dylib
# Include the compiler flags and the complete list of source files in the key.
# Metal shading language source is compiled at runtime by the system Metal API.
sources=(mac/metal/*.mm mac/metal/*.cpp)
flags=(-std=c++17 -O3 -fobjc-arc -dynamiclib -framework Metal -weak_framework MetalFX -framework Foundation
       -framework Accelerate -framework QuartzCore -framework AVFoundation -framework CoreMedia -framework CoreVideo
       -framework VideoToolbox -framework ImageIO -framework CoreGraphics -framework CoreText -framework CoreFoundation -framework Vision -framework CoreML)
shopt -s nullglob
inputs=("${sources[@]}" mac/metal/*.h mac/metal/*.hpp)
shopt -u nullglob
key=$(printf '%s\n' "${flags[@]}" "$(shasum -a 256 "${inputs[@]}")" | shasum -a 256)

built() {
    [[ -f "$library" && -f .build/compiler.key && "$key" == "$(cat .build/compiler.key)" ]]
}

build() {
    if ! xcrun --find clang++ >/dev/null 2>&1; then
        echo "Install Apple Command Line Tools with xcode-select --install first." >&2
        return 1
    fi
    echo "Building the native Metal renderer…" >&2
    xcrun clang++ "${flags[@]}" "${sources[@]}" -o "$fresh/ashen.dylib"
    mv "$fresh/ashen.dylib" "$library"
    printf '%s\n' "$key" > .build/compiler.key
}

env_dir=.venv-metal
lock=mac-arm64.lock
binary=(--only-binary :all:)
source mac/setup.sh
[[ $command != update ]] || exec "$python" -I -B mac/studio/update.py "${@:2}"
exec "$python" -I -B -X thread_inherit_context=1 mac/main.py "$@"
