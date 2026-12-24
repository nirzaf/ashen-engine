#!/bin/bash
# Install a fresh Studio workspace. Never merge into an existing engine.
set -euo pipefail
source_dir="$(cd "$(dirname "$0")" && pwd -P)/ashen-engine"
dest="$HOME/Applications/Ashen Studio Director"
show=1
if [[ $# == 2 && $1 == --destination && $2 == /* && $2 != / ]]; then
    dest="$2"
    show=0
elif [[ $# != 0 ]]; then
    echo 'Usage: Install Ashen.command [--destination /absolute/path/to/new-folder]' >&2
    exit 2
fi

echo "Ashen  /  Studio Director"
echo "Installing to $dest"
echo 'The first setup downloads a private Python environment and builds the Metal renderer.'
export PATH="$PATH:$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin"

if [[ -e "$dest" || -L "$dest" ]]; then
    echo 'This folder already exists. Your files are unchanged.'
    echo 'Use the existing installation or choose a fresh destination. See Start Here.html.'
    exit 1
fi
if [[ "$(uname -sm)" != 'Darwin arm64' ]]; then
    echo 'Use a native Apple Silicon Mac terminal with Rosetta disabled.'
    exit 1
fi
if ! xcode-select -p >/dev/null 2>&1 || ! xcrun --find clang++ >/dev/null 2>&1; then
    echo 'Install the Apple Command Line Tools with xcode-select --install and try again.'
    exit 1
fi
if ! command -v uv >/dev/null; then
    echo 'Install uv first. With Homebrew, run brew install uv. See Start Here.html for other options.'
    exit 1
fi
if [[ ! -x "$source_dir/run.sh" || ! -f "$source_dir/mac-arm64.lock" ]]; then
    echo 'Run this installer next to its original ashen-engine folder on the disk image.'
    exit 1
fi

mkdir -p "$(dirname "$dest")"
mkdir "$dest"
ditto "$source_dir" "$dest"
cd "$dest"
echo 'Setting up the renderer. To resume after a setup error, run the following in Terminal.'
printf 'cd %q && ./run.sh setup && ./run.sh agent preview start\n' "$PWD"
./run.sh setup
echo 'Rendering your first Metal preview…'
preview=$(./run.sh agent preview start)
printf '%s\n' "$preview"
image=$(printf '%s' "$preview" | .venv-metal/bin/python -I -B -c '
import json, sys
from pathlib import Path
result = json.load(sys.stdin)
image = Path(result["file"])
receipt = json.loads(Path(result["receipt"]).read_text())
if not image.is_file() or receipt["device"]["backend"] != "Metal":
    raise SystemExit("Could not confirm a Metal preview. See ONBOARDING.md.")
print(image.resolve())
')
printf '\nReady. Give your agent this folder and your idea.\n%s\n' "$PWD"
if [[ $show == 1 ]]; then
    open "$image" || printf 'Open %s to see your preview.\n' "$image"
fi
