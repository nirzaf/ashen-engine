#!/bin/bash
# Package the committed Mac engine without demo media or local renders.
set -euo pipefail
cd "$(dirname "$0")/.."
output=${1:?Provide a new ZIP path relative to the repo root or an absolute path}
if [[ -e "$output" || -L "$output" ]]; then
    echo "Choose a new ZIP path." >&2
    exit 1
fi
paths=(
    LICENSE NOTICE run.sh mac-arm64.lock mac linux/lib/media.py examples AGENTS.md ONBOARDING.md FEATURES.md
    STUDIO.md SOUND.md ASTRA.md CHARACTERS.md QUALITY.md MAC.md llms.txt CONTRIBUTING.md
    FILMS.md PICTURES.md MODELS.md CONNECT.md connect SCULPTING.md MOVEMENT.md PERFORMANCE.md DYNAMICS.md OPTICS.md DIRECTING.md
    "Ashen Core"/{API.md,SOURCE.sha256,WHAT_CAN_I_DO.md,shot.py,scene.py,gallery.py,watch.py}
    "Ashen Core/src/ashen_core"/{scene.py,geometry.py,output.py,examples}
    "Ashen Core"/{LICENSE.txt,NOTICE,NOTICES.md,CC-BY-4.0.txt}
    "Ashen Bridge"/{LICENSE.txt,NOTICE,NOTICES.md,CC-BY-4.0.txt}
)
if [[ -n $(git status --porcelain -- docs/engine/README.md "${paths[@]}") ]]; then
    echo "Commit these first. The package holds only what is committed." >&2
    git status --short -- docs/engine/README.md "${paths[@]}" >&2
    exit 1
fi
source tools/package-version.sh docs/engine/README.md
git archive --format=zip --prefix=ashen-engine/ --add-file="$own/all/README.md" --add-file="$own/.ashen-app" --add-file="$own/.ashen-files" \
    --output="$output" HEAD -- "${paths[@]}"
shasum -a 256 "$output"
