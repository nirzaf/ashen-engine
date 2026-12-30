#!/bin/bash
# Package the committed Linux engine without the Bridge artwork or local renders.
set -euo pipefail
cd "$(dirname "$0")/.."
output=${1:?Provide a new .tar.gz path relative to the repo root or an absolute path}
if [[ $output != *.tar.gz || -e "$output" || -L "$output" ]]; then
    echo "Choose a new .tar.gz path." >&2
    exit 1
fi
paths=(
    LICENSE NOTICE run.sh linux.lock mac-arm64.lock linux mac gpu examples LINUX.md AGENTS.md ONBOARDING.md FEATURES.md
    STUDIO.md SOUND.md ASTRA.md CHARACTERS.md QUALITY.md MAC.md llms.txt CONTRIBUTING.md
    FILMS.md PICTURES.md MODELS.md CONNECT.md connect SCULPTING.md MOVEMENT.md PERFORMANCE.md DYNAMICS.md OPTICS.md DIRECTING.md
    docs/{cinematic-rendering-guide,professional-export,render-benchmarks,rendering-parity,release-notes}.md
    tools/{benchmark_linux,benchmark_report,benchmark_export,verify_daybreak}.py
    "Ashen Core" "Ashen Bridge"/{LICENSE.txt,NOTICE,NOTICES.md,CC-BY-4.0.txt}
)
if [[ -n $(git status --porcelain -- docs/engine/linux/README.md "${paths[@]}") ]]; then
    echo "Commit these first. The package holds only what is committed." >&2
    git status --short -- docs/engine/linux/README.md "${paths[@]}" >&2
    exit 1
fi
source tools/package-version.sh docs/engine/linux/README.md
git archive --format=tar.gz --prefix=ashen-engine/ --add-file="$own/all/README.md" --add-file="$own/.ashen-app" --add-file="$own/.ashen-files" \
    --output="$output" HEAD -- "${paths[@]}"
if command -v sha256sum >/dev/null; then sha256sum "$output"; else shasum -a 256 "$output"; fi
