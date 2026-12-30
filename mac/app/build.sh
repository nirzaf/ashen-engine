#!/bin/bash
# Build Ashen.app from the Swift files beside this script. ./run.sh app builds it when something changed and opens it.
set -euo pipefail
cd "$(dirname "$0")/../.."
app=.build/Ashen.app
key=$(xcrun swiftc --version 2>/dev/null | cat - mac/app/build.sh mac/app/*.swift mac/app/Info.plist mac/app/Resources/* | shasum -a 256)
if [[ ! -d "$app" || "$key" != "$(cat .build/app.key 2>/dev/null)" ]]; then
    if ! xcrun --find swiftc >/dev/null 2>&1; then
        echo "Install Apple Command Line Tools with xcode-select --install, then try again." >&2
        exit 1
    fi
    echo "Building Ashen.app…" >&2
    mkdir -p .build
    new=$(mktemp -d "$PWD/.build/app.XXXXXXXX")
    trap 'rm -rf "$new"' EXIT
    mkdir -p "$new/Ashen.app/Contents/MacOS" "$new/Ashen.app/Contents/Resources"
    xcrun swiftc -O -suppress-warnings -swift-version 5 -target arm64-apple-macos13.0 mac/app/*.swift -o "$new/Ashen.app/Contents/MacOS/Ashen"
    strip -x "$new/Ashen.app/Contents/MacOS/Ashen"
    cp mac/app/Info.plist "$new/Ashen.app/Contents/"
    cp mac/app/Resources/* "$new/Ashen.app/Contents/Resources/"
    codesign --force --sign - "$new/Ashen.app" 2>/dev/null
    rm -rf "$app"
    mv "$new/Ashen.app" "$app"
    printf '%s\n' "$key" > .build/app.key
fi
if [[ "${1-}" == "--build" ]]; then echo "$PWD/$app"; elif [[ -t 1 ]]; then open -a "$PWD/$app" "$PWD"; else open -g -a "$PWD/$app" "$PWD"; fi    # an agent never puts a window over what somebody does
