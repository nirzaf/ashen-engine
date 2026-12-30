#!/bin/bash
# Make the Mac DMG: Ashen.app with the committed engine, its own Python and its built renderer inside.
#   bash tools/package-app.sh OUTPUT.dmg
# Beside it goes Ashen-Mac-App.aar, with which an installed app and ./run.sh update get a newer Ashen. tools/package-list.sh
# says how a release is made of this and the other packages.
# Sign it with SIGN="Developer ID Application: …" and have Apple check it with NOTARY=KEYCHAIN_PROFILE.
set -euo pipefail
cd "$(dirname "$0")/.."
output=${1:?Provide a new .dmg path}
if [[ $output != *.dmg || -e "$output" || -L "$output" ]]; then echo 'Choose a new .dmg path.' >&2; exit 1; fi
output="$(cd "$(dirname "$output")" && pwd -P)/$(basename "$output")"
sign=${SIGN:--}
stamp=(--timestamp=none); [[ $sign == - ]] || stamp=(--timestamp --options runtime)
root=$PWD
work=$(cd "$(mktemp -d "${TMPDIR:-/tmp}/ashen-app.XXXXXXXX")" && pwd -P)
trap 'rm -rf "$work"' EXIT

bash tools/package-mac.sh "$work/engine.zip" >/dev/null
unzip -q "$work/engine.zip" -d "$work"
engine="$work/ashen-engine"
version=$(cat "$engine/.ashen-app")
echo "Engine $version" >&2
cd "$engine"

# A Python that runs from wherever the folder is: no virtual environment, only a link beside it.
export UV_PYTHON_INSTALL_DIR="$work/python" MACOSX_DEPLOYMENT_TARGET=13.0
uv() { command uv tool run --quiet --from uv==0.14.0 uv "$@"; }
uv python install --quiet --no-bin 3.14.11
mkdir -p .python .venv-metal/bin
found=$(uv python find --managed-python --no-project 3.14.11)
ditto "$(dirname "$(dirname "$(realpath "$found")")")" .python/cpython
python=.python/cpython/bin/python3.14
rm -f .python/cpython/lib/python3.14/EXTERNALLY-MANAGED
uv pip install --quiet --python "$python" --python-platform aarch64-apple-darwin --only-binary :all: --require-hashes --link-mode copy -r mac-arm64.lock
ln -s "../../$python" .venv-metal/bin/python
cp mac-arm64.lock .venv-metal/installed.lock
(
    cd .python/cpython
    rm -rf share include lib/pkgconfig lib/libpython* lib/tcl* lib/tk* lib/itcl* lib/thread* lib/libtcl* lib/libtk* lib/python3.14/{idlelib,tkinter,turtledemo,ensurepip,test,config-3.14*} \
        lib/python3.14/turtle.py lib/python3.14/lib-dynload/_tkinter* lib/python3.14/site-packages/{pip,pip-*}
    find lib/python3.14/site-packages -type d \( -name tests -o -name include \) -prune -exec rm -rf {} +
    find lib/python3.14 -name '*.pyi' -delete
    find lib -name __pycache__ -type d -prune -exec rm -rf {} +
    find bin -mindepth 1 ! -name 'python3.14' -delete
    sed -i '' "s|$work|/ashen|g" lib/python3.14/_sysconfig*.py lib/python3.14/_sysconfig*.json 2>/dev/null || true
    # Compiled once here, so the first picture does not wait for it.
    ./bin/python3.14 -I -B -m compileall -q -f -j 0 --invalidation-mode unchecked-hash lib/python3.14 || true
)
./run.sh setup >&2
library=.build/ashen.dylib
install_name_tool -id @rpath/ashen.dylib "$library" 2>/dev/null

./run.sh app --build >/dev/null
app="$work/disk/Ashen.app"
mkdir "$work/disk"
mv .build/Ashen.app "$app"
rm -f .build/app.key
rm -rf takes

# Nothing of the Mac this was made on goes along.
if grep -rlaF -e "$HOME" -e "$work" -e "$USER" . "$app"; then echo 'These files name this Mac.' >&2; exit 1; fi
find . "$app" -type f \( -name '*.so' -o -name '*.dylib' -o -perm +111 \) -print0 | xargs -0 file | sed -n '/Mach-O/{s/ (for architecture.*//;s/:.*//;p;}' | sort -u > "$work/code"
while read -r file; do
    if [[ $(vtool -show-build "$file" | awk '/minos|^ *version/ {print $2; exit}' | cut -d. -f1) -gt 13 ]]; then echo "$file needs a newer macOS than 13." >&2; exit 1; fi
done < "$work/code"

grep -v -e "$app" -e '/bin/python3.14$' "$work/code" | tr '\n' '\0' | xargs -0 -n 12 -P 6 codesign --force --sign "$sign" "${stamp[@]}" 2>/dev/null
codesign --force --sign "$sign" "${stamp[@]}" --entitlements "$root/tools/dmg/python.entitlements" "$python" 2>/dev/null
.venv-metal/bin/python -I -B -c 'import numpy, scipy.spatial, PIL.Image, ctypes, os; ctypes.CDLL(os.path.abspath(".build/ashen.dylib"))'

aa archive -a lzma -d "$engine" -o "$app/Contents/Resources/Engine.aar"
plist="$app/Contents/Info.plist"
plutil -insert AshenEngine -string "$version" "$plist"
plutil -insert AshenName -string "$(sed -n 1p "$root/tools/news.txt")" "$plist"
plutil -replace CFBundleVersion -string "$(git -C "$root" rev-list --count HEAD)" "$plist"
codesign --force --sign "$sign" "${stamp[@]}" "$app"
codesign --verify --strict "$app"

check() { xcrun notarytool submit "$1" --keychain-profile "$NOTARY" --wait >&2; }
if [[ -n ${NOTARY-} ]]; then
    ditto -c -k --keepParent "$app" "$work/app.zip"
    check "$work/app.zip"
    xcrun stapler staple "$app" >&2
fi
# What the app fetches when it updates itself. It goes into the release beside the DMG.
aa archive -a lz4 -d "$work/disk" -o "$(dirname "$output")/Ashen-Mac-App.aar"

command uv tool run --quiet --from dmgbuild==2.0.0 dmgbuild -s "$root/tools/dmg/layout.py" -D app="$app" -D art="$root/tools/dmg" Ashen "$output" >&2
if [[ $sign != - ]]; then codesign --force --sign "$sign" --timestamp "$output"; fi
if [[ -n ${NOTARY-} ]]; then
    check "$output"
    xcrun stapler staple "$output" >&2
fi
shasum -a 256 "$output"
