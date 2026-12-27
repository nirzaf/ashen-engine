#!/bin/bash
# Install one pinned FTLC release into a folder of its own, checked against the SHA-256 that release publishes.
# Only for the native benchmarks in this folder: the engine never needs FTLC. See docs/performance/ftlc-evaluation.md.
#
#   tools/native-bench/install-ftlc.sh [DIR]      default DIR: ~/.local/opt/ftlc-0.4.26
#   export PATH="DIR/bin:$PATH"
#   rm -rf DIR ~/.cache/ftlc                       removes it again
set -euo pipefail
version=0.4.26
dir=${1:-$HOME/.local/opt/ftlc-$version}
case "$(uname -s)-$(uname -m)" in
    Linux-x86_64) asset=ftlc-x64-linux sum=35bc9b7788f7ef1c1d06a6cd2fb5c19b9ebf605885cfb7be2b5abb9445e9a61c ;;
    Linux-aarch64) asset=ftlc-a64-linux sum=8f9d91d1361ac087a22708c7f34c2d886e1523bbcd4591fc4cd0957515cac951 ;;
    Darwin-arm64) asset=ftlc-a64-macos sum=e1c5d3385ac5a2ac3e589fbabc048acde71d1a9089a94a24690cc3683ada1266 ;;
    *) echo "FTLC $version publishes no binary for $(uname -s) $(uname -m)." >&2; exit 1 ;;
esac
mkdir -p "$dir/bin"
temporary=$(mktemp "$dir/bin/.ftlc.XXXXXX")
trap 'rm -f "$temporary"' EXIT
curl -fsSL -o "$temporary" "https://github.com/rysana-os/ftlc/releases/download/$version/$asset"
if command -v sha256sum >/dev/null; then got=$(sha256sum "$temporary" | cut -c1-64); else got=$(shasum -a 256 "$temporary" | cut -c1-64); fi
if [[ "$got" != "$sum" ]]; then
    echo "The download's SHA-256 is $got, not the published $sum. Nothing was installed." >&2
    exit 1
fi
chmod 755 "$temporary"
mv "$temporary" "$dir/bin/ftlc"
trap - EXIT
"$dir/bin/ftlc" --version
echo "Installed in $dir/bin. Add it to PATH for this shell: export PATH=\"$dir/bin:\$PATH\""
