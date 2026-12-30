#!/bin/bash
# The last step of a release. All five files go into it under these names, made from one commit in this order:
#   bash tools/package-app.sh FOLDER/Ashen-Mac-Engine.dmg          with SIGN and NOTARY, also makes Ashen-Mac-App.aar
#   bash tools/package-mac.sh FOLDER/Ashen-Mac-Engine.zip
#   bash tools/package-linux.sh FOLDER/Ashen-Linux-Engine.tar.gz
#   bash tools/package-list.sh FOLDER                              makes Ashen-Mac-App.json
# The list is what installed copies read once a day: the version, the checksum of each package, and tools/news.txt with the
# name in its first line and then a line for each thing that is new. Nothing is installed that does not match it.
set -euo pipefail
folder=$(cd "${1:?Provide the folder with the packages}" && pwd -P)
cd "$(dirname "$0")/.."
work=$(mktemp -d "${TMPDIR:-/tmp}/ashen-list.XXXXXXXX")
trap 'hdiutil detach -quiet "$work/disk" 2>/dev/null || true; rm -rf "$work"' EXIT
aa extract -i "$folder/Ashen-Mac-App.aar" -d "$work" -include-path Ashen.app/Contents/Info.plist
version=$(plutil -extract AshenEngine raw "$work/Ashen.app/Contents/Info.plist")
mkdir "$work/disk"
hdiutil attach -quiet -readonly -nobrowse -mountpoint "$work/disk" "$folder/Ashen-Mac-Engine.dmg"
if [[ $version != "$(plutil -extract AshenEngine raw "$work/disk/Ashen.app/Contents/Info.plist")" || $version != "$(unzip -p "$folder/Ashen-Mac-Engine.zip" ashen-engine/.ashen-app)" || $version != "$(tar -xzOf "$folder/Ashen-Linux-Engine.tar.gz" ashen-engine/.ashen-app)" ]]; then
    echo "These packages are not all from one commit." >&2
    exit 1
fi
/usr/bin/python3 - "$version" "$folder" tools/news.txt > "$work/list" <<'END'
import hashlib, json, os, sys
version, folder, news = sys.argv[1:]
name, *lines = [line.strip() for line in open(news, encoding="utf-8") if line.strip()]
def digest(package):
    with open(os.path.join(folder, package), "rb") as file:
        return hashlib.sha256(file.read()).hexdigest()
packages = "Ashen-Mac-App.aar", "Ashen-Mac-Engine.dmg", "Ashen-Mac-Engine.zip", "Ashen-Linux-Engine.tar.gz"
print(json.dumps({"version": version, "name": name, "news": lines,
                  "bytes": {package: os.path.getsize(os.path.join(folder, package)) for package in packages},
                  "sha256": {package: digest(package) for package in packages}}, indent=1))
END
mv "$work/list" "$folder/Ashen-Mac-App.json"
cat "$folder/Ashen-Mac-App.json"
