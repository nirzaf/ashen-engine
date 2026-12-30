# Sourced by the package scripts, with the README that goes in as its argument. Every package says which version it is and
# lists what it holds, so that ./run.sh update and the Mac app know what is Ashen's and what somebody added or changed.
# A version sorts after every one it was made from: the latest time in its history, then how many commits that history has.
version="$(TZ=UTC0 git log --format=%cd --date=format-local:%Y.%m.%d.%H%M | LC_ALL=C sort | tail -n 1).$(printf %06d "$(git rev-list --count HEAD)")-$(git rev-parse --short=9 HEAD)"
own=$(mktemp -d "${TMPDIR:-/tmp}/ashen-own.XXXXXXXX")
trap 'rm -rf "$own"' EXIT
printf '%s\n' "$version" > "$own/.ashen-app"
mkdir "$own/all"
paths+=(":(exclude)mac/studio/make_head.py" ":(exclude)mac/studio/make_matter.py")
git archive --format=tar HEAD -- "${paths[@]}" | tar -x -C "$own/all"
python3 -I -B - "$1" "$own/all" <<'END'
import ast, sys
from pathlib import Path
source, root = map(Path, sys.argv[1:])
name = Path("tools/news.txt").read_text().splitlines()[0].strip()
tree = ast.parse((root/"mac/studio/agent.py").read_text())
scenes = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
              and any(isinstance(t, ast.Name) and t.id == "BUILTINS" for t in node.targets))
heading, body = source.read_text().split("\n", 1)
body = body.replace("](" + "../"*len(source.parent.parts), "](")
(root/"README.md").write_text(f"{heading} · {name} · {len(scenes)} built-in scenes\n{body}")
END
sum=(shasum -a 256); ! command -v sha256sum >/dev/null || sum=(sha256sum)
(cd "$own/all" && find * -type f -print0 | LC_ALL=C sort -z | xargs -0 "${sum[@]}") > "$own/.ashen-files"
