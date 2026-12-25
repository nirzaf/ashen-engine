# Sourced by run.sh and linux/run.sh. They name the environment, its lock file and `binary`, how to take the packages,
# and say in `built` and `build` what else has to be there.
# The environment is a whole Python with the packages in it. It does not depend on where it is, so the folder can be
# moved, renamed or copied. It is made in .build/setup and put in place when it is complete.
version=3.14.11
python="$env_dir/bin/python"
fresh=.build/setup

environment_ready() {
    # `./run.sh setup` also opens the packages, so that it can repair a damaged environment.
    local check="import sys; sys.exit(sys.version.split()[0] != '$version')" how=-IBS
    if [[ $command == setup ]]; then check="import numpy, scipy.signal, PIL.Image; $check" how=-IB; fi
    cmp -s "$lock" "$env_dir/installed.lock" && { "$python" $how -c "$check"; } >/dev/null 2>&1
}

pinned() {  # A fixed uv release knows this exact Python even with an older host uv.
    uv tool run $offline --from uv==0.14.0 uv "$@" $offline
}

make_environment() {
    rm -rf "$fresh/python"
    UV_PYTHON_INSTALL_DIR="$PWD/$fresh/python" UV_PYTHON_CACHE_DIR="$archives" \
        pinned python install --no-bin "$version" || return
    local new
    new=$(echo "$fresh/python/cpython-$version"-*)
    pinned pip install --python "$new/bin/python" --break-system-packages "${binary[@]}" --require-hashes -r "$lock" || return
    # Compiled once here, or each command would do it again: half a second and more every time.
    "$new/bin/python" -IBS -m compileall -q -j 0 -s "$new" -p "$env_dir" -x '/(test|tests|idlelib|lib2to3)/' "$new/lib" >/dev/null 2>&1 || true
    cp "$lock" "$new/installed.lock" || return
    rm -rf "$env_dir" && mv "$new" "$env_dir" || return
    # Older versions kept Python in .python. Remove it when no environment here starts from it.
    if [[ ! -L .python && "$(readlink .venv-metal/bin/python .venv-linux/bin/python)" != *.python/* ]]; then
        rm -rf .python/cpython* .python/.temp .python/.lock .python/.gitignore
        rmdir .python 2>/dev/null
    fi
    return 0
}

install_environment() {
    if [[ -L "$env_dir" ]]; then
        echo "$env_dir is a link to $(readlink "$env_dir"), which does not fit this version of Ashen. Delete the link and try again." >&2
        return 1
    fi
    export PATH="$PATH:$HOME/.local/bin:$HOME/.cargo/bin:/opt/homebrew/bin"
    if ! command -v uv >/dev/null; then
        echo "Install uv from https://docs.astral.sh/uv/ first." >&2
        return 1
    fi
    echo "Setting up Python and its packages in this folder…" >&2
    # The download of Python is kept for the next folder.
    local archive archives="${XDG_CACHE_HOME:-$HOME/.cache}/ashen/python"
    for archive in "$archives"/*.gz; do  # A damaged download would stop every setup on this computer.
        [[ ! -f "$archive" ]] || gzip -t "$archive" 2>/dev/null || rm -f "$archive"
    done
    # What this computer already has is enough for a second folder, also without internet.
    offline=--offline
    make_environment 2>/dev/null && return
    offline=
    make_environment || return
}

lock_folder() {  # The lock is on file 9 and ends with this script, however it ends. -n does not wait.
    if command -v flock >/dev/null; then
        flock "$@" 9
    else
        perl -e 'use Fcntl ":flock"; open my $f, ">&=", 9; exit !flock $f, LOCK_EX | (@ARGV ? LOCK_NB : 0)' -- "$@"
    fi 2>/dev/null
}

unfinished() {
    local status=$? free
    [[ $status != 0 ]] || return 0
    free=$(df -Pk . | awk 'END {print int($4 / 1024)}')
    rm -rf "$fresh"
    echo "Setup did not finish. Fix what it says above, then run the same command again." >&2
    if ((free < 450)); then
        echo "This disk has only $free MB free. The first setup needs about 450 MB." >&2
    fi
}

updated() {
    local now=
    { read -r now < .build/engine.lock; } 2>/dev/null || true
    [[ $now != "${ASHEN_STARTED-$now}" || -f .ashen-next/.ashen-update ]]
}

prepare() {
    if environment_ready && built; then return; fi
    exec 9>>.build/setup.lock
    if ! lock_folder -n; then
        echo "Another command is setting up this folder. Waiting for it…" >&2
        lock_folder || true
    fi
    if updated; then exec 9>&-; return; fi  # It was an update, which holds this lock too.
    trap unfinished EXIT
    rm -rf "$fresh"
    mkdir "$fresh"
    environment_ready || install_environment
    built || build
    rm -rf "$fresh"
    trap - EXIT
    exec 9>&-
}

command=${1-}
mkdir -p .build takes
prepare </dev/null >&2
if updated; then exec "$BASH" run.sh "$@"; fi
