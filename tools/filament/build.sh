#!/usr/bin/env bash
# Build the experimental Filament prototype (evaluation only; Ashen does not use it).
#
#   tools/filament/build.sh            # Filament v1.82.0 from source, then ashen_filament
#
# Why from source: the v1.82.0 Linux release needs glibc 2.43 for its tools and its
# OpenGL backend there is GLX only (it needs an X display). Ashen renders on EGL with no
# display, which Filament offers only with FILAMENT_SUPPORTS_EGL_ON_LINUX=ON.
#
# Needs clang, libc++ and libc++abi (Filament builds with libc++), cmake, ninja,
# python3 and the EGL, GLES and Vulkan headers. On Ubuntu 24.04:
#   sudo apt install clang libc++-18-dev libc++abi-18-dev cmake ninja-build \
#        libegl-dev libgles-dev libgl-dev libx11-dev mesa-vulkan-drivers
# The first build takes about an hour on four cores.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
work=${ASHEN_FILAMENT_WORK:-$root/.build/filament}
version=1.82.0
sha256=820ee29627ea4f196e0e9fe92c907bc8f8df7d556f5e5596e1219dc17a84da67   # codeload tarball of tag v1.82.0
src=$work/filament-$version
out=$work/out-egl
mkdir -p "$work"

if [ ! -d "$src" ]; then
    tarball=$work/v$version.tar.gz
    [ -f "$tarball" ] || curl -fsSL -o "$tarball" "https://codeload.github.com/google/filament/tar.gz/refs/tags/v$version"
    echo "$sha256  $tarball" | sha256sum -c -
    tar -xzf "$tarball" -C "$work"
fi

if [ ! -f "$out/build.ninja" ]; then
    CC=clang CXX=clang++ cmake -S "$src" -B "$out" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DFILAMENT_SUPPORTS_EGL_ON_LINUX=ON -DFILAMENT_SKIP_SAMPLES=ON -DFILAMENT_SKIP_SDL2=ON \
        -DFILAMENT_BUILD_TESTING=OFF -DFILAMENT_SUPPORTS_WEBGPU=OFF -DFILAMENT_ENABLE_MATDBG=OFF
fi
ninja -C "$out" filament gltfio_core uberarchive filament-iblprefilter ktxreader

libs=(
    libs/gltfio/libgltfio_core.a libs/gltfio/libuberarchive.a libs/iblprefilter/libfilament-iblprefilter.a
    libs/ktxreader/libktxreader.a filament/libfilament.a filament/backend/libbackend.a
    filament/backend/libvkshaders.a libs/bluevk/libbluevk.a libs/bluegl/libbluegl.a
    libs/filabridge/libfilabridge.a libs/filaflat/libfilaflat.a libs/ibl/libibl-lite.a
    libs/geometry/libgeometry.a libs/utils/libutils.a third_party/meshoptimizer/tnt/libmeshoptimizer.a
    third_party/draco/tnt/libdracodec.a third_party/basisu/tnt/libbasis_transcoder.a
    third_party/zstd/tnt/libzstd.a third_party/smol-v/tnt/libsmol-v.a third_party/mikktspace/libmikktspace.a
    third_party/stb/tnt/libstb.a libs/uberz/libuberzlib.a libs/math/libmath.a shaders/libshaders.a
)
args=()
for l in "${libs[@]}"; do [ -f "$out/$l" ] && args+=("$out/$l"); done
inc=()
for d in filament/include filament/backend/include libs/utils/include libs/math/include libs/gltfio/include \
         libs/iblprefilter/include libs/ktxreader/include libs/image/include libs/filabridge/include; do
    inc+=("-I$src/$d")
done
clang++ -std=c++20 -stdlib=libc++ -O2 -fno-rtti "${inc[@]}" -I"$out/libs" \
    "$here/ashen_filament.cpp" -o "$work/ashen_filament" \
    -Wl,--start-group "${args[@]}" -Wl,--end-group -lc++abi -lEGL -lGLESv2 -ldl -lpthread
echo "$work/ashen_filament"
