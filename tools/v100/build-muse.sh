#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$here/../.." && pwd)

# Keep the new artifact ABI out of the original Qwen engine and its build.
readonly release=2026-12-20.10
readonly rev=9454cece13c9f01d855e9357646e0c903c5344a5
readonly src_sha=787e88514be6277bc4bd704bd7a9236295a5d54a1eff684727ea63bf61252b76
# An explicitly selected existing generated build cache may be reused from
# a clean checkout; the source patches and native WebUI still come from this repo.
readonly work=$(realpath -m -- "${NINFER_MUSE_BUILD_WORK:-$repo/build-v100-duo/muse-glimmer-sm70}")
readonly archive="$work/ninfer-all-$rev.tar.gz"
readonly source="$work/ninfer-all-$rev"
readonly build="$work/build-sm70"
readonly prefix="$work/build-host-tooling/prefix/usr"
readonly patch_file="$here/muse-glimmer-ninfer-all.patch"
readonly tile_patch="$here/muse-sm70-mlp-tile.patch"
readonly tile_default_patch="$here/muse-sm70-mlp-default.patch"
readonly parallel_patch="$here/muse-sm70-parallel-decode.patch"
readonly attention_patch="$here/muse-sm70-attention.patch"
readonly prefill_patch="$here/muse-sm70-prefill.patch"
readonly nvcc="${NINFER_MUSE_NVCC:-/usr/local/cuda-12.9/bin/nvcc}"

die() { printf 'build-muse: %s\n' "$*" >&2; exit 1; }
[[ $(uname -sm) == 'Linux x86_64' ]] || die 'this build profile requires Linux x86_64'
[[ -x "$nvcc" ]] || die 'set NINFER_MUSE_NVCC to the CUDA 12.9 nvcc path'
"$nvcc" --version | grep -Eq 'release 12\.(8|9),' || die 'SM70 needs CUDA 12.8 or 12.9, not CUDA 13'
# If dependencies were bootstrapped in the build tree, use only that private
# installation for this build. Do not install/upgrade packages on the host.
export PATH="$prefix/bin:$HOME/.local/bin:$PATH"
if [[ -d "$prefix/lib/python3/dist-packages" ]]; then
    export PYTHONPATH="$prefix/lib/python3/dist-packages${PYTHONPATH:+:$PYTHONPATH}"
fi
for tool in cmake curl flock meson nasm ninja patch python3 sha256sum tar; do
    command -v "$tool" >/dev/null ||
        die "missing $tool; see docs/muse-glimmer-v100-duo.md"
done
jobs=${NINFER_MUSE_BUILD_JOBS:-16}
[[ "$jobs" =~ ^[1-9][0-9]*$ ]] || die 'NINFER_MUSE_BUILD_JOBS must be positive'

mkdir -p -- "$work/bin"
exec 9>"$work/build.lock"
flock -n 9 || die 'another Muse build is active'
verify() { printf '%s  %s\n' "$src_sha" "$1" | sha256sum -c --status; }
if [[ ! -f "$archive" ]]; then
    curl --fail --location --silent --show-error --retry 3 --connect-timeout 15 \
        --max-time 300 --output "$archive.part" \
        "https://codeload.github.com/iamwavecut/ninfer-all/tar.gz/$rev"
    verify "$archive.part" || die 'source archive checksum mismatch'
    mv -- "$archive.part" "$archive"
fi
verify "$archive" || die "source archive checksum mismatch: $archive"
if [[ ! -f "$source/.duo-source-sha256" ]]; then
    tar --extract --gzip --no-same-owner --no-same-permissions \
        --file "$archive" --directory "$work"
    printf '%s\n' "$src_sha" >"$source/.duo-source-sha256"
fi
[[ $(cat "$source/.duo-source-sha256") == "$src_sha" ]] || die 'unexpected source stamp'
apply_profile_patch() {
    local input=$1
    if patch --batch --forward --fuzz=0 --dry-run --strip=1 --directory "$source" --input "$input" >/dev/null; then
        patch --batch --forward --fuzz=0 --strip=1 --directory "$source" --input "$input"
    elif ! patch --batch --reverse --fuzz=0 --dry-run --strip=1 --directory "$source" --input "$input" >/dev/null; then
        die "the SM70 Duo profile patch does not match pinned source: $input"
    fi
}
# Later supplemental patches change the context of earlier ones. A final
# source verifies the newest patch directly; a partially built source first
# completes the preceding pipeline, then applies the prefill patch.
if ! patch --batch --reverse --fuzz=0 --dry-run --strip=1 \
    --directory "$source" --input "$prefill_patch" >/dev/null; then
    if ! patch --batch --reverse --fuzz=0 --dry-run --strip=1 \
        --directory "$source" --input "$attention_patch" >/dev/null; then
        if ! patch --batch --reverse --fuzz=0 --dry-run --strip=1 \
            --directory "$source" --input "$parallel_patch" >/dev/null; then
            apply_profile_patch "$patch_file"
            if ! patch --batch --reverse --fuzz=0 --dry-run --strip=1 \
                --directory "$source" --input "$tile_default_patch" >/dev/null; then
                apply_profile_patch "$tile_patch"
                apply_profile_patch "$tile_default_patch"
            fi
            apply_profile_patch "$parallel_patch"
        fi
        apply_profile_patch "$attention_patch"
    fi
    apply_profile_patch "$prefill_patch"
fi
# Install standalone source modules into the pinned backend only. Preserve file
# times on rebuilds that do not change these objects.
for name in muse_mlp_tile.cu muse_mlp_tile.h muse_tile_layout.h; do
    from="$here/muse-mlp-tile/$name"
    to="$source/src/ops/linear/sm70/$name"
    if ! cmp -s -- "$from" "$to"; then install -m 644 -- "$from" "$to"; fi
done

cmake -DNINFER_MEDIA_SOURCES_DIR="$work/media-sources" -P "$source/cmake/FetchMediaSources.cmake"
cmake -S "$source" -B "$build" -G Ninja \
    -DCMAKE_CUDA_COMPILER="$nvcc" -DCMAKE_CUDA_ARCHITECTURES=70 \
    -DCMAKE_BUILD_TYPE=Release -DNINFER_BUILD_APPS=ON -DBUILD_TESTING=OFF \
    -DNINFER_BUILD_BENCHMARKS=OFF -DNINFER_SHARED_RUNTIME=OFF -DNINFER_WEBUI_DIR= \
    -DCMAKE_PREFIX_PATH="$prefix" -DNINFER_MEDIA_SOURCES_DIR="$work/media-sources"
# Source archives live beneath the original repo: do not let the upstream
# stamping script discover the unrelated outer repository's Git revision.
export NINFER_VERSION="$release" NINFER_BUILD_ID="${rev:0:12}"
cmake --build "$build" --target ninfer-serve --parallel "$jobs"
# Stage the embedded UI and relink only the HTTP, assets and host telemetry units.
# Never replace the deployed executable until the candidate build and identity checks pass.
python3 -B "$here/webui/native/build_incremental.py" "$repo" "$work/webui-native" "$build"
backend="$work/webui-native/ninfer-serve-muse-webui"
info=$("$backend" --version)
[[ "$info" == *"+duo-muse"* && "$info" == *", 70)"* ]] || die "unexpected backend identity: $info"
install -m 755 -- "$backend" "$work/bin/ninfer-serve-muse.new"
mv -f -- "$work/bin/ninfer-serve-muse.new" "$work/bin/ninfer-serve-muse"
printf '%s\n%s\n' "$info" "$work/bin/ninfer-serve-muse"
