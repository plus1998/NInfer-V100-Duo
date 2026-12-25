#!/usr/bin/env bash
# Exercise the entry point with argument-capturing stand-ins. The real CUDA
# kernel / weight tests use the installed service, not these stand-ins.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
mkdir -p "$tmp/tools/v100" "$tmp/build-v100-duo/apps" "$tmp/build-v100-duo/muse-glimmer-sm70/bin"
cp "$root/tools/v100/ninfer-v100-duo.sh" "$tmp/tools/v100/"
legacy="$tmp/build-v100-duo/apps/ninfer-serve"
muse="$tmp/build-v100-duo/muse-glimmer-sm70/bin/ninfer-serve-muse"
cat >"$legacy" <<'STUB'
#!/usr/bin/env bash
printf '%s\n' "$0" "$@"
STUB
cp "$legacy" "$muse"
chmod +x "$legacy" "$muse"
printf 'NINFER\0\3' >"$tmp/Qwen.ninfer"
printf 'NINFER\0\4' >"$tmp/Muse.ninfer"

run() { "$tmp/tools/v100/ninfer-v100-duo.sh" "$@"; }
expect() { grep -qxF -- "$1" "$tmp/args"; }
exclude() { ! grep -qxF -- "$1" "$tmp/args"; }

run "model=$tmp/Qwen.ninfer" >"$tmp/args"
expect "$legacy"; expect --tp; expect mtp; exclude --tensor-parallel
run "model=$tmp/Muse.ninfer" --port 18081 >"$tmp/args"
expect "$muse"; expect --tensor-parallel; expect peer-write; expect none; expect 18081
exclude --tp; exclude mtp; exclude --lm-head-draft
expect 32768; expect fp16; exclude 1048576
last_value() { awk -v f="$1" '$0==f { getline; last=$0 } END {print last}' "$tmp/args"; }
run "model=$tmp/Muse.ninfer" --kv-dtype k8v4 >"$tmp/args"
[[ $(last_value --max-context) == 1048576 && $(last_value --kv-dtype) == k8v4 ]]
[[ $(last_value --tensor-split) == 3,7 && $(last_value --prefill-chunk) == 512 ]]
[[ $(last_value --embedding-residency) == host ]]
run "model=$tmp/Muse.ninfer" draft-tokens=4 --kv-dtype k8v4 >"$tmp/args"
[[ $(last_value --tensor-split) == 3,5 && $(last_value --draft-tokens) == 4 ]]
run "model=$tmp/Muse.ninfer" draft-tokens=15 --kv-dtype k8v4 >"$tmp/args"
[[ $(last_value --tensor-split) == 3,7 && $(last_value --draft-tokens) == 15 ]]
run "model=$tmp/Muse.ninfer" draft-tokens=4 --kv-dtype k8v4 --tensor-split 3,7 >"$tmp/args"
[[ $(last_value --tensor-split) == 3,7 ]]
run "model=$tmp/Muse.ninfer" --kv-dtype k8v4 --max-context 262144 >"$tmp/args"
[[ $(last_value --max-context) == 262144 ]]; exclude --tensor-split
run "model=$tmp/Muse.ninfer" --kv-dtype k8v4 --kv-dtype fp16 >"$tmp/args"
[[ $(last_value --max-context) == 32768 ]]; exclude --tensor-split
run "model=$tmp/Muse.ninfer" --kv-dtype k8v4 --prefill-chunk 256 --tensor-split 4,6 >"$tmp/args"
[[ $(last_value --prefill-chunk) == 256 && $(last_value --tensor-split) == 4,6 ]]
run "model=$tmp/Qwen.ninfer" --kv-dtype k8v4 >"$tmp/args"
[[ $(last_value --max-context) == 180224 ]]; exclude --tensor-parallel
run "model=$tmp/Muse.ninfer" draft-tokens=4 >"$tmp/args"
expect "$muse"; expect dflash2; expect --draft-tokens; expect 4
run "model=$tmp/Muse.ninfer" draft-tokens=15 >"$tmp/args"
expect "$muse"; expect dflash2; expect --draft-tokens; expect 15
if run "model=$tmp/Muse.ninfer" draft-tokens=16 >"$tmp/args" 2>&1; then
    echo 'accepted a Muse draft window beyond 15' >&2; exit 1
fi
grep -q 'draft-tokens=N must be an integer in 1..15' "$tmp/args"
if run "model=$tmp/Qwen.ninfer" draft-tokens=6 >"$tmp/args" 2>&1; then
    echo 'accepted a legacy Qwen draft window beyond 5' >&2; exit 1
fi
grep -q 'Qwen draft-tokens=N must be an integer in 1..5' "$tmp/args"
if run "model=$tmp/Muse.ninfer" proposal-head=full >"$tmp/args" 2>&1; then
    echo 'accepted Qwen-only proposal-head for Muse' >&2; exit 1
fi
grep -q 'proposal-head applies to Qwen only' "$tmp/args"
mv "$muse" "$muse.unavailable"
if run "model=$tmp/Muse.ninfer" >"$tmp/args" 2>&1; then
    echo 'fell back to legacy server for a v4 file' >&2; exit 1
fi
grep -q 'Muse v4 backend is missing' "$tmp/args"
echo 'PASS: Qwen launch, Muse TP launch, Muse draft flag, no Qwen option or silent fallback'
