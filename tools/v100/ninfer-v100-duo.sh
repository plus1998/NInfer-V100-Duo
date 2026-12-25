#!/usr/bin/env bash
set -euo pipefail

# Production server launcher for the two-card Volta profile.
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(cd -- "${script_dir}/../.." && pwd)

readonly executable="${repo_dir}/build-v100-duo/apps/ninfer-serve"
readonly muse_executable="${repo_dir}/build-v100-duo/muse-glimmer-sm70/bin/ninfer-serve-muse"
readonly runtime_lib_dir="${repo_dir}/build/_deps/install/lib"
readonly cuda_lib_dir=/usr/local/cuda-12.8/lib64

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    cat <<EOF
usage: ${BASH_SOURCE[0]} model=PATH [draft-tokens=N] [proposal-head=optimized|full] [ninfer-serve options]

Muse Glimmer v4 uses the separate SM70 backend built by tools/v100/build-muse.sh.
It defaults to TP2 with direct peer writes, 32768 tokens for FP16 KV, one request,
and drafting off. With --kv-dtype k8v4, the default is 1048576 tokens (1M),
512-token chunks, 3:7 MLP split (3:5 with DFlash2 K4) and host embeddings; override --max-context
to use a smaller window. Use draft-tokens=N (1..15) to enable Muse DFlash2.
The Qwen defaults below and --lm-head-draft do not apply to Muse.

Starts the HTTP server with the dual-V100 Qwen defaults:
  --tp 2 --devices 0,1 --max-context 180224 --prefill-chunk 4096 --kv-dtype int8
  --spec mtp --draft-tokens 3 --lm-head-draft
  --max-concurrency 1 --host 127.0.0.1 --port 8080

model=PATH, draft-tokens=N and proposal-head=... are read from the leading key=value arguments.
For Qwen only, draft-tokens defaults to 3 and takes any MTP window in 1..5. Throughput and completions depend
on the artifact and window; see README.md for the measured MTP3/4/5 results.
Any remaining arguments are passed to ninfer-serve after these defaults and therefore override them.

proposal-head defaults to optimized. Use proposal-head=full for V3 Text/MTP artifacts without
an indexed proposal head, including Qwen3.8-27B-Coder390-EfficientThink-Q6_K-MTP.ninfer.
For Coder390 single-request speed, also pass --max-context 131072 --prefill-chunk 4096
--max-concurrency 1 --kv-capacity 131072. Its measured MTP3 single-request capacity ceiling is
--max-context 183360 --prefill-chunk 128 --max-concurrency 1 --kv-capacity 183360;
this leaves only 69 MiB free per GPU and trades prefill speed for capacity.

For the previous long-context configuration, pass --max-context 200000 --prefill-chunk 1024
together: 200000 plus the 4096-token default chunk exceeds the 16 GB reservation.

Vision stays off by default. For the recommended single-request vision profile on 16 GB cards,
pass --vision --vision-max-tokens 2048 --max-context 155648 --prefill-chunk 1024
--max-concurrency 1 --kv-capacity 155648 (about 881 MiB free on the primary GPU).
For text-only concurrency, use --max-context 155648 --prefill-chunk 4096
--max-concurrency 2 --kv-capacity 155648 (about 703 MiB free on the primary GPU).
The KV pool is shared: each request can reach its context ceiling individually, but two
full-length requests need not fit together. Increase the visual-token budget only if needed;
the text-only defaults do not fit with Vision. See README.md for four-slot and vision-concurrent
profiles and measured throughput.

For the GSQ-RCO IQ3_S v3 artifact on 2 x 16 GB, native context and three Vision/text slots,
pass --vision --vision-max-tokens 2048 --max-context 262144 --prefill-chunk 1024
--max-concurrency 3 --kv-capacity 400000 (only about 283 MiB free per GPU at startup).
Use --kv-capacity auto for about 1 GiB of planned margin; the shared KV pool does not
provide three full 262144-token entitlements.
EOF
    exit 0
fi

artifact=
draft_tokens=3
proposal_head=optimized
proposal_given=false
draft_given=false
while [[ $# -gt 0 && "${1}" == ?*=?* ]]; do
    key=${1%%=*}
    value=${1#*=}
    case "${key}" in
        model)
            artifact=${value} ;;
        draft-tokens)
            if [[ ! "${value}" =~ ^([1-9]|1[0-5])$ ]]; then
                echo "draft-tokens=N must be an integer in 1..15 (Qwen: 1..5)" >&2
                exit 2
            fi
            draft_tokens=${value}; draft_given=true ;;
        proposal-head)
            if [[ "${value}" != full && "${value}" != optimized ]]; then
                echo "proposal-head must be full or optimized (see --help)" >&2
                exit 2
            fi
            proposal_head=${value}; proposal_given=true ;;
        *)
            break ;;
    esac
    shift
done
readonly artifact draft_tokens proposal_head draft_given proposal_given
if [[ -z "${artifact}" ]]; then
    echo "first argument must be model=PATH (see --help)" >&2
    exit 2
fi

if [[ ! -f "${artifact}" ]]; then
    echo "V100 Duo artifact is missing: ${artifact}" >&2
    exit 1
fi

# The legacy engine cannot parse v4. The native Muse backend verifies the
# component architecture, SM70 devices and peer access before loading weights.
if cmp -s -n 8 -- "${artifact}" <(printf 'NINFER\0\4'); then
    if "$proposal_given"; then
        echo "proposal-head applies to Qwen only; Muse uses its own head" >&2
        exit 2
    fi
    if [[ ! -x "${muse_executable}" ]]; then
        echo "Muse v4 backend is missing; build it with tools/v100/build-muse.sh" >&2
        exit 1
    fi
    muse_spec=(--spec none)
    if "$draft_given"; then muse_spec=(--spec dflash2 --draft-tokens "${draft_tokens}"); fi
    muse_context=32768
    selected_kv=fp16
    requested_context=
    muse_profile=()
    args=("$@")
    for ((i=0; i+1<${#args[@]}; i++)); do
        case "${args[i]}" in
            --kv-dtype) selected_kv=${args[i+1]} ;;
            --max-context) requested_context=${args[i+1]} ;;
        esac
    done
    if [[ "$selected_kv" == k8v4 ]]; then
        muse_context=1048576
        case "${requested_context,,}" in
            ""|1048576|1024k|1m)
                muse_split=3,7
                muse_chunk=512
                if "$draft_given" && [[ "$draft_tokens" == 4 ]]; then
                    muse_split=3,5
                    muse_chunk=1024
                fi
                muse_profile=(--prefill-chunk "$muse_chunk" --tensor-split "$muse_split" --embedding-residency host) ;;
        esac
    fi
    exec "${muse_executable}" "${artifact}" \
        --devices 0,1 --tensor-parallel --tensor-parallel-transport peer-write \
        --max-context "$muse_context" --kv-dtype fp16 --max-concurrency 1 \
        "${muse_profile[@]}" "${muse_spec[@]}" --host 127.0.0.1 --port 8080 \
        "$@"
fi
if (( draft_tokens > 5 )); then
    echo "Qwen draft-tokens=N must be an integer in 1..5 (see --help)" >&2
    exit 2
fi
if [[ ! -x "${executable}" ]]; then
    echo "ninfer executable is missing: ${executable}" >&2
    echo "build it with tools/v100/build.sh" >&2
    exit 1
fi

# A source build keeps FFmpeg and CUDA beside the build tree rather than installing them system
# wide.  Make the launcher self-contained for the normal build-v100-duo layout while preserving any
# caller-provided library path (and without forcing a path when a custom executable has its own
# rpath).  This does not change CPU scheduling: the executor remains event/condition-variable
# driven and no artificial affinity or OMP limit is installed.
runtime_ld_parts=()
if [[ -d "${runtime_lib_dir}" ]]; then runtime_ld_parts+=("${runtime_lib_dir}"); fi
if [[ -d "${cuda_lib_dir}" ]]; then runtime_ld_parts+=("${cuda_lib_dir}"); fi
if [[ ${#runtime_ld_parts[@]} -gt 0 ]]; then
    runtime_ld_path=$(IFS=:; echo "${runtime_ld_parts[*]}")
    if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
        export LD_LIBRARY_PATH="${runtime_ld_path}:${LD_LIBRARY_PATH}"
    else
        export LD_LIBRARY_PATH="${runtime_ld_path}"
    fi
fi

# The worker uses condition-variable blocking while CUDA performs the decode.  Do not set
# OMP_NUM_THREADS or an artificial CPU affinity here: that needlessly leaves host capacity idle.
# If a deployment has an external CPU quota, it can apply that quota to this process without
# changing the inference defaults.
proposal_args=()
if [[ "${proposal_head}" == optimized ]]; then proposal_args+=(--lm-head-draft); fi

exec "${executable}" "${artifact}" \
    --tp 2 --devices 0,1 \
    --max-context 180224 --prefill-chunk 4096 \
    --kv-dtype int8 \
    --spec mtp --draft-tokens "${draft_tokens}" "${proposal_args[@]}" \
    --max-concurrency 1 \
    --host 127.0.0.1 --port 8080 \
    "$@"
