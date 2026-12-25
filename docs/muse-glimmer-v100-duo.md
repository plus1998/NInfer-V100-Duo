# Muse Glimmer 1.5 on V100 Duo

Muse uses the v4 artifact ABI and a separate native SM70 backend. The original
Qwen v2/v3 backend, its kernels, web UI and launch defaults are unchanged. This
is not a conversion to a Qwen artifact or a CPU fallback: Muse divides Q/KV and
MLP weights across the two cards and exchanges the partial sums via CUDA peer
access. The executable refuses non-Muse artifacts, anything other than two
SM70 devices, and a host-memory tensor transport.

## Build

On Linux x86_64, use a CUDA 12.8 or 12.9 development toolkit (12.9 by default),
CMake ≥3.28, a C/C++ toolchain, Ninja, Meson, NASM, Zlib and Zstd development
packages. Standard command-line dependencies include Python 3.11+, curl, patch,
flock and tar. The build doesn't install system packages or change the original
Qwen executable.

    tools/v100/build-muse.sh

The script verifies the pinned [NInfer-all 2026-12-20.10 source
archive](https://github.com/iamwavecut/ninfer-all/releases/tag/2026-12-20.10),
applies the Duo device/artifact guard and fixes upstream's explicit Muse peer
transport validation, verifies the media dependency archives
pinned by upstream, installs the optional Muse MLP layout sources, compiles only for SM70, and relinks the native WebUI
and host monitor into the separate backend inside build-v100-duo. See the
[native WebUI build notes](../tools/v100/webui/native/README.md). Use NINFER_MUSE_NVCC for a different CUDA toolkit path
and NINFER_MUSE_BUILD_JOBS to limit build parallelism. The upstream source and
its third-party licenses remain in the versioned source directory.

## Run

Use the single v4 .ninfer file from
[WaveCut/Muse-Glimmer-1.5-30B-Uncensored-NVFP4-NInfer-all](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-Uncensored-NVFP4-NInfer-all)
as the model, not a GGUF or a source checkpoint. The artifact's published
SHA-256 is 6bebf193df6808a0d0d500f57deab196e4d1cd323c0e10bf76e2d8201deb934d.

    tools/v100/ninfer-v100-duo.sh \
      model="$HOME/models/Muse-Glimmer-1.5-30B-Uncensored-NVFP4-ninferall-v4.ninfer"

The launcher selects the backend by the artifact header. Defaults for Muse are
two devices (0,1), peer-write transport, FP16 KV with 32,768 context, one
request and drafting off. Selecting --kv-dtype k8v4 changes the default
context to 1,048,576 tokens, with 512-token prefill chunks, a 3:7 MLP split
and host-resident token embeddings. DFlash2 K4 uses the 3:5 split and
1,024-token prefill chunks instead. Other KV profiles and Qwen are unchanged.
An explicit --max-context still overrides the default.

The default listener is 127.0.0.1:8080. GET / serves the embedded WebUI.
GET /health and GET /v1/models report the server/model; POST
/v1/chat/completions is the OpenAI-compatible generation endpoint. The normal Qwen options and server
remain on the original v2/v3 path.

The existing draft-tokens=N option explicitly enables the artifact's DFlash2
drafter (1–15 for this artifact). The Qwen-only proposal-head option is rejected.
Other explicit Muse options, including max context and port, go to the native
backend. An explicit peer-read transport is also supported; host/auto
transport is rejected instead of silently using host RAM. Vision, added
contexts and alternative profiles need their own memory/correctness tests on
two 16 GB cards.

### Two V100-SXM2 16 GB cards

To enable the on-GPU vision tower and use four DFlash2 drafts per round, run the
original entry point as follows (text-only without draft remains the default):

    tools/v100/ninfer-v100-duo.sh \
      model="$HOME/models/Muse-Glimmer-1.5-30B-Uncensored-NVFP4-ninferall-v4.ninfer" \
      draft-tokens=4 --kv-dtype k8v4 --tensor-split 3,5 --vision --vision-max-merged 512

This keeps the HTTP listener on loopback. Use an authorized private proxy
(Tailscale Serve) or an SSH tunnel rather than binding an unauthenticated
server to all interfaces.

Reproduce the synthetic 1M-capacity text benchmark while the service is idle:

    python3 -B tools/v100/webui/native/bench.py --output muse-1m.json --include-64k

See [measured performance](../README.md#muse-glimmer-15-k8v4-1m-capacity).
The flags allocate the 1M window; the benchmark does not process a
million-token request.

With the server running, pass its PID to the manual regression runner. It
checks the actual engine identity, English and streaming Chinese generation,
retrieval near 32K, red/blue PNG recognition, a synthetic tool-result round
trip, and real accepted draft tokens. It also records the server’s allocations
and simultaneous activity on both GPUs.

    python3 -B tests/test_muse_v100_smoke.py --url http://127.0.0.1:8080 \
      --pid PID --require-duo --long --near-limit --vision --draft --tools

Use only the applicable options if testing a text-only profile.

Earlier 32K reference: two V100-SXM2 16 GB cards, SM70/CUDA 12.9,
direct peer writes and 32,768 context configured. The smoke passed on the locally compiled binary for
all seven fixtures, including a 31,481-token input, two PNGs and a synthetic
tool-result round trip. DFlash2 accepted 122/196 proposed tokens on that run.
Both GPUs reached 100% in the same sampling window. These results cover the
earlier 32K single-request profile, not video or concurrency.

## SM70 NVFP4 execution

For the documented 1M K8V4, 3:5, DFlash2 K4, single-request
dual-V100 profile, the complete draft-up matrices are placed directly on the
second device and the two independent gate/up projections execute together.
The vocabulary head uses independent 128-row-aligned shards for narrow
target and draft projections, retaining its original full head for wider
calls. Each projection keeps its original K dimension and FP32 accumulation
order. The peer copies and joins are CUDA-graph compatible.

The compatible narrow MLP path prepares BF16 activations once in P8 FP16.
A guard detects any value beyond FP16; normal inputs take a compact kernel
that loads one NVFP4 record at a time while keeping the two-chunk logical K
stripe and original FP32 sum. Overflow inputs take the exact
saturation-corrected path with the original operation order. No on-disk weight codes, scales, divisors or
quantization are changed. Other profiles retain their existing supported
routes, and optional head sharding is skipped when staging headroom is
insufficient.

The rank-local text QKVG (4,352 by 6,656) and attention-output
(6,656 by 2,048) NVFP4 A16 projections use the same exact tile ordering
when both ranks have compatible independent parents and enough temporary
repacking space. The prompt projection keeps its original FP16/FP32
matrix product, and the narrow projection preserves the original logical
K stripes and overflow correction. No additional resident weight copy is
needed.

On SM70 the K8V4 full-attention decode loader expands the existing FP8
key codes and NVFP4 value codes directly into FP16 pairs. Finite code-scale
products round at the same FP16 boundary as the scalar path; exceptional
encodings fall back to the original decoder. The attention split sizes,
causal visibility, query/softmax arithmetic and cache storage stay the
same. Other cache formats and architectures use their existing routes.

For the 512-token target down projection with 12,544 input features and
6,656 output features, cuBLASLt 12.9.2 can group two complete 1,280-row FP16
weight slabs while keeping the existing four-way K partition and FP32
accumulation. The remaining rows keep their original cuBLAS products. This
uses the available fixed workspace, without allocating more resident GPU
memory. Other widths, geometries, library versions, captured graphs and
insufficient workspace retain the standard projection.

The single-request SM70 1,024-token path retains independent 512-token
numerical tiles for attention and projections. A decoded NVFP4 weight slab
can be reused across the tiles without changing each tile's FP16/FP32 GEMM,
saturation correction, or causal attention window. Its full-attention
visibility masks occupy one bit per position; the FlashAttention kernel
restores the exact FP16 0/-infinity values in its shared tile. This also
supports branch masks and reduces the full-mask allocation while leaving
the K8V4 cache and configured context capacity intact. The original dense
kernel is a separate compile-time route.

Reproduce the documented synthetic decode and fixed uncached context
benchmarks through an idle loopback instance, at the power limit explicitly
chosen for the comparison:

    python3 tools/v100/bench_muse_decode.py --port 18093 --expected-power 300 --output muse-decode.json
    python3 tools/v100/bench_muse_1m_serving.py --port 18093 --interleaved --include-64k --output muse-context.json

The scripts do not change GPU power policy or start/stop the server.
With both GPUs idle, the independent synthetic dense/packed mask and FP32
attention equivalence test can be linked against the completed Muse build:

    python3 tools/v100/check_muse_packed_mask.py

### Isolated target projection layout validation

The tiled route is enabled automatically for compatible two-V100 Muse NVFP4
profiles. It targets the NVFP4 text model's `gate+up`, `down`, and the
compatible rank-local QKVG/output projections on two V100s.
It repacks the codes and scales byte for byte when loading the rank-local
weights. The original artifact and FP32 divisors are unchanged. The process
uses temporary staging (about 90 MiB on the larger MLP shard and 16 MiB
for attention in this profile, at separate times),
then releases it; the baseline reader and layout are not duplicated in VRAM.
The existing BF16/FP16 Tensor Core computation and FP32 across-GPU sum are
preserved. Both GPUs are checked before modifying any weights. Automatic mode
retains the original route if the devices, options, rank-local weight format
or staging headroom are incompatible. Qwen, other devices, single-device Muse,
and nonstandard projection modes are unchanged. An explicit
`NINFER_EXPERIMENT_MUSE_MLP_TILE=0` selects the original target projection readers.
An explicit `NINFER_EXPERIMENT_MUSE_MLP_TILE=1` requires tiling and reports
incompatible settings as errors. Restart the instance after changing this setting.

Run the layout test with a host C++20 compiler, no CUDA or model required:

    tests/test_muse_mlp_tile_layout.sh

After building the pinned Muse backend, an idle GPU can run the standalone
K8V4 expansion check (no model weights or server are loaded):

    source=build-v100-duo/muse-glimmer-sm70/ninfer-all-9454cece13c9f01d855e9357646e0c903c5344a5
    /usr/local/cuda-12.9/bin/nvcc -O3 -std=c++20 -arch=sm_70 \
      -DNINFER_TIER_VOLTA=1 -I"$source/src" -I"$source/include" \
      tools/v100/muse-sm70-k8v4-probe.cu -o /tmp/muse-sm70-k8v4-probe
    /tmp/muse-sm70-k8v4-probe

The check compares exact packed and scalar FP16 results for every FP8
byte/half-scale combination and every NVFP4 byte/scale combination.

For the real-weight comparison, use the same verified artifact and native
backend for both phases. Use **two idle V100s** and a dedicated loopback port.
Do not run this model alongside an existing GPU replica. Start each phase in
its own terminal. Stop only the test instance between phases; the benchmark
script doesn't start, stop or reconfigure any process.

    MODEL=/path/to/Muse-Glimmer-1.5-30B-Uncensored-NVFP4-ninferall-v4.ninfer

    # A: normal layout, sample a fresh test process.
    NINFER_EXPERIMENT_MUSE_MLP_TILE=0 tools/v100/ninfer-v100-duo.sh \
      model="$MODEL" draft-tokens=4 --kv-dtype k8v4 --tensor-split 3,7 --prefill-chunk 512 --vision --vision-max-merged 512 \
      --port 18093 > muse-tile-a.log 2>&1
    # In another terminal, after /health is ready:
    python3 tools/v100/bench_muse_mlp_tile.py measure --port 18093 --mode A \
      --server-log muse-tile-a.log --output muse-tile-a.json

    # B: repack, with 52 fail-closed layout tests plus wide weight-reuse checks at startup.
    NINFER_EXPERIMENT_MUSE_MLP_TILE=1 NINFER_EXPERIMENT_MUSE_MLP_TILE_PROBE=1 \
      tools/v100/ninfer-v100-duo.sh \
      model="$MODEL" draft-tokens=4 --kv-dtype k8v4 --tensor-split 3,7 --prefill-chunk 512 --vision --vision-max-merged 512 \
      --port 18093 > muse-tile-b.log 2>&1
    # In another terminal, after /health is ready:
    python3 tools/v100/bench_muse_mlp_tile.py measure --port 18093 --mode B \
      --server-log muse-tile-b.log --output muse-tile-b.json
    python3 tools/v100/bench_muse_mlp_tile.py compare muse-tile-a.json muse-tile-b.json

Use fresh logs and new result paths. Check both test phases for matching engine
settings before interpreting performance; the benchmark includes an initial
warm-up, three different inputs in each workload, and one identical repeat.
It compares output bytes and draft counters rather than comparing screenshots
or claimed output rates. The startup probe is optional for the layout itself
but required for the B test. Use the 3:7 profile here to isolate the target MLP layout from the dedicated
3:5 peer-draft and head-sharding path. The latest serving measurements use
the distinct documented production profile in the [README](../README.md#muse-glimmer-15-30b-nvfp4).
This does not establish speed at a fully occupied 1M window.
