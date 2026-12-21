# NInfer V100 Duo

Qwen3.8-27B inference on **2 × Tesla V100-SXM2 16 GB (NVLink)**, TP2 and
CUDA 12.8. One build supports all four artifacts below; choose one at server
startup. The primary artifact is the official **Qwen3.8-27B NVFP4** release
with Text, Vision, MTP and a DFlash2 companion; the other three are
alternative artifacts of the same family. The launcher defaults to **MTP3**.
Based on [Neroued/ninfer](https://github.com/Neroued/ninfer) and
[geoffwatts/ninfer-v100](https://github.com/geoffwatts/ninfer-v100).

[Muse Glimmer 1.5 (v4) on V100 Duo: build and run](docs/muse-glimmer-v100-duo.md)

## Models

Download the `.ninfer` artifact, not the source checkpoint or raw GGUF:

| Model | Download | Artifact filename | Features |
|---|---|---|---|
| Official Qwen3.8-27B NVFP4 | [Hugging Face](https://huggingface.co/neroued/Qwen3.8-27B-nvfp4-NInfer) | `qwen3_8_27b_nvfp4.ninfer` | Text, Vision and MTP |
| GSQ-RCO IQ3_S NInfer v3 | [Hugging Face](https://huggingface.co/WaveCut/Qwen3.8-27B-GSQ-RCO-IQ3_S-NInfer-v3) | `Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer` | IQ3_S weights; native 262,144-token context |
| Swift-1.5 Qwen3.8-27B OracleRouter DFlash2 NVFP4 | [Hugging Face](https://huggingface.co/kvnxiao/swift-1.5-qwen3.8-27b-orcarouter-dflash2-nvfp4-ninfer) | `swift-1.5-qwen3.8-27b-orcarouter-dflash2-nvfp4.ninfer` | Fine-tuned NVFP4 with DFlash2 |
| Qwen3.8-27B Coder390 EfficientThink Q6_K MTP | [Hugging Face](https://huggingface.co/nerkyor/Qwen3.8-27B-Coder390-EfficientThink-Opus5.5-GPT6Astra-Grok4.7-DSV4Pro-K3-SFT-RLOO-GGUF-NInfer) | `Qwen3.8-27B-Coder390-EfficientThink-Q6_K-MTP.ninfer` | Coder fine-tune with native Q6_K weights and full-vocabulary MTP |

All four load as the `qwen3.8-27b` family. The first three use an indexed
proposal head; Coder390 requires `proposal-head=full`. Swift-1.5 and
Coder390 are separately fine-tuned models, so their completions differ from
the official artifact's.

Build with `tools/v100/build.sh`. To start the official NVFP4 artifact:

```bash
tools/v100/ninfer-v100-duo.sh model=/absolute/path/to/qwen3_8_27b_nvfp4.ninfer
```

The launcher defaults to TP2 on GPUs 0/1, INT8 KV, CUDA Graph, MTP3 with the
optimized proposal head, one active request, and `127.0.0.1:8080`. Run any
other artifact by replacing `model=...` with **one** downloaded artifact
path; put profile flags *after* it. Stop the previous server before
switching models.

## NVFP4 Performance

Measured November 2, 2026 with the official Qwen3.8-27B NVFP4 artifact on
**2 × V100-SXM2 16 GB**, CUDA 12.8, TP2, INT8 KV, CUDA Graph and optimized
MTP3. Each point uses the fixed token corpus, a 2,048-token prefill chunk,
one warmup and three measured single-request runs. Values are means; request
time excludes model loading.

| Input tokens | Context capacity | Prefill | Decode | Total request |
|---:|---:|---:|---:|---:|
| 2,048 | 4,096 | 2,131.6 tok/s | 144.0 tok/s | 2.739 s |
| 16,384 | 32,768 | 1,970.2 tok/s | 142.9 tok/s | 10.108 s |

Each run generates 257 tokens, with the first produced during prefill and
256 counted in decode. Model stops are disabled for this fixed-length test;
these numbers do not describe long-answer quality or end-to-end Agent latency.
For these runs, generated token IDs matched the same workload on the build
before the prefill fix.

### Long occupied contexts

Measured with the official NVFP4 artifact, TP2, INT8 KV, CUDA Graph, optimized
MTP3, a 180,224-token context capacity and 4,096-token prefill chunks. The
code-chat token corpus has the occupied prompt lengths shown below. Each row
is the mean of two uncached requests, with no discarded warmup; each request
generates one prefill token and 1,024 measured decode tokens. Model loading
is excluded.

| Occupied prompt | First token | Prefill | Decode |
|---:|---:|---:|---:|
| 30,000 | 16.108 s | 1,862.5 tok/s | 118.5 tok/s |
| 100,000 | 73.125 s | 1,367.6 tok/s | 91.9 tok/s |
| 150,000 | 132.261 s | 1,134.2 tok/s | 78.0 tok/s |

These fixed-output runs disable model stops and can continue past a natural
stop; they measure throughput, not useful answer length or completion
quality. Prompt contents differ by length. For the corpus generator and
benchmark recipe, see [context decay](docs/performance.md#v100-duo-context-decay).

### Agent first requests

The Pi, Codex and Claude Agent SDKs sent their first requests to a local
capture endpoint; no request was sent to a model provider. The captured
system, tool and message fields were serialized and tokenized, then measured
on the official NVFP4 artifact with TP2, INT8 KV, CUDA Graph, optimized MTP3,
131,072-token context capacity and 4,096-token prefill chunks. Each result is
the mean of three uncached Engine requests, with no measured-request warmup,
followed by eight measured decode tokens.

| Captured SDK | Input tokens | Engine first token | Prefill |
|---|---:|---:|---:|
| Pi | 1,296 | 0.675 s | 1,919.4 tok/s |
| Codex | 11,689 | 5.735 s | 2,038.3 tok/s |
| Claude Code | 16,362 | 8.208 s | 1,993.3 tok/s |

First-token time starts at the Engine request and ends at its first generated
token. It excludes model loading, SDK startup, protocol translation, network,
Agent tool execution and UI rendering; it is not the time to the first visible
character in a Codex client. The captured requests and SDK versions affect
prompt length and performance. This capture used Pi SDK 0.73.1, Codex SDK
0.158.0 and Claude Agent SDK 0.3.283. Capture and tokenization tools are in
[agent_prefill](tools/v100/agent_prefill/README.md).

### Reproduction

For the fixed-corpus measurements above, use a CUDA build and replace the
executable and weight paths:

```bash
BENCH=/path/to/build/bench/ninfer_bench
WEIGHTS=/path/to/qwen3_8_27b_nvfp4.ninfer
CORPUS=bench/fixtures/bench_corpus.ids
"$BENCH" --weights "$WEIGHTS" --corpus "$CORPUS" --tp 2 --devices 0,1 \
  --kv-dtype int8 --max-ctx 4096 --prefill-chunk 2048 \
  --mtp-draft-tokens 3 --lm-head-draft -pg 2048,256 --warmup 1 -r 3 -o json
"$BENCH" --weights "$WEIGHTS" --corpus "$CORPUS" --tp 2 --devices 0,1 \
  --kv-dtype int8 --max-ctx 32768 --prefill-chunk 2048 \
  --mtp-draft-tokens 3 --lm-head-draft -pg 16384,256 --warmup 1 -r 3 -o json
```

For the SDK captures, install the harness dependencies as described in its
README, then capture to a private temporary directory and tokenize with the
same model. SDK updates can change the captured payload and token counts.

```bash
CAPTURE=/tmp/ninfer-agent-capture
CORPUS_TOOL=/path/to/build/bench/ninfer_v100_corpus
node tools/v100/agent_prefill/capture.mjs "$CAPTURE"
for agent in pi codex claude; do
  "$CORPUS_TOOL" "$WEIGHTS" "$CAPTURE/$agent.ids" "$CAPTURE/$agent.prompt.txt"
  tokens=$(wc -l < "$CAPTURE/$agent.ids")
  "$BENCH" --weights "$WEIGHTS" --corpus "$CAPTURE/$agent.ids" \
    --tp 2 --devices 0,1 --kv-dtype int8 --max-ctx 131072 \
    --prefill-chunk 4096 --mtp-draft-tokens 3 --lm-head-draft \
    -pg "$tokens,8" --warmup 0 -r 3 -o json
done
```

## Muse Glimmer 1.5 (K8V4, 1M capacity)

December 21, 2026: the native WebUI and API share the same loopback HTTP server. Measurements use the 2026-12-20.10+9454cece13c9+duo-muse SM70 build, CUDA 12.9, 2 × V100-SXM2 16 GB, TP2 peer-write, 3:7 MLP split, host-resident token embeddings, K8V4, 1,048,576-token capacity, 512-token prefill chunks, one slot, and DFlash2 (four drafts).
Vision stayed loaded. Each row is one greedy streaming request with thinking disabled
and 256 output tokens. A fresh prompt carries a new identifier near its start; the
model is already resident. Repeats use the identical request and report actual prefix
hits without clearing cache. No other traffic was included in the recorded samples.

| Run | Input tokens | Output tokens | Cached tokens | First SSE text | Prefill | Decode |
|---|---:|---:|---:|---:|---:|---:|
| Fresh prompt | 2,195 | 256 | 0 | 1.88 s | 1,201.3 tok/s | 48.3 tok/s |
| Repeated prompt | 2,195 | 256 | 2,186 | 0.12 s | 143.2 tok/s | 49.6 tok/s |
| Fresh prompt | 8,357 | 256 | 162 | 5.62 s | 1,475.0 tok/s | 45.3 tok/s |
| Repeated prompt | 8,357 | 256 | 8,348 | 0.13 s | 141.7 tok/s | 45.3 tok/s |
| Fresh prompt | 32,924 | 256 | 162 | 22.48 s | 1,463.2 tok/s | 43.0 tok/s |
| Fresh prompt | 65,688 | 256 | 162 | 47.65 s | 1,378.9 tok/s | 41.8 tok/s |

First text is client-observed time to the first nonempty SSE content chunk over
loopback, excluding model load. Prefill and decode rates are deltas of engine token
counters divided by the corresponding engine time, not wall-clock throughput. For
cached repeats only newly computed prefill tokens appear in the prefill rate.
Sampled peak memory was 14,225 / 14,059 MiB (GPU 0/1), with sampled
utilization peaks of 89% / 100% (not necessarily simultaneous).
After startup nvidia-smi reported 1,941 / 2,097 MiB free. A separate online PNG
test identified blue; the drafter accepted 10/12 proposals for that test.

**Capacity is not an occupied-context benchmark.** The server allocates and reports
1,048,576 tokens for input and output together. The longest measured text input here
was **65,688 tokens**; a million-token input was not processed.
The 1M default applies to Muse when K8V4 is selected, not to FP16 or Qwen.
See [benchmark evidence](eval/results/muse-k8v4-1m/text-streaming.json),
[release checks](eval/results/muse-k8v4-1m/release-checks.json), and the
[native run recipe](docs/muse-glimmer-v100-duo.md#two-v100-sxm2-16-gb-cards).

### SM70 MLP weight-layout A/B

December 21, 2026: same Uncensored NVFP4 v4 weights, same two V100-SXM2
16 GB cards and 1M-capacity profile above. Variant A uses the original
projection layout; B reorders only Muse's `gate+up` and `down` matrices
on each GPU. E2M1 codes, the original E4M3 group-16 block scales, the FP32
divisors and the FP32 tensor-parallel reduction are unchanged.

| Single-request run | Input tokens | Output tokens | Cached tokens | First SSE text A → B | Decode A → B |
|---|---:|---:|---:|---:|---:|
| Code, fresh (median of 3) | 1,115 | 256 | 160 | 0.762 → 0.752 s | 91.53 → 103.25 tok/s |
| Code, repeat | 1,115 | 256 | 1,106 | 0.118 → 0.106 s | 90.72 → 102.23 tok/s |
| Inventory review, fresh (median of 3) | 4,846 | 256 | 160 | 3.335 → 3.327 s | 78.39 → 88.27 tok/s |
| Inventory review, repeat | 4,846 | 256 | 4,837 | 0.125 → 0.114 s | 78.41 → 88.28 tok/s |

Fresh prompts still share a 160-token prefix. All eight paired greedy output
byte streams and draft counts matched. Twenty-four real-weight projection
checks on both ranks matched bit for bit in FP32, including 1/5/8-token
decode, wider prefill, and a BF16-range boundary case. A separate warm
160-output-token Nsight capture measured the median two-rank target
verification graph at **44.67 → 38.38 ms/round**; all 7,072 expected tiled
projection launches were visible. Peak sampled decode memory was unchanged,
14,230 / 14,072 MiB on GPU 0/1. B needs transient workspace at initialization,
not a second resident weight copy.

Only these short text inputs were timed. A near-full 1M window and
multimodal performance were not timed. Tiling is now **on by default** for
compatible two-V100 Muse NVFP4 profiles; set
`NINFER_EXPERIMENT_MUSE_MLP_TILE=0` to select the original route.
A separate default-route check used 1M K8V4 capacity, real HTTPS streaming,
two PNGs and a 31,481-token text retrieval. See the
[reproduction and rollback instructions](docs/muse-glimmer-v100-duo.md#sm70-mlp-layout-ab),
[performance measurements](eval/results/muse-k8v4-1m/mlp-tile-ab.json), and
[default-route checks](eval/results/muse-k8v4-1m/mlp-tile-default-checks.json).

### Serving performance: 1M, 3:5 split

Measured December 21, 2026 UTC with the same Muse Glimmer 1.5 Uncensored
NVFP4 v4 artifact and 2 × V100-SXM2 16 GB (NVLink). This is the
`2026-12-20.10+9454cece13c9+duo-muse` SM70 build (CUDA 12.9.86) at Duo
commit `b81f2ff9`: TP2 peer-write, 3:5 MLP, tiled projections, host token
embeddings, 1,048,576-token K8V4 capacity (FP8 K / NVFP4 V in full
attention, FP16 in sliding layers), 512-token prefill chunks, CUDA Graph,
DFlash2 with four drafts and one active slot. On-GPU vision was loaded with a
512-merged-token image limit; the timed requests were text only.

The short rows match the prior Qwen benchmark's **input lengths**, not its
token IDs or engine harness. Each is the mean of three sequential requests
after one untimed same-shape warmup (32 output tokens). A fixed synthetic prompt
was tokenized with Muse and sent through the native `/completion` SSE endpoint.
Cache reuse was disabled per benchmark request and verified at zero; server
and user caches were not cleared. Every measured request generates 257 tokens:
one first token and 256 measured decode intervals. Stops are disabled and these
results measure throughput, not answer quality. Greedy generated token IDs
matched across each row's measured requests.

| Input tokens | Requests | Output tokens | Cached tokens | First SSE text | Prefill | Decode | Total request |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2,048 | 3 | 257 | 0 | 1.259 s | 1,691.5 tok/s | 54.4 tok/s | 5.917 s |
| 16,384 | 3 | 257 | 0 | 9.966 s | 1,654.4 tok/s | 51.3 tok/s | 14.914 s |

#### Long occupied context

Same profile and timing rules, two uncached requests with no discarded warmup
at this length. These runs use 257 output tokens, not the Qwen long-context
recipe's first token plus 1,024 decode tokens. The 100K, 150K and captured SDK
workloads were not rerun against the live server.

| Input tokens | Requests | Output tokens | Cached tokens | First SSE text | Prefill | Decode | Total request |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 30,000 | 2 | 257 | 0 | 18.950 s | 1,589.3 tok/s | 52.9 tok/s | 23.742 s |

First SSE text is the client-observed time to the first nonempty content frame
over loopback. Prefill and decode use the terminal event's per-request engine
timings. Total request runs through the terminal SSE frame and excludes model
loading. Peak sampled GPU memory used was **15,083 / 13,193 MiB**
(GPU 0 / 1; sampled approximately every 250 ms).

**Allocated capacity is 1,048,576 input and output tokens combined; the
longest timed input was 30,000 tokens.** No near-full 1M request was run for this
section. See the [per-request results](eval/results/muse-k8v4-1m/serving-3to5-readme.json)
and the 3:5 startup profile below.

#### Reproduction

With that exact 3:5 profile loaded, run on the host only while the service is idle:

```bash
python3 -B tools/v100/bench_muse_1m_serving.py --output muse-1m-3to5.json
```

The benchmark does not start, stop or configure the service. It waits for an idle
slot and cancels its own request if other traffic queues.

## Startup Profiles

On **2 × 16 GB**, select a profile for the artifact and workload. Extra
slots allow multiple simultaneous requests but do not make a single request
faster. Memory headroom depends on context, prefill chunk and concurrency.

**Muse Glimmer 1.5 — tested 1M K8V4 (3:5, one request, vision loaded):**

Build the native SM70 backend with `tools/v100/build-muse.sh` if it is not
already built. Use the single Muse Glimmer NVFP4 v4 `.ninfer` artifact. This
direct invocation shows all effective settings and binds once to the loopback
listener. Use it to start a replacement service only after the previous GPU
instance has stopped.

```bash
MODEL=/absolute/path/to/Muse-Glimmer-1.5-30B-Uncensored-NVFP4-ninferall-v4.ninfer
SERVER=build-v100-duo/muse-glimmer-sm70/bin/ninfer-serve-muse

env -u NINFER_EXPERIMENT_MUSE_MLP_TILE "$SERVER" "$MODEL" \
  --devices 0,1 --tensor-parallel --tensor-parallel-transport peer-write \
  --max-context 1048576 --kv-dtype k8v4 --max-concurrency 1 \
  --prefill-chunk 512 --tensor-split 3,5 --embedding-residency host \
  --spec dflash2 --draft-tokens 4 --vision --vision-max-merged 512 \
  --host 127.0.0.1 --port 8080
```

The compatible SM70 tiled MLP route is on by default. This explicitly selects
3:5, overriding the wrapper's 3:7 default for its 1M K8V4 profile. K8V4 and
DFlash2 are explicit choices here; generic Muse startup defaults to FP16 KV
with 32,768 context and no drafts. It does not change any Qwen profile.

**NVFP4 — text speed (one request):**

```bash
tools/v100/ninfer-v100-duo.sh model=/absolute/path/to/qwen3_8_27b_nvfp4.ninfer \
  draft-tokens=5 --max-context 180224 --prefill-chunk 4096 \
  --max-concurrency 1 --kv-capacity 180224
```

This profile trades context capacity for a larger prefill chunk. The launcher
defaults to MTP3; `draft-tokens=5` selects a different speculative window.
Check output quality and free memory for your workload, and lower context and
KV capacity if needed.

**Swift-1.5 — example text profile:**

```bash
tools/v100/ninfer-v100-duo.sh model=/absolute/path/to/swift-1.5-qwen3.8-27b-orcarouter-dflash2-nvfp4.ninfer \
  draft-tokens=3 --max-context 131072 --prefill-chunk 4096 \
  --max-concurrency 1 --kv-capacity 131072
```

Swift-1.5 loads as the same `qwen3.8-27b` target. Check free memory on both
GPUs when changing context or KV capacity.

**GSQ-RCO — text default (one request or up to three concurrent):**

```bash
tools/v100/ninfer-v100-duo.sh model=/absolute/path/to/Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer \
  --max-context 262144 --prefill-chunk 4096 \
  --max-concurrency 3 --kv-capacity auto
```

The `auto` KV pool is shared across requests; concurrent requests cannot all
necessarily occupy the full per-request context at the same time.

**Choose another profile only when the workload requires Vision, NVFP4 text
concurrency, or NVFP4's absolute maximum context.** Flags go after `model=...`
and override the launcher's MTP3 defaults. These alternatives prioritize
features or aggregate throughput over single-request speed:

| Model | Use | Flags after `model=...` | Tradeoff |
|---|---|---|---|
| NVFP4 | Text concurrency | `--max-context 155648 --prefill-chunk 4096 --max-concurrency 2 --kv-capacity 155648` | Two-row decode for overlapping requests; smaller per-request ceiling. |
| NVFP4 | Vision | `--vision --vision-max-tokens 2048 --max-context 155648 --prefill-chunk 1024 --max-concurrency 2 --kv-capacity 155648` | Two Vision slots, tested image requests; reserves space for visual tokens. |
| GSQ-RCO | Vision and native context | `--vision --vision-max-tokens 2048 --max-context 262144 --prefill-chunk 1024 --max-concurrency 3 --kv-capacity auto` | Three Vision slots share the automatically sized KV pool. |

**NVFP4 text-only maximum context (separate, single-request option):**

```bash
tools/v100/ninfer-v100-duo.sh model=/absolute/path/to/qwen3_8_27b_nvfp4.ninfer \
  --max-context 200000 --prefill-chunk 1024 \
  --max-concurrency 1 --kv-capacity 200000
```

This is a **previously observed NVFP4 startup ceiling**, measured before the
latest prefill change. It trades a larger prefill chunk and concurrency for
200K capacity and leaves little memory headroom. Treat it as a near-OOM experimental
capacity setting, not a reliably qualified 200K-occupied completion; reduce
`--max-context` if more memory margin is needed. NVFP4 cannot serve a native
262,144-token request on these 16 GB cards. GSQ-RCO *can* retain its native
262K per-request ceiling with three slots, so no single-slot GSQ profile is
recommended by default.

The concurrent profiles were selected from existing startup/short-request
evidence; no matched mixed-workload A/B has established a universal fastest
concurrency setting. `--max-context` is a
*per-request ceiling*, whereas `--kv-capacity` is a **shared pool**: three
GSQ slots do not imply three simultaneous full-length requests. See the
[text concurrency](docs/performance.md#v100-duo-text-concurrency),
[Vision](docs/performance.md#v100-duo-vision-and-concurrency) and
[GSQ-RCO](docs/performance.md#v100-duo-gsq-rco-iq3_s-gguf-blocks) evidence.

**Coder390 — text speed (one request):**

```bash
tools/v100/ninfer-v100-duo.sh \
  model="$HOME/models/Qwen3.8-27B-Coder390-EfficientThink-Q6_K-MTP.ninfer" \
  draft-tokens=3 proposal-head=full \
  --max-context 131072 --prefill-chunk 4096 \
  --max-concurrency 1 --kv-capacity 131072
```

Coder390 requires the full-vocabulary proposal head. For multiple active
requests, the KV capacity is shared; verify free memory and reduce context or
prefill chunk as needed.

### Adjusting to Available VRAM

Check **both** GPUs' free memory after startup; Vision puts more pressure on
the primary GPU. If memory is tight, reduce the shared `--kv-capacity`, then
lower `--prefill-chunk`, `--max-concurrency`, `--vision-max-tokens` or
`--max-context` to match the workload. Lower chunks cost prefill throughput.
Use `--kv-capacity auto` for the largest admissible pool with planned headroom;
for an explicit value, keep it at least `--max-context` if **one** full-length
request must fit. Several near-limit requests need a pool covering their
combined occupied contexts, plus startup memory margin.

| Flag | Meaning |
|---|---|
| `--max-context N` | Maximum input (including expanded media) **plus output** tokens for each request. |
| `--kv-capacity N\|auto` | Physical main-KV tokens shared across active requests; `auto` reserves planned headroom. |
| `--max-concurrency N` | Startup-fixed maximum number of active requests and decode batch slots. |
| `--prefill-chunk N` | Largest text prefill chunk; larger chunks use more scratch memory. |
| `--vision --vision-max-tokens N` | Enable media and reserve room for up to `N` merged visual tokens per prompt. |

See [serving options](docs/serving.md) and [benchmarks](bench/README.md) for
further detail. Requirements: Linux x86_64, two V100-SXM2 GPUs with NVLink
(16 GB tested), CUDA 12.8, CMake 3.28+, Ninja, C++20, zlib headers and
pkg-config. Licensed under Apache 2.0.
