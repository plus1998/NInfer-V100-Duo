# NInfer V100 Duo

Run **Muse Glimmer 1.5 30B** or **Qwen3.8-27B** on **2 × Tesla V100-SXM2
16 GB (NVLink)** with TP2. Both families use the same launcher, with a
separate native backend for Muse.

Based on [Neroued/ninfer](https://github.com/Neroued/ninfer),
[geoffwatts/ninfer-v100](https://github.com/geoffwatts/ninfer-v100) and
[iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all).

## Models

Download the `.ninfer` artifact, not the source checkpoint or raw GGUF:

| Model | Download | Artifact filename | Features |
|---|---|---|---|
| Muse Glimmer 1.5 30B Uncensored NVFP4 (v4) | [Hugging Face](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-Uncensored-NVFP4-NInfer-all) | `Muse-Glimmer-1.5-30B-Uncensored-NVFP4-ninferall-v4.ninfer` | Text, Vision and DFlash2; 1M K8V4 profile |
| Official Qwen3.8-27B NVFP4 | [Hugging Face](https://huggingface.co/neroued/Qwen3.8-27B-nvfp4-NInfer) | `qwen3_8_27b_nvfp4.ninfer` | Text, Vision and MTP |
| GSQ-RCO IQ3_S NInfer v3 | [Hugging Face](https://huggingface.co/WaveCut/Qwen3.8-27B-GSQ-RCO-IQ3_S-NInfer-v3) | `Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer` | IQ3_S weights; native 262,144-token context |
| Swift-1.5 Qwen3.8-27B OracleRouter DFlash2 NVFP4 | [Hugging Face](https://huggingface.co/kvnxiao/swift-1.5-qwen3.8-27b-orcarouter-dflash2-nvfp4-ninfer) | `swift-1.5-qwen3.8-27b-orcarouter-dflash2-nvfp4.ninfer` | Fine-tuned NVFP4 with DFlash2 |
| Qwen3.8-27B Coder390 EfficientThink Q6_K MTP | [Hugging Face](https://huggingface.co/nerkyor/Qwen3.8-27B-Coder390-EfficientThink-Opus5.5-GPT6Astra-Grok4.7-DSV4Pro-K3-SFT-RLOO-GGUF-NInfer) | `Qwen3.8-27B-Coder390-EfficientThink-Q6_K-MTP.ninfer` | Coder fine-tune with native Q6_K weights and full-vocabulary MTP |

All four Qwen artifacts load as the `qwen3.8-27b` family. The first three use an indexed
proposal head; Coder390 requires `proposal-head=full`. Swift-1.5 and
Coder390 are separately fine-tuned models, so their completions differ from
the official artifact's.

Build Qwen with `tools/v100/build.sh`. To start the official Qwen NVFP4 artifact:

```bash
tools/v100/ninfer-v100-duo.sh model=/absolute/path/to/qwen3_8_27b_nvfp4.ninfer
```

For Qwen, the launcher defaults to TP2 on GPUs 0/1, INT8 KV, CUDA Graph,
MTP3 with the optimized proposal head, one active request and `127.0.0.1:8080`.
For another Qwen artifact, replace `model=...` with its downloaded path
and put profile flags after it.

Build Muse with `tools/v100/build-muse.sh`. To start its 1M K8V4 text profile:

```bash
tools/v100/ninfer-v100-duo.sh \
  model=/absolute/path/to/Muse-Glimmer-1.5-30B-Uncensored-NVFP4-ninferall-v4.ninfer \
  draft-tokens=4 --kv-dtype k8v4 --tensor-split 3,5
```

See [Muse build and run](docs/muse-glimmer-v100-duo.md) or
[Startup Profiles](#startup-profiles) for the Vision-enabled profile.
Stop the previous server before switching models.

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

Measured December 21, 2026 with the Muse Glimmer 1.5 Uncensored NVFP4 v4
artifact on **2 × V100-SXM2 16 GB**, CUDA 12.9.86, TP2 peer-write, K8V4,
CUDA Graph and DFlash2 (four drafts). This uses a 3:5 MLP split, default
SM70 tiling (Duo commit `b81f2ff9`), host embeddings and a 512-token prefill
chunk. Vision stayed loaded; the measured requests were text only. Each
point uses the fixed token corpus, one warmup and three measured
single-request runs. Values are means; request time excludes model loading.

| Input tokens | Context capacity | Prefill | Decode | Total request |
|---:|---:|---:|---:|---:|
| 2,048 | 1,048,576 | 1,691.5 tok/s | 54.4 tok/s | 5.917 s |
| 16,384 | 1,048,576 | 1,654.4 tok/s | 51.3 tok/s | 14.914 s |

Each run generates 257 tokens, with the first produced during prefill and
256 counted in decode. Model stops are disabled and cached tokens were zero.
Time to the first nonempty SSE content frame over loopback was 1.259 s and
9.966 s, respectively.

### Long occupied contexts

Same 3:5 profile and timing rules, with two uncached requests and no
discarded warmup. Each request generates 257 tokens.

| Occupied prompt | First token | Prefill | Decode |
|---:|---:|---:|---:|
| 30,000 | 18.950 s | 1,589.3 tok/s | 52.9 tok/s |

Mean total request time was 23.742 s. Peak sampled GPU memory was
**15,083 / 13,193 MiB** (GPU 0 / 1). **1,048,576 is the configured input
plus output capacity; 30,000 tokens is the longest measured input for 3:5.**

### Reproduction

With the [3:5 startup profile](#startup-profiles) running idle, run:

```bash
python3 -B tools/v100/bench_muse_1m_serving.py --output muse-1m-3to5.json
```

Input lengths match the Qwen tables, but the synthetic token corpus and
HTTP benchmark differ. See the [per-request results](eval/results/muse-k8v4-1m/serving-3to5-readme.json).

## Startup Profiles

On **2 × 16 GB**, select a profile for the artifact and workload. Extra
slots allow multiple simultaneous requests but do not make a single request
faster. Memory headroom depends on context, prefill chunk and concurrency.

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

**Muse Glimmer 1.5 — 1M K8V4 (one request, Vision):**

```bash
tools/v100/ninfer-v100-duo.sh \
  model=/absolute/path/to/Muse-Glimmer-1.5-30B-Uncensored-NVFP4-ninferall-v4.ninfer \
  draft-tokens=4 --kv-dtype k8v4 --tensor-split 3,5 \
  --max-context 1048576 --prefill-chunk 512 \
  --max-concurrency 1 --vision --vision-max-merged 512
```

Build with `tools/v100/build-muse.sh`. The 3:5 split overrides the
launcher's 3:7 default for 1M K8V4; host embeddings and the loopback
listener (`127.0.0.1:8080`) are unchanged. Compatible SM70 MLP tiling is on
by default. Stop the previous server before switching profiles.

### Adjusting to Available VRAM

The KV pool and vision flags below apply to Qwen. See
[Muse build and run](docs/muse-glimmer-v100-duo.md#run) for Muse options.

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
(16 GB tested), CMake 3.28+, Ninja and C++20. Qwen uses CUDA 12.8; Muse
supports CUDA 12.8 or 12.9. See the build instructions for system
dependencies. Licensed under Apache 2.0.
