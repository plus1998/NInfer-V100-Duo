# NInfer V100 Duo

## What it supports

Run Muse Glimmer 1.5 30B or Qwen3.8-27B locally on **two Tesla V100-SXM2
16 GB cards connected by NVLink**. Both use the same launcher. Chat in the
browser or use the OpenAI-compatible API. Choose an image-enabled profile
if you want to send pictures.

[Download a model](#where-to-download-models) · [See benchmark results](#benchmarks) · [Start the server](#how-to-run)

![NInfer WebUI Monitor tab with generation speed, both GPUs and host metrics](docs/assets/webui-chat.webp)

*Built-in WebUI Monitor tab with demo telemetry. See the Benchmarks section for measured results.*

<a name="models"></a>

## Where to download models

Download the listed `.ninfer` file, not the original weights or a GGUF file.

| Model | Download | File to use | What it supports |
|---|---|---|---|
| Muse Glimmer 1.5 30B Uncensored NVFP4 (v4) | [Hugging Face](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-Uncensored-NVFP4-NInfer-all) | `Muse-Glimmer-1.5-30B-Uncensored-NVFP4-ninferall-v4.ninfer` | Text and images; DFlash2; 1M K8V4 profile. [Benchmarks](#muse-glimmer-15-30b-nvfp4) |
| Qwen3.8-27B NVFP4 | [Hugging Face](https://huggingface.co/neroued/Qwen3.8-27B-nvfp4-NInfer) | `qwen3_8_27b_nvfp4.ninfer` | Text and images; MTP. [Benchmarks](#qwen38-27b-nvfp4) |
| Qwen3.8-27B GSQ-RCO IQ3_S | [Hugging Face](https://huggingface.co/WaveCut/Qwen3.8-27B-GSQ-RCO-IQ3_S-NInfer-v3) | `Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer` | Text and images; up to 262,144 tokens per request. |
| Swift-1.5 Qwen3.8-27B OracleRouter NVFP4 | [Hugging Face](https://huggingface.co/kvnxiao/swift-1.5-qwen3.8-27b-orcarouter-dflash2-nvfp4-ninfer) | `swift-1.5-qwen3.8-27b-orcarouter-dflash2-nvfp4.ninfer` | Fine-tuned for text; DFlash2. |
| Qwen3.8-27B Coder390 EfficientThink Q6_K | [Hugging Face](https://huggingface.co/nerkyor/Qwen3.8-27B-Coder390-EfficientThink-Opus5.5-GPT6Astra-Grok4.7-DSV4Pro-K3-SFT-RLOO-GGUF-NInfer) | `Qwen3.8-27B-Coder390-EfficientThink-Q6_K-MTP.ninfer` | Coding fine-tune; requires `proposal-head=full`. |

## Benchmarks

All results below are for one request at a time on **two 16 GB V100s**.
**First token** is the wait before text starts, **prefill** is the rate of
reading the input, and **decode** is the rate of generating the rest of the
reply. Model loading is not included. The models were tested with different
inputs and settings, so this is not a head-to-head test.

<a name="muse-glimmer-15-k8v4-1m-capacity"></a>

### Muse Glimmer 1.5 30B NVFP4

Two Tesla V100-SXM2 16 GB cards at **300 W power limit each**, SM70 / CUDA 12.9.86,
Uncensored NVFP4 v4, K8V4, 3:5 tensor split, 1,024-token prefill chunks (512-token numerical tiles), host
embeddings, one request, DFlash2 K4 and CUDA graphs. Vision was loaded;
all benchmark inputs below were text.

**Controlled chat decode (256 output tokens per request)**

| Workload | Input tokens | Avg. first token | Avg. decode | Best measured request |
|---|---:|---:|---:|---:|
| Code generation | 1,115 | 0.718 s | **160.4 tok/s** | **168.8 tok/s** |
| Analysis / inventory checklist | 4,846 | 2.860 s | 145.0 tok/s | 149.1 tok/s |

**149.54 tok/s aggregate** across eight requests (three distinct prompts
and one exact repeat of each workload). The average/peak columns use the three
distinct prompts per workload, with 0–160 shared-prefix cached tokens; the
aggregate includes both repeats. DFlash2 accepted 1,566/1,883 drafted tokens (83.17%).

**Fixed uncached context benchmark (257 output tokens per request)**

| Input tokens | First token | Prefill | Decode | Total request |
|---:|---:|---:|---:|---:|
| 2,048 | 1.218 s | 1,725.5 tok/s | 85.2 tok/s | 4.195 s |
| 16,384 | 9.404 s | 1,750.7 tok/s | 80.1 tok/s | 12.572 s |
| 30,000 | 17.779 s | 1,693.0 tok/s | 80.8 tok/s | 20.917 s |

**64K cold prompt:** 65,536 input tokens, 32 output tokens, 1,569.9 tok/s prefill and 41.838 s first token.

**1,048,576 tokens is the configured input-plus-output limit.** The longest
input measured here was **65,536 tokens**, not a fully occupied 1M window.
The fixed-context rows average three, three and two measured runs, respectively,
with zero cached input, interleaved after warm-up; measured peak GPU memory was **14,391 / 13,191 MiB**.

[Chat decode raw results](eval/results/muse-k8v4-1m/decode-300w.json) ·
[Fixed-context raw results](eval/results/muse-k8v4-1m/serving-300w.json) ·
[Decode verification](eval/results/muse-k8v4-1m/decode-verification-300w.json) ·
[Prefill verification](eval/results/muse-k8v4-1m/prefill-verification-300w.json) ·
[Reproduce](docs/muse-glimmer-v100-duo.md#sm70-nvfp4-execution) · [Startup command](#start-muse)

<a name="nvfp4-performance"></a>

### Qwen3.8-27B NVFP4

| Input tokens | Context capacity | First token | Prefill | Decode | Total request |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 4,096 | n/a | 2,131.6 tok/s | 144.0 tok/s | 2.739 s |
| 16,384 | 32,768 | n/a | 1,970.2 tok/s | 142.9 tok/s | 10.108 s |
| 30,000 | 180,224 | 16.108 s | 1,862.5 tok/s | 118.5 tok/s | n/a |
| 100,000 | 180,224 | 73.125 s | 1,367.6 tok/s | 91.9 tok/s | n/a |
| 150,000 | 180,224 | 132.261 s | 1,134.2 tok/s | 78.0 tok/s | n/a |

CUDA 12.8, INT8 KV, MTP3. The first two rows use a fixed token input and 257
output tokens. The last three use uncached code-chat inputs and 1,025 output
tokens. `n/a` means the original run did not report that timing.
[Long-context test details](docs/performance.md#v100-duo-context-decay) · [Startup command](#start-qwen)

<details>
<summary>Qwen first-token timing with Pi, Codex and Claude Code inputs</summary>

These inputs were captured locally and sent to the Qwen engine, not to a
model provider. They measure model input processing, not the full wait in
the agent UI. Each row averages three uncached requests with eight decode steps.

| Captured SDK | Input tokens | Engine first token | Prefill |
|---|---:|---:|---:|
| Pi | 1,296 | 0.675 s | 1,919.4 tok/s |
| Codex | 11,689 | 5.735 s | 2,038.3 tok/s |
| Claude Code | 16,362 | 8.208 s | 1,993.3 tok/s |

[Details on the captured inputs](tools/v100/agent_prefill/README.md).

</details>

<a name="startup-profiles"></a>

## How to run

On Linux x86-64, run these commands from the project directory after downloading
the model. Replace `/absolute/path/to/` with your download folder.
Open <http://127.0.0.1:8080> for browser chat. For an API client, set the base
URL to <http://127.0.0.1:8080/v1>, get the model ID from `/v1/models`, and send
chat requests to `/v1/chat/completions`. Stop the previous server before starting another.

### Start Muse

The profile below enables images and one request at a time with a 1M window.
See [Muse build requirements and options](docs/muse-glimmer-v100-duo.md) for CUDA 12.8/12.9.

```bash
tools/v100/build-muse.sh
tools/v100/ninfer-v100-duo.sh \
  model=/absolute/path/to/Muse-Glimmer-1.5-30B-Uncensored-NVFP4-ninferall-v4.ninfer \
  draft-tokens=4 --kv-dtype k8v4 --tensor-split 3,5 \
  --max-context 1048576 --prefill-chunk 1024 \
  --max-concurrency 1 --vision --vision-max-merged 512
```

### Start Qwen

Use CUDA 12.8. The commands start Qwen3.8-27B NVFP4 in text mode; see
[serving options](docs/serving.md) for image prompts and other settings.

```bash
tools/v100/build.sh
tools/v100/ninfer-v100-duo.sh model=/absolute/path/to/qwen3_8_27b_nvfp4.ninfer
```

For Swift, change the model path. For GSQ-RCO, add `--max-context 262144
--kv-capacity auto` for the full per-request window. For Coder390, add
`proposal-head=full`. Put options after `model=...`. A shared KV cache
doesn't guarantee that several full-length requests fit at once.

[Qwen options for images and concurrent requests](docs/performance.md#v100-duo-vision-and-concurrency) ·
[GSQ-RCO profile](docs/performance.md#v100-duo-gsq-rco-iq3_s-gguf-blocks)

[Documentation](docs/README.md) · [API and WebUI options](docs/serving.md) · [License](LICENSE)

Based on [Neroued/ninfer](https://github.com/Neroued/ninfer),
[geoffwatts/ninfer-v100](https://github.com/geoffwatts/ninfer-v100) and
[iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all).
