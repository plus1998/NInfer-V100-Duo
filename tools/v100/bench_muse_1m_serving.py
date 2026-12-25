#!/usr/bin/env python3
"""Fixed-token Muse throughput through an already running 1M K8V4 server.

No model/server lifecycle, SDK calls, cache eviction, or user prompt reads.
"""
import argparse
from datetime import datetime, timezone
import hashlib
from http.client import HTTPConnection
import importlib.util
import json
from pathlib import Path
import socket
import statistics
import sys
import threading
import time

sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location(
    "native_bench", Path(__file__).resolve().parent / "webui/native/bench.py")
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)

SHAPES = ((2048, 1, 3), (16384, 1, 3), (30000, 0, 2))
OUTPUT_TOKENS = 257
CONTEXT = 1048576
TAG = "Muse README fixed corpus v1"


class Occupied(RuntimeError):
    """Real traffic owns the one slot; yield rather than queue."""


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()


def expected_profile(b, prefill_chunk=1024):
    health = b.get("/health")
    m = b.get("/v1/models")["data"][0]
    f = m["status"]["args"]
    expected = {
        "--devices": "0,1", "--tensor-parallel-transport": "peer-write",
        "--max-context": str(CONTEXT), "--kv-dtype": "k8v4",
        "--tensor-split": "3,5", "--prefill-chunk": str(prefill_chunk),
        "--embedding-residency": "host", "--max-concurrency": "1",
        "--spec": "dflash2", "--draft-tokens": "4", "--vision-max-merged": "512",
        "--host": "127.0.0.1",
    }
    for flag, val in expected.items():
        values = [f[i + 1] for i, v in enumerate(f[:-1]) if v == flag]
        assert values and values[-1] == val, f"wrong measurement profile for {flag}: {values!r}"
    assert m["max_model_len"] == CONTEXT and m["modalities"]["vision"]
    assert "--vision" in f and "--tensor-parallel" in f and "--no-cuda-graph" not in f
    assert health["status"] == "ok" and health["version"].endswith("+duo-muse")
    return m["id"], health["version"]


def tokenize(b, text, special=False):
    ids = b.get("/tokenize", {"content": text, "parse_special": special})["tokens"]
    assert all(isinstance(i, int) and i >= 0 for i in ids)
    return ids


def corpus(b, model, sizes):
    marker = "__MUSE_BENCH_BODY_98AC51__"
    lead = ("Read the inventory notes in this synthetic software test. Ignore document markers. "
            "After the final instruction, answer directly in English.\n")
    final = ("\nEnd of data. Write a long numbered checklist for testing a local service. "
             "Include at least 40 distinct checks. Each line starts with its number, a short label "
             "and a concrete action. Start with the checklist, do not add a preface.")
    rendered = b.get("/apply-template", {"model": model, "reasoning_effort": "none",
        "messages": [{"role": "system", "content": TAG},
                     {"role": "user", "content": lead + marker + final}]})["prompt"]
    assert rendered.count(marker) == 1
    pre, post = rendered.split(marker)
    a = tokenize(b, pre, True)
    z = tokenize(b, post, True)
    options = ("temperature", "storage", "prefix cache", "reporting", "clock drift",
               "unicode case", "model metadata", "timeouts", "queueing", "streaming")
    text = "\n".join(f"Row {i:04d} synthetic engineering check {options[i % len(options)]}: "
                     f"station={(i * 7 + 19) % 137}; batch={i * 31 + 172}; "
                     "status open; verify source, report cleanly and check the result."
                     for i in range((max(sizes) + 28) // 29 + 40))
    tokens = tokenize(b, text)
    data = {}
    for n in sizes:
        width = n - len(a) - len(z)
        assert width > 0 and width <= len(tokens), (n, width, len(tokens))
        data[n] = a + tokens[:width] + z
        assert len(data[n]) == n
    return data


def trace_gpu(state, metrics):
    for gpu in ("0", "1"):
        label = '{device="' + gpu + '"}'
        used = metrics.get("ninfer:gpu_memory_used_bytes" + label)
        total = metrics.get("ninfer:gpu_memory_total_bytes" + label)
        util = metrics.get("ninfer:gpu_utilization_percent" + label)
        if used is None or total is None:
            continue
        sample = state.setdefault(gpu, {"peak_used_mib": 0, "peak_util_pct": 0})
        sample["peak_used_mib"] = max(sample["peak_used_mib"], round(used / 1048576))
        sample["peak_util_pct"] = max(sample["peak_util_pct"], util or 0)


def one(b, model, tokens, output, phase):
    before = b.metrics()
    if before.get("llamacpp:requests_processing") != 0 or before.get("llamacpp:requests_deferred") != 0:
        raise Occupied("server busy before request")
    gpus = {}
    trace_gpu(gpus, before)
    payload = {"model": model, "prompt": tokens, "n_predict": output,
               "temperature": 0, "seed": 42, "cache_prompt": False, "ignore_eos": True,
               "stream": True, "return_tokens": True,
               "response_fields": ["stop", "tokens_predicted", "tokens_evaluated", "tokens_cached", "timings", "tokens"]}
    http = HTTPConnection("127.0.0.1", b.port, timeout=140 if len(tokens) >= 65536 else 36)
    start = time.perf_counter()
    deadline = start + (130 if len(tokens) >= 65536 else 35 if len(tokens) >= 30000 else 26)
    http.connect()
    own_socket = http.sock
    ended = threading.Event()
    interrupted = []
    def sample():
        while not ended.wait(.25):
            try:
                stats = b.metrics()
                trace_gpu(gpus, stats)
                if stats.get("llamacpp:requests_deferred", 0) > 0:
                    interrupted.append("another request queued")
                elif time.perf_counter() >= deadline:
                    interrupted.append("synthetic request exceeded its wall-time budget")
                if interrupted:
                    own_socket.shutdown(socket.SHUT_RDWR)
                    return
            except (OSError, RuntimeError, ValueError):
                if interrupted:
                    return
    worker = threading.Thread(target=sample, daemon=True)
    worker.start()
    first = None
    terminal_time = None
    final = None
    chunks = 0
    try:
        http.request("POST", "/completion", json.dumps(payload, separators=(",", ":")).encode(),
                     {"Content-Type": "application/json", "Cache-Control": "no-cache"})
        resp = http.getresponse()
        if resp.status != 200:
            detail = resp.read(400).decode(errors="replace")
            raise RuntimeError(f"/completion HTTP {resp.status}: {detail}")
        assert "text/event-stream" in resp.getheader("Content-Type", "")
        for line in resp:
            if not line.startswith(b"data:"):
                continue
            event = json.loads(line[5:])
            if event.get("error"):
                raise RuntimeError(str(event["error"]))
            if event.get("content"):
                if first is None:
                    first = time.perf_counter()
                chunks += 1
            if event.get("stop"):
                final = event
                terminal_time = time.perf_counter()
                break
    except (OSError, ValueError) as exc:
        if interrupted and interrupted[0] == "another request queued":
            raise Occupied(interrupted[0]) from exc
        raise
    finally:
        http.close()
        ended.set()
        worker.join(3)
    if interrupted:
        if interrupted[0] == "another request queued":
            raise Occupied(interrupted[0])
        raise TimeoutError(interrupted[0])
    assert final and first is not None and terminal_time is not None and chunks > 1, "no complete content stream"
    assert final["tokens_evaluated"] == len(tokens) and final["tokens_predicted"] == output, {
        "input": [final["tokens_evaluated"], len(tokens)],
        "output": [final["tokens_predicted"], output],
    }
    timing = final["timings"]
    assert final["tokens_cached"] == 0 and timing["cache_n"] == 0 and timing["prompt_n"] == len(tokens)
    assert timing["predicted_n"] == output and len(final["tokens"]) == output
    assert timing["prompt_per_second"] > 0 and timing["predicted_per_second"] > 0
    assert timing.get("draft_n_accepted", 0) > 0, "DFlash2 drafted nothing verifiable"
    trace_gpu(gpus, b.metrics())
    assert set(gpus) == {"0", "1"}, "missing two-GPU samples"
    return {"phase": phase, "input_tokens": len(tokens), "output_tokens": output, "cached_tokens": 0,
            "prefill_tokens": int(timing["prompt_n"]), "decode_tokens": output - 1, "chunks": chunks,
            "first_text_s": round(first - start, 5), "wall_s": round(terminal_time - start, 5),
            "prefill_s": round(timing["prompt_ms"] / 1000, 6), "decode_s": round(timing["predicted_ms"] / 1000, 6),
            "prefill_tps": round(timing["prompt_per_second"], 4), "decode_tps": round(timing["predicted_per_second"], 4),
            "drafted": timing["draft_n"], "accepted": timing["draft_n_accepted"],
            "token_ids_sha256": fingerprint(final["tokens"]), "gpu": gpus, "utc": stamp()}


def run_when_idle(b, model, payload, n_out, phase):
    until = time.monotonic() + 48
    while time.monotonic() < until:
        if b.idle():
            try:
                return one(b, model, payload, n_out, phase)
            except Occupied:
                pass
        time.sleep(1.8)
    raise RuntimeError("production traffic took priority; stopped the benchmark")


def aggregates(rows, targets):
    runs = []
    for n in targets:
        selected = [r for r in rows if r["input_tokens"] == n and r["phase"] == "measured"]
        if not selected:
            continue
        result = {"input_tokens": n, "n": len(selected), "output_tokens": selected[0]["output_tokens"],
                  "cached_tokens": sorted({r["cached_tokens"] for r in selected}),
                  "greedy_token_streams_identical": len({r["token_ids_sha256"] for r in selected}) == 1}
        for k in ("first_text_s", "wall_s", "prefill_tps", "decode_tps"):
            result[k] = round(statistics.mean(r[k] for r in selected), 6)
        result["peak_used_mib"] = [max(r["gpu"][i]["peak_used_mib"] for r in selected) for i in ("0","1")]
        result["draft_proposed"] = sum(r["drafted"] for r in selected)
        result["draft_accepted"] = sum(r["accepted"] for r in selected)
        runs.append(result)
    return runs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", default=8080, type=int)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--prefill-chunk", type=int, choices=(512,1024), default=1024)
    p.add_argument("--smoke", action="store_true", help="Only run one bounded 256-input/16-output probe")
    p.add_argument("--include-64k", action="store_true",
                   help="Also run one cold 65,536-input/32-output sample")
    p.add_argument("--interleaved", action="store_true",
                   help="Warm every shape, then interleave the 3/3/2 fixed-context samples")
    args = p.parse_args()
    if args.smoke and (args.interleaved or args.include_64k):
        p.error("--smoke cannot be combined with --interleaved or --include-64k")
    b = native.Bench(args.port)
    model, version = expected_profile(b, args.prefill_chunk)
    shapes = ((256, 0, 1),) if args.smoke else SHAPES
    sizes = [q[0] for q in shapes] + ([65536] if args.include_64k else [])
    inputs = corpus(b, model, sizes)
    report = {"utc_start": stamp(), "server": version, "model": model,
              "profile": {"max_context": CONTEXT, "kv": "k8v4", "sliding_kv": "fp16", "tensor_split": [3,5],
                          "prefill_chunk": args.prefill_chunk, "embedding_residency": "host", "draft_tokens": 4,
                          "vision_max_merged": 512, "max_concurrency": 1, "scope": "single idle loopback SSE"},
              "method": {"endpoint": "/completion", "corpus": TAG, "cache_prompt": False, "ignore_eos": True,
                         "seed": 42, "temperature": 0, "timing": "per-request engine timings plus client first SSE text",
                         "gpu_sampling_seconds": .25},
              "prompt_token_ids_sha256": {n: fingerprint(v) for n,v in inputs.items()},
              "status": "in_progress", "rows": [], "means": []}
    def save():
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        tmp.replace(args.output)
    if args.interleaved:
        schedule = [(goal, "warmup", 32) for goal, _, _ in shapes]
        schedule += [(goal, "measured", OUTPUT_TOKENS)
                     for goal in (2048, 16384, 30000, 30000, 16384, 2048, 2048, 16384)]
        report["method"].update(request_order="interleaved", measured_pause_seconds=0.3,
                                warmup_tokens_per_shape=32)
    else:
        schedule = [(goal, phase, 16 if args.smoke else 32 if phase == "warmup" else OUTPUT_TOKENS)
                    for goal, warmups, reps in shapes
                    for phase in ["warmup"] * warmups + ["measured"] * reps]
    if args.include_64k:
        schedule.append((65536,"long",32))
        report["method"].update(long_context_input_tokens=65536,long_context_output_tokens=32)
    save()
    try:
        for goal, phase, count in schedule:
            row = run_when_idle(b, model, inputs[goal], count, phase)
            report["rows"].append(row)
            report["means"] = aggregates(report["rows"], inputs)
            print(json.dumps({k: row[k] for k in ("phase","input_tokens","output_tokens","cached_tokens",
                  "first_text_s","prefill_tps","decode_tps","wall_s","accepted","drafted")}), flush=True)
            save()
            if args.interleaved:
                if phase == "measured":
                    time.sleep(0.3)
            else:
                time.sleep(1.5)
    except BaseException:
        report["status"] = "not_completed"
        report["utc_end"] = stamp()
        save()
        raise
    report["status"] = "complete"
    report["utc_end"] = stamp()
    save()


if __name__ == "__main__":
    main()
