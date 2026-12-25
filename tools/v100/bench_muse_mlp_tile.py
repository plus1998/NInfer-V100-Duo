#!/usr/bin/env python3
"""Measure a dedicated loopback Muse instance; never start, stop or reconfigure it."""

import argparse
from contextlib import closing
import hashlib
from http.client import HTTPConnection
import json
from pathlib import Path
import re
import statistics
import time

COUNTERS = {
    "tokens": "llamacpp:tokens_predicted_total",
    "seconds": "llamacpp:tokens_predicted_seconds_total",
    "rounds": "llamacpp:n_decode_total",
    "drafted": "ninfer:draft_tokens_total",
    "accepted": "ninfer:draft_accepted_tokens_total",
}
PENDING = ("llamacpp:requests_processing", "llamacpp:requests_deferred")
SYSTEM = "You are completing a local engineering benchmark. Follow the output specification exactly."


def prompt(kind, rep):
    head = f"Controlled V100 systems benchmark: workload {kind}, corpus {rep}.\n"
    if kind == "code":
        body = "\n".join(
            f"def put_{i:03d}(name, value): return cache.setdefault(name + ':k{i * 11 + 7}', str(value))"
            for i in range(45)
        )
        tail = (
            "\nWrite a long Python pytest module with more than 30 individual tests for these helpers. "
            "Start immediately with imports and no Markdown. Continue writing full tests."
        )
    else:
        colors = ["blue", "purple", "red", "black", "silver", "peach"]
        body = "\n".join(
            f"Entry {i:03d}, source shelf {(i * 13 + 5) % 29}, status pending, part {colors[i % 6]}, cost {11 + i % 37}. "
            f"Detail: confirm packaging, destination zone {i % 13}, count {i % 7 + 1}, ref serial R{i * 19 + 37}."
            for i in range(120)
        )
        tail = (
            "\nReturn a long numbered English inventory review. Include a complete recommendation for each of "
            "40 entries, without a title/summary. Continue until the checklist is complete."
        )
    return head + body + tail


class TestServer:
    def __init__(self, port):
        self.port = port

    def get(self, path):
        with closing(HTTPConnection("127.0.0.1", self.port, timeout=7)) as conn:
            conn.request("GET", path)
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError(f"{path} returned HTTP {response.status}")
            return response.read()

    def config(self):
        model = json.loads(self.get("/v1/models"))["data"][0]
        flags = model["status"]["args"]
        exact = {
            "--host": "127.0.0.1", "--port": str(self.port), "--devices": "0,1", "--spec": "dflash2",
            "--draft-tokens": "4", "--kv-dtype": "k8v4", "--max-context": "1048576", "--prefill-chunk": "512",
            "--tensor-split": "3,7", "--tensor-parallel-transport": "peer-write",
            "--max-concurrency": "1", "--embedding-residency": "host", "--vision-max-merged": "512",
        }
        for flag, value in exact.items():
            if flag not in flags or flags[flags.index(flag) + 1] != value:
                raise RuntimeError(f"Reproduce the recorded A/B settings: expected {flag} {value}")
        if "--vision" not in flags or "--no-cuda-graph" in flags:
            raise RuntimeError("Expected vision available and CUDA graphs on")
        if model["max_model_len"] != 1048576 or "Muse Glimmer" not in model["id"]:
            raise RuntimeError("Unexpected model or context")
        return model["id"]

    def metrics(self):
        values = {}
        for line in self.get("/metrics").decode().splitlines():
            fields = line.split()
            if len(fields) >= 2 and fields[0] in (*COUNTERS.values(), *PENDING):
                values[fields[0]] = float(fields[1])
        if any(values[name] != 0 for name in PENDING):
            raise RuntimeError("The dedicated benchmark server has other traffic")
        return values

    def chat(self, model, text, n=256):
        body = {
            "model": model, "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
            "reasoning_effort": "none", "temperature": 0, "seed": 42, "max_tokens": n,
            "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True},
        }
        first = None
        done = False
        usage = {}
        result = hashlib.sha256()
        with closing(HTTPConnection("127.0.0.1", self.port, timeout=75)) as conn:
            start = time.perf_counter()
            conn.request("POST", "/v1/chat/completions", json.dumps(body).encode(),
                         {"Content-Type": "application/json", "Cache-Control": "no-cache"})
            response = conn.getresponse()
            if response.status != 200 or "text/event-stream" not in response.getheader("Content-Type", ""):
                raise RuntimeError(f"Expected SSE, got HTTP {response.status}")
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                event = json.loads(data)
                if "error" in event:
                    raise RuntimeError("The test server returned an SSE error")
                if event.get("usage"):
                    usage = event["usage"]
                for item in event.get("choices", []):
                    if piece := item.get("delta", {}).get("content"):
                        if first is None:
                            first = time.perf_counter() - start
                        result.update(piece.encode())
        if not done or first is None or usage.get("completion_tokens") != n:
            raise RuntimeError("Missing data or output did not reach the fixed token count")
        return {
            "inputs": usage["prompt_tokens"], "outputs": n,
            "cache": usage.get("prompt_tokens_details", {}).get("cached_tokens"), "ttft_s": first,
            "content_sha256": result.hexdigest(),
        }


def check_probes(log, mode):
    lines = log.read_text(errors="replace").splitlines()
    enabled = [row for row in lines if row.startswith("MUSE_TILE_ENABLED ") and "matrices=104 " in row]
    cases = [row for row in lines if row.startswith("MUSE_TILE_PROBE ")]
    if mode == "A":
        if enabled or cases:
            raise RuntimeError("A log is not from a fresh baseline process")
        return 0
    if len(enabled) != 2 or {int(re.search(r"rank=(\d+)", row)[1]) for row in enabled} != {0, 1}:
        raise RuntimeError("B must show two freshly tiled SM70 ranks")
    if any("matrices=104" not in row or "resident_extra=0" not in row for row in enabled):
        raise RuntimeError("B did not tile exactly both MLP matrices of all 52 blocks per rank")
    records = {tuple(re.search(r"rank=(\d+) projection=(\w+) .* m=(\d+) saturated=(\d+)", row).groups())
               for row in cases if "changed=0 nonfinite=0 max_abs=0" in row}
    expected = {
        (rank, projection, str(m), str(saturated))
        for rank in ("0", "1") for projection in ("gate_up", "down")
        for m, saturated in ((1, 0), (5, 0), (8, 0), (33, 0), (65, 0), (5, 1),
                             (64, 0), (127, 0), (128, 0), (129, 0), (511, 0), (512, 0), (512, 1))
    }
    if len(cases) != len(expected) or records != expected:
        raise RuntimeError("B did not complete all real-weight FP32 bitwise comparisons")
    reuse = [row for row in lines if row.startswith("MUSE_REUSE_PROBE ")]
    reuse_records = {
        tuple(re.search(r"rank=(\d+) projection=(\w+) .* m=(\d+) saturated=(\d+)", row).groups())
        for row in reuse if "changed=0 nonfinite=0 max_abs=0" in row
    }
    projections = ("gate_up", "down")
    if any(row.startswith("MUSE_ATTN_TILE_ENABLED ") for row in lines):
        projections += ("qkvg", "output")
    expected_reuse = {
        (rank, projection, str(m), str(saturated))
        for rank in ("0", "1") for projection in projections
        for m, saturated in ((513, 0), (769, 0), (1024, 0), (1024, 1))
    }
    if len(reuse) != len(expected_reuse) or reuse_records != expected_reuse:
        raise RuntimeError("B did not complete exact wide weight-reuse comparisons")
    return len(records)


def measure(args):
    # Do not accidentally benchmark the user's ordinary listener.
    if not 1024 <= args.port <= 65535 or args.port == 8080:
        raise RuntimeError("Select a dedicated loopback test port, not 8080")
    nprobe = check_probes(args.server_log, args.mode)
    server = TestServer(args.port)
    model = server.config()
    server.metrics()
    server.chat(model, "Write a short guide to sorting tea leaves by size.", 64)
    rows = []
    for kind in ("code", "analysis"):
        for rep in range(3):
            for reuse in (("fresh", "repeat") if rep == 0 else ("fresh",)):
                before = server.metrics()
                row = server.chat(model, prompt(kind, rep))
                after = server.metrics()
                d = {key: after[name] - before[name] for key, name in COUNTERS.items()}
                if d["tokens"] != 256 or d["seconds"] <= 0 or d["rounds"] <= 0 or d["drafted"] <= 0:
                    raise RuntimeError("Engine counters did not match the isolated DFlash2 request")
                rows.append(dict(row, kind=kind, rep=rep, reuse=reuse, decode_tps=d["tokens"] / d["seconds"],
                                 decode_ms_per_round=1000 * d["seconds"] / d["rounds"],
                                 rounds=d["rounds"], accepted=d["accepted"], drafted=d["drafted"]))
    with args.output.open("x") as out:
        json.dump({"mode": args.mode, "model": model, "probes_passed": nprobe, "requests": rows}, out, indent=2)
        out.write("\n")


def compare(a, b):
    old, new = (json.loads(path.read_text()) for path in (a, b))
    if old["mode"] != "A" or new["mode"] != "B" or old["model"] != new["model"] or new["probes_passed"] != 24:
        raise RuntimeError("Use the A and B receipts for the same verified checkpoint")
    previous, current = old["requests"], new["requests"]
    if len(previous) != 8 or len(current) != 8:
        raise RuntimeError("Each phase must contain all eight requests")
    pair_fields = ("kind", "rep", "reuse", "inputs", "outputs", "cache",
                   "rounds", "drafted", "accepted", "content_sha256")
    for x, y in zip(previous, current, strict=True):
        if any(x[field] != y[field] for field in pair_fields):
            raise RuntimeError(f"Content, cache or speculation differed for {x['kind']}/{x['rep']}/{x['reuse']}")
    for kind in ("code", "analysis"):
        for mode in ("fresh", "repeat"):
            med = [statistics.median(x["decode_tps"] for x in rr if (x["kind"], x["reuse"]) == (kind, mode))
                   for rr in (previous, current)]
            print(f"{kind} {mode}: {med[0]:.2f} -> {med[1]:.2f} tok/s ({med[1] / med[0] - 1:+.1%})")
    print("All eight outputs, input counts and draft counts agree.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("measure")
    run.add_argument("--port", required=True, type=int)
    run.add_argument("--mode", required=True, choices=("A", "B"))
    run.add_argument("--server-log", required=True, type=Path)
    run.add_argument("--output", required=True, type=Path)
    diff = sub.add_parser("compare")
    diff.add_argument("a", type=Path)
    diff.add_argument("b", type=Path)
    args = parser.parse_args()
    if args.command == "measure":
        measure(args)
    else:
        compare(args.a, args.b)


if __name__ == "__main__":
    main()
