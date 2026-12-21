#!/usr/bin/env python3
"""Smoke the running V100 Duo Muse HTTP process; no model loading or files written here."""

import argparse
import base64
import csv
import json
import re
import struct
import subprocess
import threading
import time
import urllib.request
import zlib
from urllib.parse import urlsplit


def gpu_samples(stop, records):
    while not stop.is_set():
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=7,
        )
        for index, utilization, memory in csv.reader(output.splitlines()):
            if index.strip() in ("0", "1"):
                records.setdefault(int(index), []).append((int(utilization), int(memory)))
        stop.wait(0.25)


def request(url, route, payload=None, timeout=180):
    headers = {"Content-Type": "application/json"}
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode()
    return urllib.request.urlopen(
        urllib.request.Request(url + route, data=data, headers=headers), timeout=timeout
    )


def payload(model, prompt, stream=False):
    return {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "reasoning_effort": "none",
        "max_tokens": 192,
        "stream": stream,
        **({"stream_options": {"include_usage": True}} if stream else {}),
    }


def complete(url, model, prompt):
    started = time.monotonic()
    with request(url, "/v1/chat/completions", payload(model, prompt)) as reply:
        value = json.load(reply)
    text = value["choices"][0]["message"]["content"]
    assert isinstance(text, str) and text.strip(), "no final answer"
    assert value["usage"]["completion_tokens"] > 1, value["usage"]
    return {"text": text, "usage": value["usage"], "wall_s": round(time.monotonic() - started, 3)}


def streaming(url, model, prompt):
    text = []
    done = False
    usage = None
    t_first = None
    started = time.monotonic()
    with request(url, "/v1/chat/completions", payload(model, prompt, True)) as reply:
        assert "text/event-stream" in reply.headers.get("Content-Type", ""), reply.headers
        for raw in reply:
            if not raw.startswith(b"data:"):
                continue
            data = raw[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            packet = json.loads(data)
            if packet.get("usage"):
                usage = packet["usage"]
            for choice in packet.get("choices", []):
                fragment = choice.get("delta", {}).get("content")
                if fragment:
                    if t_first is None:
                        t_first = time.monotonic()
                    text.append(fragment)
    assert done and t_first is not None and text, "stream did not finish with text and [DONE]"
    now = time.monotonic()
    return {
        "text": "".join(text),
        "usage": usage,
        "wall_s": round(now - started, 3),
        "first_content_s": round(t_first - started, 3),
    }


def solid_png(rgb, width=256, height=256):
    """Make a plain PNG test input without any image package or external fixture."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    raw = (b"\x00" + bytes(rgb) * width) * height
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def image_color(url, model, rgb):
    data_url = "data:image/png;base64," + base64.b64encode(solid_png(rgb)).decode()
    return complete(url, model, [
        {"type": "text", "text": "What is the main color in this image? Answer in one complete English sentence."},
        {"type": "image_url", "image_url": {"url": data_url, "detail": "low"}},
    ])


def draft_metrics(url):
    with request(url, "/metrics") as reply:
        lines = reply.read().decode()
    return {
        name: int(float(re.search(rf"^ninfer:{name}\s+([0-9.eE+\-]+)$", lines, re.M)[1]))
        for name in ("draft_tokens_total", "draft_accepted_tokens_total")
    }


def tool_round_trip(url, model):
    query = payload(model, "Use the lookup_platform tool for station code WQ17, then report the platform.")
    tools = [{
        "type": "function",
        "function": {
            "name": "lookup_platform",
            "description": "Get the departure platform from a station code.",
            "parameters": {
                "type": "object",
                "properties": {"station_code": {"type": "string"}},
                "required": ["station_code"],
                "additionalProperties": False,
            },
        },
    }]
    query["tools"] = tools
    query["tool_choice"] = {"type": "function", "function": {"name": "lookup_platform"}}
    with request(url, "/v1/chat/completions", query) as reply:
        choice = json.load(reply)["choices"][0]
    assert choice["finish_reason"] == "tool_calls", choice
    call, = choice["message"]["tool_calls"]
    assert call["function"]["name"] == "lookup_platform", call
    args = json.loads(call["function"]["arguments"])
    assert args == {"station_code": "WQ17"}, args
    # No actual external action. Only replay a synthetic tool result to the engine.
    follow_up = {**query, "tool_choice": "none", "messages": [
        *query["messages"], choice["message"],
        {"role": "tool", "tool_call_id": call["id"], "content": '{"platform":"LIME-897"}'},
    ]}
    with request(url, "/v1/chat/completions", follow_up) as reply:
        answer = json.load(reply)["choices"][0]["message"]["content"]
    assert "LIME-897" in answer, answer
    return {"args": args, "answer": answer}


def inventory_question(count, label):
    records = "".join(
        f"Inventory line {i:03}: three clean towels, two ceramic cups, and one spare tray.\n"
        for i in range(count)
    )
    return (
        f"The workshop door access label is {label}.\n" + records
        + "\nWhat is the workshop door access label? Answer briefly."
    )


def gpu_process_memory(server_pid):
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=7,
    )
    devices = {}
    for uuid, pid, mem in csv.reader(output.splitlines()):
        if int(pid) == server_pid:
            devices[uuid.strip()] = int(mem)
    assert len(devices) == 2 and min(devices.values()) >= 2048, devices
    return sorted(devices.values())


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--url", default="http://127.0.0.1:8080")
    arg.add_argument("--pid", type=int, required=True, help="expected CUDA-using server process")
    arg.add_argument("--long", action="store_true", help="also cross Muse's sliding attention length")
    arg.add_argument("--near-limit", action="store_true", help="verify retrieval near 32K tokens")
    arg.add_argument("--vision", action="store_true", help="verify two different real PNG inputs")
    arg.add_argument("--draft", action="store_true", help="require actual accepted speculative tokens")
    arg.add_argument("--require-duo", action="store_true", help="require the built +duo-muse backend")
    arg.add_argument("--tools", action="store_true", help="verify a synthetic tool-result round trip")
    opts = arg.parse_args()
    target = urlsplit(opts.url)
    if target.scheme != "http" or target.hostname not in ("127.0.0.1", "localhost", "::1"):
        arg.error("the smoke runner only contacts the loopback service")
    with request(opts.url, "/health") as reply:
        health = json.load(reply)
    assert health.get("status") == "ok", health
    if opts.require_duo:
        assert health.get("version", "").endswith("+duo-muse"), health
    draft_before = draft_metrics(opts.url) if opts.draft else None
    with request(opts.url, "/v1/models") as reply:
        model = json.load(reply)["data"][0]["id"]
    assert "muse" in model.lower(), model
    allocated = gpu_process_memory(opts.pid)
    stop = threading.Event()
    samples = {}
    monitor = threading.Thread(target=gpu_samples, args=(stop, samples))
    monitor.start()
    try:
        maths = complete(
            opts.url,
            model,
            "What is (17 + 25) times 3? Explain every step in two complete English sentences.",
        )
        print(json.dumps({"math": maths}, ensure_ascii=False), flush=True)
        assert "126" in maths["text"] and len(maths["text"].split()) >= 9, maths
        chinese = streaming(
            opts.url,
            model,
            "请用两句完整的简体中文解释冰块放进温水为什么会融化，明确说到热量从水传到冰。",
        )
        print(json.dumps({"chinese_stream": chinese}, ensure_ascii=False), flush=True)
        assert len(re.findall(r"[\u4e00-\u9fff]", chinese["text"])) >= 18, chinese
        assert re.search(r"热量|传热|吸热", chinese["text"]), chinese
        if opts.long:
            long = complete(opts.url, model, inventory_question(200, "COBALT-413"))
            print(json.dumps({"long_prefill": long}, ensure_ascii=False), flush=True)
            assert long["usage"]["prompt_tokens"] > 2048 and "COBALT-413" in long["text"], long
        if opts.near_limit:
            near = complete(opts.url, model, inventory_question(1700, "JUNIPER-579"))
            print(json.dumps({"near_limit": near}, ensure_ascii=False), flush=True)
            assert 28672 < near["usage"]["prompt_tokens"] < 32768 and "JUNIPER-579" in near["text"], near
        if opts.vision:
            for color, rgb in {"red": (240, 21, 31), "blue": (13, 65, 239)}.items():
                vision = image_color(opts.url, model, rgb)
                print(json.dumps({"vision": color, "result": vision}, ensure_ascii=False), flush=True)
                assert re.search(rf"\b{color}\b", vision["text"], re.I), vision
        if opts.tools:
            print(json.dumps({"tools": tool_round_trip(opts.url, model)}, ensure_ascii=False), flush=True)
        if draft_before is not None:
            deadline = time.monotonic() + 4
            while True:
                now = draft_metrics(opts.url)
                delta = {key: now[key] - old for key, old in draft_before.items()}
                if delta["draft_accepted_tokens_total"] > 0 or time.monotonic() >= deadline:
                    break
                time.sleep(0.15)
            print(json.dumps({"draft": delta}), flush=True)
            assert 0 < delta["draft_accepted_tokens_total"] <= delta["draft_tokens_total"], delta
    finally:
        stop.set()
        monitor.join()
    peaks = {i: max(s[0] for s in values) for i, values in samples.items()}
    assert len(peaks) == 2 and min(peaks.values()) >= 5, peaks
    # Both rows in one nvidia-smi query represent the same sampling window.
    paired_peak = max((min(a[0], b[0]) for a, b in zip(samples[0], samples[1])), default=0)
    assert paired_peak >= 5, paired_peak
    print(
        json.dumps(
            {
                "health": health,
                "model": model,
                "server_vram_mib_sorted": allocated,
                "peak_gpu_utilization_percent": peaks,
                "simultaneous_gpu_utilization_percent_lower_of_two": paired_peak,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
