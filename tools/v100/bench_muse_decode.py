#!/usr/bin/env python3
"""Controlled synthetic Muse code/analysis decode benchmark on an idle loopback server.

The script never starts/stops a service, changes power, reads user requests or
changes model/quantization settings. A repeated prompt is measured separately;
the three fresh requests per scenario have the same bounded output length.
"""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import time
import urllib.request

MET = ("llamacpp:prompt_tokens_total", "llamacpp:prompt_seconds_total",
       "llamacpp:tokens_predicted_total", "llamacpp:tokens_predicted_seconds_total",
       "llamacpp:n_decode_total", "ninfer:draft_tokens_total",
       "ninfer:draft_accepted_tokens_total")
IDLE = ("llamacpp:requests_processing", "llamacpp:requests_deferred")
SYSTEM = "You are completing a local engineering benchmark. Follow the output specification exactly."


def prompt(kind, rep):
    head = f"Controlled V100 systems benchmark: workload {kind}, corpus {rep}.\n"
    if kind == "code":
        body = "\n".join(f"def put_{i:03d}(name, value): return cache.setdefault(name + ':k{i*11+7}', str(value))" for i in range(45))
        tail = "\nWrite a long Python pytest module with more than 30 individual tests for these helpers. Start immediately with imports and no Markdown. Continue writing full tests."
    else:
        colors = ["blue", "purple", "red", "black", "silver", "peach"]
        body = "\n".join(f"Entry {i:03d}, source shelf {(i*13+5)%29}, status pending, part {colors[i%6]}, cost {11+i%37}. "
                         f"Detail: confirm packaging, destination zone {i%13}, count {i%7+1}, ref serial R{i*19+37}." for i in range(120))
        tail = "\nReturn a long numbered English inventory review. Include a complete recommendation for each of 40 entries, without a title/summary. Continue until the checklist is complete."
    return head + body + tail


class Bench:
    def __init__(self, port, expected_power):
        self.url = f"http://127.0.0.1:{port}"
        self.expected_power = expected_power

    def get(self, path, body=None, timeout=5):
        return urllib.request.urlopen(urllib.request.Request(
            self.url + path, data=json.dumps(body).encode() if body is not None else None,
            headers={"Content-Type":"application/json"}), timeout=timeout)

    def metrics(self):
        with self.get("/metrics") as f:
            values = {}
            for line in f.read().decode().splitlines():
                words = line.split()
                if len(words) > 1 and words[0] in MET + IDLE:
                    values[words[0]] = float(words[1])
            if any(k not in values for k in MET + IDLE):
                raise RuntimeError("server did not expose the required Muse metrics")
            return values

    def idle(self):
        values = self.metrics()
        if any(values[k] != 0 for k in IDLE):
            raise RuntimeError("server busy; refusing to queue a synthetic request")
        return values

    def after_request(self):
        # A final SSE usage event can be seen just before the worker releases
        # its slot. Never wait behind someone else's queued request.
        for _ in range(10):
            values=self.metrics()
            if values[IDLE[1]]!=0:raise RuntimeError("another request queued")
            if values[IDLE[0]]==0:return values
            time.sleep(.05)
        raise RuntimeError("synthetic request did not return the server to idle")

    def power(self):
        q = subprocess.check_output(
            ["nvidia-smi","--query-gpu=index,power.limit","--format=csv,noheader,nounits"], text=True)
        limits = [float(row.split(",")[1]) for row in q.splitlines()]
        if len(limits) != 2 or any(abs(x-self.expected_power) > .1 for x in limits):
            raise RuntimeError(f"expected two {self.expected_power} W limits, got {limits}")
        return limits

    def payload(self, model, kind, rep):
        return {"model":model,"messages":[{"role":"system","content":SYSTEM},
                {"role":"user","content":prompt(kind,rep)}],"reasoning_effort":"none",
                "temperature":0,"seed":42,"max_tokens":256,"ignore_eos":True}

    def measure(self, model, kind, rep, cache_mode):
        pre=self.idle(); self.power()
        data=self.payload(model,kind,rep)
        data.update({"stream":True,"stream_options":{"include_usage":True}})
        start=time.perf_counter();first=None;usage=None;out=[];done=False
        with self.get("/v1/chat/completions",data,75) as f:
            for line in f:
                if not line.startswith(b"data:"):continue
                buf=line[5:].strip()
                if buf==b"[DONE]":done=True;break
                if not buf:continue
                d=json.loads(buf)
                if "error" in d:raise RuntimeError("synthetic generation failed")
                usage=d.get("usage") or usage
                for choice in d.get("choices",[]):
                    content=choice.get("delta",{}).get("content")
                    if content:
                        if first is None:first=time.perf_counter()-start
                        out.append(content)
        if not done or not usage or first is None or usage["completion_tokens"]!=256:
            raise RuntimeError("incomplete fixed-output request")
        post=self.after_request();self.power()
        delta={k:post[k]-pre[k] for k in MET}
        sec=delta["llamacpp:tokens_predicted_seconds_total"]
        tokens=delta["llamacpp:tokens_predicted_total"]; rounds=delta["llamacpp:n_decode_total"]
        return {"kind":kind,"rep":rep,"mode":cache_mode,"prompt":usage["prompt_tokens"],
                "cached":usage.get("prompt_tokens_details",{}).get("cached_tokens"),
                "output":usage["completion_tokens"],
                "sha256":hashlib.sha256("".join(out).encode()).hexdigest(),"ttft":round(first,5),
                "decode_tps":round(tokens/sec,6),"decode_ms_per_round":round(sec*1000/rounds,6),
                "rounds":rounds,"drafted":delta["ninfer:draft_tokens_total"],
                "accepted":delta["ninfer:draft_accepted_tokens_total"],"decode_tokens":tokens}

    def token_probe(self, model):
        pre=self.idle();self.power()
        data=self.payload(model,"code",0);data.update({"stream":False,"logprobs":True,"top_logprobs":0})
        with self.get("/v1/chat/completions",data,75) as f:answer=json.load(f)
        post=self.after_request();self.power()
        if answer["usage"]["completion_tokens"]!=256:raise RuntimeError("incomplete token probe")
        entry=answer["choices"][0];tokens=entry.get("logprobs",{}).get("content",[])
        if not 0<len(tokens)<=256:raise RuntimeError("token probe returned no visible records")
        records=[{"token":x.get("token"),"bytes":x.get("bytes"),"logprob":x.get("logprob")} for x in tokens]
        sequence=[(x["token"],x["bytes"]) for x in records]
        return {"usage_completion_tokens":256,"count":len(records),
                "token_sha256":hashlib.sha256(json.dumps(sequence,ensure_ascii=False,separators=(",",":")).encode()).hexdigest(),
                "text_sha256":hashlib.sha256(entry["message"]["content"].encode()).hexdigest(),
                "logprob_sha256":hashlib.sha256(json.dumps([x["logprob"] for x in records],separators=(",",":")).encode()).hexdigest(),
                "drafted":post["ninfer:draft_tokens_total"]-pre["ninfer:draft_tokens_total"],
                "accepted":post["ninfer:draft_accepted_tokens_total"]-pre["ninfer:draft_accepted_tokens_total"],
                "rounds":post["llamacpp:n_decode_total"]-pre["llamacpp:n_decode_total"],"records":records}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port",type=int,default=8080)
    parser.add_argument("--expected-power",type=float,default=300)
    parser.add_argument("--prefill-chunk",type=int,choices=(512,1024),default=1024)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--token-proof",type=Path,help="Optional synthetic per-visible-token records")
    args=parser.parse_args();b=Bench(args.port,args.expected_power)
    power=b.power()
    with b.get("/health") as f:health=json.load(f)
    with b.get("/v1/models") as f:info=json.load(f)["data"][0]
    settings=info["status"]["args"]
    expected={"--devices":"0,1","--max-context":"1048576","--kv-dtype":"k8v4","--tensor-split":"3,5",
              "--prefill-chunk":str(args.prefill_chunk),"--embedding-residency":"host","--max-concurrency":"1",
              "--spec":"dflash2","--draft-tokens":"4","--vision-max-merged":"512",
              "--tensor-parallel-transport":"peer-write","--host":"127.0.0.1"}
    for k,v in expected.items():
        vals=[settings[i+1] for i,x in enumerate(settings[:-1]) if x==k]
        if not vals or vals[-1]!=v:raise RuntimeError(f"wrong benchmark profile {k}: {vals}")
    if "--vision" not in settings or "--no-cuda-graph" in settings:
        raise RuntimeError("benchmark requires vision loaded and CUDA graphs enabled")
    b.idle()
    rows=[]
    for kind,rep,repeat in (("code",0,True),("code",1,False),("code",2,False),
                             ("analysis",0,True),("analysis",1,False),("analysis",2,False)):
        rows.append(b.measure(info["id"],kind,rep,"fresh"))
        print(json.dumps(rows[-1]),flush=True)
        if repeat:
            rows.append(b.measure(info["id"],kind,rep,"repeat"));print(json.dumps(rows[-1]),flush=True)
    token=b.token_probe(info["id"])
    if args.token_proof:
        args.token_proof.write_text(json.dumps(token,indent=2)+"\n")
    summary={}
    for kind in ("code","analysis"):
        fresh=[r for r in rows if r["kind"]==kind and r["mode"]=="fresh"]
        summary[kind]={"mean_decode_tps":statistics.mean(r["decode_tps"] for r in fresh),
                       "mean_round_ms":statistics.mean(r["decode_ms_per_round"] for r in fresh),
                       "mean_ttft_s":statistics.mean(r["ttft"] for r in fresh),
                       "peak_decode_tps":max(r["decode_tps"] for r in fresh)}
    result={"server":health["version"],"model":info["id"],"profile":expected,
            "power_limit_w":power,"rows":rows,"means":summary,
            "aggregate_decode_tps":sum(r["decode_tokens"] for r in rows)/sum(r["decode_tokens"]/r["decode_tps"] for r in rows),
            "token_probe":{k:v for k,v in token.items() if k!="records"}}
    b.power()
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({"aggregate":result["aggregate_decode_tps"],"means":summary}),flush=True)


if __name__=="__main__":
    main()
