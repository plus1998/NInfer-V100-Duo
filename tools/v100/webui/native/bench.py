#!/usr/bin/env python3
"""One-slot synthetic Muse text benchmark. Does not clear any user's prefix/cache."""
import argparse
from datetime import datetime, timezone
from http.client import HTTPConnection
from pathlib import Path
import json, math, threading, time, socket

METRICS=("llamacpp:prompt_tokens_total","llamacpp:prompt_seconds_total",
         "llamacpp:tokens_predicted_total","llamacpp:tokens_predicted_seconds_total",
         "llamacpp:requests_processing","llamacpp:requests_deferred","ninfer:prefix_cache_hit_tokens_total",
         "ninfer:draft_tokens_total", "ninfer:draft_accepted_tokens_total")
SYSTEM='You are an engineering writer reviewing a synthetic dataset. Follow the last instruction exactly.'
HEADER='Synthetic benchmark {name}; tests identifiers, prose, table rows, and format constraints. Preserve the title.'
TAIL=('end of input. Use the available record types to write a substantial numbered checklist in English. '
      'For each item give a short name followed by a concrete reason for the test in a full sentence. '
      'Write 40 items to exercise response streaming; no preamble, no code fences, no conclusions. Subject: local model reliability.')
def metric_key(line):
    return line.lstrip().split(' ',1)[0]

class Bench:
    def __init__(self,port):
        self.port=port
    def session(self,uri,body=None,timeout=5):
        c=HTTPConnection("127.0.0.1",self.port,timeout=timeout)
        h={"Content-Type":"application/json","Cache-Control":"no-cache"}
        c.request("GET" if body is None else "POST",uri,json.dumps(body,ensure_ascii=False).encode() if body is not None else None,h)
        r=c.getresponse()
        if r.status!=200:
            detail=r.read(300)
            c.close()
            raise RuntimeError(f"HTTP {r.status} {uri}: {detail.decode(errors='replace')}")
        return c,r
    def get(self,uri,body=None):
        c,r=self.session(uri,body)
        try: return json.load(r)
        finally: c.close()
    def metrics(self):
        c,r=self.session("/metrics",timeout=2)
        try:
            plain=r.read().decode()
        finally: c.close()
        vals={}
        for line in plain.splitlines():
            if not line or line.startswith("#"): continue
            parts=line.split()
            if len(parts)<2: continue
            name=parts[0]
            if (name in METRICS or name.startswith("ninfer:gpu_")):
                v=float(parts[1])
                if math.isfinite(v): vals[name]=v
        return vals
    def build_payload(self,model,goal,run_name):
        categories=["timeout","text rendering","streaming","checkpoint","statistical sampling",
                    "tool schema","context rollover","Unicode output","model metadata","clock drift"]
        def prompt(n):
            rows="\n".join(f"record {i:05d} item {categories[i%10]}: validate the measured behavior; "
                           f"do not infer from a label. revision={(i*7919+17)%99991} result pending."
                           for i in range(n))
            return HEADER.format(name=run_name)+"\n"+rows+"\n"+TAIL
        def size(s):
            return len(self.get("/tokenize",{"content":s,"add_special":False})["tokens"])
        n=max(1,int(goal/34))
        for _ in range(4):
            s=prompt(n)
            got=size(s)
            if abs(got-goal) < 35: break
            n=max(1,n+round((goal-got)/max(1,got/n)))
        payload={"model":model,"messages":[{"role":"system","content":SYSTEM},{"role":"user","content":s}],
                 "reasoning_effort":"none","temperature":0,"seed":42,"max_tokens":256,
                 "stream":True,"stream_options":{"include_usage":True}}
        return payload
    def idle(self):
        m=self.metrics()
        return m.get("llamacpp:requests_processing")==0 and m.get("llamacpp:requests_deferred")==0

    def run(self,requested,kind,payload):
        if not self.idle():
            raise RuntimeError("real traffic appeared; benchmark will not enqueue a request")
        b=self.metrics()
        gpus={}
        def sample(vals):
            for device in range(2):
                label='{device="'+str(device)+'"}'
                used=vals.get("ninfer:gpu_memory_used_bytes"+label)
                total=vals.get("ninfer:gpu_memory_total_bytes"+label)
                util=vals.get("ninfer:gpu_utilization_percent"+label)
                if used is None or total is None: continue
                d=gpus.setdefault(str(device),{"peak_used_mib":0,"min_free_mib":int(total/1048576),"peak_util":0})
                d["peak_used_mib"]=max(d["peak_used_mib"],round(used/1048576))
                d["min_free_mib"]=min(d["min_free_mib"],round((total-used)/1048576))
                d["peak_util"]=max(d["peak_util"],util or 0)
        sample(b)
        stopped=threading.Event()
        canceled=threading.Event()
        response={}
        def observe():
            while not stopped.wait(.28):
                try:
                    m=self.metrics()
                    sample(m)
                    if m.get("llamacpp:requests_deferred",0)>0 and "socket" in response:
                        canceled.set()
                        response["socket"].shutdown(socket.SHUT_RDWR)
                        return
                except (OSError,ValueError):
                    if canceled.is_set(): return
        t0=time.perf_counter(); first=None; last=None; chunks=0; usage=None; completion=False
        t=threading.Thread(target=observe,daemon=True)
        t.start()
        try:
            c,r=self.session("/v1/chat/completions",payload,timeout=105)
            # On ordinary HTTP keep-alive c.sock remains valid for the response lifetime.
            if c.sock is not None: response["socket"]=c.sock
            try:
                assert "text/event-stream" in r.getheader("Content-Type","")
                for line in r:
                    if not line.startswith(b"data:"): continue
                    data=line[5:].strip()
                    if data==b"[DONE]":
                        completion=True
                        break
                    e=json.loads(data)
                    assert "error" not in e,e.get("error")
                    usage=e.get("usage") or usage
                    for ch in e.get("choices",[]):
                        val=ch.get("delta",{}).get("content")
                        if val:
                            last=time.perf_counter()
                            if first is None: first=last
                            chunks+=1
            finally: c.close()
        finally:
            stopped.set()
            t.join(2)
        if canceled.is_set(): raise RuntimeError("user traffic queued; ended synthetic request")
        assert completion and first and last and usage and usage["completion_tokens"]>16
        a=self.metrics()
        sample(a)
        def delta(k):
            if k not in a or k not in b: return None
            return round(a[k]-b[k],6)
        pretok=delta("llamacpp:prompt_tokens_total")
        pres=delta("llamacpp:prompt_seconds_total")
        dectok=delta("llamacpp:tokens_predicted_total")
        decs=delta("llamacpp:tokens_predicted_seconds_total")
        rate=lambda tok,dur: round(tok/dur,2) if tok and dur and tok>0 and dur>0 else None
        return {"target_input":requested,"mode":kind,"prompt_tokens":usage["prompt_tokens"],"completion_tokens":usage["completion_tokens"],
                "cache_hit_tokens":usage.get("prompt_tokens_details",{}).get("cached_tokens",delta("ninfer:prefix_cache_hit_tokens_total")),
                "prefill_tokens":pretok,"prefill_s":pres,"prefill_tps":rate(pretok,pres),"decode_tokens":dectok,
                "decode_s":decs,"decode_tps":rate(dectok,decs),"first_content_s":round(first-t0,4),
                "wall_s":round(time.perf_counter()-t0,4),"content_chunks":chunks,"sampled_gpus":gpus,
                "draft_tokens":delta("ninfer:draft_tokens_total"),"accepted_draft_tokens":delta("ninfer:draft_accepted_tokens_total")}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port",type=int,default=8080)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--include-64k",action="store_true",help="Run one real ~64K input only if no request is active")
    args=p.parse_args()
    b=Bench(args.port)
    m=b.get("/v1/models")["data"][0]
    assert m["max_model_len"]==1048576 and m["modalities"]["vision"]
    flags=m["status"]["args"]
    kv = [flags[i+1] for i,k in enumerate(flags[:-1]) if k=="--kv-dtype"]
    assert kv and kv[-1]=="k8v4"
    chunk = [flags[i+1] for i,k in enumerate(flags[:-1]) if k=="--prefill-chunk"]
    draft = [flags[i+1] for i,k in enumerate(flags[:-1]) if k=="--draft-tokens"]
    receipt={"utc":datetime.now(timezone.utc).isoformat(),"context":m["max_model_len"],
             "model":m["id"],"server":b.get("/health")["version"],
             "draft":int(draft[-1]) if draft else None,"prefill_chunk":int(chunk[-1]) if chunk else None,
             "warm_definition":"same exact prompt immediately repeated, no cache forced/cleared",
             "cold_definition":"distinct prompt ID near the start. Cache hits reported; never clear user cache.",
             "status":"in_progress","rows":[]}
    def save():
        tmp=args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+"\n")
        tmp.replace(args.output)
    save()
    shapes=[(2048,True),(8192,True),(32768,False)]
    if args.include_64k: shapes.append((65536,False))
    try:
        for target, warm in shapes:
            if not b.idle(): raise RuntimeError("serve already active; skip subsequent synthetic work")
            label=datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S%f")+f"-{target}"
            payload=b.build_payload(m["id"],target,label)
            for kind in (("fresh","repeat") if warm else ("fresh",)):
                row=b.run(target,kind,payload)
                receipt["rows"].append(row)
                print(json.dumps(row,ensure_ascii=False),flush=True)
                save()
                time.sleep(.6)
    except Exception:
        receipt["status"]="not_completed"
        save()
        raise
    receipt["status"]="complete"
    save()

if __name__=="__main__": main()
