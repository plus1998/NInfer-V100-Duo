/* Native Muse WebUI: reuse Prometheus counters and the existing system monitor in the same process. */
"use strict";
(() => {
  const names = {
    prompt: "llamacpp:prompt_tokens_total", promptSeconds: "llamacpp:prompt_seconds_total",
    output: "llamacpp:tokens_predicted_total", outputSeconds: "llamacpp:tokens_predicted_seconds_total",
    busy: "llamacpp:requests_processing", queue: "llamacpp:requests_deferred",
    kv: "llamacpp:kv_cache_tokens", kvRatio: "llamacpp:kv_cache_usage_ratio",
    uptime: "ninfer:uptime_seconds",
  };
  const operators = Object.entries(names);
  const hKeys = ["prefill_tok_s", "tok_s", "cpu_util", "cpu_temp", "ram_used"];
  let previous = null, last = {}, model = {}, lastModelAt = -Infinity;
  let history = Object.fromEntries(hKeys.map((k) => [k, []]));
  let priorAuth = null;
  function parse(raw) {
    const values = {};
    for (const row of raw.split("\n")) {
      const [key, number] = row.trim().split(/\s+/);
      const match = operators.find(([, name]) => name === key);
      const v = Number(number);
      if (match && Number.isFinite(v) && v >= 0) values[match[0]] = v;
    }
    return values;
  }
  function ratio(a,b,key,s) {
    if (!a || !b) return null;
    const t = a[key] - b[key], d = a[s] - b[s];
    return t > 0 && d > 0 && Number.isFinite(t/d) ? t/d : null;
  }
  async function nativeTelemetry(headers, timeout) {
    const auth = headers.Authorization || "";
    if (priorAuth !== auth) {
      previous = null; last = {}; model = {}; lastModelAt = -Infinity; priorAuth = auth;
      history = Object.fromEntries(hKeys.map(k=>[k,[]]));
    }
    const signal = AbortSignal.timeout(timeout), opts = {headers, cache: "no-store", signal};
    const now = performance.now();
    const refresh = now - lastModelAt >= 10000;
    const [prom, hwResp, list, health] = await Promise.all([
      fetch("metrics", opts),
      fetch("_ninfer_ui/host", opts).catch(() => null),
      refresh ? fetch("v1/models", opts).catch(() => null) : null,
      refresh ? fetch("health", opts).catch(() => null) : null,
    ]);
    if (!prom.ok) return prom;
    if (hwResp && (hwResp.status === 401 || hwResp.status === 403)) return hwResp;
    if (refresh && list?.ok && health?.ok) {
      const l = await list.json(), stat = await health.json();
      const m = l.data && l.data[0];
      if (m) {
        const args = Array.isArray(m.status?.args) ? m.status.args : [];
        const pos = args.lastIndexOf("--devices");
        const devices = pos >= 0 ? (args[pos+1] || "").split(",").filter(Boolean) : [];
        model = {model:m.id, max_context:m.max_model_len, max_context_ceiling:m.meta?.n_ctx_train,
                 version:stat.version, tp:args.includes("--tensor-parallel") ? devices.length : null};
        lastModelAt = now;
      }
    }
    const stats = parse(await prom.text());
    if (!Number.isFinite(stats.busy)) throw new Error("Unrecognized Muse metrics");
    const hw = hwResp?.ok ? await hwResp.json() : {};
    const hardware = hw.hardware || {}, hardwareStatic = hw.hardware_static || {};
    if (previous && stats.uptime < previous.uptime) {
      previous = null; last = {};
      history = Object.fromEntries(hKeys.map(k=>[k,[]]));
      lastModelAt = -Infinity;
    }
    const prefill = ratio(stats, previous, "prompt", "promptSeconds");
    const decode = ratio(stats, previous, "output", "outputSeconds");
    if (prefill !== null) last.prefill_tok_s = prefill;
    if (decode !== null) last.tok_s = decode;
    const rates = {prefill_tok_s:prefill,tok_s:decode};
    for (const k of hKeys) {
      history[k].push(rates[k] ?? hardware[k] ?? null);
      if (history[k].length > 60) history[k].shift();
    }
    previous = stats;
    const live = {
      state: stats.busy ? (decode !== null ? "generating" : prefill !== null ? "reading" : "working") : "idle",
      active:stats.busy, queued:stats.queue, kv_tokens:stats.kv, kv_usage_ratio:stats.kvRatio,
      prefill_tok_s:stats.busy ? prefill : null, tok_s:stats.busy ? decode : null,
    };
    return new Response(JSON.stringify({live,hardware,hardware_static:hardwareStatic,
      engine:model,last,history}), {headers:{"content-type":"application/json"}});
  }
  // Token/key state only lives in the open page; no additional credentials are written to disk.
  window.ninferNativeTelemetry = nativeTelemetry;
})();
