# Native Muse WebUI (V100 Duo)

The embedded WebUI is the existing Chinese Chat, Monitor and About app,
with new styles, a fixed live model selector and native system telemetry.
The Muse serving binary carries the app and static assets and handles
the existing API and the WebUI on the same loopback listener (8080).
Tailscale or another reverse proxy can use its existing route unchanged.

Use tools/v100/build-muse.sh. The incremental relink retains the pinned
SM70/CUDA libraries from the normal Muse build, compiles App HTTP, embedded
assets, and the repository's existing system monitor, and writes a candidate
binary before publishing it to the conventional launcher location.
Legacy Qwen builds and the old WebUI directory are unchanged.

The WebUI polls the existing /metrics values plus an authenticated
/_ninfer_ui/host endpoint on the same server. No external HTTP service,
mock stats, extra GPU model, or retired preview gateway is used.
If an API key is set, normal API and host telemetry require it; only static
resources are available without it, as in the upstream bundled WebUI.

Benchmarks: run python3 tools/v100/webui/native/bench.py --output RESULT.json
against an idle 1M K8V4 listener. --include-64k adds one longer request.
This uses short synthetic traffic, never clears the server's prefix cache,
and abandons a measurement rather than queueing more work when other requests
are waiting. It does not test a million-token input.
