#!/usr/bin/env python3
"""Stage exact embedded assets and a small HTTP addition for the pinned Muse branch."""
from pathlib import Path
from sys import argv
import re
import shutil

here = Path(__file__).resolve().parent
web, source, dest = map(Path, argv[1:])
dest.mkdir(parents=True, exist_ok=True)
out = dest / "web-assets"
static = out / "web"
(static / "fonts").mkdir(parents=True, exist_ok=True)
files = ("app.css", "components.css", "tokens.css", "workbench.css", "favicon.svg",
         "sprite.svg", "fonts/outfit-latin-ext-wght.woff2", "fonts/outfit-latin-wght.woff2", "fonts/OFL.txt")
for f in files:
    shutil.copyfile(web / f, static / f)
html = (web / "index.html").read_text()
inline = re.search(r"<script>(.*?)</script>", html, flags=re.S)
assert inline is not None
(static / "theme.js").write_text(inline[1])
html = html[:inline.start()] + '<script src="web/theme.js"></script>' + html[inline.end():]
entry = '<script src="web/app.js"></script>'
assert html.count(entry) == 1
(out / "index.html").write_text(html.replace(entry, '<script src="web/telemetry.js"></script>\n'+entry))
shutil.copyfile(here / "telemetry.js", static / "telemetry.js")
app = (web / "app.js").read_text()
old = 'const r = await fetch("_ninfer_ui/monitor", {headers: headers(), cache: "no-store", signal: AbortSignal.timeout(4500)});'
assert app.count(old) == 1
(static / "app.js").write_text(app.replace(old, 'const r = await window.ninferNativeTelemetry(headers(), 4500);'))

f = source / "src/serve/http_server.cpp"
s = f.read_text()
def patch(a,b):
    global s
    if s.count(a) != 1:
        raise ValueError("source revision differs at "+a[:100])
    s=s.replace(a,b,1)
patch("namespace ninfer::serve {\nnamespace {", "namespace ninfer::serve {\nnlohmann::json webui_hardware(const std::vector<int>& devices);\nnamespace {")
patch('path == "/stats" || path == "/slots"', 'path == "/_ninfer_ui/host" || path == "/stats" || path == "/slots"')
patch('    // Registered last: httplib tries routes in order, so every API route above wins its path.',
'''    if (webui_enabled()) {
        server_.Get("/_ninfer_ui/host", [this](const httplib::Request&, httplib::Response& res) {
            const auto devices = options_.devices.empty() ? std::vector<int>{options_.device} : options_.devices;
            res.set_header("Cache-Control", "no-store");
            res.set_header("X-Content-Type-Options", "nosniff");
            res.set_content(webui_hardware(devices).dump(), "application/json");
        });
    }
    // Registered last: httplib tries routes in order, so every API route above wins its path.''')
patch('    res.set_header("Cache-Control", "no-cache");\n    res.set_header("ETag", std::string(asset->etag));',
'''    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-Content-Type-Options", "nosniff");
    if (asset->path == "index.html") {
        res.set_header("Referrer-Policy", "no-referrer");
        res.set_header("Content-Security-Policy",
            "default-src 'self'; base-uri 'self'; frame-ancestors 'none'; object-src 'none'; "
            "script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'");
    }
    res.set_header("ETag", std::string(asset->etag));''')
(dest / "http_server.cpp").write_text(s)
