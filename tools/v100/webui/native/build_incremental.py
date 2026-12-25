#!/usr/bin/env python3
"""Relink the pinned SM70 executable with a native WebUI; leave original objects and CUDA code untouched."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from sys import argv, executable
import json
import shlex
import shutil
import subprocess

here=Path(__file__).resolve().parent
stage=here.parents[3]
root, work = map(lambda p:Path(p).resolve(), argv[1:3])
build = Path(argv[3]).resolve() if len(argv)==4 else root / "build-v100-duo/muse-glimmer-sm70/build-sm70"
work.mkdir(parents=True,exist_ok=True)
cache={key.split(":",1)[0]:val for row in (build/"CMakeCache.txt").read_text().splitlines()
       if row and row[0] not in "#/" and "=" in row for key,val in [row.split("=",1)]}
src=Path(cache["CMAKE_HOME_DIRECTORY"])
if not src.name.endswith("9454cece13c9f01d855e9357646e0c903c5344a5"):
    raise SystemExit("Pinned Muse source differs; rebuild normally against the selected source")
if cache.get("CMAKE_CUDA_ARCHITECTURES") != "70" or cache.get("NINFER_WEBUI_DIR"):
    raise SystemExit("This incremental recipe expects the original SM70 build without native WebUI")
def run(cmd, cwd=work):
    print("→", Path(cmd[0]).name, Path(cmd[-1]).name, flush=True)
    subprocess.run(cmd,cwd=cwd,check=True)

run([executable,str(here/"prepare.py"),str(here/"web-src"),str(src),str(work)])
ninja=cache["CMAKE_MAKE_PROGRAM"]
obj_target = "src/serve/CMakeFiles/ninfer_serve.dir/http_server.cpp.o"
def command(target):
    return shlex.split(subprocess.check_output([ninja,"-t","commands",target],cwd=build,text=True).splitlines()[-1])
comp=command(obj_target)
assert Path(comp[-1]).name == "http_server.cpp" and comp[0] == cache["CMAKE_CXX_COMPILER"]
def host_compile(file, name):
    obj=(work/name)
    cmd=list(comp)
    cmd += ["-I"+str(root/"src")]
    for arg,val in (("-MT",obj),("-MF",obj.with_suffix(".d")),("-o",obj),("-c",file)):
        cmd[cmd.index(arg)+1]=str(val)
    run(cmd)
    return obj
cxx=cache["CMAKE_CXX_COMPILER"]
asset_source=work/"webui_assets.cpp"
with ThreadPoolExecutor(max_workers=3) as worker:
    main=worker.submit(host_compile,work/"http_server.cpp","http_server.cpp.o")
    sysmon=worker.submit(host_compile,root/"src/serve/system_monitor.cpp","system_monitor.cpp.o")
    host=worker.submit(host_compile,here/"host.cpp","native_webui_host.cpp.o")
    embed=work/"ninfer_webui_embed"
    run([cxx,"-O2","-std=gnu++20",str(src/"src/serve/webui/embed.cpp"),"-o",str(embed)])
    run([str(embed),str(asset_source),str(work/"web-assets")])
server_archive=work/"libninfer_serve.a"
shutil.copyfile(build/"src/serve/libninfer_serve.a", server_archive)
run([cache["CMAKE_AR"],"rcs",str(server_archive),str(main.result()),str(sysmon.result()),str(host.result())])
assets=host_compile(asset_source,"webui_assets.cpp.o")
asset_archive=work/"libninfer_webui_assets.a"
if asset_archive.exists():
    asset_archive.unlink()
run([cache["CMAKE_AR"],"rcs",str(asset_archive),str(assets)])
link=command("apps/ninfer-serve")
assert link[0:2]==[":","&&"] and link[-2:]==["&&",":"]
link=link[2:-2]
assert link[link.index("-o")+1]=="apps/ninfer-serve"
for match,replace in (
    ("src/serve/libninfer_serve.a",server_archive),
    ("src/serve/libninfer_webui_assets.a",asset_archive),
    ("apps/ninfer-serve",work/"ninfer-serve-muse-webui.next"),
):
    assert link.count(match)==1
    link[link.index(match)]=str(replace)
run(link,cwd=build)
candidate=(work/"ninfer-serve-muse-webui")
(work/"ninfer-serve-muse-webui.next").replace(candidate)
def digest(f):
    with open(f,"rb") as fh: return __import__("hashlib").file_digest(fh,"sha256").hexdigest()
baseline=build/"apps/ninfer-serve"
meta={"sha256":digest(candidate),"baseline_sha256":digest(baseline),
      "implementation":"pinned SM70 kernels + native WebUI assets/HTTP/host telemetry",
      "source":src.name,"web_assets_sha256":digest(asset_archive)}
(work/"build-receipt.json").write_text(json.dumps(meta,indent=2)+"\n")
print(json.dumps(meta),flush=True)
if __import__("os").environ.get("NINFER_WEBUI_BUILD_PROBE") == "1":
    probe=host_compile(here/"probe_main.cpp","probe_main.cpp.o")
    assert link.count("apps/CMakeFiles/ninfer-serve.dir/serve/main.cpp.o")==1
    link[link.index("apps/CMakeFiles/ninfer-serve.dir/serve/main.cpp.o")]=str(probe)
    link[link.index("-o")+1]=str(work/"native_http_cpu_probe")
    run(link,cwd=build)
