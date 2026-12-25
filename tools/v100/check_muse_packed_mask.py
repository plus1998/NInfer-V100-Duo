#!/usr/bin/env python3
"""Link the SM70 packed-mask numerical test against a completed Muse build.

The test uses synthetic Q/K/V, causal and branch masks; no model weights or
service lifecycle. Run only with the inference GPUs idle.
"""
import argparse
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile

PIN = "9454cece13c9f01d855e9357646e0c903c5344a5"


def main():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build-work", type=Path, default=Path(os.environ.get(
        "NINFER_MUSE_BUILD_WORK", here.parent.parent / "build-v100-duo/muse-glimmer-sm70")))
    p.add_argument("--device", type=int, default=1)
    p.add_argument("--cuda", type=Path, default=Path("/usr/local/cuda-12.9"))
    args = p.parse_args()
    root = args.build_work.resolve()
    source, build = root / ("ninfer-all-" + PIN), root / "build-sm70"
    if not (source / "src/ops/linear/gguf/ggml_fattn.h").is_file() or not (
            build / "apps/ninfer-serve").is_file():
        p.error("run tools/v100/build-muse.sh for this build first")
    if subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
                                "--format=csv,noheader,nounits"], text=True).strip():
        p.error("the GPU is occupied; stop only your own inference test instance first")
    with tempfile.TemporaryDirectory(prefix="ninfer-mask-test-") as tmp:
        tmp = Path(tmp)
        obj, binary = tmp / "mask.o", tmp / "mask-test"
        subprocess.run(["c++", "-O2", "-std=c++20", "-I" + str(source / "src"),
                        "-I" + str(source / "include"), "-I" + str(args.cuda / "include"),
                        "-c", str(here / "test_muse_packed_mask.cpp"), "-o", str(obj)],
                       check=True)
        ninja = (shutil.which(os.environ.get("NINJA", "ninja")) or
                 str(Path.home() / ".local/bin/ninja"))
        link = shlex.split(subprocess.check_output(
            [ninja, "-t", "commands", "apps/ninfer-serve"], cwd=build,
            text=True).splitlines()[-1])
        if link[:2] != [":", "&&"] or link[-2:] != ["&&", ":"]:
            raise RuntimeError("unexpected Muse Ninja link recipe")
        link = link[2:-2]
        main_obj = "apps/CMakeFiles/ninfer-serve.dir/serve/main.cpp.o"
        if link.count(main_obj) != 1 or link.count("apps/ninfer-serve") != 1:
            raise RuntimeError("unexpected Muse application object or output")
        link[link.index(main_obj)] = str(obj)
        link[link.index("apps/ninfer-serve")] = str(binary)
        subprocess.run(link, cwd=build, check=True)
        subprocess.run([str(binary), str(args.device)], check=True)


if __name__ == "__main__":
    main()
