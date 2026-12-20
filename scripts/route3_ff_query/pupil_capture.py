"""Generate Cycles sub-aperture reference views of the B internal hold-out."""

import argparse
import os
import shutil
import subprocess
import time
from pathlib import Path

from route3_ff_optics.data import DATA, ROOT, split

from .inputs import DEST
from .stats import read

HERE = DEST / "pupil"
BLENDER = ROOT.parent / "tools/blender-4.5.13-linux-x64/blender"
FRAMES = HERE / "cycles"
PROGRAM = Path(__file__).parent / "pupil_reference.py"


def render_reference(name, spp):
    target = FRAMES / name
    if target.exists():
        info = read(target / "ready.json")
        if info["name"] != name or info["spp"] != spp or len(info["pupil"]) != 16:
            raise ValueError(("Different existing capture", name))
        return info
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES")
    if gpu != "0":
        raise ValueError("Select the authorized GPU explicitly")
    subprocess.run(
        ["nvidia-smi", "--id=0", "--query-gpu=memory.free,utilization.gpu", "--format=csv"], check=True
    )
    others = subprocess.check_output(
        ["nvidia-smi", "--id=0", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader"],
        text=True,
    ).strip()
    if others:
        raise RuntimeError("An existing GPU process must be left undisturbed")
    if shutil.disk_usage(HERE).free < 62 * 2**30:
        raise RuntimeError("Insufficient free space")
    num = 0
    tmp = HERE / "capture-logs"
    tmp.mkdir(parents=True, exist_ok=True)
    while (tmp / f"{name}-{num}.log").exists() or (tmp / f"{name}-{num}").exists():
        num += 1
    scratch = tmp / f"{name}-{num}"
    output = tmp / f"{name}-{num}.log"
    cmd = [
        str(BLENDER),
        "--background",
        "--disable-autoexec",
        "--threads",
        "5",
        "--python-exit-code",
        "1",
        "--python",
        str(PROGRAM),
        "--",
        str(DATA / "units" / "training" / name),
        str(scratch),
        "--samples",
        str(spp),
    ]
    with output.open("x") as log:
        result = subprocess.run(cmd, check=False, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        print(output.read_text(errors="replace")[-1500:], flush=True)
        raise RuntimeError((name, result.returncode))
    meta = read(scratch / "ready.json")
    if meta["spp"] != spp or len(meta["methods"]) != 3:
        raise ValueError("Incomplete reference")
    scratch.rename(target)
    return meta


def capture(limit, spp):
    FRAMES.mkdir(parents=True, exist_ok=True)
    _, validation = split()
    first = next(n for n in validation if n.startswith("training-091-"))
    sequence = [first, *[x for x in validation if x != first]]
    start = time.monotonic()
    for i, name in enumerate(sequence[:limit]):
        summary = render_reference(name, spp)
        print(
            "READY",
            i + 1,
            name,
            "center",
            summary["center_mae"],
            "render",
            round(summary["seconds"], 2),
            "elapsed",
            round(time.monotonic() - start, 1),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int)
    p.add_argument("--spp", type=int, default=128)
    args = p.parse_args()
    capture(args.limit, args.spp)
