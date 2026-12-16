"""Time one baseline or accelerated arm of the 25-frame, given-input benchmark.

Run the three invocations serially when the GPU is idle, in separate processes.
Change the foreground rasterizer, then add GPU subdivision. The same archived geometry,
controls and track are read by render_stage in each process.
"""

import argparse
from time import monotonic

import cv2
import numpy as np
import torch
from route3_ff_alpha_cost import WORK, N, render_stage, sizes, start
from route3_ff_expand import RUN, write

from src.ff_small_splat import SmallSplat


@torch.inference_mode()
def check_grid(kernel):
    """Check every subpixel of the first lifted image, outside the timed run."""
    from route3_ff_alpha_cost import frames
    from route3_ff_video import from_cache

    from src.ff_detail import lift
    from src.ovg_connected_depth import subdivide

    _, src, fields = next(from_cache(WORK, N))
    _, f = lift(next(frames()), src, fields, (0, 112, 512, 288), (1024, 576))
    z = torch.as_tensor(f["z"], device="cuda")
    kernel.subdivide(z, f["tears"])
    begin = start()
    for _ in range(20):
        grid = kernel.subdivide(z, f["tears"])
    duration = (start() - begin) / 20
    begin = start()
    sub = 1 / subdivide(z.reciprocal().cpu().numpy(), f["tears"])[0]
    sub[..., 2, 2] = f["z"]
    ref = sub.transpose(0, 2, 1, 3).reshape(grid.shape)
    cpu = monotonic() - begin
    error = np.abs(grid.cpu().numpy() - ref)
    if np.any(error):
        raise ValueError("Reference subdivision mismatch")
    return {
        "max": float(error.max()),
        "unequal": int(np.count_nonzero(error)),
        "total": int(error.size),
        "cpu_s": cpu,
        "cuda_s": duration,
    }


@torch.inference_mode()
def run(method):
    accelerate = method != "reference"
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    dest = RUN / "speed" / method
    dest.mkdir(parents=True)
    t = monotonic()
    torch.cuda.reset_peak_memory_stats()
    ext = SmallSplat(RUN / "kernel") if accelerate else None
    begin = start()
    result = render_stage(
        "hq", front_raster=ext, refine_depth=ext.subdivide if method == "grid" else None, destination=dest
    )
    stop = start()
    report = {
        **sizes(),
        **result,
        "elapsed_s": stop - begin,
        "load_cuda_s": begin - t,
        "n": N,
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
    }
    if accelerate:
        report.update(calls=ext.calls, fallbacks=ext.fallbacks)
    base = dest.parent / "reference" if accelerate else WORK
    x = np.load(dest / "hq-rgb.npy")
    diff = np.abs(x.astype("f") - np.load(base / "hq-rgb.npy"))
    report["difference"] = {
        "compared_to": "repeat" if accelerate else "archived",
        "max": int(diff.max()),
        "mae": float(diff.mean()),
        "changed": int((diff != 0).sum()),
        "over_one": int((diff > 1).sum()),
        "elements": int(diff.size),
    }
    for arm in ("atb", "hq", "track", "vda", "da3", "geometry"):
        assert (WORK / (arm + ".json")).is_file()
    write(dest / "timing.json", report)
    print(report, flush=True)
    if method == "grid" and not (dest.parent / "grid-compare.json").exists():
        write(dest.parent / "grid-compare.json", check_grid(ext))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["reference", "small", "grid"])
    run(parser.parse_args().method)
