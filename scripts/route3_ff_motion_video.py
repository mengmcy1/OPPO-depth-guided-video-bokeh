"""Run the research 3DGS + VDA variants on a video or RGB directory.

Example from the project root, using the route3 environment:
  CUDA_VISIBLE_DEVICES=0 python scripts/route3_ff_motion_video.py outputs/clip-a \
    --source clip.mp4 --point .4 .66 --version R1 --limit 25
  CUDA_VISIBLE_DEVICES=0 python scripts/route3_ff_motion_video.py outputs/clip-b \
    --reuse outputs/clip-a --version A

Consecutive input files are sorted by name. A positive normalized (x,y)
click in the first frame defines the subject. A is the original rendering,
R1 learns local defocus changes, R2 separates shutter layers, R2J uses
R1 for occluders and R3 permits supported local defocus in motion. Use
--neighbor-background with R3 to test additional background observations.
The saved cache contains
predicted geometry, track and normalized disparity. Re-rendering stays
offline and needs none of the original source files or ground truth.
"""

import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from route3_ff_atb import put
from route3_ff_video import DEFAULT, ROOT, estimate, extract, frames, from_cache

VERSIONS = {"A": "base", "R1": "low", "R2": "shutter", "R2J": "joint", "R3": "adaptive"}
RUN = ROOT / "outputs/route3-ff-motion-2026-12-17"


def load(path):
    return json.loads((path / "clip.json").read_text())


def controls(args):
    # VDA is isolated so that its weights and allocations leave with the process.
    import torch
    from route3_ff_motion.movie_inputs import estimate_depth
    from route3_v2data_bokeh_dev15_video import load_video_depth_model

    if (args.output / "input/controls.npz").exists():
        raise FileExistsError("VDA controls already exist")
    net, revision = load_video_depth_model()
    with torch.inference_mode():
        estimate_depth(args.output, net, revision, load(args.output)["count"])


def geometry(args):
    import torch
    from route3_ff_track import subject_track

    from src.ff_detail import output_shape

    root = args.output
    clip = load(root)
    n = clip["count"]
    w, h = output_shape(clip["roi"], args.long_side)
    frames_out = root / "input"
    frames_out.mkdir()

    def sequence():
        for i, (image, fps) in enumerate(frames(args.video)):
            if i >= n:
                break
            if max(image.shape[:2]) < max(w, h):
                raise ValueError("Choose a render long side no larger than the input")
            bgr = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
            if not cv2.imwrite(str(frames_out / f"{i + 1:05}.png"), bgr, [cv2.IMWRITE_PNG_COMPRESSION, 2]):
                raise OSError("Cannot write frames")
            yield bgr, fps

    from src.ff_subject import SubjectSelection

    choice = SubjectSelection(args.point, whole=True) if args.whole_subject else None
    mask = subject_track(
        root, clip, args.point, args.sam, root / "sam-source", sequence(), (w, h), selection=choice
    )
    if choice is not None:
        put(root / "selection.json", choice.info)
    masks = np.stack([mask[i] for i in range(n)])
    if not masks.any():
        raise ValueError("No subject was located at the selected point")
    np.savez(root / "track.npz", masks=masks)
    torch.cuda.empty_cache()
    subprocess.run([str(args.vda_python), str(Path(__file__).resolve()), str(root), "--vda-worker"], check=True)
    for i, _, _ in estimate(root, args.layers):
        if (i + 1) % 10 == 0:
            print("Geometry", i + 1, "/", n, flush=True)
    if i + 1 != n:
        raise RuntimeError("Incomplete geometry")


def neighbors(root, masks, pool):
    """Prepare at most three observations ahead on CPU while CUDA renders."""
    from src.ff_alpha import distance
    from src.ff_reveal import best_view

    n = len(masks)

    @lru_cache(11)
    def rgb(i):
        im = cv2.imread(str(root / f"input/{i + 1:05d}.png"))
        if im is None or im.shape[:2] != masks.shape[1:]:
            raise ValueError("Invalid source during background transfer")
        return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

    @lru_cache(11)
    def dist(i):
        return distance(masks[i]).clip(-120, 120)

    jobs = {}
    for i in range(n):
        for j in range(i, min(n, i + 3)):
            if j not in jobs:
                jobs[j] = pool.submit(best_view, j, n, rgb, dist)
        yield jobs.pop(i).result()


def render(args):
    import torch
    from route3_ff_controlled import RADIUS
    from route3_ff_motion.render import Render
    from route3_ff_visuals import writer

    root = args.reuse or args.output
    clip = load(root)
    n = clip["count"]
    with np.load(root / "track.npz") as z:
        masks = z["masks"]
    with np.load(root / "input/controls.npz") as z:
        q = z["q"]
        focus = z["focus"]
    if (
        masks.dtype != bool
        or masks.shape != q.shape
        or q.dtype != np.uint8
        or len(masks) != n
        or focus.shape != (n,)
    ):
        raise ValueError("Incompatible cache")
    h, w = masks.shape[1:]
    from src.ff_subject import distance_at, pair

    distances = distance_at(masks)
    fps = args.fps or clip.get("fps", 24.0)
    arm = VERSIONS[args.version]
    stop = args.f_number
    weights = {"weights": args.r1, "shutter": args.r2, "alpha": args.alpha}
    transfer = args.neighbor_background and np.isfinite(stop)
    if transfer:
        weights["reveal"] = args.neighbor_weights
    net = Render(
        args.output / "kernel",
        weights,
        (arm,),
        not args.no_fast,
        device_controls=args.gpu_controls,
        prune=args.prune,
    )
    torch.cuda.reset_peak_memory_stats()
    if args.png:
        (args.output / "frames").mkdir()
    start = time.monotonic()
    with writer(args.output / "bokeh.mp4", fps) as film, ExitStack() as resources:
        if transfer:
            sequence = neighbors(root, masks, resources.enter_context(ThreadPoolExecutor(max_workers=3)))
        for i, small, f in from_cache(root, n):
            bgr = cv2.imread(str(root / f"input/{i + 1:05d}.png"))
            if bgr is None or bgr.shape[:2] != (h, w):
                raise ValueError("Invalid cached source")
            y = net(
                bgr,
                small,
                f,
                masks[i],
                q[i].astype("f") / 255.0,
                float(focus[i]),
                roi=clip["roi"],
                strength=RADIUS * max(w, h) / 1280,
                stop=stop,
                adjacent=pair(masks, i, distances) if arm == "adaptive" else None,
                observation=next(sequence) if transfer else None,
            )[arm]
            if np.isinf(stop):
                np.testing.assert_array_equal(y, bgr[:, :, ::-1])
            if args.png and not cv2.imwrite(str(args.output / "frames" / f"{i + 1:05d}.png"), y[:, :, ::-1]):
                raise OSError("Cannot save output PNG")
            film.append_data(y)
            if (i + 1) % 10 == 0 or i + 1 == n:
                print("Rendered", i + 1, "/", n, flush=True)
    return {
        "render_and_encode_s": time.monotonic() - start,
        "peak_render_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "cuda_fallbacks": net.fast.fallbacks if net.fast else None,
        "fps": fps,
        "count": n,
        "shape": [w, h],
        "f_number": "closed" if np.isinf(stop) else stop,
        "version": args.version,
        "cached": bool(args.reuse),
        "gpu_controls": args.gpu_controls,
        "prune": args.prune,
        "neighbor_background": bool(transfer),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("output", type=Path, help="New output directory")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--source", dest="video", type=Path, help="Video file or directory of frames")
    g.add_argument("--reuse", type=Path, help="Cache from a previous run of this script")
    p.add_argument("--point", nargs=2, type=float, metavar=("X", "Y"))
    p.add_argument(
        "--whole-subject",
        action="store_true",
        help="Prefer the largest enclosing SAM2 proposal if the first click picked less than 1%% of the image",
    )
    p.add_argument(
        "--seed", dest="prior_seed", type=int, default=171226, help="Seed DA3 confidence sampling per window"
    )
    p.add_argument("--limit", type=int)
    p.add_argument("--fps", type=float)
    p.add_argument("--version", choices=VERSIONS, default="A")
    p.add_argument(
        "--long-side", type=int, default=1280, help="Even input long side, 512 to 1280, before caching"
    )
    p.add_argument("--f-number", type=float, default=1.4, help="Reference f-number. inf closes the aperture")
    p.add_argument("--png", action="store_true", help="Also save uncompressed outputs as lossless PNGs")
    p.add_argument(
        "--prune",
        action="store_true",
        help="Cull background splats outside the active correction area (R2, R2J or R3)",
    )
    p.add_argument("--gpu-controls", action="store_true", help="Move dense image statistics to the GPU")
    p.add_argument("--no-fast", action="store_true", help="Use gsplat for both surfaces")
    p.add_argument("--vda-python", type=Path, default=ROOT.parent / "envs/conda-magicbokeh/bin/python")
    p.add_argument("--da3-python", type=Path, default=ROOT.parent / "envs/infinisplat-v2/bin/python")
    p.add_argument("--da3", type=Path, default=ROOT / "models/DA3NESTED-GIANT-LARGE-1.1")
    p.add_argument("--sam", type=Path, default=ROOT.parent / "ext-sam2-20261216/sam2.1_hiera_large.pt")
    p.add_argument("--layers", type=Path, default=DEFAULT / "layers-v3/step-2400.pt")
    p.add_argument("--alpha", type=Path, default=ROOT / "outputs/route3-ff-alpha-2026-12-16/fit/alpha.pt")
    p.add_argument("--r1", type=Path, default=RUN / "shutter/weights/net.pt")
    p.add_argument("--r2", type=Path, default=RUN / "shutter/plates/fit/net.pt")
    p.add_argument(
        "--neighbor-background",
        action="store_true",
        help="Optional R3 experiment: estimate exposed background from up to six neighboring frames, protected by motion and detail",
    )
    p.add_argument(
        "--neighbor-weights", type=Path, default=RUN.parent / "route3-ff-reveal-2026-12-17/fit/net.pt"
    )
    p.add_argument("--vda-worker", action="store_true", help=argparse.SUPPRESS)
    p.set_defaults(bridge=False, window=11, resolution=392)
    args = p.parse_args()
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        p.error("Set CUDA_VISIBLE_DEVICES to your allocated GPU")
    cv2.setNumThreads(1)
    if args.vda_worker:
        return controls(args)
    if not args.reuse and (args.video is None or not args.point or not all(0 <= v <= 1 for v in args.point)):
        p.error("Pass --source with a normalized --point, or --reuse")
    if args.reuse and (args.point or args.limit is not None or args.whole_subject):
        p.error("Reused clips keep the full original track")
    if args.neighbor_background and args.version != "R3":
        p.error("--neighbor-background requires --version R3")
    if not 512 <= args.long_side <= 1280 or args.long_side % 2:
        p.error("Unsupported output size")
    if not args.f_number >= 1 or (args.fps is not None and (not np.isfinite(args.fps) or args.fps <= 0)):
        p.error("Expected f-number >= 1 and positive FPS")
    if args.limit is not None and args.limit < 3:
        p.error("At least three frames are required")
    import torch

    torch.set_num_threads(2)
    start = time.monotonic()
    args.output.mkdir(exist_ok=False, parents=True)
    if not args.reuse:
        extract(args)
        geometry(args)
        torch.cuda.empty_cache()
    report = render(args)
    report.update(
        total_s=time.monotonic() - start, point=args.point, prior_seed=None if args.reuse else args.prior_seed
    )
    put(args.output / "run.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
