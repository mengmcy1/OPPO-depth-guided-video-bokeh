"""Run the frozen real adapter on additional DAVIS clips. No annotated masks."""

import argparse
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_atb import ROOT, put

RUN = ROOT / "outputs/route3-ff-motion-2026-12-17"
NEW = RUN / "extra"
SRC = ROOT / "data/raw/DAVIS-2017/DAVIS/JPEGImages/Full-Resolution"
# One user-like seed on the 512x288 first RGB frame, specified before any trial render.
POINTS = {
    "dog-agility": (345, 164),
    "bear": (170, 163),
    "camel": (259, 117),
    "dance-twirl": (252, 101),
    "scooter-black": (378, 124),
    "bmx-trees": (273, 114),
    "mallard-water": (273, 135),
    "lady-running": (282, 160),
}
COUNT = 25


def raw(code):
    for j in range(COUNT):
        im = cv2.imread(str(SRC / code / f"{j:05d}.jpg"))
        assert im.shape[0] * 16 == im.shape[1] * 9
        yield im, 24.0


def track(code, weights):
    from route3_ff_track import subject_track
    from route3_ff_video import letters

    folder = NEW / code
    data = folder / "inputs"
    data.mkdir(parents=True)
    clip = {"roi": [0, 112, 512, 288], "count": COUNT, "window": 11, "bridge": False, "process_res": 392}
    for j, (im, _) in enumerate(raw(code)):
        x, roi = letters(im)
        assert tuple(roi) == tuple(clip["roi"])
        np.save(data / f"{j:06d}.npy", x)
    put(folder / "clip.json", clip)
    point = tuple(np.array(POINTS[code]) / [511.0, 287.0])
    masks = subject_track(folder, clip, point, weights, folder / "sam-source", raw(code), (1280, 720))
    guide = np.stack([masks[i] for i in range(COUNT)])
    areas = guide.sum((1, 2))
    print(code, "areas", areas, flush=True)
    np.savez(folder / "track.npz", masks=guide)
    put(folder / "areas.json", {"point": point, "counts": areas.tolist()})


def estimate_prior(model, code):
    from route3_ff_video import clip_ranges
    from route3_v2data_prior_da3 import run_mode

    folder = NEW / code
    parts = []
    for a, b in clip_ranges(COUNT, 11):
        inputs = [np.load(folder / f"inputs/{i:06d}.npy") for i in range(a, b)]
        data, stats = run_mode(model, "estimated", list(range(b - a)), inputs, None, None, 392)
        np.savez(folder / f"inputs/prior-{a:06d}.npz", **data)
        parts.append(dict(start=a, end=b, **stats))
    put(folder / "prior.json", parts)


def flow(code):
    from route3_ff_flicker import motion

    motion(code, full=True, root=NEW, count=COUNT)


def run(mode, codes, checkpoint):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    NEW.mkdir(parents=True, exist_ok=True)
    if mode == "cache":
        from route3_ff_motion.cache import run as generate

        generate(codes, NEW)
        return
    if mode == "da3":
        from depth_anything_3.api import DepthAnything3

        net = DepthAnything3.from_pretrained(str(ROOT / "models/DA3NESTED-GIANT-LARGE-1.1")).eval().cuda()
    if mode == "vda":
        from route3_ff_atb import prepare
        from route3_v2data_bokeh_dev15_video import load_video_depth_model

        net, revision = load_video_depth_model()
    if mode == "atb":
        import route3_v2data_baseline_dev3_video as video
        from route3_ff_atb import render
        from route3_v2data_bokeh_dev15 import configure_gpu

        revision = subprocess.check_output(
            ["git", "-C", str(video.REPO), "rev-parse", "HEAD"], text=True
        ).strip()
        assert revision == video.FROZEN["author_commit"]
        configure_gpu(30)
        torch.manual_seed(0)
        pipe = video.get_pipeline()
    if mode == "geometry":
        from route3_ff_video import DEFAULT, estimate
    started = time.monotonic()
    for code in codes:
        if code not in POINTS:
            raise ValueError(code)
        path = NEW / code
        if mode == "track" and not (path / "areas.json").exists():
            track(code, checkpoint)
        if mode == "da3" and not (path / "prior.json").exists():
            estimate_prior(net, code)
        if mode == "geometry" and not (path / "gaussians" / f"{COUNT - 1:06}.npz").exists():
            assert len(list(estimate(path, DEFAULT / "layers-v3/step-2400.pt"))) == COUNT
        if mode == "vda" and not (path / "input/vda.json").exists():
            prepare(code, net, revision, workspace=NEW)
        if mode == "atb" and not (path / "atb/run.json").exists():
            render(code, pipe, video, revision, workspace=NEW)
        if mode == "flow":
            flow(code)
        print(mode, code, "seconds", round(time.monotonic() - started, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["track", "da3", "geometry", "vda", "atb", "flow", "cache"])
    p.add_argument("codes", nargs="*")
    p.add_argument("--sam", type=Path)
    args = p.parse_args()
    with torch.inference_mode():
        run(args.mode, args.codes or list(POINTS), args.sam)
