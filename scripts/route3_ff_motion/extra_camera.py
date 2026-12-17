"""Post-selection check on eight additional DAVIS train clips. Never tune here.

Choose the first target from RGB only, once. No GT masks or cached scores
enter rendering. All frames and all methods are kept in the measurements.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from route3_ff_atb import ROOT, put

DATA = ROOT / "data/raw/DAVIS-2017/DAVIS"
CLIPS = DATA / "JPEGImages/Full-Resolution"
RUN = ROOT / "outputs/route3-ff-camera-2026-12-17"
DEST = RUN / "additional"
N = 25
EXCLUDE = {
    "dog-agility",
    "bear",
    "camel",
    "dance-twirl",
    "scooter-black",
    "bmx-trees",
    "mallard-water",
    "lady-running",
    "blackswan",
    "goat",
    "dog",
    "libby",
    "horsejump-high",
    "horsejump-low",
}
# Clicks are on a 512x288 display of the first source frame.
POINTS = {
    "motorbike": (151, 143),
    "sheep": (193, 131),
    "hike": (288, 140),
    "walking": (298, 148),
    "car-turn": (449, 158),
    "stunt": (170, 97),
    "lindy-hop": (255, 110),
    "paragliding": (373, 93),
}
TITLES = dict(
    zip(POINTS, ["摩托车", "羊群", "徒步", "街头行人", "汽车", "滑板车", "双人舞", "滑翔伞"], strict=True)
)


def eligible():
    valid = []
    for code in (DATA / "ImageSets/2017/train.txt").read_text().splitlines():
        if code in EXCLUDE or len(list((CLIPS / code).glob("*.jpg"))) < N:
            continue
        with Image.open(CLIPS / code / "00000.jpg") as frame:
            w, h = frame.size
        if w * 9 == h * 16:
            valid.append(code)
    assert len(valid) == 53
    assert list(np.random.default_rng(171226).permutation(valid)[:8]) == list(POINTS)


def inputs(folder):
    for j in range(N):
        yield cv2.imread(str(folder / f"input/{j + 1:05d}.png")), 24.0


@torch.inference_mode()
def track(code, folder):
    from route3_ff_track import subject_track

    (folder / "input").mkdir(parents=True)
    for i in range(N):
        source = cv2.imread(str(CLIPS / code / f"{i:05}.jpg"))
        assert source.shape[1] * 9 == source.shape[0] * 16
        im = cv2.resize(source, (1280, 720), interpolation=cv2.INTER_AREA)
        if not cv2.imwrite(str(folder / f"input/{i + 1:05d}.png"), im, [cv2.IMWRITE_PNG_COMPRESSION, 2]):
            raise OSError
    clip = {
        "roi": [0, 112, 512, 288],
        "count": N,
        "window": 11,
        "bridge": False,
        "fps": 24.0,
        "process_res": 392,
    }
    put(folder / "clip.json", clip)
    m = subject_track(
        folder,
        clip,
        tuple(np.asarray(POINTS[code]) / [511.0, 287.0]),
        ROOT.parent / "ext-sam2-20261216/sam2.1_hiera_large.pt",
        folder / "sam",
        inputs(folder),
        (1280, 720),
    )
    np.savez_compressed(folder / "track.npz", masks=np.stack([m[i] for i in range(N)]))


@torch.inference_mode()
def atb(folder):
    import route3_v2data_baseline_dev3_video as video
    from route3_v2data_bokeh_dev15 import configure_gpu

    rev = subprocess.check_output(["git", "-C", str(video.REPO), "rev-parse", "HEAD"], text=True).strip()
    assert rev == video.FROZEN["author_commit"]
    configure_gpu(30)
    torch.manual_seed(0)
    pipeline = video.get_pipeline()
    ids = range(1, N + 1)
    source = [folder / f"input/{j:05d}.png" for j in ids]
    with np.load(folder / "input/controls.npz") as z:
        frames, _ = video.run_clip(pipeline, folder / "atb", source, z["q"], z["focus"], [16.0] * N, 4, 2, ids)
    np.save(folder / "atb.npy", np.stack([frames[j] for j in ids]))


@torch.inference_mode()
def render(code, folder):
    import imageio_ffmpeg
    from evaluate_davis_vepi import author_module
    from route3_ff_controlled import RADIUS
    from route3_ff_flicker import correspondence, luma
    from route3_ff_video import DEFAULT, estimate

    from route3_ff_motion.camera import NETS
    from route3_ff_motion.camera import RUN as MAIN
    from route3_ff_motion.camera_review import check_mp4, quad
    from route3_ff_motion.reel import TITLES as LABELS
    from route3_ff_motion.render import Render
    from route3_ff_motion.scores import average, full_measure
    from route3_ff_motion.validation import check_annotation
    from src.ff_alpha import distance
    from src.ff_subject import distance_at, pair

    LABELS.update(TITLES)
    net0 = Render(MAIN / "kernel", NETS, ("adaptive",), device_controls=True, prune=True)
    net1 = Render(
        MAIN / "kernel",
        {**NETS, "weights": RUN / "matched/net.pt"},
        ("adaptive",),
        device_controls=True,
        prune=True,
    )
    with np.load(folder / "input/controls.npz") as z:
        q = z["q"].astype("f") / 255.0
        fd = z["focus"]
    masks = np.load(folder / "track.npz")["masks"]
    dist = distance_at(masks)
    baseline = np.load(folder / "atb.npy", mmap_mode="r")
    author = author_module(json.loads((ROOT / "configs/davis-eval-v2.json").read_text()))
    assert baseline.shape == (N, 576, 1024, 3)
    temp = folder / "temp.mp4"
    movie = imageio_ffmpeg.write_frames(
        str(temp),
        (1536, 960),
        fps=12,
        quality=None,
        codec="libx264",
        ffmpeg_log_level="error",
        output_params=["-crf", "16", "-preset", "fast", "-threads", "4", "-movflags", "+faststart"],
    )
    movie.send(None)
    rows = []
    prev = prev_raw = None
    overlap = []
    areas = []
    try:
        source = estimate(folder, DEFAULT / "layers-v3/step-2400.pt", save=False)
        for (bgr, _), (i, small, fields) in zip(inputs(folder), source, strict=True):
            raw = bgr[:, :, ::-1].copy()
            control = {
                "mask": masks[i],
                "q": q[i],
                "fd": float(fd[i]),
                "adjacent": pair(masks, i, dist),
                "strength": RADIUS,
            }
            frames = {
                "fixed": net0(bgr, small, fields, **control)["adaptive"],
                "M96": net1(bgr, None, None, **control)["adaptive"],
                "S32": net1(bgr, None, None, **control, samples=32, scheme="split")["adaptive"],
                "ATB": cv2.resize(baseline[i], (1280, 720), interpolation=cv2.INTER_CUBIC),
            }
            # No annotation access above this line.
            mask, edge = check_annotation(code, i + 1)
            overlap.append(int((masks[i] & mask).sum()) / max(1, int((masks[i] | mask).sum())))
            areas.append(float(masks[i].mean()))
            now = luma(raw)
            flow = None if i == 0 else correspondence(prev_raw, now)
            stats, prev = full_measure(raw, distance(mask), frames, prev, flow)
            prev_raw = now
            ref = author.edge_map(cv2.resize(bgr, (1024, 576), interpolation=cv2.INTER_AREA))
            for k, im in frames.items():
                displayed = (
                    baseline[i] if k == "ATB" else cv2.resize(im, (1024, 576), interpolation=cv2.INTER_AREA)
                )
                stats[k]["vepi"] = float(author.correlation(ref, author.edge_map(displayed[:, :, ::-1]), edge))
            rows.append(stats)
            movie.send(
                quad(
                    code, i + 1, [raw, frames["ATB"], frames["fixed"], frames["S32"]], reference="R3 · 校正内参"
                )
            )
        assert len(rows) == N
    finally:
        movie.close()
    check_mp4(temp, N)
    report = {
        "n": N,
        "point": POINTS[code],
        "iou_union": float(np.mean(overlap)),
        "mask_fraction_mean": float(np.mean(areas)),
        "missing_masks": int(np.sum(np.array(areas) == 0)),
        "fallbacks": [net0.fast.fallbacks, net1.fast.fallbacks],
        "mean": average(rows),
    }
    for key, data in report["mean"].items():
        print(code, key, [round(data[m], 5) for m in ("temporal", "vepi", "far", "core")], flush=True)
    put(folder / "detail.json", {"scores": rows, "areas": areas, "iou": overlap})
    put(folder / "result.json", report)


def run(code):
    from route3_ff_motion_video import transient_input

    eligible()
    DEST.mkdir(exist_ok=True)
    out = DEST / (code + ".json")
    if out.exists():
        return
    start = time.monotonic()
    with transient_input(DEST) as path:
        folder = path / "R3"
        for stage, env in (
            ("track", None),
            ("depth", "conda-magicbokeh"),
            ("prior", "infinisplat-v2"),
            ("atb", "conda-any2bokeh"),
            ("render", None),
        ):
            exe = sys.executable if env is None else str(ROOT.parent / "envs" / env / "bin/python")
            if stage in ("depth", "prior"):
                args = ["route3_ff_motion.endtoend", "R3", "--tag", str(path), "--stage", stage, "--defer-vda"]
            else:
                args = ["route3_ff_motion.extra_camera", code, "--stage", stage, "--folder", str(folder)]
            subprocess.run([exe, "-u", "-m", *args], check=True)
            print(code, stage, round(time.monotonic() - start, 2), flush=True)
        for src, dst in [("temp.mp4", ".mp4"), ("detail.json", "-detail.json"), ("result.json", ".json")]:
            target = DEST / (code + dst)
            if target.exists():
                raise FileExistsError(target)
            (folder / src).rename(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("code", choices=POINTS)
    p.add_argument("--stage", choices=["track", "atb", "render"])
    p.add_argument("--folder", type=Path)
    arg = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if not arg.stage:
        run(arg.code)
    elif arg.stage == "track":
        track(arg.code, arg.folder)
    elif arg.stage == "atb":
        atb(arg.folder)
    else:
        render(arg.code, arg.folder)
