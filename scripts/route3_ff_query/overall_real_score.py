"""Compute fixed-focus real scores using the project scorer and public MP4 path.

Only the evaluator reads DAVIS annotations. Identical renders share scores
within one clip. Score differences and prediction changes are different
questions, so both are retained.
"""

import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from evaluate_davis_vepi import author_module, scores

from src.ff_video_io import dump

from .davis import EXAMPLES, N
from .davis_score import region_metrics
from .motion_variants import PRIORS
from .overall_real import (
    comparison_frame,
    control,
    directory,
    parser,
    ready,
    version_frames,
)
from .stats import read


def path(args, name, p, mode):
    return args.out / "real-metrics" / p / name / (mode + ".json")


def evaluate(job):
    args, name, p, mode = job
    dest = path(args, name, p, mode)
    dest.parent.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    cfg = read(Path(__file__).resolve().parents[2] / "configs/davis-eval-v2.json")
    cfg["vepi"]["author_repository"] = str(args.vepi_repo.resolve())
    cfg["derived"] = str(args.source.resolve())
    if imageio_ffmpeg.__version__ != cfg["vepi"]["codec"]["imageio_ffmpeg"]:
        raise ValueError("Different encoder version")
    author = author_module(cfg)
    tag, track, _, focus = control(args, name, p)
    if name in EXAMPLES:
        folder = args.real / p / name
        info = read(folder / "ready.json")
        if mode == "ATB":
            info = read(args.real / "atb" / p / name / "complete.json")
    elif name == "dog-agility" and mode == "step":
        info = {"track": tag, "focus": focus.tolist(), "k": 16}
        recorded = read(args.poles / f"trace/{name}/{p}/summary.json")
        np.testing.assert_allclose([x["anchor"] for x in recorded["frames"]], focus, atol=1.0e-6)
    else:
        info = read(directory(args, name, p, mode) / "done.json")
    if info["focus"] != focus.tolist() or tag != info["track"] or info["k"] != 16:
        raise ValueError(f"Unmatched controls {name} {p}")
    video = []
    for j in range(N):
        video.append(
            {"ATB": comparison_frame(args, name, p, j)} if mode == "ATB" else version_frames(args, name, p, j)
        )
    gray = []
    mapping = {}
    for k in video[0]:
        for key in mapping:
            if all(np.array_equal(v[key], v[k]) for v in video):
                mapping[k] = mapping[key]
                break
        else:
            mapping[k] = k
    unique = sorted(set(mapping.values()))
    for v in video:
        gray.append({k: cv2.cvtColor(v[k], cv2.COLOR_RGB2GRAY) for k in unique})
    regional = region_metrics(args.source / "eval" / name, track, gray.__getitem__)
    rows = {}
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        for k in unique:
            root = Path(tmp) / k
            root.mkdir()
            for j, v in enumerate(video):
                if not cv2.imwrite(
                    str(root / f"{j:05}.png"), v[k][:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]
                ):
                    raise OSError(root)
            result = scores(cfg, name, root, root.with_suffix(".mp4"), author)
            row = {key: result[key] for key in ("VEPI_public_mp4", "VEPI_png")}
            for zone, out in regional["areas"].items():
                for measure in ("texture", "change"):
                    row[zone + "_" + measure] = out[k][measure]
            rows[k] = row
    final = {k: rows[m] for k, m in mapping.items()}
    if name in EXAMPLES:
        item = "atb" if mode == "ATB" else "ours"
        old = read(args.real / f"results/{item}/{p}/{name}/values.json")
        archive = old["ATB" if mode == "ATB" else "after"]
        new = final["ATB" if mode == "ATB" else "previous"]
        for k in ("VEPI_png", "VEPI_public_mp4"):
            np.testing.assert_allclose(archive[k], new[k], rtol=1.0e-9, atol=1.0e-9)
    dump(
        dest,
        dict(
            clip=name,
            prior=p,
            k=16,
            n=N,
            track=tag,
            mean_iou=float(np.mean(regional["iou"])),
            mapping=mapping,
            scores=final,
        ),
    )
    return p, name, mode


def run(args):
    jobs = []
    for name in sorted(read(args.guard)):
        for p in PRIORS:
            for mode in ("step", "ATB"):
                dest = path(args, name, p, mode)
                if dest.is_file():
                    continue
                ok = (
                    name in EXAMPLES
                    or (name == "dog-agility" and mode == "step")
                    or ready(directory(args, name, p, mode))
                )
                if ok:
                    jobs.append((args, name, p, mode))
                elif not args.available:
                    raise FileNotFoundError(directory(args, name, p, mode))
    print("pending, ready", len(jobs), flush=True)
    if jobs:
        with ProcessPoolExecutor(args.workers) as pool:
            for name in pool.map(evaluate, jobs):
                print(*name, flush=True)


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--vepi-repo", required=True, type=Path)
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--available", action="store_true")
    run(cli.parse_args())
