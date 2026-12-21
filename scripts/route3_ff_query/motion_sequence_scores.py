"""Score continuous 25-frame pulls separately from the three-frame exposure audit.

The reference, masks and ATB renderings are read here, not in motion_sequence.
Use the established 720p controls and 576p full-sequence metrics verbatim.
"""

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_motion.scene import manifest

from src.ff_video_io import dump
from src.ff_video_models import load_raft, require_file

from .davis import EXAMPLES
from .davis_score import frame, region_metrics
from .metrics import metric, metrics_setup, regions, tensor
from .more_inputs import codes, prompt_stem
from .more_score import load_extra
from .motion_consistency import get_frames, with_change
from .motion_replay import COUNT, TIMES
from .motion_scores import compare_transfer
from .motion_sequence import unpack
from .motion_variants import PRIORS, frame_path, read_frames


def read(path):
    return json.loads(path.read_text())


def real_score(args):
    """Use the identical DAVIS masks, optical flow and prior accepted track."""
    cv2.setNumThreads(1)
    for code in EXAMPLES:
        dest = args.out / code / "real.json"
        if dest.exists():
            continue
        old = read(args.frames.parent / "real-motion" / code / "scores.json")
        track = old["track"]
        initial = np.load(args.data / "davis/controls" / code / f"{track}.npy", mmap_mode="r")

        def pictures(j):
            orig, pred = get_frames(args.frames.parent, code, "vda", j)
            stable = with_change(args.temporal, code, "vda", j, pred)
            images = {
                name: cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
                for name, img in {"on": orig, "motion_gs": pred, "stable": stable}.items()
            }
            images["ATB"] = frame(args.data / "davis/renders/autoATB" / code / f"{j:05}.png")
            return images

        labels = args.assets / "data/processed/davis2016-v2/eval" / code
        score = region_metrics(labels, initial, pictures)
        for area, result in score["areas"].items():
            for a, b in (("motion_gs", "recovered"), ("on", "on"), ("ATB", "ATB")):
                np.testing.assert_array_equal(result[a]["sums"], old["areas"][area][b]["sums"])
        dump(dest, {"track": track, **score})
        print(code, {k: round(v["change"], 5) for k, v in score["areas"]["boundary"].items()}, flush=True)


def verify_controls(source, prior):
    guide = read(source / f"cluster-{prior}.json")
    atb = read(source / f"ATB-cluster-{prior}.json")
    if guide["focus"] != atb["focus"] or atb["k"] != 16 or guide["prompt"] != prompt_stem(prior):
        raise ValueError(f"Unmatched controls in {source.name} {prior}")
    with np.load(source / f"camera-cluster-{prior}.npz") as camera:
        np.testing.assert_array_equal(camera["focus"], guide["focus"])


def load_run(args, code, prior):
    directory = args.data / "more" / code
    verify_controls(directory, prior)
    atb = np.load(directory / f"ATB-cluster-{prior}.npy", mmap_mode="r")
    archive = np.load(directory / f"cluster-{prior}-query.npy", mmap_mode="r")
    pictures, sizes, direct = {}, {}, {}
    for j in range(COUNT):
        results, supports = unpack(frame_path(args.frames, code, prior, j))
        if args.temporal:
            results["stable"] = with_change(args.temporal, code, prior, j, results["motion_gs"])
        for key, img in results.items():
            pictures.setdefault(key, []).append(img)
        for key, alpha in supports.items():
            n = int((alpha > 127).sum())
            sizes.setdefault(key, []).append(n)
            if not alpha.any():
                np.testing.assert_array_equal(results[key], results["on"])
        if j in TIMES:
            previous = read_frames(frame_path(args.matched, code, prior, j))
            direct[j + 1] = {
                key: compare_transfer(results[key], previous[other])
                for key, other in (("on", "on"), ("off", "off"), ("motion_gs", "recovered"),
                                   ("motion_2d", "motion_2d_after"))
            }
    all_images = {k: np.stack(items) for k, items in pictures.items()}
    all_images["ATB"] = atb
    return all_images, {
        "area": sizes, "three_frames": direct,
        "vs_archive": compare_transfer(all_images["on"], archive),
    }


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    if args.real:
        return real_score(args)
    # Read local checkpoints independently. Do not download or alter the input tree.
    flow = load_raft(args.raft)
    require_file(args.metric_home / "hub/checkpoints/squeezenet1_1-b8a52dc0.pth")
    os.environ["TORCH_HOME"] = str(args.metric_home)
    models = (*metrics_setup(False)[:2], flow)
    library = manifest(args.assets / "data/processed/route3-v2data-2026-11-20/A/manifest.json")
    plan = read(args.plan)
    start = time.monotonic()
    for code in args.clips:
        folder = args.out / code
        if all((folder / f"{p}.json").exists() for p in PRIORS):
            continue
        status = read(args.frames / code / "complete.json")
        if status["frames"] != COUNT or status["samples"] != 32:
            raise ValueError(code)
        ref, edge, zones, static = load_extra(
            code, more=args.data / "more", plan=plan, library=library, assets=args.assets
        )
        target = tensor(ref)
        valid = regions(edge, zones, static)
        for prior in PRIORS:
            dest = folder / f"{prior}.json"
            if dest.exists():
                continue
            frames, control = load_run(args, code, prior)
            values = {}
            for arm in frames:
                same = next((k for k in values if np.array_equal(frames[arm], frames[k])), None)
                if same is not None:
                    values[arm] = values[same]
                else:
                    values[arm] = metric(target, tensor(frames[arm]), valid, models, use_flow=True)
            dump(dest, {"code": code, "prior": prior, "values": values, "control": control})
            del frames
            print(code, prior, round(time.monotonic() - start, 1), round(torch.cuda.max_memory_reserved() / 2**30, 2),
                  " ".join(f"{k}={v['mean']['PSNR']:.3f}" for k, v in values.items()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("data", "assets", "plan", "frames", "matched", "out", "metric-home"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--raft", type=Path)
    p.add_argument("--temporal", type=Path, help="Optional second-pass sparse differences")
    p.add_argument("--real", action="store_true", help="Evaluate the four archived DAVIS clips on CPU")
    p.add_argument("--clips", nargs="+", default=codes())
    args = p.parse_args()
    if args.real and args.temporal is None:
        p.error("Real second-pass scoring requires --temporal")
    run(args)
