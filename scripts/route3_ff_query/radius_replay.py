"""Project the same Gaussian scene at fixed strength and at a held-out gain.

Single camera trajectory, shared depth and foreground compensation for
each prior. Only the aperture radius and its optical prefilter change.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_disparity import RADIUS as CONTROL
from src.ff_quadrature import pupil
from src.ff_query_flow import bidirectional_pairs
from src.ff_step_inference import StepRenderer
from src.ff_step_layers import integrate
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .angular_video_replay import paired_old
from .angular_video_scan import states, variants
from .continuity_inputs import parser
from .continuity_render import frozen_step, overlays, posts
from .cover_eval import read_heads
from .motion_replay import Models
from .motion_variants import PRIORS, frame_path
from .near_distance import inputs
from .order_replay import save
from .stats import read
from .step_real import byte


def prior_images(args, k, p, j, previous=None):
    if previous is None:
        with np.load(args.extension / f"render/{p}/{k}/{j:05}.npz") as z:
            base = z["base"]
    else:
        base = previous[p](j)[0]
    path = frame_path(args.readers / ("reader/extra" if previous is None else "reader/real"), k, p, j)
    if not path.is_file():
        return dict(base=base, paired=base)
    with np.load(path) as z:
        return dict(base=base, paired=base + z["paired"])


def gains(out):
    doc = read(out / "calibration.json")
    values = {p: doc[p]["main"]["gain"] for p in PRIORS}
    if any(not np.isfinite(g) or not 0.0 < g <= 1.5 for g in values.values()):
        raise ValueError("Outside the precomputed aperture support")
    return values


@torch.inference_mode()
def replay(args):
    if args.series != "real":
        raise ValueError("New real videos only")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    gain = gains(args.out)
    nets, raft = Models(), load_raft()
    head = read_heads(args.archive / "models", ["motion_gs"])["motion_gs"][0]
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    readers = {"base": nets.query, **variants(args.readers, ["paired"])}
    held = {q["code"] for q in read(args.extension / "controls/plan.json")}
    trained = set(read(args.guard))
    if held & trained or len(held) != 40 or not set(args.clips) <= (trained if args.examples else held):
        raise ValueError("Invalid split")
    root = args.out / ("examples" if args.examples else "render")
    start = time.monotonic()
    with ThreadPoolExecutor(4) as pool, ThreadPoolExecutor(3) as writing:
        for k in args.clips:
            done = root / k / "ready.json"
            if done.is_file():
                if read(done)["gain"] != gain:
                    raise FileExistsError(done)
                continue
            if not args.examples and any(
                read(args.extension / f"render/{p}/{k}/record.json")["post"]["base"] for p in PRIORS
            ):
                raise ValueError("Unexpected post intervention")
            group = "real" if args.examples else "extra"
            if "paired" not in read(args.readers / f"reader/{group}/{k}/ready.json")["arms"]:
                raise ValueError("Missing 1x archive")
            if args.examples:
                if not (args.earlier and args.baseline and args.poles):
                    raise ValueError("Missing track or post data")
                rgb, cams, previous = paired_old(args, k)
            else:
                rgb, cams = inputs(args, k)
                previous = None
            steps = {
                (p, m): StepRenderer(args.steps, disk, 0.8 * CONTROL, c.radius, 1.5 * c.radius)
                for p, c in cams.items()
                for m in readers
            }
            jobs = []
            drift = {m: 0 for m in readers}
            peak_mean = {m: 0.0 for m in readers}
            checked = 0
            for j, _, flow in bidirectional_pairs(rgb, *raft):
                for p, c in cams.items():
                    old = prior_images(args, k, p, j, previous)
                    layout = posts(args, k, p, c, rgb, j) if args.examples else None
                    images = {}
                    for name, scene in states(nets, head, readers, rgb, c, j, flow, pool):
                        step = steps[p, name]
                        frozen_step(step, j, rgb, c, scene, flow)

                        def image(radius):
                            return overlays(
                                byte(integrate(scene, radius, 0.0, disk)), radius, 0.0, disk, step, layout
                            )

                        center = byte(integrate(scene, 0.0, 0.0, disk[:1]))
                        np.testing.assert_array_equal(center, rgb[j])
                        checked += 1
                        err = cv2.absdiff(image(c.radius), old[name])
                        drift[name] = max(drift[name], int(err.max()))
                        peak_mean[name] = max(peak_mean[name], float(err.mean()))
                        if err.max() > 1 or err.mean() > 0.001:
                            raise ValueError(("Unmatched 1x", k, j, p, name, drift, peak_mean))
                        images[name] = image(c.radius * gain[p]) - old[name]
                    jobs.append(writing.submit(save, frame_path(root, k, p, j), images))
                    if len(jobs) > 3:
                        jobs.pop(0).result()
            for job in jobs:
                job.result()
            if checked != 100:
                raise ValueError((k, checked))
            dump(
                done,
                dict(
                    clip=k, checked=checked, pinhole_max=0, baseline_max=drift, peak_mean=peak_mean, gain=gain
                ),
            )
            print(k, drift, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    c = parser()
    for tag in ("readers", "extension"):
        c.add_argument("--" + tag, type=Path, required=True)
    for tag in ("poles", "baseline", "earlier"):
        c.add_argument("--" + tag, type=Path)
    c.add_argument(
        "--examples", action="store_true", help="Separate visual examples from the calibration set"
    )
    replay(c.parse_args())
