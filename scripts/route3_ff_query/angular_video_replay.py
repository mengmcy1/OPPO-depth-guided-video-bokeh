"""Move the portable Query to its original clip renderer with all other nets fixed.

Reuse the exact trained optical and flow inputs. Depth-step decisions can
respond to a change of the predicted opacity, so keep separate causal
history per arm. No reference image or mask selects an output.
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
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .angular_motion import learned_plates
from .angular_video_scan import variants, with_plates
from .continuity_inputs import parser
from .continuity_render import frozen_step, posts
from .cover_eval import read_heads
from .motion_replay import Models
from .motion_variants import PRIORS, frame_path
from .near_distance import inputs, reference, render
from .order_replay import save
from .stats import read
from .step_real import byte, integrate


def paired_old(args, k):
    from .cover_eval import prepare_tracked
    from .davis import rgb_only
    from .extra_defocus import earlier

    rgb = rgb_only(k, source=args.source)
    cameras = {}
    old = {}
    for p in PRIORS:
        track, q, anchor, old[p] = earlier(args, k, p)
        sensor, cameras[p], *_ = prepare_tracked(args.source, k, "linked", track, q, anchor, decoded=rgb)
    return sensor, cameras, old


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    nets = Models()
    head = read_heads(args.archive / "models", ["motion_gs"])["motion_gs"][0]
    raft = load_raft()
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    readers = dict(base=nets.query, **variants(args.out, args.models))
    plates = learned_plates(args.out, args.models)
    group = "extra" if args.extension else args.series
    root = args.out / ("native/" + args.name if args.dynamic else args.name + "/" + group)
    start = time.monotonic()
    with ThreadPoolExecutor(4) as pool, ThreadPoolExecutor(3) as io:
        for k in args.clips:
            flag = root / k / ("done.json" if args.dynamic else "ready.json")
            if flag.exists():
                if read(flag)["arms"] != args.models:
                    raise ValueError("Previous study differs")
                continue
            if args.extension and any(
                read(args.extension / f"render/{p}/{k}/record.json")["post"]["base"] for p in PRIORS
            ):
                raise ValueError("Need to check a repeated-post overlay")
            linked = args.earlier is not None and args.series == "real" and not args.extension
            if linked:
                rgb, cams, previous = paired_old(args, k)
            else:
                rgb, cams = inputs(args, k)
            steps = {
                (p, m): StepRenderer(args.steps, disk, 0.8 * CONTROL, c.radius, 1.5 * c.radius)
                for p, c in cams.items()
                for m in readers
            }
            change = {p: dict.fromkeys(args.models, 0) for p in PRIORS}
            pending = []
            checked = pin_max = drift = 0
            selected = []
            for j, _, flow in bidirectional_pairs(rgb, *raft):
                for p, c in cams.items():
                    post = None if args.extension else posts(args, k, p, c, rgb, j)
                    keys = ("pull", "hold") if args.dynamic else ("native",)
                    results = {}
                    for m, scene in with_plates(nets, head, readers, plates, rgb, c, j, flow, pool):
                        step = steps[p, m]
                        frozen_step(step, j, rgb, c, scene, flow)
                        result = render(scene, c, j, disk, step, post, keys)
                        center = byte(integrate(scene, 0.0, 0.0, disk[:1]))
                        diff = cv2.absdiff(center, rgb[j])
                        pin_max = max(pin_max, int(diff.max()))
                        if pin_max:
                            raise ValueError(("Pinhole changed", k, p, m, j, pin_max))
                        checked += 1
                        results[m] = result
                    old = {"native": previous[p](j)[0]} if linked else reference(args, k, p, j)
                    deltas = {}
                    for t, ref in old.items():
                        d = cv2.absdiff(results["base"][t], ref)
                        drift = max(drift, int(d.max()))
                        if d.max() > 1 or d.mean() > 0.001:
                            raise ValueError(("Baseline differs", k, p, j, t, d.max(), d.mean()))
                        for m in args.models:
                            deltas[m + "_" + t if args.dynamic else m] = results[m][t] - ref
                    for m in args.models:
                        change[p][m] += int(any(not np.array_equal(old[t], results[m][t]) for t in keys))
                    if any(d.any() for d in deltas.values()):
                        pending.append(io.submit(save, frame_path(root, k, p, j), deltas))
                    while len(pending) > 3:
                        pending.pop(0).result()
                    selected.append(
                        dict(j=j, p=p, active=[m for m in readers if steps[p, m].current is not None])
                    )
            for job in pending:
                job.result()
            dump(
                flag,
                dict(
                    clip=k,
                    arms=args.models,
                    priors=PRIORS,
                    frames=25,
                    n=25,
                    checks=checked,
                    changes=change,
                    pin_max=pin_max,
                    reference_max=drift,
                    pupil=32,
                    steps=selected,
                ),
            )
            print(group, k, change, drift, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--models", nargs="+", required=True)
    cli.add_argument("--dev", type=Path, required=True)
    cli.add_argument("--poles", type=Path, required=True)
    cli.add_argument("--extension", type=Path)
    cli.add_argument("--earlier", type=Path)
    cli.add_argument("--baseline", type=Path)
    cli.add_argument("--name", required=True)
    cli.add_argument("--dynamic", action="store_true")
    run(cli.parse_args())
