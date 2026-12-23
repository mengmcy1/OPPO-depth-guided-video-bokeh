"""Paired deployment replay and 2x2 color/geometry ablation, no labels.

The focus and input calibration follow the archived benchmark. The actual
surface constructor and sparse integrator are shared with the public video
entry. Archive reads are confined to immutable controls, the unchanged
optical result, prior post decisions and paired verification.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_context_gs import evidence_gate, verified_front
from src.ff_disparity import RADIUS as STRENGTH
from src.ff_order_context import guidance
from src.ff_quadrature import pupil
from src.ff_query_flow import bidirectional_pairs
from src.ff_signed_observations import pack_observations
from src.ff_step_inference import StepRenderer
from src.ff_surface_separation import separate
from src.ff_surface_video import (
    SurfaceVideo,
    clip_order,
    materialize,
    render_byte,
    select_surface,
)
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .continuity_inputs import parser
from .continuity_render import frozen_step, overlays, posts, uses_steps
from .cover_eval import read_heads
from .davis import rgb_only
from .more_inputs import prompt_stem
from .motion_replay import Models
from .motion_variants import PRIORS, frame_path
from .order_replay import save
from .overall_real import control
from .signed_insert import replayed, same_scene_images, source, unchanged_field
from .stats import read
from .step_real import original

ARMS = ("color", "geom", "live", "front")


def inputs(args, code, model):
    # Use full running RGB, never the continuously rendered target.
    real = args.series == "real"
    if real:
        images = (
            cv2.resize(im, (1280, 720), interpolation=cv2.INTER_AREA)[:, :, ::-1]
            for im in rgb_only(code, source=args.source)
        )
    else:
        root = (args.dev / "dev" if args.dynamic else args.data / "more") / code
        images = (cv2.imread(str(root / f"input/{j + 1:05}.png"))[:, :, ::-1] for j in range(25))
    video = np.stack(list(images))
    roles = {}
    selected = {}
    for p in PRIORS:
        if real:
            _, m, q, _ = control(args, code, p)
        else:
            q = np.load(root / (p + ".npy"))
            m = np.load(root / (prompt_stem(p) + ".npy"))
        roles[p] = clip_order(model, video, q, m, "cuda").float().cuda()
        if args.dynamic:
            selected[p] = np.ones(25, bool)
        else:
            # A proven no-op has exactly zero new sheets and no existing
            # moving surface to recolor. Reuse the previous frame bytes.
            with np.load(args.line_cache / "select" / args.series / code / (p + ".npz")) as f:
                moving = f["base"].any((1, 2))
            candidate = [evidence_gate(v[None], (144, 256)) is not None for v in roles[p]]
            selected[p] = np.logical_or(candidate, moving)
    return roles, selected


def estimated(roles, net, flow, motion, raw, c, j, before):
    cue = evidence_gate(roles, raw.shape[1:3])
    if cue is None:
        return None, None, None
    x = pack_observations(motion["sensor"], motion["alignment"], flow, motion["prediction"])
    estimate = net(x, order_hint=guidance(roles, raw.shape[1:3], depth=False))
    w = select_surface(cue, estimate, "ordered", before, c.guide[j], c.anchors[j])
    front = verified_front(w, estimate, c.guide[j], c.anchors[j])
    return estimate, w, front


def render(state, estimate, w, c, unit, step, post, j, raw, keys, stats):
    loc = materialize(state, estimate, w, scale=c.scale / c.radius)
    layers = (loc.blocker, loc.front, loc.middle, loc.rear)
    active = w[0, 0] > 0
    for near, far in zip(layers, layers[1:]):
        if ((near.disparity + 1e-5 < far.disparity) & active).any():
            raise ValueError("Inverted geometric order on a new surface")
    pin = render_byte(loc, unit[:1], 1.0, 0.0)
    diff = cv2.absdiff(pin, raw[j])
    if diff.max() > 1 or diff.mean() > 0.001:
        raise ValueError(("Pin", j, int(diff.max())))
    stats["pin_max"] = max(stats["pin_max"], int(diff.max()))
    stats["pins"] += 1
    out = {}
    cache = {}
    for key in keys:
        amount = 0.0 if key == "hold" else float(c.amount[j])
        if amount not in cache:
            im = render_byte(loc, unit, 1.0 - amount, c.radius, cull=True)
            cache[amount] = overlays(im, c.radius, amount, unit, step, post)
        out[key] = cache[amount]
    a = torch.stack(
        [t.texture[3] for t in layers[:3]]
        + [(loc.blocker.disparity - 1) / 1.6, (1 - loc.middle.disparity) / 1.6]
    )
    return out, (a.clamp(0, 1) * 255.0).round().byte().cpu().numpy()


def compare(args, code, p, j, delivered, base, stats):
    prev = args.out / "native/ordered" if args.dynamic else args.out / "ordered" / args.series
    path = frame_path(prev, code, p, j)
    previous = base
    if path.is_file():
        with np.load(path) as z:
            if args.dynamic:
                previous = dict(hold=z["clear_hold"], pull=z["clear_hold"] + z["clear_pull"])
            else:
                previous = dict(native=base["native"] + z["clear"])
    for k, im in delivered.items():
        dif = cv2.absdiff(im, previous[k])
        stats["sum"] += int(dif.sum(dtype="i8"))
        stats["worst"] = max(stats["worst"], int(dif.max()))
        stats["above_one"] += int(np.count_nonzero(dif > 1))
        stats["changed"] += int(np.count_nonzero(dif))


def record(images, base, item, counts, dynamic):
    for k in ARMS:
        frames = images[k]
        counts[k] += int(any(not np.array_equal(frames[t], base[t]) for t in frames))
        if dynamic:
            item[k + "_hold"] = frames["hold"]
            item[k + "_pull"] = frames["pull"] - frames["hold"]
        else:
            item[k] = frames["native"] - base["native"]
    return item


@torch.inference_mode()
def run(args):
    start = time.monotonic()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    nets, raft = Models(), load_raft()
    order, network = SurfaceVideo.models(args.weights)
    head = read_heads(args.archive / "models", ["motion_gs"])["motion_gs"][0]
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    root = args.out / "native" / args.name if args.dynamic else args.out / args.name / args.series
    with ThreadPoolExecutor(4) as pool, ThreadPoolExecutor(3) as io:
        for code in args.clips:
            dest = root / code / ("done.json" if args.dynamic else "ready.json")
            if dest.is_file():
                prev = read(dest)
                assert prev["mode"] == "deployed" and tuple(prev["arms"]) == ARMS
                continue
            roles, requested = inputs(args, code, order)
            stats = dict(sum=0, worst=0, changed=0, above_one=0, pins=0, pin_max=0)
            active = {p: dict(full=0, front=0, color=0) for p in PRIORS}
            counts = {p: {k: 0 for k in ARMS} for p in PRIORS}
            queue = []
            if any(v.any() for v in requested.values()):
                raw, cams = source(args, code)
                step = {
                    p: StepRenderer(args.steps, disk, 0.8 * STRENGTH, c.radius, 1.5 * c.radius)
                    for p, c in cams.items()
                    if args.dynamic or (requested[p].any() and uses_steps(args, code, p))
                }
                for j, _, flow in bidirectional_pairs(raw, *raft):
                    for p, c in cams.items():
                        if not requested[p][j] and p not in step:
                            continue
                        motion = {}
                        before = original(raw, c, j, flow, nets, head, pool, motion=motion)
                        patch = step.get(p)
                        if patch is not None:
                            frozen_step(patch, j, raw, c, before, flow)
                        if not requested[p][j]:
                            continue
                        est, w, f = estimated(roles[p][j : j + 1], network, flow, motion, raw, c, j, before)
                        recolor = before.blocker_axes is not None
                        if not args.dynamic and not recolor and w is None:
                            continue
                        ref = replayed(args, code, p, j)
                        layout = posts(args, code, p, c, raw, j)
                        output = {k: ref for k in ARMS}
                        corrected = before
                        if recolor:
                            corrected = separate(before, clear_back=True)
                            output["color"] = same_scene_images(
                                corrected, disk, c, raw, j, patch, layout, ref
                            )
                            active[p]["color"] += 1
                        item = {}
                        output["live"] = output["front"] = output["color"]
                        if w is not None:
                            output["geom"], field = render(
                                before, est, w, c, disk, patch, layout, j, raw, ref, stats
                            )
                            active[p]["full"] += 1
                            output["live"] = output["geom"]
                            if recolor:
                                output["live"], field = render(
                                    corrected, est, w, c, disk, patch, layout, j, raw, ref, stats
                                )
                            item["selection"] = (w[0, 0] * 255.0).round().byte().cpu().numpy()
                            item["field"] = field
                            if f is not None:
                                active[p]["front"] += 1
                                item["accepted"] = (f[0, 0] * 255.0).round().byte().cpu().numpy()
                                if torch.equal(f, w):
                                    output["front"] = output["live"]
                                else:
                                    output["front"], _ = render(
                                        corrected, est, f, c, disk, patch, layout, j, raw, ref, stats
                                    )
                        if args.dynamic and "field" not in item:
                            item["field"] = unchanged_field(corrected)
                        compare(args, code, p, j, output["live"], ref, stats)
                        payload = record(output, ref, item, counts[p], args.dynamic)
                        if len(queue) >= 4:
                            queue.pop(0).result()
                        queue.append(io.submit(save, frame_path(root, code, p, j), payload))
            for future in queue:
                future.result()
            dump(
                dest,
                dict(
                    mode="deployed",
                    clip=code,
                    frames=25,
                    n=25,
                    arms=ARMS,
                    changes=counts,
                    priors=PRIORS,
                    active=active,
                    comparison=stats,
                    pin_max=stats["pin_max"],
                    pupil=32,
                ),
            )
            print(
                code, active, stats["worst"], stats["pin_max"], round(time.monotonic() - start, 1), flush=True
            )


if __name__ == "__main__":
    cli = parser()
    for key in ("line-cache", "weights", "poles", "dev"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--dynamic", action="store_true")
    cli.add_argument("--name", default="deploy")
    args = cli.parse_args()
    if args.dynamic and args.series != "synth":
        cli.error("Invalid series")
    run(args)
