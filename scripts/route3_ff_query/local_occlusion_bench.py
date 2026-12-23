"""Keep a clip-supported near sheet outside a motion occluder.

Activation is fixed by already checked RGB-only detector archives. No
annotations are needed for selection. The prior camera and post-processing
decisions are held fixed. Store only changed frames, using RGB8 deltas.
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
from src.ff_surface_video import render_byte
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .continuity_inputs import parser
from .continuity_render import frozen_step, overlays, posts, uses_steps
from .cover_eval import read_heads
from .local_occlusion_clip import alternatives, center
from .motion_replay import Models
from .motion_variants import PRIORS, frame_path
from .order_replay import save
from .signed_insert import replayed, source
from .stats import read
from .step_real import original

ARMS = ("general", "union", "supplement")


def trigger(args, code, p):
    if args.dynamic:
        root = args.dev / "replay" / code
        old = read(root / (p + ".json"))
        enabled, count = old["legacy"], old["active"]["base"]
        if not enabled or not count:
            return np.zeros(25, bool), enabled
        which = old["order"].index("base")
        hits = []
        for j in range(25):
            with np.load(frame_path(root.parent, code, p, j)) as entry:
                hits.append(bool(entry["selection"][which].any()))
        hits = np.asarray(hits)
    else:
        src = read(args.line_cache / "observations" / args.series / code / "ready.json")["activity"][p]
        enabled, count = src["fallback_enabled"], src["events"][1]
        if not enabled or not count:
            return np.zeros(25, bool), enabled
        with np.load(args.line_cache / "select" / args.series / code / (p + ".npz")) as z:
            hits = z["base"].any((1, 2))
    if count != int(hits.sum()):
        raise ValueError((code, p, "Detector changed"))
    return hits, enabled


def render(scene, unit, camera, baseline, step, layout):
    cache = {}
    frames = {}
    for lens in baseline:
        amount = 0.0 if lens == "hold" else float(camera)
        if amount not in cache:
            im = render_byte(scene, unit, 1.0 - amount, step.unit, cull=True)
            cache[amount] = overlays(im, step.unit, amount, unit, step, layout)
        frames[lens] = cache[amount]
    return frames


def stats(far, post, baseline, alternative):
    e = cv2.absdiff(post, baseline)
    f = cv2.absdiff(post, alternative)
    return dict(
        n=int(far.sum()), sum=int(e.sum()), exterior=int(e[far].sum()), vs_general_outside=int(f[far].sum())
    )


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    begin = time.monotonic()
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    models, raft = Models(), load_raft()
    head = read_heads(args.archive / "models", ["motion_gs"])["motion_gs"][0]
    root = args.out / ("native/" + args.name if args.dynamic else args.name + "/" + args.series)
    with ThreadPoolExecutor(4) as pool, ThreadPoolExecutor(2) as writer:
        for code in args.clips:
            marker = root / code / ("done.json" if args.dynamic else "ready.json")
            if marker.exists():
                assert tuple(read(marker)["arms"]) == ARMS
                continue
            requests = {p: trigger(args, code, p) for p in PRIORS}
            flags = {p: u for p, (u, en) in requests.items() if u.any()}
            changed = {p: dict.fromkeys(ARMS, 0) for p in PRIORS}
            records = {p: [] for p in PRIORS}
            pending = []
            pin, checks, drift = 0, 0, 0
            if flags:
                raw, cams = source(args, code)
                for p in PRIORS:
                    if bool(cams[p].blocker) != requests[p][1]:
                        raise ValueError("Camera gate changed")
                step = {
                    p: StepRenderer(args.steps, disk, 0.8 * CONTROL, cams[p].radius, 1.5 * cams[p].radius)
                    for p in flags
                }
                prior = {p: args.dynamic or uses_steps(args, code, p) for p in flags}
                for j, _, flow in bidirectional_pairs(raw, *raft):
                    for p, active in flags.items():
                        c = cams[p]
                        if not active[j] and not prior[p]:
                            continue
                        before = original(raw, c, j, flow, models, head, pool)
                        if prior[p]:
                            frozen_step(step[p], j, raw, c, before, flow)
                        if not active[j]:
                            continue
                        if before.blocker_axes is None:
                            raise ValueError(("Source trigger missing", code, p, j))
                        scenes, mask = alternatives(
                            raw, c, j, flow, models, head, pool, before, with_none=False
                        )
                        reference = replayed(args, code, p, j)
                        layout = posts(args, code, p, c, raw, j)
                        payload = {}
                        images = {}
                        for tag in ("base", *ARMS):
                            scene = scenes[tag]
                            pin = max(pin, center(scene, raw[j], disk))
                            checks += 1
                            images[tag] = render(scene, disk, c.amount[j], reference, step[p], layout)
                        details = {}
                        for t, expected in reference.items():
                            drift_map = cv2.absdiff(images["base"][t], expected)
                            drift = max(drift, int(drift_map.max()))
                            if drift_map.max() > 1 or drift_map.mean() > 0.001:
                                raise ValueError(
                                    ("Reference mismatch", code, p, j, drift_map.max(), drift_map.mean())
                                )
                        for tag in ARMS:
                            errors = {}
                            if tag in mask:
                                selected = mask[tag].cpu().numpy()
                                far = cv2.distanceTransform((~selected).astype("uint8"), cv2.DIST_L2, 5) > 48
                            for lens, ref in reference.items():
                                if tag in mask:
                                    errors[lens] = stats(far, images[tag][lens], ref, images["general"][lens])
                                key = tag + "_" + lens if args.dynamic else tag
                                payload[key] = images[tag][lens] - ref
                            changed[p][tag] += int(
                                any(not np.array_equal(images[tag][k], ref) for k, ref in reference.items())
                            )
                            if tag in mask:
                                details[tag] = errors
                        payload["mask"] = np.packbits(mask["union"].cpu().numpy(), axis=-1)
                        records[p].append(dict(j=j + 1, distances=details))
                        if len(pending) >= 4:
                            pending.pop(0).result()
                        pending.append(writer.submit(save, frame_path(root, code, p, j), payload))
                for t in pending:
                    t.result()
            dump(
                marker,
                dict(
                    clip=code,
                    frames=25,
                    n=25,
                    arms=ARMS,
                    priors=PRIORS,
                    changes=changed,
                    comparisons=records,
                    checks=checks,
                    pin_max=pin,
                    reference_max=drift,
                    pupil=32,
                ),
            )
            print(code, checks, changed, drift, round(time.monotonic() - begin, 2), flush=True)


if __name__ == "__main__":
    cli = parser()
    for k in ("dev", "poles", "line-cache"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--dynamic", action="store_true")
    cli.add_argument("--name", default="join")
    args = cli.parse_args()
    if args.dynamic and args.series != "synth":
        cli.error("Expect synthetic for dynamic inputs")
    run(args)
