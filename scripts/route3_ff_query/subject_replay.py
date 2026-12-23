"""A paired 2x2 subject-mask and focus experiment on disagreement clips.

Do not load region annotations, reference images of simulated defocus or
quality scores here. Input cues select two tracking proposals, then fixed
cameras render them. Frozen pre-existing images are used for deltas only.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_disparity import RADIUS as STRENGTH
from src.ff_query_flow import bidirectional_pairs
from src.ff_step_inference import StepRenderer
from src.ff_step_layers import integrate
from src.ff_surface_separation import separate
from src.ff_surface_video import SurfaceVideo, render_byte
from src.ff_video_io import dump
from src.ff_video_priors import focus_curve

from .continuity_inputs import parser
from .continuity_render import reference
from .cover_eval import prepare_tracked
from .davis import rgb_only, scaled
from .motion_variants import PRIORS, frame_path
from .order_replay import save
from .overall_profile import components, series
from .overall_real import control
from .stats import read
from .step_real import byte, original

BASE = ("mask", "focus", "both")
ARMS = (*BASE, "live")


def prepare(args, code, p, decoded, session, unit):
    tag, old, q, current = control(args, code, p)
    if tag != "semantic":
        raise ValueError("Expected an initial single-prompt fallback")
    track = np.load(args.data / f"davis/controls/{code}/cluster.npy", mmap_mode="r")
    if args.linked:
        track = track | old
    revised = focus_curve(q, track)
    video = scaled(decoded)
    surface = SurfaceVideo.with_models(session, video, q, track, guard="ordered")
    cams = {}
    patches = {}
    for key in BASE:
        raw, c, *_ = prepare_tracked(
            args.source,
            code,
            tag,
            old if key == "focus" else track,
            q,
            current if key == "mask" else revised,
            decoded=decoded,
        )
        cams[key] = c
        patches[key] = StepRenderer(args.steps, unit, 0.8 * STRENGTH, c.radius, 1.5 * c.radius)
    return raw, cams, patches, surface, float(np.mean(abs(revised - current)) * 0.8 * STRENGTH)


@torch.inference_mode()
def replay(args):
    if args.series != "real":
        raise ValueError("DAVIS only")
    start = time.monotonic()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    loaded, _ = components(args)
    nets, head, raft, _, disk = loaded
    session = SurfaceVideo.models(args.weights)
    votes = read(args.out / "subject/choice.json")
    veto = read(args.out / "veto-subject/choice.json")
    links = read(args.out / "links/first.json") if args.linked else {}
    root = args.out / ("linked/real" if args.linked else "tracking/real")
    with ThreadPoolExecutor(4) as pool, ThreadPoolExecutor(3) as io:
        for code in args.clips:
            marker = root / code / "ready.json"
            if marker.exists():
                assert tuple(read(marker)["arms"]) == ARMS
                continue
            if votes[code]["previous"] == votes[code]["use_expanded"]:
                continue
            if args.linked and not links.get(code, {}).get("co_motion"):
                continue
            decoded = rgb_only(code, source=args.source)
            cameras = {}
            details = {}
            out = {}
            for p in PRIORS:
                raw, cams, steps, aux, drift = prepare(args, code, p, decoded, session, disk)
                cameras[p] = cams, steps, aux
                details[p] = dict(
                    anchor_mean_abs_px=drift, blocker={k: bool(c.blocker) for k, c in cams.items()}
                )
                out[p] = {k: [] for k in ARMS}
            worst = 0
            for j, _, flow in bidirectional_pairs(raw, *raft):
                for p, (cams, steps, aux) in cameras.items():
                    for k, c in cams.items():
                        step = steps[k]
                        obs = {} if k == "both" else None
                        state = original(raw, c, j, flow, nets, head, pool, motion=obs)
                        step.observe(j, raw[j], c.guide[j], c.anchors[j], c.masks[j], state, flow)
                        pin = byte(integrate(state, 0.0, 0.0, disk[:1]))
                        worst = max(worst, int(cv2.absdiff(raw[j], pin).max()))
                        result = step.render(byte(integrate(state, c.radius, 0.0, disk)), c.radius, 1.0)
                        out[p][k].append(result)
                        if k == "both":
                            changed = (
                                separate(state, clear_back=True) if state.blocker_axes is not None else state
                            )
                            aux.observe(
                                j,
                                flow=flow,
                                head=head,
                                base=changed,
                                guide=c.guide[j],
                                original=state,
                                scale=c.scale / c.radius,
                                anchor=c.anchors[j],
                                **obs,
                            )
                            if aux.scene is not None:
                                pin = render_byte(aux.scene, disk[:1], 1.0, 0.0)
                                selected = render_byte(aux.scene, disk, 1.0, c.radius, cull=True)
                                aux.scene = None
                            elif changed is not state:
                                pin = byte(integrate(changed, 0.0, 0.0, disk[:1]))
                                selected = byte(integrate(changed, c.radius, 0.0, disk))
                            else:
                                selected = None
                            worst = max(worst, int(cv2.absdiff(raw[j], pin).max()))
                            out[p]["live"].append(
                                result if selected is None else step.render(selected, c.radius, 1.0)
                            )
            if worst > 1:
                raise ValueError((code, worst))
            changes = {}
            writers = []
            for p, (cams, _, _) in cameras.items():
                changes[p] = {}
                for key in ARMS:
                    val, events = series(
                        raw, cams[key if key != "live" else "both"], np.stack(out[p][key]), disk
                    )
                    out[p][key] = val
                    changes[p][key] = 0
                    details[p][key + "_post"] = events
                for j in range(25):
                    ref = reference(args, code, p, j)
                    piece = {key: out[p][key][j] - ref for key in ARMS}
                    for key, item in piece.items():
                        changes[p][key] += int(item.any())
                    writers.append(io.submit(save, frame_path(root, code, p, j), piece))
            for future in writers:
                future.result()
            dump(
                marker,
                dict(
                    frames=25,
                    clip=code,
                    arms=ARMS,
                    changes=changes,
                    pin_max=worst,
                    eligible=veto[code]["use_expanded"],
                    details=details,
                ),
            )
            print(code, worst, changes, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--linked", action="store_true")
    for k in ("poles", "weights"):
        cli.add_argument("--" + k, type=Path, required=True)
    replay(cli.parse_args())
