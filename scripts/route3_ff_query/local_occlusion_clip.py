"""Isolate whole-frame fallback selection by changing no other input.

Use the saved, calibrated 49-frame controls and paired images. Freeze
the old depth-step corrections for every alternative. At the center of
the aperture both local and whole-frame controls must reconstruct RGB8.
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from src.ff_disparity import RADIUS as STRENGTH
from src.ff_gs_scene import LocalGS
from src.ff_local_occlusion import compose_layers, ownership
from src.ff_quadrature import pupil
from src.ff_query_flow import bidirectional_pairs
from src.ff_query_inference import RADIUS, resize
from src.ff_rack_near import use_blocker
from src.ff_step_inference import StepRenderer
from src.ff_surface_video import render_byte
from src.ff_video_io import dump, read_clip, read_controls
from src.ff_video_models import load_raft
from src.ff_video_priors import lens_profile

from .cover_eval import read_heads
from .motion_replay import Models
from .order_replay import save
from .stats import read
from .step_real import original

ARMS = ("base", "general", "none", "union", "supplement")


def controls(image, path):
    q, m = read_controls(path, image.shape[:3])
    profile, anchors, _ = lens_profile(q, m)
    blocker = use_blocker(profile, m, anchors)[0]
    z = np.stack([resize(d) for d in q])
    masks = np.stack(
        [cv2.resize(a.astype("uint8"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 0 for a in m]
    )
    return SimpleNamespace(
        q=z.astype("f") / 255.0,
        masks=masks,
        z=z,
        guide=np.stack([resize(v.astype("f") / 255.0) for v in profile]),
        anchors=anchors,
        blocker=blocker,
        scale=RADIUS,
        radius=RADIUS,
    )


def alternatives(rgb, c, j, flow, nets, head, pool, state, *, with_none):
    """Force an empty selection to measure the general near model on the same frame."""
    present = state.blocker_axes is not None
    loc = LocalGS.encode(state, filtered=True)
    scenes = dict.fromkeys(ARMS, loc)
    active = {}
    empty = np.zeros_like(c.masks[j])
    if not c.blocker:
        return scenes, active
    if present:
        fallback = original(rgb, c, j, flow, nets, head, pool, selected=empty)
        broad = LocalGS.encode(fallback, filtered=True)
        scenes["general"] = broad
        for tag, protect in (("union", None), ("supplement", c.masks[j])):
            k = ownership(state, protect)
            scenes[tag] = compose_layers(broad, loc, k)
            active[tag] = k
    elif with_none:
        lightweight = SimpleNamespace(**{**vars(c), "blocker": False})
        bare = original(rgb, lightweight, j, flow, nets, head, pool, selected=empty)
        scenes["none"] = LocalGS.encode(bare, filtered=True)
    return scenes, active


def center(scene, raw, disk):
    zero = render_byte(scene, disk[:1], 1.0, 0.0)
    diff = cv2.absdiff(zero, raw)
    if diff.max() > 1 or diff.mean() > 0.001:
        raise ValueError("Changed center color")
    return int(diff.max())


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    start = time.monotonic()
    image, *_ = read_clip(args.source, None)
    c = controls(image, args.controls)
    rgb = np.stack([resize(x) for x in image])
    ref = read(args.previous / "run.json")
    assert ref["occluder"] == c.blocker
    nets, raft = Models(), load_raft()
    head = read_heads(args.archive / "models", ["motion_gs"])["motion_gs"][0]
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    step = StepRenderer(args.models, disk, 0.8 * STRENGTH, RADIUS, 1.5 * RADIUS)
    args.dest.mkdir(exist_ok=True, parents=True)
    entries = []
    with ThreadPoolExecutor(4) as pool, ThreadPoolExecutor(2) as io:
        tasks = []
        for j, _, flow in bidirectional_pairs(rgb, *raft):
            state = original(rgb, c, j, flow, nets, head, pool)
            step.observe(j, rgb[j], c.guide[j], c.anchors[j], c.masks[j], state, flow)
            activated = state.blocker_axes is not None
            if activated != (j in ref["motion_cover"]["active_zero_based"]):
                raise ValueError("Detector mismatch")
            shots, mask = alternatives(rgb, c, j, flow, nets, head, pool, state, with_none=True)
            cache = {}
            out = {}
            pin = 0
            for tag, loc in shots.items():
                if id(loc) not in cache:
                    pin = max(pin, center(loc, rgb[j], disk))
                    im = render_byte(loc, disk, 1.0, RADIUS, cull=True)
                    cache[id(loc)] = step.render(im, RADIUS, 1.0)
                out[tag] = cache[id(loc)]
            expected = cv2.imread(str(args.previous / f"take-00/{j:05}.png"))[:, :, ::-1]
            base = out["base"]
            diff = cv2.absdiff(base, expected)
            if diff.max() > 1 or diff.mean() > 0.001:
                raise ValueError(("Archive mismatch", j, diff.max(), diff.mean()))
            active = mask["union"].cpu().numpy() if activated else np.zeros_like(c.masks[j])
            far = cv2.distanceTransform((~active).astype("uint8"), cv2.DIST_L2, 5) > 48
            val = dict(
                base=base,
                active=active,
                z=np.rint(0.8 * STRENGTH * (c.guide[j] - c.anchors[j]) * 512).astype("i2"),
            )
            stats = {}
            for k in ARMS[1:]:
                error = cv2.absdiff(out[k], base)
                stats[k] = dict(
                    sum=int(error.sum()), far_sum=int(error[far].sum()), changed=int(error.any(2).sum())
                )
                val[k] = out[k] - base
            da = cv2.absdiff(out["general"], out["union"])
            entries.append(
                dict(
                    j=j + 1,
                    motion=activated,
                    near=int(active.sum()),
                    far=int(far.sum()),
                    pin=pin,
                    replay_max=int(diff.max()),
                    compared=stats,
                    general_to_union_far_sum=int(da[far].sum()),
                )
            )
            if len(tasks) >= 3:
                tasks.pop(0).result()
            tasks.append(io.submit(save, args.dest / f"{j + 1:03}.npz", val))
            if j % 6 == 0 or j == 26:
                print(
                    j + 1,
                    activated,
                    float(diff.mean()),
                    stats["union"],
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
        for v in tasks:
            v.result()
    assert len(entries) == len(rgb)
    dump(
        args.dest / "summary.json",
        dict(
            frames=len(entries),
            motion=sum(x["motion"] for x in entries),
            pin=max(x["pin"] for x in entries),
            rows=entries,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "controls", "previous", "archive", "models", "dest"):
        parser.add_argument("--" + name, required=True, type=Path)
    run(parser.parse_args())
