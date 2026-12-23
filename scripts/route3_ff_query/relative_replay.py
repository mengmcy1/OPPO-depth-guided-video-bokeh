"""Render each ill-conditioned prior under two constant-gap controls.

Use the current video, not newly trained weights. Hold the input byte
disparity and track, command curve and physical pupil constant. The lens
profile changes, including its downstream effects on near and step layers.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from src.ff_disparity import RADIUS as CONTROL
from src.ff_quadrature import pupil
from src.ff_query_flow import bidirectional_pairs
from src.ff_query_inference import RADIUS, resize
from src.ff_rack_near import use_blocker
from src.ff_relative_lens import (
    centered,
    conservative_profile,
    dominates,
    guarded_profile,
)
from src.ff_step_inference import StepRenderer
from src.ff_step_layers import integrate
from src.ff_video_io import dump
from src.ff_video_models import load_raft
from src.ff_video_priors import focus_curve, focus_pull, lens_profile

from .continuity_inputs import parser
from .continuity_render import frozen_step
from .cover_eval import read_heads
from .davis import rgb_only
from .motion_replay import Models
from .motion_variants import PRIORS, frame_path
from .near_distance import render
from .order_replay import inputs, save
from .relative_gap import get_shared
from .signed_insert import replayed
from .stats import read
from .step_real import byte, original

ARMS = ["clip", "relative"]


def cameras(args, group, k, p, study):
    q, m = get_shared(args, group, k, p)
    primary, near, end = lens_profile(q, m)
    (alternative, _, _), report = guarded_profile(q, m)
    (guard, _, _), decision = conservative_profile(q, m)
    gate = dominates(study["original"], study["relative"])
    if not report["invalid"] or gate != (decision["mode"] == "relative"):
        raise ValueError(study)
    np.testing.assert_array_equal(guard, alternative if gate else primary)
    anchor = focus_curve(q, m)
    gap = np.median(anchor - study["far"])
    if gap < 1.0 / 255.0:
        raise ValueError("No fixed-span control")
    original_gap = centered(q, anchor, 8.0 / CONTROL / gap, near)
    profiles = dict(original=primary, relative=alternative, clip=original_gap)
    _, amount = focus_pull(near, end, sweep=(5, 21))
    raw = np.stack([resize(x) for x in q])
    track = np.stack(
        [cv2.resize(a.astype("u1"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 0 for a in m]
    )
    views = {}
    for key, control in profiles.items():
        np.testing.assert_allclose(control.mean((1, 2)), study[key]["center"], atol=1.0e-7, rtol=1.0e-7)
        views[key] = SimpleNamespace(
            q=raw.astype("f") / 255.0,
            z=raw,
            masks=track,
            scale=RADIUS,
            radius=RADIUS,
            anchors=near,
            amount=amount,
            guide=np.stack([resize(x.astype("f") / 255.0) for x in control]),
            blocker=bool(use_blocker(control, m, near)[0]),
        )
    return views, decision


def raw(args, k, group):
    if group in ("synth", "dynamic"):
        return inputs((args.data / "more" if group == "synth" else args.dev / "dev") / k)
    source = args.source if group == "real" else args.root / "source"
    return np.stack(
        [
            cv2.resize(x, (1024, 576), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
            for x in rgb_only(k, source=source)
        ]
    )


def complete(args, group, k, models, disk, pool):
    dynamic = group == "dynamic"
    real = group in ("real", "extra")
    args.dynamic = dynamic
    args.series = "real" if real else "synth"
    folder = args.out / ("native/lens" if dynamic else "lens/" + group)
    dest = folder / k / ("done.json" if dynamic else "ready.json")
    if dest.is_file():
        return
    studies = {p: read(args.out / f"camera/{group}/{k}/{p}.json") for p in PRIORS}
    active = [p for p, x in studies.items() if x.get("active")]
    if not active and real:
        return
    diag = {}
    changes = {p: dict.fromkeys(ARMS, 0) for p in PRIORS}
    views = {}
    checks = drift = 0
    if active:
        rgb = raw(args, k, group)
        nets, head, raft = models
        for p in active:
            views[p], diag[p] = cameras(args, group, k, p, studies[p])
            diag[p]["near_enabled"] = {t: v.blocker for t, v in views[p].items()}
        steps = {
            (p, t): StepRenderer(args.steps, disk, 0.8 * CONTROL, RADIUS, 1.5 * RADIUS)
            for p in active
            for t in views[p]
        }
        lenses = ("pull", "hold") if dynamic or real else ("native",)
        queue = []
        for j, _, flow in bidirectional_pairs(rgb, *raft):
            for p in active:
                results = {}
                for t, c in views[p].items():
                    scene = original(rgb, c, j, flow, nets, head, pool)
                    step = steps[p, t]
                    frozen_step(step, j, rgb, c, scene, flow)
                    results[t] = render(scene, c, j, disk, step, None, lenses)
                    pin = byte(integrate(scene, 0.0, 0.0, disk[:1]))
                    np.testing.assert_array_equal(pin, rgb[j])
                    checks += 1
                base = results["original"] if real else replayed(args, k, p, j)
                delta = {}
                for lens in lenses:
                    a = base[lens]
                    if real:
                        delta["base_" + lens] = a
                    residual = cv2.absdiff(a, results["original"][lens])
                    drift = max(drift, int(residual.max()))
                    if residual.max() > 1 or residual.mean() > 0.001:
                        raise ValueError((k, p, j, lens, drift, residual.mean()))
                    for arm in ARMS:
                        name = arm if group == "synth" else arm + "_" + lens
                        delta[name] = results[arm][lens] - a
                for arm in ARMS:
                    changes[p][arm] += int(any(not np.array_equal(base[t], results[arm][t]) for t in lenses))
                if real or any(d.any() for d in delta.values()):
                    queue.append(pool.submit(save, frame_path(folder, k, p, j), delta))
                if len(queue) > 4:
                    queue.pop(0).result()
        for j in queue:
            j.result()
    dump(
        dest,
        dict(
            clip=k,
            frames=25,
            n=25,
            arms=ARMS,
            changes=changes,
            priors=PRIORS,
            active=active,
            info=diag,
            reference_max=None if real else drift,
            pin_max=0,
            checks=checks,
            reference="new pull" if real else "archive",
            pupil=32,
        ),
    )
    if active:
        print(group, k, active, changes, checks, drift, flush=True)


@torch.inference_mode()
def main():
    cli = parser()
    for v in ("root", "dev", "earlier", "baseline", "poles"):
        cli.add_argument("--" + v, type=Path, required=True)
    cli.add_argument("--group", choices=("synth", "dynamic", "real", "extra"), required=True)
    args = cli.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    group = args.group
    keys = (
        sorted(z.name for z in (args.out / "camera" / group).iterdir() if z.is_dir())
        if args.clips == ["all"]
        else args.clips
    )
    if not keys:
        raise ValueError("No clips")
    models = Models(), read_heads(args.archive / "models", ["motion_gs"])["motion_gs"][0], load_raft()
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    start = time.monotonic()
    with ThreadPoolExecutor(4) as pool:
        for k in keys:
            complete(args, group, k, models, disk, pool)
    print(group, len(keys), round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    main()
