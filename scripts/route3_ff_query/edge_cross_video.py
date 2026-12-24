"""Real-video intervention with common coverage, frozen scene and camera.

Evaluate several confidence rules on the same two-surface reconstruction.
The four alternatives are rendered together; do not use this as a timer.
The previous image is only used to verify the unedited re-render.
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from src.aperture_renderer import srgb_to_linear
from src.ff_cross_step import assemble, detect, gains
from src.ff_disparity import RADIUS as STRENGTH
from src.ff_quadrature import pupil
from src.ff_query_inference import RADIUS, colors, decode, motion_scenes, resize
from src.ff_rack_near import use_blocker
from src.ff_step_inference import StepRenderer
from src.ff_surface_video import SurfaceVideo, render_byte
from src.ff_video_io import dump, read_clip, read_controls
from src.ff_video_priors import lens_profile

from .assets import PORTABLE
from .order_replay import save

ARMS = ("net", "review", "motion", "shared")


class Tap(StepRenderer):
    def observe(self, j, x, guide, anchor, mask, scene, flow):
        self.incoming = flow
        super().observe(j, x, guide, anchor, mask, scene, flow)


def observe(step, raw, guide, anchor, tracked, state, local, flow, past, arms, *, maximum=None):
    proposal, h = detect(
        raw,
        guide,
        anchor,
        tracked,
        state,
        (step.head, step.verify),
        step.unit,
        step.strength,
        local=local,
        previous_patch=step.current,
    )
    all_steps = None
    values = {}
    history = None
    if proposal is not None:
        values, history = gains(proposal, flow, h, past, raw, arms)
        all_steps = assemble(proposal, h, torch.ones_like(h), step.disk, maximum if maximum else step.maximum)
    return all_steps, values, history, h


def difference(block, values, base, raw, masks, disk, radius, focus, arms, *, pin=True, collect=False):
    changes = {}
    report = {}
    if block is None:
        for k in arms:
            report[k] = dict(mass=0, pixels=0, maximum=0)
        return changes, report
    y, x = block.roi
    initial = srgb_to_linear(
        torch.as_tensor(np.ascontiguousarray(base[y, x]), device=disk.device).float() / 255.0
    )
    signal = block.paint(disk, radius, focus)
    if pin:
        center = block.paint(disk[:1], 0.0, focus)
        original = block.bank.raw.permute(1, 2, 0)
        if float((center - original).abs().max()) > 2.0e-6:
            raise ValueError("Invalid Gaussian center reconstruction")
    for k in arms:
        weight = block.active * values[k][0, 0, y, x]
        output = colors(torch.lerp(initial, signal, weight[:, :, None]))
        diff = cv2.absdiff(output, base[y, x])
        if diff[masks[y, x]].any():
            raise ValueError("Changed tracked subject")
        if pin:
            restored = colors(torch.lerp(original, center, weight[..., None]))
            if cv2.absdiff(restored, raw[y, x]).any():
                raise ValueError("Invalid pinhole input")
        delta = np.zeros_like(base)
        delta[y, x] = output - base[y, x]
        changes[k] = delta
        if collect:
            u = np.zeros(masks.shape, np.uint8)
            u[y, x] = (weight * 255.0).round().byte().cpu().numpy()
            changes["weight_" + k] = u
        report[k] = dict(
            mass=float(weight.sum()), pixels=int((diff > 0).any(2).sum()), maximum=int(diff.max())
        )
    return changes, report


@torch.inference_mode()
def evaluate(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    start = time.monotonic()
    image, *_ = read_clip(args.source, None)
    q, track = read_controls(args.controls, image.shape[:3])
    profile, near, _ = lens_profile(q, track)
    video = np.stack([resize(x) for x in image])
    masks = np.stack(
        [cv2.resize(m.astype("uint8"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 0 for m in track]
    )
    occ, _ = use_blocker(profile, track, near)
    aux = SurfaceVideo(args.weights, image, q, track, guard="ordered")
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    step = Tap(args.models, disk, 0.8 * STRENGTH, RADIUS, 1.5 * RADIUS)
    states = motion_scenes(
        video,
        q,
        track,
        profile,
        near,
        motion_weights=PORTABLE / "motion.pt",
        plate_weights=PORTABLE / "plate.pt",
        near_weights=PORTABLE / "near.pt" if occ else None,
        raft_checkpoint=None,
        reuse=True,
        cover_weights=args.weights / "motion_gs.pt",
        repair_edges=True,
        step_renderer=step,
        separate_occluder=True,
        surface_video=aux,
        repair_borders=False,  # compared with archived frames
    )
    past = None
    rows = []
    tasks = []
    args.dest.mkdir(exist_ok=True, parents=True)
    if (args.dest / "summary.json").exists():
        raise FileExistsError(args.dest)
    with ThreadPoolExecutor(2) as pool:
        for j, state in states:
            local = aux.scene
            base = (
                render_byte(local, disk, 1.0, RADIUS, cull=True)
                if local is not None
                else decode(state, 0.0, disk, "adaptive", True, radius=RADIUS)
            )
            base = step.render(base, RADIUS, 1.0)
            err = cv2.absdiff(base, cv2.imread(str(args.previous / f"take-00/{j:05}.png"))[:, :, ::-1])
            if err.max() > 1 or err.mean() > 0.001:
                raise ValueError(("Re-render mismatch", j, int(err.max()), float(err.mean())))
            block, w, past, h = observe(
                step,
                video[j],
                resize(profile[j].astype("f") / 255.0),
                near[j],
                masks[j],
                state,
                local,
                step.incoming,
                past,
                ARMS,
            )
            changes, stats = difference(
                block, w, base, video[j], masks[j], disk, RADIUS, 1.0, ARMS, collect=True
            )
            item = dict(base=base, z=(h[0, 0] * 512).round().short().cpu().numpy(), **changes)
            if len(tasks) >= 3:
                tasks.pop(0).result()
            tasks.append(pool.submit(save, args.dest / f"{j + 1:03}.npz", item))
            rows.append(dict(frame=j + 1, max_drift=int(err.max()), arms=stats))
            if j % 5 == 0 or j == 26:
                print(
                    j + 1, [stats[k]["pixels"] for k in ARMS], round(time.monotonic() - start, 1), flush=True
                )
        for t in tasks:
            t.result()
    assert len(rows) == len(video)
    dump(
        args.dest / "summary.json",
        dict(
            frames=len(rows),
            details=rows,
            seconds=time.monotonic() - start,
            coverage=ARMS,
            active={k: sum(v["arms"][k]["pixels"] > 0 for v in rows) for k in ARMS},
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "controls", "previous", "weights", "models", "dest"):
        cli.add_argument("--" + k, type=Path, required=True)
    evaluate(cli.parse_args())
