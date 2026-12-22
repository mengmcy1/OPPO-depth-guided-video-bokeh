"""Change only the near-occluder depth, its eligibility, or the whole near arm."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_defocus import smooth
from src.ff_edge_repair import SELECTED, repair_scene
from src.ff_motion_cover import proposal
from src.ff_occluder_query import recover, retrieve
from src.ff_quadrature import pupil
from src.ff_query_flow import bidirectional_pairs
from src.ff_query_inference import layers, predict
from src.ff_query_observations import sensor_channels
from src.ff_rack_near import block, gather
from src.ff_step_inference import StepRenderer
from src.ff_step_layers import integrate
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .cover_eval import prepare, read_heads
from .motion_replay import Models, observations
from .motion_variants import PRIORS, store_arrays
from .step_real import byte, inputs, original


def step_image(scene, corr, c, disk):
    obs = byte(integrate(scene, c.radius, 0.0, disk))
    return corr.render(obs, c.radius, 1.0)


def alternates(rgb, c, j, flow, nets, head, pool, current):
    sensor, alignment = prepare(rgb, c, j, flow)
    hit = proposal(head, sensor, alignment, c.masks[j])
    reverse = torch.as_tensor(np.stack([v[1] for v in flow]), device="cuda").permute(0, 3, 1, 2)
    bank, _ = observations(rgb, c.q, c.masks, j, flow, pool)
    inputs = np.concatenate(sensor_channels(rgb[j], c.masks[j], c.z[j]), axis=2)
    x = torch.as_tensor(inputs, device="cuda").permute(2, 0, 1)[None]
    plate = predict(
        nets.plate, rgb[j][:, :, ::-1].copy(), c.masks[j], c.guide[j], float(c.anchors[j]), c.radius
    )

    def rebuild(value):
        base = layers(value, radius=c.radius)
        query = nets.query(base, x, bank)[0]
        return repair_scene(
            base, query, c.masks, c.guide[j], c.anchors[j], c.scale, j, SELECTED, x=x, bank=bank
        )

    none = rebuild(plate)
    out = {"none": none}
    if current.blocker is None:
        out.update(radius=current, allowed=current)
        return out
    top = current.blocker[0]
    alpha = top[None, 3:4]
    signed = (torch.as_tensor(c.guide[j], device="cuda") - float(c.anchors[j]))[None, None] * c.radius
    # Radius-only control keeps the entire previously reconstructed scene.
    width = gather(signed, alpha.square(), signed, (21, 9))
    positive = width.clamp_min(0)
    out["radius"] = replace(current, blocker=(top, 1.0 + positive[0, 0] / c.radius))
    # Re-evaluate the decomposition only where the observations also support
    # a near surface. Keep both colors and motion retrieval at the same lens.
    accepted = alpha * smooth(positive / 1.5)
    revised = block(plate, accepted, positive, inferred=None if hit is None else hit[0].behind)
    target = rebuild(revised)
    if hit is not None:
        observations_pair = retrieve(*alignment, reverse, accepted)
        target = replace(recover(target, *observations_pair), blocker_axes=hit[0].axes[0])
    out["allowed"] = target
    return out


@torch.no_grad()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    start = time.monotonic()
    nets, raft = Models(), load_raft()
    code = args.clip
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    head = read_heads(args.archive / "models", ["motion_gs"])["motion_gs"][0]
    with ThreadPoolExecutor(4) as pool, ThreadPoolExecutor(2) as writer:
        for p in args.priors:
            rgb, c = inputs(args, code, p)
            path = args.out / code / p
            if (path / "summary.json").exists():
                continue
            proc = StepRenderer(args.heads, disk, c.radius, c.radius, 1.5 * c.radius)
            jobs = []
            table = []
            for j, ids, flow in bidirectional_pairs(rgb, *raft):
                state = original(rgb, c, j, flow, nets, head, pool)
                proc.observe(j, rgb[j], c.guide[j], c.anchors[j], c.masks[j], state, flow)
                old = step_image(state, proc, c, disk)
                dest = path / f"{j:05}.npz"
                with np.load(args.trace / code / p / dest.name) as z:
                    np.testing.assert_array_equal(old, z["raw"] + z["base"] + z["delta"])
                images = {}
                for k, scene in alternates(rgb, c, j, flow, nets, head, pool, state).items():
                    pin = byte(integrate(scene, 0.0, 0.0, disk[:1]))
                    np.testing.assert_array_equal(pin, rgb[j])
                    images[k] = step_image(scene, proc, c, disk) - old
                table.append({k: int(v.any(2).sum()) for k, v in images.items()})
                if not dest.exists():
                    if len(jobs) >= 3:
                        jobs.pop(0).result()
                    jobs.append(writer.submit(store_arrays, dest, images))
                if j % 5 == 4:
                    print(p, j + 1, table[-1], round(time.monotonic() - start, 1), flush=True)
            for job in jobs:
                job.result()
            dump(path / "summary.json", dict(prior=p, frames=table, pinhole_max=0))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "real", "guard", "heads", "archive", "source", "out", "trace"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--clip", default="dog-agility")
    p.add_argument("--priors", nargs="+", choices=PRIORS, default=PRIORS)
    run(p.parse_args())
