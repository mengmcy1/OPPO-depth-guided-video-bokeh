"""Check three exterior coverage rules against the frozen motion candidate.

The growth cap uses the predicted track. Thin-structure probes also use
relative depth and optionally two independent donor times. Only evaluation
uses labels. The normal third-layer recovery path is included in each arm.
"""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_alpha import distance
from src.ff_defocus import smooth
from src.ff_disparity import RADIUS as STRENGTH
from src.ff_edge_repair import move_to_rear as reassign, repair_scene
from src.ff_horn_support import thin_proximity
from src.ff_motion_cover import proposal
from src.ff_occluder_query import recover, retrieve
from src.ff_quadrature import pupil
from src.ff_query_flow import bidirectional_pairs
from src.ff_query_inference import RADIUS, decode, layers, predict
from src.ff_query_observations import sensor_channels
from src.ff_rack_near import block
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .cover_eval import prepare, prepare_real, read_heads
from .davis import EXAMPLES
from .davis_score import region_metrics
from .edge_trace import read_query, restrict_growth
from .more_inputs import codes
from .motion_replay import TIMES, Capture, Models, flow_path, images, observations
from .motion_scores import regions
from .motion_variants import PRIORS, frame_path, store_arrays
from .occlusion import measurements
from .occlusion_scores import merge_frames
from .stats import read


def background_votes(x, bank):
    """Use at most one vote per donor time, even if both motion hypotheses agree."""
    rgb = x[:, None, :3].float()
    photo = (bank[:, :, :3].float() - rgb).abs().mean(2)
    disparity = (bank[:, :, 3].float() - x[:, None, 3].float()).abs()
    vote = smooth((25.5 - photo) / 17.85) * smooth((45.9 - disparity) / 30.6)
    vote = vote * (bank[:, :, 5] > 0)
    times = vote.unflatten(1, (4, 2)).amax(2)
    return times.topk(2, dim=1).values[:, 1:2]


def backing_gate(camera, j, dist):
    """Exterior of a thin protrusion, independently far according to the input prior."""
    thin = thin_proximity(camera.masks[j], width=9, extended_only=True)
    thin = torch.as_tensor(thin, device=dist.device)[None, None]
    direct = float(camera.anchors[j]) - torch.as_tensor(camera.guide[j], device=dist.device)[None, None]
    gap = direct * (0.8 * STRENGTH)
    far = smooth((gap - 1) / 3) * smooth((gap / max(1., camera.scale) - 0.5) / 0.35)
    return thin * far * smooth((-dist - 1) / 2)


def estimate(nets, head, rgb, c, j, flow, pool, *, selected=None, motion=None):
    """Construct observations once for a production render or a paired diagnostic."""
    bank, _ = observations(rgb, c.q, c.masks, j, flow, pool)
    sensor, alignment = prepare(rgb, c, j, flow)
    pred = head(sensor) if motion is not None else None
    if motion is not None:
        motion.update(sensor=sensor, alignment=alignment, prediction=pred)
    hit = proposal(head, sensor, alignment, c.masks[j], selected=selected, prediction=pred)
    plate = predict(nets.plate, rgb[j][:, :, ::-1].copy(), c.masks[j], c.guide[j],
                    float(c.anchors[j]), 0.8 * STRENGTH, blocker=nets.near if hit is None and c.blocker else None)
    views, options = (), {}
    if hit is not None:
        pred, _, alpha, lead = hit
        plate = block(plate, alpha, lead * c.scale, inferred=pred.behind)
        reverse = torch.as_tensor(np.stack([v[1] for v in flow]), device="cuda").permute(0, 3, 1, 2)
        views = tuple(retrieve(*alignment, reverse, alpha))
        options = dict(near_axes=pred.axes[0], near_mode="adaptive")
    base = layers(plate, radius=c.radius)
    x = np.concatenate(sensor_channels(rgb[j], c.masks[j], c.z[j]), axis=2)
    x = torch.as_tensor(x, device="cuda").permute(2, 0, 1)[None]
    return base, x, bank, views, options


def paired(nets, head, disk, rgb, c, j, flow, pool, thin=False, repairs=None, *, capture=None):
    base, x, bank, views, options = estimate(nets, head, rgb, c, j, flow, pool)
    dist = torch.as_tensor(distance(c.masks[j]), device="cuda")[None, None]
    if repairs:
        state, _ = nets.query(base, x, bank)
        variants = {"on": state}
        for key in repairs:
            variants[key] = repair_scene(base, state, c.masks, c.guide[j], c.anchors[j], c.scale, j, key,
                                         x=x, bank=bank)
    elif thin:
        state, _ = nets.query(base, x, bank)
        gate = backing_gate(c, j, dist)
        if state.blocker is not None:
            gate = gate * (1. - state.blocker[0][None, 3:4])
        variants = dict(on=state, depth=reassign(state, gate),
                        witness=reassign(state, gate * background_votes(x, bank)))
    else:
        state, preferred, _ = read_query(nets.query, base, x, bank)
        variants = dict(on=state, guard=restrict_growth(base, state, preferred, dist))
    frames = {}
    for key, pair in variants.items():
        scene = recover(pair, *views) if views else pair
        pin = decode(scene, 0, disk[:1], "adaptive", True, radius=0, **options)
        np.testing.assert_array_equal(pin, rgb[j])
        frames[key] = decode(scene, float(c.amount[j]), disk, "adaptive", True, radius=c.radius, **options)
        if capture is not None:
            capture(key, scene, options, bank, x)
    return frames


def audit(out, arrays, path):
    with np.load(path) as p:
        np.testing.assert_array_equal(arrays["on"], p["off"] + p["recovered"], err_msg=str(path))
    deltas = {"delta" if k == "guard" else k: v - arrays["on"]
              for k, v in arrays.items() if k != "on"}
    if out.exists():
        with np.load(out) as saved:
            if set(deltas) != set(saved.files):
                raise ValueError(f"Existing run has different arms at {out}")
            for name, diff in deltas.items():
                np.testing.assert_array_equal(diff, saved[name])
    else:
        store_arrays(out, deltas)


def real(args, render, raft, code):
    rgb, camera, tag, masks = prepare_real(args, code)
    predictions = []
    for j, _, flow in bidirectional_pairs(rgb, *raft):
        frames = render(rgb, camera, j, flow)
        rel = Path(code) / f"{j:05}.npz"
        audit(args.out / rel, frames, args.archive / "real-matched" / rel)
        predictions.append({k: cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) for k, img in frames.items()})
    score = region_metrics(args.source / "eval" / code, masks, predictions.__getitem__)
    old = read(args.archive / "real-matched" / code / "scores.json")
    if tag != old["track"]:
        raise ValueError(code)
    for area, data in score["areas"].items():
        np.testing.assert_array_equal(data["on"]["sums"], old["areas"][area]["recovered"]["sums"])
    return score


def simulated(args, render, code):
    folder = args.data / "more" / code
    rgb = images(folder, TIMES)
    estimates = {}
    for prior in PRIORS:
        camera = Capture(folder, prior)
        camera.radius = camera.scale = RADIUS
        estimates[prior] = []
        for j in TIMES:
            flow = np.load(flow_path(args.archive, code, j), "r")
            frames = render(rgb, camera, j, flow)
            dest = frame_path(args.out, code, prior, j)
            audit(dest, frames, frame_path(args.archive / "matched", code, prior, j))
            estimates[prior].append(frames)

    target = np.load(folder / "target.npy", "r")
    labels = np.load(folder / "masks.npy", "r")
    with np.load(args.data / "occlusion/motion" / code / "exposure.npz") as f:
        known = dict(f)
    old = read(args.archive / "matched-scores" / f"{code}.json")
    result = {p: [] for p in PRIORS}
    for i, j in enumerate(TIMES):
        masks = regions(known, i)
        truth = distance(np.unpackbits(labels[j], axis=1).astype(bool))
        masks["boundary"] = cv2.resize((abs(truth) <= 4).astype("f"), (1024, 576), interpolation=cv2.INTER_AREA)
        for p in PRIORS:
            table = measurements(target[j].astype("f") / 255,
                                 {k: v.astype("f") / 255 for k, v in estimates[p][i].items()}, masks, base="on")
            for name in ("weighted", "full", "ob"):
                expected = old["scores"][p][str(j + 1)]["recovered"][name]
                np.testing.assert_allclose(table["on"][name][:3], expected[:3], rtol=1e-6, atol=1e-7)
            result[p].append(table)
    return {p: dict(total=merge_frames(v), frames=v) for p, v in result.items()}


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    nets = Models()
    head = read_heads(args.archive / "models", ["motion_gs"])["motion_gs"][0]
    disk = pupil(32, 1., device="cuda", dtype=torch.float32, scheme="split")
    raft = load_raft() if any(c in EXAMPLES for c in args.clips) else None
    start = time.monotonic()
    with ThreadPoolExecutor(4) as pool:
        def render(rgb, c, j, flow):
            return paired(nets, head, disk, rgb, c, j, flow, pool, args.thin, args.repairs)

        for code in args.clips:
            dest = args.out / code / "scores.json"
            if dest.exists():
                saved = read(dest)
                arms = saved["areas"]["boundary"] if code in EXAMPLES else saved[PRIORS[0]]["total"]
                expected = {"on", "depth", "witness"} if args.thin else {"on", "guard"}
                if set(arms) != ({"on", *args.repairs} if args.repairs else expected):
                    raise ValueError(f"Different controls in {dest}")
                continue
            value = real(args, render, raft, code) if code in EXAMPLES else simulated(args, render, code)
            dump(dest, value)
            print(code, round(time.monotonic()-start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "archive", "source", "guard", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--clips", nargs="+", choices=[*codes(), *EXAMPLES], default=[*codes(), *EXAMPLES])
    group = p.add_mutually_exclusive_group()
    group.add_argument("--thin", action="store_true", help="Thin structure controls, use a separate output root")
    group.add_argument("--repairs", nargs="+", choices=("separate", "core", "travel", "confirmed", "physical", "motion"))
    run(p.parse_args())
