"""Real clips with and without subject relief. Everything else in the video path is identical."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from src.ff_alpha import distance
from src.ff_contour import load_contour, video_scene
from src.ff_disparity import RADIUS as CONTROL
from src.ff_edge_repair import SELECTED, repair_scene
from src.ff_exposure_query import ExposureQuery
from src.ff_layer_repair import repair_layers
from src.ff_quadrature import pupil
from src.ff_occluder_query import recover
from src.ff_ownership import OwnershipNet, refine
from src.ff_query_flow import bidirectional_pairs
from src.ff_query_inference import restore
from src.ff_relief import MODEST, ReliefNet, Steady, apply, focus_depths, lens_scene, predict, scale_cues
from src.ff_layer_motion import update_moving
from src.ff_motion_ownership import give_back, neighbours
from src.ff_step_inference import StepRenderer
from src.ff_update import load_update
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .angular_video_replay import paired_old
from .continuity_inputs import parser
from .continuity_render import frozen_step, posts
from .cover_eval import read_heads
from .edge_control import estimate
from .motion_replay import Models
from .near_distance import inputs, render
from .step_real import byte, integrate


def schedule(name, c, j, count):
    """Blur-radius distance between focus and subject, over the lens radius."""
    if name == "hold":
        return 0.0
    first, last = 4, count - 5
    t = min(1.0, max(0.0, (j - first) / (last - first)))
    return float(c.scale / c.radius) * t * t * (3 - 2 * t)


def scenes_and_bank(nets, head, readers, rgb, c, j, flow, pool):
    """The deployed scene for every reader, and the backgrounds they were given."""
    base, x, bank, hidden, opts = estimate(nets, head, rgb, c, j, flow, pool)
    out = {}
    for name, reader in readers.items():
        scene = repair_scene(base, reader(base, x, bank)[0], c.masks, c.guide[j], c.anchors[j], c.scale, j, SELECTED, x=x, bank=bank)
        out[name] = replace(recover(scene, *hidden), blocker_axes=opts["near_axes"]) if hidden else scene
    return out, bank


def signals(rgb, c, j):
    x = torch.as_tensor(rgb[j].copy(), device="cuda").permute(2, 0, 1)[None].float() / 255
    signed = 0.8 * CONTROL * (torch.as_tensor(c.guide[j].copy(), device="cuda")[None, None].float() - float(c.anchors[j]))
    dist = torch.as_tensor(distance(c.masks[j]), device="cuda")[None, None].clamp(-120, 120)
    return x, signed, dist


def correct(args, k, rgb, cams, net):
    """Replace the tracked masks. Focus and the depth gauge keep their original values."""
    for p, c in cams.items():
        new = []
        for j in range(len(rgb)):
            x, signed, dist = signals(rgb, c, j)
            new.append(refine(net, x, signed * (1 / c.scale), dist, factor=2)[0, 0].cpu().numpy())
        path = args.out / k / p
        path.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path / "masks.npz", old=np.packbits(np.stack(c.masks), -1), new=np.packbits(np.stack(new), -1))
        c.masks = np.stack(new)


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    nets = Models()
    nets.near.skip_own_rim = args.refine
    head = read_heads(args.archive / "models", ["motion_gs"])["motion_gs"][0]
    raft = load_raft()
    disk = pupil(args.samples, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    reader = {"flat": restore(ExposureQuery(), args.query)}
    if args.also:
        reader["also"] = restore(ExposureQuery(), args.also)
        reader["also"].match_exposure = args.refine
    contour = load_contour(args.contour).net if args.contour else None
    updates = {n: load_update(p) for n, p in (v.split("=") for v in args.update)}
    relief = {r: restore(ReliefNet(), args.relief / r / "ema.pt") for r in args.runs}
    owner = restore(OwnershipNet(), args.ownership) if args.ownership else None
    gain = {p: v["main"]["gain"] for p, v in json.loads(args.gain.read_text()).items() if p in args.priors} if args.gain else {}
    start = time.monotonic()

    def store(path, im):
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), im[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise OSError(path)

    with ThreadPoolExecutor(4) as pool, ThreadPoolExecutor(6) as io:
        for k in args.clips:
            if args.extension or args.earlier is None:
                rgb, cams = inputs(args, k)
            else:
                rgb, cams, _ = paired_old(args, k)
            cams = {p: c for p, c in cams.items() if p in args.priors}
            if args.openings and (args.openings / f"{k}.npz").exists():
                # Focus and the depth gauge keep their original values.
                masks = np.load(args.openings / f"{k}.npz")
                for p, c in cams.items():
                    c.masks = masks[p]
            if args.ownership:
                correct(args, k, rgb, cams, owner)
                if args.masks_only:
                    continue
            arms = ["flat", *relief] + (["clean"] + (["also"] if args.also else []) + (["contour"] if args.contour else []) + list(updates) + [r + "-lens" for r in relief if args.real_lens] if args.clean else [])
            steps = {(p, m): StepRenderer(args.steps, disk, 0.8 * CONTROL, c.radius, 1.5 * c.radius) for p, c in cams.items() for m in arms}
            log = {p: [] for p in cams}
            steady = {(p, r): Steady(raft) for p in cams for r in relief}
            near = {p: focus_depths(*zip(*(signals(rgb, c, j)[1:] for j in range(len(rgb)))), c.radius) for p, c in cams.items()} if args.real_lens else {}
            jobs = []
            for j, ids, flow in bidirectional_pairs(rgb, *raft):
                jobs.append(io.submit(store, args.out / k / "input" / f"{j:05}.png", rgb[j]))
                for p, c in cams.items():
                    post = None if args.extension else posts(args, k, p, c, rgb, j)
                    found, bank = scenes_and_bank(nets, head, reader, rgb, c, j, flow, pool)
                    scene = found["flat"]
                    scenes, row = {"flat": scene}, {}
                    if relief or args.clean:
                        x, signed, dist = signals(rgb, c, j)
                    if args.clean:
                        scenes["clean"] = repair_layers(scene, dist, c.radius, bank)
                        if args.also:
                            second = found["also"]
                            if args.refine:
                                second = give_back(second, dist.float(), bank, *neighbours(rgb, c.masks, ids, flow), signed)[0]
                            scenes["also"] = repair_layers(second, dist, c.radius, bank)
                            if contour is not None:
                                scenes["contour"] = video_scene(contour, scenes["also"], x, signed, dist.float(), scale_cues(signed, dist, c.radius), bank, c.radius, 1 - schedule(args.lens, c, j, len(rgb)))
                    for n, net in updates.items():
                        scenes[n], row[n] = update_moving(net, scenes["also"], rgb, c.masks, j, signed, dist, raft, c.radius)
                    for r, net in relief.items():
                        h, gate = predict(net, scene, x, signed, dist, c.scale, c.radius)
                        scenes[r] = apply(scene, h)
                        if args.real_lens:  # the relief on top of the best scene so far, seen by a lens without protection for the subject
                            scenes[r + "-lens"] = apply(scenes[next(iter(updates), "also")], steady[p, r](rgb[j], h, dist), MODEST)
                        inside = dist > 0
                        px = h * c.radius
                        row[r] = [float(gate[inside].mean()) if inside.any() else 0.0, float(px[inside].abs().mean()) if inside.any() else 0.0]
                        view = ((px[0, 0] / 3).clamp(-1, 1) * 127 + 128).byte().cpu().numpy()
                        jobs.append(io.submit(store, args.out / k / p / f"{r}-height" / f"{j:05}.png", np.repeat(view[..., None], 3, 2)))
                    log[p].append(dict(j=j, span=float(c.scale), **row))
                    c.amount[j] = schedule(args.lens, c, j, len(rgb))
                    for m, s in scenes.items():
                        if args.only and m not in args.only:
                            continue
                        pulled = schedule(args.lens, c, j, len(rgb))
                        c.amount[j] = pulled - (1 - pulled) * near[p][j] if m.endswith("-lens") else pulled
                        frozen_step(steps[p, m], j, rgb, c, s, flow)
                        # The repairs change depth of the backing, so blend relief against their own plane.
                        plane = s if m in ("clean", "also", "contour", *updates) else scene
                        seen = lens_scene(s, plane, 1 - c.amount[j], c.radius, keep=0.0 if args.physical or m.endswith("-lens") else 1.0)
                        im = render(seen, c, j, disk, steps[p, m], post, ("native",))["native"]
                        if cv2.absdiff(byte(integrate(s, 0.0, 0.0, disk[:1])), rgb[j]).max():
                            raise ValueError(("Closed aperture changed", k, p, m, j))
                        jobs.append(io.submit(store, args.out / k / p / m / f"{j:05}.png", im))
                        if args.gain:
                            # Smaller pupil only. Depth, focus and scene stay the same.
                            small = SimpleNamespace(amount=c.amount, radius=c.radius * gain[p])
                            im = render(seen, small, j, disk, steps[p, m], post, ("native",))["native"]
                            jobs.append(io.submit(store, args.out / k / p / f"{m}-matched" / f"{j:05}.png", im))
            for job in jobs:
                job.result()
            dump(args.out / k / "log.json", log)
            print(k, {p: {r: [round(float(np.mean([v[r][i] for v in rows])), 3) for i in (0, 1)] for r in relief} | {"span": round(rows[0]["span"], 2)} for p, rows in log.items()}, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    c = parser()
    c.add_argument("--query", type=Path, required=True)
    c.add_argument("--relief", type=Path, required=True)
    c.add_argument("--ownership", type=Path, help="Correct the tracked masks with these weights")
    c.add_argument("--only", nargs="+", help="Render these versions only, when the others exist already")
    c.add_argument("--samples", type=int, default=32, help="Pupil positions. 64 hides the last contour lines next to bright scenery")
    c.add_argument("--contour", type=Path, help="Also render --also after the joint contour network")
    c.add_argument("--update", nargs="*", default=[], help="name=weights of update networks, applied to --also with the neighbouring frames")
    c.add_argument("--refine", action="store_true", help="Correct mistaken occluder rims, and swallowed background for --also")
    c.add_argument("--openings", type=Path, help="Tracked masks per clip and prior from src.ff_track_openings")
    c.add_argument("--masks-only", action="store_true", help="Store corrected masks without rendering")
    c.add_argument("--gain", type=Path, help="Also render at the aperture that matches Any-to-Bokeh's measured blur")
    c.add_argument("--runs", nargs="*", default=[])
    c.add_argument("--priors", nargs="+", default=["vda", "dpL"])
    c.add_argument("--poles", type=Path, required=True)
    c.add_argument("--extension", type=Path)
    c.add_argument("--earlier", type=Path)
    c.add_argument("--baseline", type=Path)
    c.add_argument("--lens", choices=("hold", "pull"), default="pull")
    c.add_argument("--clean", action="store_true", help="Also render the flat scene with the edge repairs")
    c.add_argument("--also", type=Path, help="Second query weights, rendered with the repairs")
    c.add_argument("--real-lens", action="store_true", help="Also render the relief of --runs on the finished scene, with the subject blurred in front of and behind the focus")
    c.add_argument("--physical", action="store_true", help="No sharpness protection for the tracked subject")
    run(c.parse_args())
