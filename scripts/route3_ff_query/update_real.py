"""Update networks on the real scenes of real_aperture, scored on photographs through a real large aperture.

solve  find the frames that stand inside the lens around every frame, once for all networks
run    update every frame with every network, with the self-check on the frames left out
report merge the frames. The arms "now" and "corrected" (optimisation) are read from --before

A clip is updated as a whole or not at all, by the median doubt and the share of accepted frames.
"""

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

import src.ff_query_inference as inference
from src.ff_disparity import RADIUS as STRENGTH
from src.ff_joint_motion import lens_frames
from src.ff_optical_gs import Layers
from src.ff_parallax import fit, left_out, verdict
from src.ff_query_inference import RADIUS
from src.ff_relief import lens_scene, scale_cues
from src.ff_update import Views, aligned, listed, load_update, readable
from src.ff_video_io import dump
from src.ff_video_priors import lens_profile

from .contour_data import FIELDS
from .real_aperture import FOCUS, WALK, Clip, cuda, tally
from .update_views import MARGIN


def scenes(args, name, clip, todo):
    """The current layers of the wanted frames. They never change, so they are kept in half precision."""
    folder = args.out / name / "now"
    folder.mkdir(parents=True, exist_ok=True)
    if any(not (folder / f"{j:02}.pt").exists() for j in todo):
        for j, scene, distance in clip.scenes():
            path = folder / f"{j:02}.pt"
            if j in todo and not path.exists():
                part = path.with_suffix(f".{os.getpid()}")
                torch.save(dict(distance=distance.cpu(), **{k: getattr(scene, k).half().cpu() for k in FIELDS}), part)
                part.rename(path)
    for j in todo:
        q = torch.load(folder / f"{j:02}.pt", map_location="cuda", weights_only=True)
        yield j, Layers(*[q[k].float() for k in FIELDS]), q["distance"]


def solve(args, name, case, clip):
    out = args.out / name
    out.mkdir(parents=True, exist_ok=True)
    todo = [j for j in range(len(WALK))[args.start :: args.step] if not (out / f"place-{j:02}.npz").exists()]
    pictures = {i: cuda(v) for i, v in enumerate(clip.rgb)}
    for j, scene, distance in scenes(args, name, clip, todo):
        pairs = {i: clip.flow(clip.rgb[j], clip.rgb[i]) for i in range(len(WALK)) if i != j}
        used, doubt = lens_frames(scene, distance, j, pictures, {i: v[0] for i, v in pairs.items()}, {i: v[1] for i, v in pairs.items()}, clip.span)
        np.savez_compressed(out / f"place-{j:02}.npz", frames=np.array([v[0] for v in used], int), planes=np.array([v[1] for v in used]), positions=np.array([v[2] for v in used]), doubt=np.inf if doubt is None else doubt)
        print(name, j, len(used), doubt, flush=True)


def run(args, name, case, clip, nets):
    out = args.out / name
    motion = json.loads((args.before / name / "frames/motion.json").read_text())
    profile, near, _ = lens_profile(clip.q, clip.masks)
    todo = list(args.frames or range(len(WALK)))[args.start :: args.step]
    for j, scene, distance in scenes(args, name, clip, todo):
        with np.load(out / f"place-{j:02}.npz") as z:
            frames, planes, positions, doubt = (z[k] for k in ("frames", "planes", "positions", "doubt"))
        row, pictures = dict(frame=j, doubt=float(doubt), neighbours=len(frames)), {}
        if len(frames) >= 4:
            field = distance[None, None].clamp(-120, 120)
            guide = torch.as_tensor(inference.resize(profile[j].astype("f") / 255.0).copy(), device="cuda")[None, None].float()
            signed = 0.8 * STRENGTH * (guide - float(near[j]))
            with torch.inference_mode():
                views = Views(*aligned(torch.stack([cuda(clip.rgb[i]) for i in frames]), planes, MARGIN), torch.as_tensor(positions, device="cuda", dtype=torch.float32)[:, :, None, None], MARGIN)
                truth, shoot = clip.lens(motion, j)
                seen = listed(views)
                before = left_out(scene, seen, field, True)
                for n, net in nets.items():
                    if n.endswith("+"):  # the network of the same name went first
                        with torch.inference_mode(False), torch.enable_grad():
                            copy = lambda v: v.detach().clone()
                            start = replace(fixed, **{k: copy(getattr(fixed, k)) for k in ("fg", "bg", "alpha", "d", "gs")})
                            fixed = fit(start, [tuple(copy(q) for q in v) for v in seen], copy(field), ("front", "back"), whole=True, steps=args.polish)[0]
                    else:
                        fixed = net(scene, cuda(clip.rgb[j])[None], signed, field, scale_cues(signed, field, RADIUS), readable(views), RADIUS)[-1]
                    row[f"{n}-held"] = verdict(before, left_out(fixed, seen, field, True))
                    for f in FOCUS:
                        pictures[f"{f}-{n}"] = shoot(fixed, f)
                        row[f"{f}-{n}"] = tally(pictures[f"{f}-{n}"], truth[f], distance)
                    pictures[f"depth-{n}"] = fixed.d[0]
                    # The switch for viewers who want the whole subject sharp: only the scenery keeps its new depth.
                    whole = lens_scene(fixed, replace(fixed, d=torch.cat([torch.maximum(torch.ones_like(fixed.alpha), fixed.d[:, 1:] + 0.02), fixed.d[:, 1:]], 1)), FOCUS["near"], RADIUS)
                    pictures[f"sharp-{n}"] = shoot(whole, "near")
        for n in nets:
            folder = out / n
            folder.mkdir(exist_ok=True)
            mine = {k: v for k, v in pictures.items() if k.endswith("-" + n)}
            if mine:
                np.savez_compressed(folder / f"{j:02}.npz", **{k: v.half().cpu().numpy() if k.startswith("depth") else (v * 255).round().clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy() for k, v in mine.items()})
            (folder / f"{j:02}.json").write_text(json.dumps({k: v for k, v in row.items() if "-" not in k or n in k.split("-")}))
        print(name, j, {n: row.get(f"{n}-held") for n in nets}, flush=True)


def report(args, cases):
    db = lambda v: -10 * np.log10(v[1] / v[0])
    result = {}
    for name in cases:
        old = {j: json.loads(f.read_text()) for j in range(len(WALK)) if (f := args.before / name / f"frames/{j:02}.json").exists()}
        result[name] = {}
        for n in args.names_of:
            new = {j: json.loads(f.read_text()) for j in old if (f := args.out / name / n / f"{j:02}.json").exists()}
            both = [j for j in old if f"near-{n}" in new.get(j, {})]
            if not both:
                continue
            held = [new[j][f"{n}-held"] for j in both]
            line = dict(frames=len(both), doubt=float(np.median([new[j]["doubt"] for j in both])), accepted=float(np.mean([b <= 0.95 * a for a, b in held])), unseen=cases[name]["unseen"])
            for f in FOCUS:
                for z in ("full", "edge", "inside"):
                    base = np.array([db(old[j][f"{f}-now"][z]) for j in both])
                    line[f"{f}_{z}"] = float(np.mean([db(new[j][f"{f}-{n}"][z]) for j in both] - base))
                    line[f"{f}_{z}_fit"] = float(np.mean([db(old[j].get(f"{f}-corrected", old[j][f"{f}-now"])[z]) for j in both] - base))
            result[name][n] = line
            print("%-14s %-10s doubt %.2f accepted %.2f |" % (name, n, line["doubt"], line["accepted"]), " ".join("%s %+.1f(%+.1f)" % (k, line[k], line[k + "_fit"]) for k in line if k + "_fit" in line))
    for n in args.names_of:
        use = [v[n] for v in result.values() if n in v and v[n]["doubt"] <= 0.2 and v[n]["accepted"] >= 0.5]
        if use:
            print("used", len(use), n, " ".join("%s %+.2f(%+.2f)" % (k, np.mean([v[k] for v in use]), np.mean([v[k + "_fit"] for v in use])) for k in use[0] if k + "_fit" in use[0]))
    if args.summary:
        dump(args.summary, result)


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    c.add_argument("action", choices=("solve", "run", "report"))
    c.add_argument("names", nargs="*", help="Default: every case that is not excluded")
    c.add_argument("--nets", nargs="*", default=[], help="name=weights, or names for report")
    c.add_argument("--cases", type=Path, default=Path("configs/route3-real-aperture.json"))
    c.add_argument("--data", type=Path, default=Path("data/raw/stanford-lightfield-20261225"))
    c.add_argument("--before", type=Path, required=True, help="Finished output of real_aperture")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--polish", type=int, default=0, help="Also let the optimisation take this many steps from every network's result, as name+")
    c.add_argument("--frames", type=int, nargs="+")
    c.add_argument("--start", type=int, default=0)
    c.add_argument("--step", type=int, default=1)
    c.add_argument("--summary", type=Path)
    options = c.parse_args()
    table = json.loads(options.cases.read_text())["cases"]
    chosen = {k: table[k] for k in options.names or [k for k, v in table.items() if "excluded" not in v]}
    if options.action == "report":
        options.names_of = [v.split("=")[0] for v in options.nets]
        report(options, chosen)
    else:
        loaded = {}
        for n, p in (v.split("=") for v in options.nets):
            loaded[n] = load_update(p)
            if options.polish:
                loaded[n + "+"] = None
        paths = options.out
        for key, value in chosen.items():
            options.out = options.before  # tracking and depth are read from the finished run
            clip = Clip(options, key, value)
            options.out = paths
            solve(options, key, value, clip) if options.action == "solve" else run(options, key, value, clip, loaded)
