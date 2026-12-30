"""P0 + P1 controlled ablation on static 3D scenes: aperture-aware neighbour selection vs ordinary MVS,
and depth-only vs 4-variable joint refinement under an identical net70 start.

For every scene:
  - Fixed initial scene: official net70 (unified_static.arms(kit, name)["net70"])
  - Fixed camera path: ff_joint_motion.solve_path run ONCE per scene
  - Fixed frame count K: every selection strategy picks EXACTLY K = len(choose(found, radius)) frames
    (for scenes where aperture-band has >= 4 frames; when < 4, also records a fallback K=min(10,len(found))
    for B/C arms so both matched-eligible and full-dataset comparisons are exact)
  - Fixed optimizer: src.ff_parallax.fit(..., whole=True, steps=90, seed=args.seed)
  - Fixed renderer: 32-sample split pupil on the identical net70 scene gauge

Arms:
  A_net70          : uncorrected official net70 baseline
  B_nearest_time   : K temporally nearest solved frames to CENTRE (ordinary multi-frame, 4 vars)
  C1_uniform_mvs   : K aperture-agnostic frames spread evenly over ALL solved baselines (4 vars)
  C2_wide_mvs      : K largest-baseline solved frames (wide-baseline MVS, 4 vars)
  D_aperture_4var  : K aperture-band frames (0.15R < ||p|| < 1.2R), 4 vars (front/back/alpha/colour)
  D_aperture_depth : exact same K aperture-band frames, depth-only (front/back)
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from src.ff_joint_motion import disagreement
from src.ff_optical_gs import display
from src.ff_parallax import fit, offset, rectify
from src.ff_quadrature import pupil
from src.ff_relief_shape import render
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .contour_audit import SHOTS
from .contour_data import Kit, options, rays
from .parallax_fit import CENTRE, choose, joint_views, picture
from .static_width import parser
from .unified_static import arms as scenes_of

PARTS_4 = ("front", "back", "alpha", "colour")
PARTS_2 = ("front", "back")
OPT_ARMS = (
    ("B_nearest_time", "nearest", PARTS_4),
    ("C1_uniform_mvs", "uniform", PARTS_4),
    ("C2_wide_mvs", "wide", PARTS_4),
    ("D_aperture_4var", "aperture", PARTS_4),
    ("B_nearest_depth", "nearest", PARTS_2),
    ("C1_uniform_depth", "uniform", PARTS_2),
    ("C2_wide_depth", "wide", PARTS_2),
    ("D_aperture_depth", "aperture", PARTS_2),
)


def select_views(found, radius, mode, k_target):
    """Select exactly k_target frames from solved views `found` according to `mode`."""
    if mode == "aperture":
        return choose(found, radius)
    if k_target < 4 or len(found) < k_target:
        return []
    if mode == "nearest":
        return sorted(found, key=lambda v: (abs(v[0] - CENTRE), float(np.linalg.norm(v[2]))))[:k_target]
    by_base = sorted(found, key=lambda v: float(np.linalg.norm(v[2])))
    if mode == "uniform":
        if len(by_base) <= k_target:
            return by_base
        idx = np.linspace(0, len(by_base) - 1, k_target).round().astype(int)
        return [by_base[i] for i in idx]
    if mode == "wide":
        return by_base[-k_target:]
    raise ValueError(mode)


@torch.no_grad()
def score_scene(record, scene, disk):
    out = {}
    for i, (shot, k) in enumerate(SHOTS.items()):
        e = (display(render(scene, record["command"][k][None], disk, fill=True)[0]) - record["target"][k]).square().mean(0)
        for z, w in (("full", torch.ones_like(e)), ("edge", record["edge"]), ("recoverable", record["recover"][i])):
            out[f"{shot}_{z}"] = [float(w.sum()), float((e * w).sum())]
    return out


def safe_doubt(path, used, centre):
    if path is None or not used:
        return None
    d = disagreement(path, [v[0] for v in used], lambda a, b: offset(a, b, centre))
    return float(d) if d is not None and np.isfinite(d) else None


def main(args):
    torch.set_num_threads(2)
    kit, raft, start = Kit(args), load_raft(), time.monotonic()
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    pool = kit.names[1] if args.part == "held" else kit.names[0][args.first :: 9]
    table, log = {}, {}
    arm_list = [x for x in OPT_ARMS if not args.only_arms or x[0] in args.only_arms]
    for name in pool[args.start : args.stop : args.step]:
        try:
            with torch.no_grad():
                s, made = scenes_of(kit, name)
        except ValueError as error:
            print("skipped", name, error, flush=True)
            continue
        scene = replace(made["net70"], **{k: getattr(made["net70"], k).detach().clone().float() for k in ("fg", "bg", "alpha", "d", "gs")})
        unit, distance = args.data / "units/training" / name, s.dist.float()
        edge = torch.zeros(512 * 512, device="cuda")
        edge[torch.as_tensor(s.item.edge.astype("int64"), device="cuda")] = 1
        record = dict(
            command=s.command,
            edge=edge.view(512, 512),
            recover=rays(name, kit.data)[3].float().mean(1).cuda(),
            target=torch.as_tensor(np.array(s.item.target)).permute(2, 0, 1).reshape(4, 3, 512, 512).cuda().float() / 255,
        )
        centre, radius = (distance[0, 0].abs() < 4).nonzero().double().mean(0).cpu().numpy()[::-1], float(s.command[0, 1])
        with torch.no_grad():
            found, path = joint_views(unit, scene, distance, raft, centre)
        used_ap = choose(found, radius)
        k_ap = len(used_ap)
        k_match = k_ap if k_ap >= 4 else min(10, len(found))

        # Cache rectified views by frame index so repeated views across arms cost zero extra work
        pic_cache = {}
        def materialize(used):
            out_views = []
            for j, h, p in used:
                if j not in pic_cache:
                    pic_cache[j] = rectify(torch.as_tensor(picture(unit, j), device="cuda").permute(2, 0, 1).float(), h)
                out_views.append((*pic_cache[j], torch.as_tensor(p, device="cuda", dtype=torch.float32)))
            return out_views

        row = {"A_net70": score_scene(record, scene, disk)}
        sc_log = {
            "radius": round(radius, 3),
            "solved_total": len(found),
            "k_aperture": k_ap,
            "k_match": k_match,
            "doubt_ap": safe_doubt(path, used_ap, centre),
            "arms": {},
        }
        for arm_name, mode, parts in arm_list:
            used = select_views(found, radius, mode, k_match)
            d_own = safe_doubt(path, used, centre)
            bases = [float(np.linalg.norm(v[2]) / max(radius, 1e-6)) for v in used]
            info = {
                "frames": [int(v[0]) for v in used],
                "k": len(used),
                "doubt": d_own,
                "baseline_over_R_median": round(float(np.median(bases)), 3) if bases else None,
                "baseline_over_R_min_max": [round(min(bases), 3), round(max(bases), 3)] if bases else None,
                "held": None,
            }
            if len(used) >= 4:
                views = materialize(used)
                fixed, before, after = fit(scene, views, distance, parts, steps=args.steps, seed=args.seed, whole=True)
                row[arm_name] = score_scene(record, fixed, disk)
                info["held"] = [float(before), float(after)]
            sc_log["arms"][arm_name] = info
        table[name], log[name] = row, sc_log
        db = lambda v: -10.0 * np.log10(v[1] / v[0])
        print(
            name[9:12],
            f"k_ap={k_ap:2d}/{len(found):2d}",
            f"doubt_ap={sc_log['doubt_ap'] and round(sc_log['doubt_ap'],3)}",
            {a[:7]: round(db(v["near_full"]), 2) for a, v in row.items()},
            round(time.monotonic() - start, 1),
            flush=True,
        )
    dump(args.report, dict(scenes=table, log=log, part=args.part, masks=str(args.masks), steps=args.steps, seed=args.seed))


if __name__ == "__main__":
    c = parser()
    options(c)
    c.add_argument("--part", choices=("held", "fresh"), default="held")
    c.add_argument("--first", type=int, default=4)
    c.add_argument("--step", type=int, default=1)
    c.add_argument("--steps", type=int, default=90)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--only-arms", nargs="*", default=None)
    c.add_argument("--report", type=Path, required=True)
    main(c.parse_args())
