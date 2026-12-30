"""Do Gaussians earn anything when neighbouring frames correct the scene?

Every arm starts from the same net70 scene and reads the same rectified neighbours, chosen and
aligned with the solved camera path. A 2 x 2 design separates the renderer from the freedom:

now       net70, not corrected
gs        depth, opacity and backing colour corrected, drawn as Gaussians
gs_shape  the same, and the footprints, sub-pixel centres, density and thickness of the Gaussians
sp        as gs, but drawn as bilinear forward splats while fitting and while scoring
sp_shape  as sp, and the sub-pixel centres and weights, which are all the shape a splat has

now_sp is the uncorrected scene drawn with splats. A scene without enough close neighbours, or
one where the frames left out do not agree better, keeps its start. The wide aperture never enters the fit.
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from src.ff_joint_motion import disagreement
from src.ff_optical_gs import display
from src.ff_parallax import RATE, SPREAD, STEEP, _unit, offset, rectify, soften
from src.ff_quadrature import pupil
from src.ff_relief_shape import render
from src.ff_shutter import feasible
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .contour_audit import SHOTS
from .contour_data import Kit, options, rays
from .parallax_fit import choose, joint_views, picture, true_views
from .static_width import parser
from .unified_static import arms as scenes_of
from .unified_static import compare, pooled

PARTS = ("front", "back", "alpha", "colour")
SPLAT = dict(tent=True, back="tent")
ARMS = {"gs": (False, {}), "gs_shape": (True, {}), "sp": (False, SPLAT), "sp_shape": (True, SPLAT)}


def mismatch(layers, view, drawing, noise=None):
    shown, ok, p = view
    e = (soften(display(render(layers, _unit(shown), p[None], fill=True, **drawing)[0]), 2) - soften(shown, 2)).square().mean(0)
    e = 2 * ((1 + e / noise**2).sqrt() - 1) if noise else (e + 1e-4).sqrt()
    return (e * ok).sum() / ok.sum()


def fit(scene, views, shape, drawing, *, steps=90, prior=0.01, noise=0.012, seed=0, rate=0.05, spread=0.5):
    """ff_parallax.fit over the whole picture, with an optional field of shape controls. The closed aperture stays as it is."""
    torch.manual_seed(seed)
    h, w = scene.alpha.shape[-2:]
    raw = (scene.fg + (1 - scene.alpha) * scene.bg).detach()
    hidden, start = ((scene.alpha - 0.05) / 0.5).clamp(0, 1), torch.logit(scene.alpha.clamp(0.003, 0.997))
    v = {k: torch.zeros(1, 3 if k == "colour" else 1, h // STEEP[k][1], w // STEEP[k][1], device=raw.device, requires_grad=True) for k in PARTS}
    groups = [dict(params=[v[k]], lr=RATE[k]) for k in PARTS]
    if shape:
        v["shape"] = torch.zeros_like(scene.gs).requires_grad_()
        groups.append(dict(params=[v["shape"]], lr=rate))
    opt = torch.optim.Adam(groups, betas=(0.9, 0.99))

    def build():
        get = lambda k: F.interpolate(v[k], (h, w), mode="bilinear", align_corners=False)
        alpha = (scene.alpha + (start + 3 * get("alpha")).sigmoid() - start.sigmoid()).clamp(0, 1)
        bg, fg = feasible(raw, (scene.bg + hidden * get("colour")).clamp(0, 1), alpha)
        front = scene.d[:, :1] + get("front")
        back = torch.minimum(scene.d[:, 1:] + get("back"), torch.maximum(front - 0.02, scene.d[:, 1:]))
        gs = (scene.gs + v["shape"]).clamp(-1, 1) if shape else scene.gs
        return replace(scene, fg=fg, bg=bg, alpha=alpha, d=torch.cat([front, back], 1), gs=gs)

    def cost():
        total = 0.0
        for k in PARTS:
            q, n = STEEP[k]
            total = total + v[k].square().mean() / SPREAD[k] ** 2 + (v[k].diff(dim=-1).square().mean() + v[k].diff(dim=-2).square().mean()) / (q * n) ** 2
        return total + (v["shape"].square().mean() / spread**2 if shape else 0.0)

    train, held = [u for i, u in enumerate(views) if i % 4 != 1], views[1::4]
    judge = lambda s: float(np.mean([float(mismatch(s, u, drawing)) for u in held]))
    with torch.no_grad():
        before = judge(scene)
    for _ in range(steps):
        layers = build()
        chosen = torch.randperm(len(train))[:3]
        loss = sum(mismatch(layers, train[i], drawing, noise) for i in chosen) / len(chosen) + prior * cost()
        opt.zero_grad()
        loss.backward()
        opt.step()
        for g in opt.param_groups:
            g["lr"] *= 0.985
    with torch.no_grad():
        layers = build()
        return layers, [before, judge(layers)]


@torch.no_grad()
def score(record, scene, disk, drawing):
    out = {}
    for i, (shot, k) in enumerate(SHOTS.items()):
        e = (display(render(scene, record["command"][k][None], disk, fill=True, **drawing)[0]) - record["target"][k]).square().mean(0)
        for z, w in (("full", torch.ones_like(e)), ("edge", record["edge"]), ("recoverable", record["recover"][i])):
            out[f"{shot}_{z}"] = [float(w.sum()), float((e * w).sum())]
    return out


def main(args):
    torch.set_num_threads(2)
    kit, raft, start = Kit(args), load_raft(), time.monotonic()
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    pool = kit.names[1] if args.part == "held" else kit.names[0][args.first :: 9]
    table, log = {}, {}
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
        record = dict(command=s.command, edge=edge.view(512, 512), recover=rays(name, kit.data)[3].float().mean(1).cuda(),
                      target=torch.as_tensor(np.array(s.item.target)).permute(2, 0, 1).reshape(4, 3, 512, 512).cuda().float() / 255)
        centre, radius = (distance[0, 0].abs() < 4).nonzero().double().mean(0).cpu().numpy()[::-1], float(s.command[0, 1])
        if args.camera == "true":
            cached = torch.load(args.cache / f"{name}.pt", map_location="cpu", weights_only=False)
            found, doubt = [v for v in true_views(cached, unit, centre) if v[0] % 2 == 0], 0.0
        else:
            with torch.no_grad():
                found, path = joint_views(unit, scene, distance, raft, centre)
        used = choose(found, radius)
        if args.camera == "joint":
            doubt = disagreement(path, [v[0] for v in used], lambda a, b: offset(a, b, centre)) if path else None
        doubt = doubt if doubt is not None and np.isfinite(doubt) else None
        views = [(*rectify(torch.as_tensor(picture(unit, j), device="cuda").permute(2, 0, 1).float(), h), torch.as_tensor(p, device="cuda", dtype=torch.float32)) for j, h, p in used]
        row, held = {"now": score(record, scene, disk, {}), "now_sp": score(record, scene, disk, SPLAT)}, {}
        for arm, (shape, drawing) in ARMS.items():
            if len(views) >= 4:
                fixed, held[arm] = fit(scene, views, shape, drawing, seed=args.seed)
                row[arm] = score(record, fixed, disk, drawing)
        table[name], log[name] = row, dict(views=len(views), doubt=doubt, held=held)
        print(name[9:12], len(views), "doubt", doubt and round(doubt, 3), {a: round(-10 * np.log10(v["near_full"][1] / v["near_full"][0]), 2) for a, v in row.items()}, round(time.monotonic() - start, 1), flush=True)
    dump(args.report, dict(scenes=table, log=log, camera=args.camera, part=args.part, seed=args.seed))


def merge(args):
    parts = [json.loads(p.read_text()) for p in args.merge]
    raw, log = ({k: v for p in parts for k, v in p[key].items()} for key in ("scenes", "log"))
    out = {}
    for rule in ("all", "gated"):
        table = {}
        for name, row in raw.items():
            held, doubt = log[name]["held"], log[name]["doubt"]
            sure = rule == "all" or (doubt is not None and doubt <= 0.2)
            good = lambda a: a in row and sure and (rule == "all" or held[a][1] <= 0.95 * held[a][0])
            table[name] = {"now": row["now"], "now_sp": row["now_sp"]} | {a: row[a] if good(a) else row["now_sp" if "sp" in a else "now"] for a in ARMS}
        pairs = [("gs", "now"), ("gs_shape", "gs"), ("sp", "now_sp"), ("sp_shape", "sp"), ("gs", "sp"), ("gs_shape", "sp_shape"), ("now", "now_sp")]
        out[rule] = dict(scenes=len(table), used={a: sum(table[n][a] is raw[n].get(a) for n in table) for a in ARMS}, pooled=pooled(table), pairs={f"{a}-{b}": compare(table, a, b) for a, b in pairs})
        print("==", rule, len(table), "scenes, corrected", out[rule]["used"])
        for a, v in out[rule]["pooled"].items():
            print("  %-9s" % a, {z: round(x, 2) for z, x in v.items()})
        for k, v in out[rule]["pairs"].items():
            print("  %-19s" % k, "  ".join("%s %+.2f[%+.2f,%+.2f] %d/%d" % (z.replace("recoverable", "rec"), x["diff"], *x["ci95"], x["wins"], x["n"]) for z, x in v.items() if z != "near_recoverable"))
    dump(args.report, out)


if __name__ == "__main__":
    c = parser()
    options(c)
    c.add_argument("--camera", choices=("joint", "true"), default="joint")
    c.add_argument("--part", choices=("held", "fresh"), default="held", help="The 30 development scenes, or training scenes this method never used")
    c.add_argument("--first", type=int, default=4, help="Offset of the fresh scenes, every ninth")
    c.add_argument("--cache", type=Path)
    c.add_argument("--step", type=int, default=1)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--report", type=Path, required=True)
    c.add_argument("--merge", type=Path, nargs="*")
    a = c.parse_args()
    merge(a) if a.merge else main(a)
