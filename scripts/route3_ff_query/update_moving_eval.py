"""Update networks on 36 composites whose subject moves by itself, with known motion of both layers.

Same clips, frames and scores as the clip by clip optimisation of opacity and backing.
--error displaces the told motion of the subject by a smooth field of that many pixels.
"""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from src.ff_exposure_query import ExposureQuery
from src.ff_layer_motion import layer_views
from src.ff_layer_repair import repair_layers
from src.ff_motion_ownership import give_back, neighbours
from src.ff_quadrature import pupil
from src.ff_query_flow import source_indices
from src.ff_query_inference import RADIUS, decode, resize, restore
from src.ff_relief import scale_cues
from src.ff_update import Views, aligned, load_update
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .cover_eval import read_heads
from .motion_replay import Capture, Models, flow_path, images
from .motion_scores import regions
from .order_measure import measured
from .relief_replay import scenes_and_bank, signals

TIMES, MARGIN = (2, 12, 22), 32


def chosen(speed, j, count=10, reach=5.0):
    """Frames whose subject moved by at most reach lens radii against the scenery, the nearest first."""
    far = lambda k: speed * abs(k - j)
    near = sorted((k for k in range(25) if k != j and far(k) <= reach * RADIUS), key=far)
    return near[:count]


@torch.inference_mode()
def main(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    env = {k: Path(os.environ[k]) for k in ("N", "MQ", "AQ", "O")}
    nets = Models()
    nets.near.skip_own_rim = True
    head = read_heads(env["O"] / "models", ["motion_gs"])["motion_gs"][0]
    reader = {"flat": restore(ExposureQuery(), args.query)}
    reader["flat"].match_exposure = True
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    updates = {n: load_update(p) for n, p in (v.split("=") for v in args.nets)}
    plan = {r["code"]: r for r in json.loads((env["AQ"] / "more/plan.json").read_text())}
    accuracy, raft = [], load_raft() if args.motion == "flow" else None
    out, noise = {}, torch.Generator("cuda").manual_seed(3)
    with ThreadPoolExecutor(4) as pool:
        for code in [c for c, r in plan.items() if r["kind"] != "front"][args.start :: args.step]:
            row, root = plan[code], env["MQ"] / "more" / code
            raw, truth = images(root, TIMES), np.load(root / "target.npy", mmap_mode="r")
            labels = dict(np.load(env["MQ"] / f"occlusion/motion/{code}/exposure.npz"))
            every = torch.stack([torch.as_tensor(resize(cv2.imread(str(root / f"input/{k + 1:05}.png"))[:, :, ::-1]).copy(), device="cuda") for k in range(25)]).permute(0, 3, 1, 2).float() / 255
            c = Capture(root, args.prior)
            c.scale = c.radius = RADIUS
            subject, scenery = np.array(row["velocity"]) * 0.8, np.array(row["bg_velocity"]) * 0.8
            speed, scores = float(np.linalg.norm(subject - scenery)), {}
            for pos, j in enumerate(TIMES):
                flow = np.load(flow_path(env["O"], code, j), mmap_mode="c")
                found, bank = scenes_and_bank(nets, head, reader, raw, c, j, flow, pool)
                x, signed, field = signals(raw, c, j)
                s = give_back(found["flat"], field.float(), bank, *neighbours(raw, c.masks, source_indices(j, len(c.masks)), flow), signed)[0]
                s = repair_layers(s, field, c.radius, bank)
                arms, ks, views = {"now": s}, chosen(speed, j), None
                if args.motion == "flow" and s.blocker is None:
                    pictures = (every * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
                    around = [k for s in (1, 2, 3, 4, 6, 8, 10, 12) for k in (j - s, j + s) if 0 <= k < 25]
                    views, ks = layer_views(pictures, c.masks, field[0, 0].float(), j, around, raft, RADIUS) or (None, [])
                    if views is not None:
                        rim = (field.abs() < 8)[0, 0]
                        true = torch.as_tensor(np.stack([(subject - scenery) * (k - j) for k in ks]), device="cuda", dtype=torch.float32)[:, :, None, None]
                        miss = lambda v, t: [round(float((v - t).norm(dim=1)[:, rim].quantile(q)), 2) for q in (0.5, 0.9)]
                        accuracy.append(miss(views.subject_shift, true) + miss(views.shift, 0 * true))
                elif len(ks) >= 3 and s.blocker is None:
                    planes = np.stack([[[1, 0, scenery[0] * (k - j)], [0, 1, scenery[1] * (k - j)], [0, 0, 1.0]] for k in ks])
                    move = torch.as_tensor(np.stack([(subject - scenery) * (k - j) for k in ks]), device="cuda", dtype=torch.float32)[:, :, None, None].expand(-1, -1, *x.shape[-2:])
                    if args.error:
                        move = move + args.error * F.interpolate(torch.randn(len(ks), 2, 6, 10, device="cuda", generator=noise), x.shape[-2:], mode="bicubic", align_corners=True)
                    zero = torch.zeros(len(ks), 2, 1, 1, device="cuda")
                    views = Views(*aligned(every[ks], planes, MARGIN), zero, MARGIN, zero, move)
                if views is not None:
                    flat = replace(s, d=torch.cat([torch.ones_like(s.alpha), s.d[:, 1:]], 1))
                    for n, net in updates.items():
                        net.seen_only = args.motion == "flow"
                        fixed = net(flat, x, signed.float(), field.float(), scale_cues(signed.float(), field.float(), RADIUS), views, RADIUS)[-1]
                        arms[n] = replace(s, alpha=fixed.alpha, bg=fixed.bg, fg=fixed.fg, d=torch.cat([s.d[:, :1], fixed.d[:, 1:]], 1) if args.depth else s.d)
                m = regions(labels, pos)
                scores[str(j)] = dict(neighbours=len(ks), scores={a: {z: [float(u) for u in np.ravel(q)] for z, q in measured(decode(v, float(c.amount[j]), disk, "adaptive", True, radius=c.radius), truth[j].astype("f"), m).items()} for a, v in arms.items()})
                if args.frames:
                    args.frames.mkdir(parents=True, exist_ok=True)
                    byte = lambda v: (np.clip(v, 0, 1) * 255).round().astype("u1")
                    np.savez_compressed(args.frames / f"{code}-{j:02}.npz", input=(x[0].permute(1, 2, 0) * 255).byte().cpu().numpy(), **{f"alpha-{a}": byte(v.alpha[0, 0].cpu().numpy()) for a, v in arms.items()}, **{f"back-{a}": byte(v.bg[0].permute(1, 2, 0).cpu().numpy()) for a, v in arms.items()})
            out[code] = dict(kind=row["kind"], speed=speed, frames=scores)
            print(code, row["kind"], "%.1f px per frame" % speed, {k: v["neighbours"] for k, v in scores.items()}, flush=True)
    if accuracy:
        print("motion of the subject and of the scenery at the rim, median and 90 % error in pixels", np.array(accuracy).mean(0).round(2), flush=True)
    dump(args.out, out)


def report(args):
    table = {k: v for p in args.report for k, v in json.loads(p.read_text()).items()}
    db, rng = lambda v: -10 * np.log10(np.maximum(v[..., 1], 1e-12) / np.maximum(v[..., 0], 1e-12)), np.random.default_rng(3)
    arms = sorted({a for r in table.values() for f in r["frames"].values() for a in f["scores"]} - {"now"})
    result = dict(clips=len(table), arms={})
    print("clips", len(table))
    for a in arms:
        result["arms"][a] = {}
        for z in ("full", "ob", "weighted"):
            q = np.array([[np.sum([f["scores"].get(k, f["scores"]["now"])[z] for f in r["frames"].values()], 0) for k in (a, "now")] for r in table.values()])
            q = q[q[:, 1, 0] > 1]
            pooled = lambda i: float(db(q[i, 0].sum(0)) - db(q[i, 1].sum(0)))
            each = db(q[:, 0]) - db(q[:, 1])
            r = result["arms"][a][z] = dict(change=pooled(np.arange(len(q))), ci95=np.quantile([pooled(rng.integers(0, len(q), len(q))) for _ in range(2000)], [0.025, 0.975]).tolist(), scene_mean=float(each.mean()), better=int((each > 0.05).sum()), worse=int((each < -0.05).sum()), worst=float(each.min()))
            print("%-10s %-9s %+.2f [%+.2f,%+.2f] mean %+.2f %d/%d worst %+.2f" % (a, z, r["change"], *r["ci95"], r["scene_mean"], r["better"], r["worse"], r["worst"]))
    if args.out:
        dump(args.out, result)


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__)
    c.add_argument("--nets", nargs="*", default=[], help="name=weights")
    c.add_argument("--query", type=Path)
    c.add_argument("--prior", default="vda")
    c.add_argument("--motion", choices=("known", "flow"), default="known", help="flow estimates the motion of both layers from the clip")
    c.add_argument("--error", type=float, default=0.0)
    c.add_argument("--depth", action="store_true", help="Also take the depth of the scenery from the network")
    c.add_argument("--out", type=Path)
    c.add_argument("--frames", type=Path)
    c.add_argument("--start", type=int, default=0)
    c.add_argument("--step", type=int, default=1)
    c.add_argument("--report", type=Path, nargs="+")
    options = c.parse_args()
    report(options) if options.report else main(options)
