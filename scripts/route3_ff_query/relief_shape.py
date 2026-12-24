"""Same predictions, different drawing of the front layer. No retraining, labels only score."""

import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from src.ff_backing_range import bounded_backing
from src.ff_depth_edges import settle_backing
from src.ff_exposure_query import ExposureQuery
from src.ff_optical_gs import display
from src.ff_quadrature import pupil
from src.ff_query_inference import RADIUS, restore
from src.ff_relief import ReliefNet, apply
from src.ff_relief_shape import render, stretch
from src.ff_shutter import ShutterPlate
from src.ff_video_io import dump

from . import data as queries
from . import occlusion_b, pupil_eval
from .angular_eval import plain
from .assets import PORTABLE
from .order_replay import save
from .relief_data import Masks, extended, load
from .static_width import diagnostics, parser, ray_ground, setup

ARMS = {
    "gs": {},
    "tilt": dict(shape="tilt"),
    "dense": dict(density=0.6),
    "opaque": dict(density=0.95),
    "tilt_opaque": dict(shape="tilt", density=0.95),
    "tent": dict(tent=True, back="tent"),
    "tent_soft": dict(tent=True, beta=10.0, back="tent"),
    "tent_hard": dict(tent=True, beta=30.0, back="tent"),
}
# Which layer, and which part of the kernel, separates Gaussians from the 2D splat.
PARTS = {
    "gs": {},
    "tent": dict(tent=True, back="tent"),
    "front_tent": dict(tent=True),
    "back_tent": dict(back="tent"),
    "front_thin": dict(shape="thin"),
    "back_thin": dict(back="tangent"),
    "thin": dict(shape="thin", back="tangent"),
    "thin_opaque": dict(shape="thin", density=0.95, back="tangent"),
}


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    _, names = setup(args)
    queries.DEST = args.banks
    masks = Masks(args.masks)
    plate = restore(ShutterPlate(), args.portable / "plate.pt")
    query = restore(ExposureQuery(), args.query)
    net = restore(ReliefNet(), args.relief)
    unit = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    where = args.out / "eval" / args.study
    t0 = time.monotonic()
    for k in names[args.start : args.stop]:
        s = load(k, masks, plate, query)
        truth, _ = extended(s)
        arms = PARTS if args.parts else ARMS
        scenes = {"pred": apply(s.base, net(s.base, s.rgb, s.signed, s.dist, RADIUS, s.scale)[0]), "true": apply(s.base, truth), "flat": s.base}
        if args.parts:
            del scenes["true"], scenes["flat"]
        if args.clean:
            arms = {a: PARTS[a] for a in ("gs", "tent")}
            scenes = {"pred": scenes["pred"], "flat": s.base}
            for name, opt in (("alike", dict(matting=False)), ("matting", {}), ("matting12", dict(front_slack=0.12)), ("mattingfree", dict(front_slack=None)), ("matting41", dict(size=41))):
                scenes["clean-" + name] = bounded_backing(scenes["pred"], s.dist, **opt)
            scenes["cleanflat"] = bounded_backing(s.base, s.dist)
        middle = torch.stack([(s.command[0, 0] + s.command[2, 0]) / 2, 1.4 * s.command[0, 1]])
        if args.edges:
            arms = {"gs": {}}
            unit_px = float(s.command[0, 1])
            best = bounded_backing(scenes["pred"], s.dist)
            scenes = {"pred": scenes["pred"], "best": best}
            scenes["edge"] = settle_backing(best, unit_px)
            scenes["edge3"] = settle_backing(best, unit_px, window=3, rounds=1)
            arms = {"gs": {}, "fill": dict(fill=True), "fill_tent": dict(fill=True, back="tent")}
        if args.matte:
            arms = {"fill": dict(fill=True)}
            unit_px, start = float(s.command[0, 1]), scenes["pred"]
            finish = lambda v: settle_backing(bounded_backing(v, s.dist, s.bank), unit_px, window=3, rounds=1)  # noqa: E731
            scenes = {"pred": start, "repair": finish(start), "flatrepair": finish(s.base)}
            truth_alpha = torch.as_tensor(np.array(s.item.y[:, :, 0]), device="cuda").float()
            band = (s.dist[0, 0].abs() < 12) & torch.isfinite(truth_alpha)
            alpha_error = {n: [float((v.alpha[0, 0] - truth_alpha)[band].abs().mean()), float((v.alpha[0, 0] - truth_alpha)[band].square().mean())] for n, v in scenes.items()}
        shots = {"near": s.command[0], "far": s.command[2], "middle": middle}
        disk = pupil_eval.labels(k, "cuda")[0]
        labels = ray_ground(args, s.item, disk, k)
        _, y, gt, _, _ = s.item.crop()
        views = torch.as_tensor(np.load(args.banks / f"pupil/cycles/{k}/middle.npy", mmap_mode="c"), device="cuda").movedim(-1, 1).float()
        # Where the subject overlaps itself: a depth step inside it, widened by the blur.
        h = torch.where(s.solid, truth, torch.full_like(truth, torch.nan))
        high = F.max_pool2d(torch.nan_to_num(h, nan=-9.0), 5, 1, 2)
        low = -F.max_pool2d(torch.nan_to_num(-h, nan=-9.0), 5, 1, 2)
        inner = 1 - F.max_pool2d(1 - s.solid.float(), 5, 1, 2)
        step = ((high - low) > 0.15).float() * inner
        r = 2 * int(min(s.span, 12)) + 1
        own = (F.max_pool2d(step, r, 1, r // 2) * s.solid)[0, 0].cpu().numpy().astype("f")
        scores, frames = {}, {}
        for i, (tag, c) in enumerate((t, shots[t]) for t in ("near", "far", "middle")):
            ref = gt[2 * i] if i < 2 else display(views.mean(0))
            zones = {"full": np.ones((512, 512), "f"), "edge": y[3].cpu().numpy()}
            if i < 2:
                zones = {z: labels[i][0][z] for z in ("full", "weighted")} | {"edge": diagnostics(s.item, i, args.data, y.cpu().numpy())["edge"]}
            zones["own"] = own
            pics = {}
            for n, scene in scenes.items():
                for a, opt in arms.items():
                    if "flat" in n and a not in ("gs", "opaque", "tent"):
                        continue
                    pics[f"{n}-{a}"] = display(render(scene, c[None], unit, **opt)[0]).permute(1, 2, 0).cpu().numpy()
            scores[tag] = plain(ref.permute(1, 2, 0).cpu().numpy(), pics, zones)
            frames |= {f"{tag}-{a}": occlusion_b.byte(im) for a, im in pics.items()} | {f"{tag}-target": occlusion_b.byte(ref.permute(1, 2, 0).cpu().numpy())}
        shut = torch.stack([s.command[0, 0], s.command.new_tensor(0.0)])[None]
        base = render(scenes["pred"], shut, unit[:1])
        still = {a: float((render(scenes["pred"], shut, unit[:1], **o) - base).abs().max()) for a, o in arms.items()}
        still |= {n: float((render(v, shut, unit[:1]) - base).abs().max()) for n, v in scenes.items() if "clean" in n}
        bend = stretch(scenes["pred"].d[0, 0], float(s.command[0, 1]))[s.solid[0, 0]]
        save(where / "frames" / (k + ".npz"), frames)
        dump(where / "metrics" / (k + ".json"), dict(scene=k, scores=scores, closed=still, alpha=alpha_error if args.matte else None, own=float(own.mean()), stretch=[float(bend.quantile(q)) for q in (0.5, 0.95, 0.99)]))
        print(k, "own %.3f" % own.mean(), "stretch", [round(float(bend.quantile(q)), 3) for q in (0.5, 0.95)], "closed", round(max(still.values()), 6), round(time.monotonic() - t0, 1), flush=True)


if __name__ == "__main__":
    c = parser()
    c.add_argument("--portable", type=Path, default=PORTABLE)
    for k in ("query", "masks", "relief"):
        c.add_argument("--" + k, type=Path, required=True)
    c.add_argument("--parts", action="store_true")
    c.add_argument("--edges", action="store_true", help="Remove in-between depths at backing steps")
    c.add_argument("--matte", action="store_true", help="Score the edge repairs and the opacity itself")
    c.add_argument("--clean", action="store_true", help="Bound the backing colours along the silhouette")
    c.add_argument("--study", default="shape")
    run(c.parse_args())
