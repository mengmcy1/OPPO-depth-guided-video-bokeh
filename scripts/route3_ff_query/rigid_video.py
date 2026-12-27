"""Relief from own motion on the official path, against true apertures. Clips of rigid_scenes.

Depth Pro 2 L, a tracked mask from a few clicks, and the focus the program chooses by itself, for whole
clips. Only the relief of the subject differs:

  now      what the official command does without --own-motion
  prior    relief of the depth network as it is
  each     own motion solved in every frame, for the clips given to --dense only
  carried  solved in every fourth frame between those, brought over by flow
  local    carried, with a weight for every place: what --own-motion does
  full     like now, but the relief of the network is not shortened
  part     for --parts: local, and where the subject as a whole fails, its largest rigid part
  true     relief of the 3D model

The photo focuses on the true near part. Errors of relief are in pixels of blur, pictures in dB inside the subject.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

import src.ff_own_motion as own
import src.ff_video_subjects as subjects
from src.ff_alpha import distance as signed_distance
from src.ff_focus import Focus
from src.ff_layer_motion import continued
from src.ff_quadrature import pupil
from src.ff_query_flow import raw_flow
from src.ff_query_inference import RADIUS, decode, motion_scenes, resize
from src.ff_relief import MODEST, apply
from src.ff_video_io import dump

from . import infer
from .assets import add_paths
from .rigid_eval import pictures, truths

Solver = own.OwnMotion  # Arms takes its place later
SHOTS, SOLVED = (4, 8, 12, 16, 20), (2, 6, 10, 14, 18, 22)


class Arms:
    """Stands in for OwnMotion. Keeps the relief of every arm and leaves the scene flat."""

    last = None

    def __init__(self, rgb, singles, ratio, raft, radius, *, dense=False, parts=False):
        self.singles, self.raft, self.rgb = singles, raft, rgb
        self.carried = Solver(rgb, singles, ratio, raft, radius, keys=SOLVED)
        self.each = Solver(rgb, singles, ratio, raft, radius, local=False, every=1, reach=1) if dense else None
        self.part = Solver(rgb, singles, ratio, raft, radius, keys=SOLVED, parts=True) if parts else None
        self.heights = []
        Arms.last = self

    def log(self):
        return dict(carried=self.carried.log(), each=self.each and self.each.log(), part=self.part and self.part.log())

    def __call__(self, j, relief, distance):
        out = dict(now=relief, full=relief / MODEST, prior=self.singles(j)[0][None, None])
        for name in ("local", "carried"):
            self.carried.local = name == "local"
            out[name] = self.carried(j, relief, distance)
        if self.each is not None:
            out["each"] = self.each(j, relief, distance)
        if self.part is not None:
            out["part"] = self.part(j, relief, distance)
        self.heights.append(out)
        return torch.zeros_like(relief)


def clicks(subject, count=6):
    """Points well inside the subject and far from each other, in pixels of 1280 x 720."""
    inner = cv2.distanceTransform(subject.astype("u1"), cv2.DIST_L2, 5)
    y, x = np.nonzero(inner > 0.35 * inner.max())
    p, chosen = np.stack([x, y], 1).astype("f"), [int(inner[y, x].argmax())]
    while len(chosen) < count:
        chosen.append(int(np.min([np.hypot(*(p - p[i]).T) for i in chosen], 0).argmax()))
    return [[round(float(v) * 1.25) for v in p[i]] for i in chosen]


def score(image, photo, area):
    return float(-10 * torch.log10((image - photo).square().mean(0)[area].mean().clamp_min(1e-9)))


@torch.inference_mode()
def run(args, name):
    path = args.out / f"{name}.json"
    if path.exists():
        return
    folder, dest = args.clips / name, args.out / "controls" / name
    dest.mkdir(parents=True, exist_ok=True)
    rgb, truth, camera = pictures(folder), truths(folder), json.loads((folder / "camera.json").read_text())
    large = np.stack([cv2.resize(v, (1280, 720), interpolation=cv2.INTER_CUBIC) for v in rgb])
    # The program's zero is the scenery behind the subject. The aperture of the photographs, in the same gauge, follows from the camera.
    true_ratio = own.ratios([t["disparity"] for t in truth], [t["subject"] for t in truth])
    far = float(np.median([r * t["disparity"][t["subject"]].mean() for r, t in zip(true_ratio, truth)]))
    # A few clicks on the first frame, the tracker does the rest. One click on a toy selects a wheel or a window of it.
    subjects.select_point = lambda *a, **k: clicks(truth[0]["subject"])
    call = SimpleNamespace(**vars(args.paths), dest=dest, prepared=None, prior="dpL", point=[0.5, 0.5], subject="linked", focus=None,
                           open_gaps=True, own_motion=True, align_windows=False, fallback_vda=False, sweep=None, hold="near")
    ctrl = infer.controls(call, large, (0, 0, 1280, 720))
    own.OwnMotion = lambda *a, **k: Arms(*a, dense=name in args.dense, parts=args.parts, **k)
    asked = dict(ratio=ctrl.metadata["scenery_ratio"])
    occluded, _ = infer.use_blocker(ctrl.profile, ctrl.masks, ctrl.near)
    call.weights = args.paths.weights
    scenes = motion_scenes(rgb, ctrl.disparity, ctrl.masks, ctrl.profile, ctrl.near, motion_weights=infer.file(call, "motion"), plate_weights=infer.file(call, "plate"),
                           near_weights=infer.file(call, "near") if occluded else None, raft_checkpoint=None, refine=True, relief_weights=args.relief, amounts=ctrl.amount, own_motion=asked)
    kept, focus, errors, before, maps = {}, {}, {}, None, {}
    for j, flat in scenes:
        mask = cv2.resize(ctrl.masks[j].astype("u1"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 0
        field = torch.as_tensor(signed_distance(mask).clip(-120, 120), device="cuda").float()
        real, disparity = (torch.as_tensor(truth[j][k], device="cuda") for k in ("subject", "disparity"))
        centre = disparity[real].mean()
        zone = (field > 3) & (torch.as_tensor(signed_distance(truth[j]["subject"]), device="cuda") > 3)
        shape = (disparity - centre) / (centre - far)
        heights = Arms.last.heights[j]
        heights["true"] = continued(shape[None, None] * zone, zone.float()[None, None])[0]
        warp = None
        if before is not None:
            forward, _ = raw_flow(*Arms.last.raft, rgb[j], rgb[j - 1][None], pairs=1)[0].double()
            warp = own.pixels(576, 1024, "cuda") + forward
        now = {}
        for arm, height in heights.items():
            scene = apply(flat, height)
            focus.setdefault(arm, Focus()).observe(scene, field[None, None])
            if j in SHOTS:
                kept[j, arm] = scene
            v, t = (h - h[zone].mean() for h in (height[0, 0], shape))
            left = RADIUS * (v - t) * zone
            now[arm] = torch.stack([left, zone.float()])
            row = errors.setdefault(arm, dict(error=[], flicker=[]))
            row["error"].append(float(left[zone].square().mean().sqrt()))
            if warp is not None and arm in before:
                old = own.sample(before[arm], warp)
                both = zone & (old[1] > 0.95)
                row["flicker"].append(float((left - old[0])[both].square().mean().sqrt()))
            if j == 12:
                maps[arm] = height[0, 0].half().cpu().numpy()
        before = now
    disk, out = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split"), []
    for j in SHOTS:
        real = truth[j]["subject"]
        radius = camera["aperture"] * camera["focal"] * (float(truth[j]["disparity"][real].mean()) - far)
        away = torch.as_tensor(signed_distance(real), device="cuda")
        areas = dict(inside=away > 8, edge=away.abs() <= 8, all=torch.ones_like(away, dtype=torch.bool))
        for view in ("front", "far"):
            photo = torch.as_tensor(cv2.imread(str(folder / f"lens/{j:02}-{view}.png"))[:, :, ::-1].copy(), device="cuda").permute(2, 0, 1).float() / 255
            for arm in heights:
                at = focus[arm].at(j) if view == "front" else 0.0
                image = decode(kept[j, arm], 1 - at, disk, "adaptive", True, radius=radius)
                if args.pictures and j == 12:
                    (args.pictures / name / view).mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(args.pictures / name / view / f"{arm}.webp"), image[:, :, ::-1], [cv2.IMWRITE_WEBP_QUALITY, 94])
                shown = torch.as_tensor(image.copy(), device="cuda").permute(2, 0, 1).float() / 255
                out.append(dict(frame=j, view=view, arm=arm, **{k: score(shown, photo, v) for k, v in areas.items()}))
    overlap = [float((m & t["subject"]).sum() / (m | t["subject"]).sum()) for m, t in zip([cv2.resize(m.astype("u1"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 0 for m in ctrl.masks], truth)]
    np.savez_compressed(path.with_suffix(".npz"), **maps)
    dump(path, dict(clip=name, log=asked["log"], ratio=asked["ratio"], ratio_true=true_ratio, overlap=overlap, relief=errors, focus={k: v.found for k, v in focus.items()}, shots=out))
    pick = lambda arm, view: float(np.mean([r["inside"] for r in out if r["arm"] == arm and r["view"] == view]))
    print("%-42s mask %.2f used %s" % (name, np.mean(overlap), asked["log"]["carried"]["used"]), " ".join("%s %.2fpx %+.2fdB" % (a, np.mean(errors[a]["error"]), pick(a, "front") - pick("now", "front")) for a in heights), flush=True)


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    c.add_argument("names", nargs="+")
    c.add_argument("--clips", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--pictures", type=Path)
    c.add_argument("--parts", action="store_true", help="Also try the largest rigid part, for clips made with +legs")
    c.add_argument("--dense", nargs="*", default=[], help="Clips where the arm 'each' is solved in every frame, to see how it flickers")
    c.add_argument("--relief", type=Path, default=Path("models/ours/relief/soft17-20261224/relief.pt"))
    add_paths(c)
    options = c.parse_args()
    names = {a.dest for g in c._action_groups if g.title == "local inference assets" for a in g._group_actions}
    options.paths = SimpleNamespace(**{k: getattr(options, k) for k in names})
    cv2.setNumThreads(1)
    for item in options.names:
        run(options, item)
