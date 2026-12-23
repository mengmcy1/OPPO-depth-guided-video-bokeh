"""Observed and oracle decompositions at the exact same front depths and pupil locations.

Isolates reconstruction before optional untracked edge overlays. Only the
reference and the explicitly named oracles use the synthetic renderer.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_motion.scene import manifest
from torch.nn import functional as F

from src.aperture_renderer import srgb_to_linear
from src.ff_quadrature import pupil
from src.ff_surface_separation import inferred, layers, repaint, required
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .continuity_inputs import frames, parser
from .continuity_render import compose
from .cover_eval import read_heads
from .more import Reference
from .motion_replay import Models, fields, flow_path
from .motion_variants import frame_path, store_arrays
from .stats import read
from .step_real import original


class Truth:
    def __init__(self, row, root, lib):
        self.cam = Reference(row, root=root, library=lib)
        top = self.cam.colors.pop(0)
        self.velocity = self.cam.motion[0]
        self.cam.d = self.cam.d[1:]
        self.cam.motion = self.cam.motion[1:]
        self.top = top
        self.exposure = row["exposure"]

    def sensor(self, j):
        bg = self.cam.sensor(j)[0]
        bg = cv2.resize(bg, (1024, 576), interpolation=cv2.INTER_AREA)
        bg = srgb_to_linear(torch.as_tensor(bg, device="cuda").float().permute(2, 0, 1)[None] / 255.0)
        t = (torch.arange(24, device="cuda") + 0.5) / 24 - 0.5
        xy = self.cam.xy
        offset = (j - 12 + t * self.exposure)[:, None] * self.velocity
        uv = (xy + 0.5 - offset[:, None, None]) * xy.new_tensor([2 / 1280, 2 / 720]) - 1
        alpha = F.grid_sample(
            self.top[:, 3:].expand(24, -1, -1, -1), uv, align_corners=False, padding_mode="border"
        )
        a = cv2.resize(alpha.mean(0)[0].cpu().numpy(), (1024, 576), interpolation=cv2.INTER_AREA)
        return torch.as_tensor(a, device="cuda")[None, None], bg


def analyze(scene, gt_alpha, gt_back):
    raw, a, b = layers(scene)
    # Restrict every replacement, including the oracles, to actual support.
    # This experiment measures unmixing, not detection.
    active = a > 0.001
    active = active & (F.max_pool2d(a, 11, 1, 5) > 0.5)
    # The measured variant is defined before using any optical label.
    new, estimated, confidence = inferred(raw, a, b)
    options = {"base": scene, "local": repaint(scene, new, estimated, active & (confidence > 0))}
    min_a = required(raw, gt_back)
    options.update(
        alpha=repaint(scene, gt_alpha, b, active),
        back=repaint(scene, a, gt_back, active),
        both=repaint(scene, gt_alpha, gt_back, active),
        feasible=repaint(scene, torch.maximum(a, min_a), gt_back, active),
    )
    info = dict(pred=a, alpha=gt_alpha, lower=min_a, confidence=confidence, local=new)
    arrays = {k: (v[0, 0].clamp(0, 1) * 255).round().byte().cpu().numpy() for k, v in info.items()}
    arrays["support"] = active[0, 0].cpu().numpy()
    for k, state in options.items():
        _, ak, bk = layers(state)
        diff = (bk - gt_back).abs().mean(1, keepdim=True)
        arrays["back_mae_" + k] = (diff[0, 0] * 255).round().byte().cpu().numpy()
    return options, arrays


def score(ims, ref, arr):
    m = (arr["alpha"] > 127).astype("uint8")
    a = arr["support"]
    kernel = np.ones((7, 7), "uint8")
    band = cv2.dilate(m, kernel) > cv2.erode(m, kernel)
    roi = cv2.dilate(m, np.ones((27, 27), "uint8")) > 0
    metrics = {}
    # Transverse second derivative of the *error*. A sharpness comparison
    # without the reference could reward residual sharp lines.
    for name, im in ims.items():
        err = (im.astype("f") - ref) / 255.0
        e = (err**2).mean(2)
        bend = np.abs(cv2.filter2D(err, -1, np.array([[1, -2, 1]], dtype="f"))).mean(2)
        out = {}
        for zone, idx in dict(full=np.ones_like(roi), band=band, footprint=roi, observed=band & a).items():
            out[zone] = [int(idx.sum()), float(e[idx].sum(dtype="d")), float(bend[idx].sum(dtype="d"))]
        metrics[name] = out
    region = band & a
    return dict(
        metrics=metrics,
        measured=int(region.sum()),
        too_low=int((region & (arr["pred"].astype("i") + 3 < arr["lower"])).sum()),
        matched_too_low=int((region & (arr["alpha"].astype("i") + 3 < arr["lower"])).sum()),
        residual={k: float(arr["back_mae_" + k][region].sum() / 255) for k in ims},
    )


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    lib = manifest(args.assets / "data/processed/route3-v2data-2026-11-20/A/manifest.json")
    head = read_heads(args.archive / "models", ["motion_gs"])["motion_gs"][0]
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    nets, raft = Models(), load_raft()
    start = time.monotonic()
    with ThreadPoolExecutor(4) as pool:
        for row in read(args.plan):
            code = row["code"]
            if code not in args.clips:
                continue
            if row["kind"] != "front":
                raise ValueError(code)
            root = args.diag / code
            if (root / "metrics.json").exists():
                continue
            cam = Truth(row, args.assets, lib)
            gt = np.load(args.data / "more" / code / "target.npy", mmap_mode="r")
            rgb, cameras = frames(args, code)
            rows = []
            for j in [2, 12, 17, 22] if code == "take-18" else [2, 12, 22]:
                cached = flow_path(args.archive, code, j)
                flow = np.load(cached) if cached.exists() else fields(*raft, rgb, j)
                target = cam.sensor(j)
                for p, c in cameras.items():
                    with np.load(args.out / f"cross/synth/{code}/{p}.npz") as z:
                        sel = np.unpackbits(z["cross"][j], axis=1).astype(bool)
                    scene = original(rgb, c, j, flow, nets, head, pool, selected=sel)
                    rec = dict(p=p, j=j + 1, selected=bool(sel.any()), blocker=scene.blocker is not None)
                    if scene.blocker is None:
                        rows.append(rec)
                        continue
                    states, a = analyze(scene, *target)
                    imgs = {k: compose(s, c, disk, None, None, rgb, j) for k, s in states.items()}
                    rec.update(score(imgs, gt[j], a))
                    rows.append(rec)
                    path = frame_path(args.diag, code, p, j)
                    if not path.exists():
                        store_arrays(path, {**{"im_" + k: v - rgb[j] for k, v in imgs.items()}, **a})
            dump(root / "metrics.json", rows)
            print(code, len(rows), round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    cli = parser()
    for k in ("assets", "plan", "diag"):
        cli.add_argument("--" + k, type=Path, required=True)
    run(cli.parse_args())
