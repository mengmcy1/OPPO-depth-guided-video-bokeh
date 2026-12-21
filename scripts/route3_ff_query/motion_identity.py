"""Did a motion query actually reach the material the aperture reveals?

Evaluation only. Trace the same 256 joint lens/shutter samples as the frozen
labels. Split sensor-space errors by hit layer. For the source-side audit,
move the revealed material back to the central shutter time *before* checking
the eight candidates. This does not turn an image-domain mask into a scene
coordinate by assuming that the lens offset is zero.
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_motion.scene import manifest
from torch.nn import functional as F

from src.ff_query_flow import source_indices
from src.ff_query_inference import SIZE, resize
from src.ff_query_observations import read
from src.ff_video_io import dump

from .more import COUNT, H, W, Reference, sample_points
from .more_inputs import codes
from .motion_replay import TIMES, Capture, Models, flow_path, images, observations
from .motion_variants import PRIORS, agreement, frame_path, read_frames
from .occlusion_motion import render_mask

SCALE = SIZE[0] / W


class Hits:
    """One sensor map and one centre-time surface map per receiving layer."""

    def __init__(self, ref, rays):
        self.sensor = ref.xy.new_zeros((len(ref.d), H, W))
        self.surface = ref.xy.new_zeros((len(ref.d), SIZE[1], SIZE[0]))
        self.rays = rays

    def __call__(self, k, xy, anchor, hit):
        self.sensor[k, xy[:, 1].long(), xy[:, 0].long()] = hit.mean(0)
        dest = (anchor + 0.5) * SCALE - 0.5
        # Pixels outside the image at mid-shutter have no corresponding query.
        valid = (hit > 0) & (dest[..., 0] >= 0) & (dest[..., 0] <= SIZE[0] - 1)
        valid &= (dest[..., 1] >= 0) & (dest[..., 1] <= SIZE[1] - 1)
        q = dest[valid]
        x, y = q.long().unbind(-1)
        dx, dy = (q - q.floor()).unbind(-1)
        mass = hit[valid] * (SCALE**2 / self.rays)
        heat = self.surface[k].view(-1)
        for xx, a in [(x, 1 - dx), ((x + 1).clamp_max(SIZE[0] - 1), dx)]:
            for yy, b in [(y, 1 - dy), ((y + 1).clamp_max(SIZE[1] - 1), dy)]:
                heat.scatter_add_(0, yy * SIZE[0] + xx, mass * a * b)


def visibility(ref, index):
    """24-tap shutter-averaged layer contributions in the input, including motion blur."""
    taps = (torch.arange(24, device=ref.xy.device) + 0.5) / 24 - 0.5
    t = index - (COUNT - 1) / 2 + taps * ref.row["exposure"]
    grid = ref.xy - ref.xy.new_tensor([(W - 1) / 2, (H - 1) / 2])
    scale = ref.xy.new_tensor([2 / W, 2 / H])
    trans = 1.0
    result = []
    for i, texture in enumerate(ref.colors[:-1]):
        assert texture.shape[-2:] == (H, W)
        uv = (grid - t[:, None, None, None] * ref.motion[i]) * scale
        alpha = F.grid_sample(
            texture[:, 3:].expand(24, -1, -1, -1), uv, padding_mode="border", align_corners=False
        )[:, 0]
        result.append((trans * alpha).mean(0))
        trans = trans * (1 - alpha)
    result.append(trans.mean(0))
    return np.stack([resize(z.cpu().numpy()) for z in result])


def locations(ref, j, layer, trace, source_vis):
    """Compute the material address independently from observed RAFT positions."""
    heat = trace.surface[layer].cpu().numpy()
    y, x = np.nonzero(heat > 0)
    ids = source_indices(j, COUNT)
    velocity = ref.motion[layer].cpu().numpy() * SCALE
    expected = np.stack([np.stack((x, y), -1) + (i - j) * velocity for i in ids], 1)
    visible = [source_vis[i][layer] for i in ids]
    return (y, x), heat[y, x].astype("d"), expected, visible


def purity(loc, evidence):
    (y, x), mass, expected, visible = loc
    if len(y) == 0:
        return {"mass": 0}
    coords, scores, blend, trust = evidence
    pos = coords[y, x]
    # Remap only supported anchors. A long column exceeds OpenCV's int16 size.
    opacity = np.zeros(pos.shape[:2], "f")
    for i, vis in enumerate(visible):
        for start in range(0, len(y), 16000):
            sl = np.s_[start : start + 16000, 2 * i : 2 * i + 2]
            opacity[sl] = read(vis, pos[sl])
    error = np.linalg.norm(pos - np.repeat(expected, 2, axis=1), axis=-1)
    l = scores[:, y, x].T.cpu().numpy()
    valid = l[:, :8] > -1e3
    prob = np.exp(l - l.max(1, keepdims=True))
    prob = prob[:, :8] / prob.sum(1, keepdims=True)
    w = prob / np.maximum(prob.sum(1, keepdims=True), 1e-7)
    chosen = l.argmax(1)
    amount = blend[y, x].cpu().numpy()
    consensus = trust[y, x].cpu().numpy()
    sums = {
        "mass": mass.sum(),
        "any": mass @ valid.any(1),
        "reject": mass @ (chosen == 8),
        "blend": mass @ amount,
        "verified_blend": mass @ (amount * consensus),
    }
    for key, hit in {
        "visible": opacity >= 0.90,
        "two": error <= 2,
        "good": (opacity >= 0.90) & (error <= 2),
        "one": (opacity >= 0.90) & (error <= 1),
        "four": (opacity >= 0.90) & (error <= 4),
    }.items():
        use = valid & hit
        part = (w * use).sum(1)
        sums[key] = {
            "present": mass @ use.any(1),
            "top": mass @ ((chosen < 8) & use[np.arange(len(y)), chosen.clip(0, 7)]),
            "blend": mass @ (amount * part),
            "verified_blend": mass @ (amount * part * consensus),
        }
    return sums


def geometry(ref, j, points, labels, i):
    trace = Hits(ref, len(points))
    _, seen, _ = render_mask(ref, j, points, trace=trace)
    np.testing.assert_allclose(seen, labels["seen"][i], rtol=2e-4, atol=2e-5)
    maps = {k: resize(trace.sensor[k].cpu().numpy()) for k in range(1, len(ref.d))}
    np.testing.assert_allclose(sum(maps.values()), seen, rtol=1e-5, atol=2e-6)
    source_vis = {k: visibility(ref, k) for k in source_indices(j, COUNT)}
    sites = {k: locations(ref, j, k, trace, source_vis) for k in maps if ref.d[k] < 1}
    return maps, sites


def layer_scores(pictures, target, masks):
    scores = {}
    for model, img in pictures.items():
        loss = ((img.astype("f") / 255 - target.astype("f") / 255) ** 2).mean(2)
        scores[model] = {
            k: [mask.sum(dtype="d"), (mask * loss).sum(dtype="d")] for k, mask in masks.items()
        }
    return scores


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    nets = Models()
    rays = sample_points(256)
    library = manifest(args.assets / "data/processed/route3-v2data-2026-11-20/A/manifest.json")
    cases = {r["code"]: r for r in json.loads(args.plan.read_text())}
    start = time.monotonic()
    with ThreadPoolExecutor(4) as pool:
        for idx, code in enumerate(args.clips):
            path = args.out / f"{code}.json"
            if path.exists():
                continue
            root = args.data / "more" / code
            rgb = images(root, TIMES)
            scenes = {p: Capture(root, p) for p in PRIORS}
            target = np.load(root / "target.npy", mmap_mode="r")
            ref = Reference(cases[code], root=args.assets, library=library)
            result = {}
            with np.load(args.data / "occlusion/motion" / code / "exposure.npz") as z:
                labels = dict(z)
            for i, j in enumerate(TIMES):
                flow = np.load(flow_path(args.flows, code, j), mmap_mode="r")
                evidence = {}
                for prior, scene in scenes.items():
                    bank, xy = observations(rgb, scene.q, scene.masks, j, flow, pool, positions=True)
                    base, x = nets.base(rgb[j], scene, j)
                    revised, logits = nets.query(base, x, bank)
                    evidence[prior] = (xy, logits[0], revised.use[0, 1], agreement(bank, logits)[0, 0])
                # Check signal and coordinate alignment against the original inputs.
                if idx == 0:
                    check = resize(ref.sensor(j)[0])
                    if np.abs(check.astype(int) - rgb[j]).max() > 1:
                        raise ValueError("Different sensor input")
                maps, sites = geometry(ref, j, rays, labels, i)
                result[str(j + 1)] = {}
                for prior in PRIORS:
                    pictures = read_frames(frame_path(args.frames, code, prior, j))
                    name = lambda k: str(ref.d[k])
                    result[str(j + 1)][prior] = {
                        "layers": layer_scores(pictures, target[j], {name(k): v for k, v in maps.items()}),
                        "source": {name(k): purity(loc, evidence[prior]) for k, loc in sites.items()},
                    }
            dump(path, {"kind": ref.row["kind"], "frames": result})
            print(idx + 1, code, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "assets", "plan", "flows", "frames", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--clips", nargs="+", default=codes(), choices=codes())
    run(parser.parse_args())
