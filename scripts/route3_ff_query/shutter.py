"""One camera, two integrals: a larger lens and a longer shutter, together or one after the other.

A cut-out moves in front of a panned photograph, filmed with an almost closed shutter. The
reference integrates lens and a 180 degree shutter over the same samples. Depth and track are
given to every method, so only the way the picture is formed differs.

joint     every sample moves both layers by their own flow and by its place on the lens
joint_gs  the same with Gaussians
after     our lens first, then a blur along the visible flow, as an editor would add it
matte     our lens first, then the finished picture cut with the matte, filled behind, both parts blurred
atb, atb_matte  the same two on the output of Any-to-Bokeh
still     our lens without the shutter
"""

import argparse
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from src.aperture_renderer import srgb_to_linear
from src.ff_alpha import distance as signed_distance
from src.ff_background_store import agreement, pixels
from src.ff_disparity import RADIUS as CONTROL
from src.ff_gap_fill import far_side
from src.ff_layer_motion import continued
from src.ff_optical_gs import bounded_sheet, display, project
from src.ff_query_flow import raw_flow
from src.ff_query_inference import RADIUS
from src.ff_video_io import dump
from src.ff_video_models import load_raft
from src.ff_video_priors import lens_profile

from .current_video import built
from .order_scene import RES, Stage, byte, library, samples
from .stats import read

FRAMES, OPEN, SHUT = (4, 8, 12, 16, 20), 0.5, 0.02
SHOTS = {"subject": 0.0, "scenery": 1.0}


class Pair(Stage):
    """The cut-out and the photograph of an order_scene clip, without the posts."""

    def __init__(self, row, root, lib):
        super().__init__(row, root, lib)
        self.items, self.posts = [], []

    def shoot(self, j, points, amount, radius, exposure):
        self.row = self.row | dict(exposure=exposure)
        total = 0.0
        for p in points.split(12):
            actor, _, back, _ = self.project(j, p, amount, radius)
            total = total + torch.cat([actor[:, :3] + (1 - actor[:, 3:]) * back, actor[:, 3:]], 1).sum(0)
        total = total / len(points)
        return total[:3], total[3]


def small(im):
    return cv2.resize(im, RES, interpolation=cv2.INTER_AREA)


def splat(texture, offset):
    """Bilinear forward splat of c x h x w by a field of offsets, normalised. Second value: covered."""
    c, h, w = texture.shape
    y, x = torch.meshgrid(torch.arange(h, device=texture.device), torch.arange(w, device=texture.device), indexing="ij")
    px, py = x + offset[0], y + offset[1]
    ax, ay, val = px.floor(), py.floor(), torch.cat([texture, torch.ones_like(texture[:1])]).view(c + 1, -1)
    acc = texture.new_zeros(c + 1, h * w)
    for i in (0, 1):
        for k in (0, 1):
            xx, yy = ax + i, ay + k
            wt = (1 - (px - xx).abs()) * (1 - (py - yy).abs()) * ((xx >= 0) & (yy >= 0) & (xx < w) & (yy < h))
            acc.index_add_(1, (xx.clamp(0, w - 1) + w * yy.clamp(0, h - 1)).long().flatten(), val * wt.flatten())
    acc = acc.view(c + 1, h, w)
    return acc[:c] / acc[c:].clamp_min(1e-6), acc[c:] > 1e-3


def pulled(texture, offset):
    h, w = texture.shape[-2:]
    y, x = torch.meshgrid(torch.arange(h, device=texture.device), torch.arange(w, device=texture.device), indexing="ij")
    grid = torch.stack([(x - offset[0] + 0.5) * 2 / w - 1, (y - offset[1] + 0.5) * 2 / h - 1], -1)
    return F.grid_sample(texture[None], grid[None], align_corners=False, padding_mode="border")[0]


def velocities(rgb, j, raft, distance):
    """Pixels per frame of the subject and of the scenery, each continued below the other."""
    cuda = lambda v: torch.as_tensor(v.copy(), device="cuda").permute(2, 0, 1).float() / 255
    uv, flows = pixels(*rgb.shape[1:3], "cuda"), raw_flow(*raft, rgb[j], rgb[[j + 1, j - 1]])
    trust = torch.stack([agreement(cuda(rgb[j]), cuda(rgb[k]), f.double(), b.double(), uv) for k, (f, b) in zip((j + 1, j - 1), flows)]).float()
    ahead, back = (v[0].permute(2, 0, 1).float() for v in flows)
    total = trust.sum(0).clamp_min(1e-3)
    move, sure = ((trust[0] * ahead - trust[1] * back) / total)[None], (total / 2).clamp(0, 1)[None, None]
    own = continued(move, sure * (distance > 3), (9, 27, 81, 243))[0][0]
    rear = continued(move, sure * (distance < -4), (9, 27, 81, 243))[0][0]
    return own, rear


def integrate(scene, points, focus, radius, own, rear, gaussians):
    """Mean over lens and shutter of the two layers, each sample at its own place and time."""
    front, back = scene.d[0]
    colour, (ground, depth) = torch.cat([scene.fg, scene.alpha], 1)[0], far_side(scene.bg[0], back, reach=24)
    sheets = [bounded_sheet(d, p, "adaptive") for d, p in zip((front, back), scene.gs[0].reshape(2, 6, *front.shape))] if gaussians else None
    w, total = front.shape[1], 0.0
    for px, py, t in points.tolist():
        lens = front.new_tensor([px, py]) * radius
        moves = [lens[:, None, None] * (focus - d) + OPEN * t * v for d, v in ((front, own), (back, rear))]
        holes = [pulled(colour, moves[0]), pulled(ground, lens[:, None, None] * (focus - depth) + OPEN * t * rear)]
        out = []
        for i, tex in enumerate((colour, scene.bg[0])):
            if gaussians:
                sheet = sheets[i]
                xyz = sheet[0].clone()
                xyz[:, :2] += (OPEN * t * (own, rear)[i]).flatten(1).T / w * xyz[:, 2:]
                got = project((xyz, *sheet[1:]), tex, lens[None], front.new_tensor([focus]), holes[i][None])[0]
            else:
                got, covered = splat(tex, moves[i])
                got = torch.where(covered, got, holes[i])
            out.append(got)
        total = total + out[0][:3] + (1 - out[0][3:4].clamp(0, 1)) * out[1][:3]
    return total / len(points)


def along(image, velocity, n=17):
    """A blur of linear light along the visible flow."""
    return sum(pulled(image, velocity * OPEN * t) for t in torch.linspace(-0.5, 0.5, n).tolist()) / n


def cut(image, alpha, own, rear):
    """The strongest 2D way: cut the finished picture with the matte, fill in behind, blur both parts along their own motion."""
    hole = cv2.dilate((alpha > 0.02).byte().cpu().numpy(), np.ones((9, 9), "u1"))
    shown = (display(image).clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
    filled = torch.as_tensor(cv2.inpaint(shown[:, :, ::-1].copy(), hole, 5, cv2.INPAINT_TELEA)[:, :, ::-1].copy(), device="cuda").permute(2, 0, 1).float() / 255
    front = along(torch.cat([image * alpha, alpha[None]]), own)
    return front[:3] + (1 - front[3:]) * along(srgb_to_linear(filled), rear)


@torch.inference_mode()
def make(args, row, lib):
    """Input clip, given controls and the reference pictures."""
    folder = args.out / row["code"]
    if (folder / "truth.npz").exists():
        return folder
    (folder / "input").mkdir(parents=True, exist_ok=True)
    stage, points, masks, truth = Pair(row, args.assets, lib), samples(768).cuda(), [], {}
    still = points[:16] * points.new_tensor([0, 0, 1.0])
    for j in range(25):
        image, alpha = stage.shoot(j, still, 0.0, 0.0, SHUT)
        cv2.imwrite(str(folder / f"input/{j + 1:05}.png"), byte(image)[:, :, ::-1])
        masks.append((alpha > 0.5).cpu().numpy())
        if j in FRAMES:
            for n, amount in SHOTS.items():
                rgb, soft = stage.shoot(j, points, amount, 8.0, OPEN)
                truth[f"{n}-{j}"] = small(byte(rgb))
                band = (soft > 0.01) & (soft < 0.99)
                truth[f"{n}-{j}-rim"] = small(band.cpu().numpy().astype("f")) > 0.5
    masks = np.stack(masks)
    q = np.where(masks, 200, 90).astype("u1")
    np.savez_compressed(folder / "controls.npz", q=q, masks=masks)
    np.savez_compressed(folder / "truth.npz", **truth)
    return folder


def inputs(folder):
    return np.stack([small(cv2.imread(str(folder / f"input/{j:05}.png"))[:, :, ::-1]) for j in range(1, 26)])


@torch.inference_mode()
def atb(args, rows, lib):
    from .atb_static import predictor

    pipe, run_clip = predictor(args)
    for row in rows:
        folder = make(args, row, lib)
        with np.load(folder / "controls.npz") as z:
            profile, near, _ = lens_profile(z["q"], z["masks"])
        for n, amount in SHOTS.items():
            if (folder / f"atb-{n}.npy").exists():
                continue
            torch.manual_seed(0)
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                got, _ = run_clip(pipe, Path(tmp), sorted((folder / "input").glob("*.png")), profile, np.clip(near - amount * RADIUS / (0.8 * CONTROL), 0, 1), [16.0] * 25, 4, 2, range(1, 26))
            np.save(folder / f"atb-{n}.npy", np.stack([got[j] for j in range(1, 26)]))
            print(row["code"], n, flush=True)


@torch.inference_mode()
def score(args, rows, lib):
    raft, points = load_raft(), samples(64, seed=5).cuda()
    for row in rows:
        folder = make(args, row, lib)
        rgb = inputs(folder)
        with np.load(folder / "controls.npz") as z:
            q, masks = z["q"], z["masks"]
        with np.load(folder / "truth.npz") as z:
            truth = dict(z)
        out, show = {}, {}
        for j, scene, _, _ in built(args, rgb, q, masks, False):
            if j not in FRAMES:
                continue
            distance = torch.as_tensor(signed_distance(cv2.resize(masks[j].astype("u1"), RES, interpolation=cv2.INTER_NEAREST_EXACT) > 0), device="cuda").float()[None, None]
            own, rear = velocities(rgb, j, raft, distance)
            seen = torch.where(scene.alpha[0] > 0.5, own, rear)
            for n, amount in SHOTS.items():
                go = lambda p, g=False: integrate(scene, p, 1.0 - amount, RADIUS, own, rear, g)
                lens = go(points * points.new_tensor([1, 1, 0.0]))
                got = dict(joint=go(points), joint_gs=go(points, True), after=along(lens, seen), matte=cut(lens, scene.alpha[0, 0], own, rear), still=lens)
                path = folder / f"atb-{n}.npy"
                if path.exists():
                    other = srgb_to_linear(torch.as_tensor(np.load(path, mmap_mode="r")[j].copy(), device="cuda").permute(2, 0, 1).float() / 255)
                    got |= dict(atb=along(other, seen), atb_matte=cut(other, scene.alpha[0, 0], own, rear))
                ref, rim = torch.as_tensor(truth[f"{n}-{j}"].copy(), device="cuda").permute(2, 0, 1).float() / 255, torch.as_tensor(truth[f"{n}-{j}-rim"], device="cuda")
                for a, im in got.items():
                    e = (display(im) - ref).square().mean(0)
                    v = out.setdefault(a, {}).setdefault(n, {"full": [0.0, 0.0], "rim": [0.0, 0.0]})
                    v["full"] = [v["full"][0] + e.numel(), v["full"][1] + float(e.sum())]
                    v["rim"] = [v["rim"][0] + float(rim.sum()), v["rim"][1] + float(e[rim].sum())]
                    if j == 12:
                        show[f"{n}-{a}"] = (display(im).clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
        dump(folder / "scores.json", out)
        np.savez_compressed(folder / "show.npz", **show)
        print(row["code"], {n: {a: round(-10 * np.log10(v[n]["rim"][1] / v[n]["rim"][0]), 2) for a, v in out.items()} for n in SHOTS}, flush=True)


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    c.add_argument("action", choices=("atb", "score"))
    for k in ("order", "assets", "out", "repo", "tree", "checkpoint", "svd"):
        c.add_argument("--" + k, type=Path)
    c.add_argument("--clips", type=int, default=12)
    c.add_argument("--start", type=int, default=0)
    c.add_argument("--step", type=int, default=1)
    a = c.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    plan = read(a.order / "plan.json")[: a.clips][a.start :: a.step]
    (atb if a.action == "atb" else score)(a, plan, library(a.assets))
