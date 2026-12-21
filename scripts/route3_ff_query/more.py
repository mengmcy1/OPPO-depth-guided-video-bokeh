"""New 48x25 development clips. No actor/background from the old 27 or 200.

Independent label renderer: deterministic joint shutter / lens sampling
in linear radiance. Never uses predicted geometry or projected Gaussians.
"""

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from route3_ff_motion.camera_report import CODES
from route3_ff_motion.movies import H, W, load_assets
from route3_ff_motion.rack_atb import source
from route3_ff_motion.scene import manifest as assets
from route3_ff_optics.data import ROOT, dump
from torch.nn import functional as F

from src.ff_motion import linear
from src.ff_optical_gs import display

from .inputs import DEST, save
from .planes import manifest

MORE = DEST / "more"
COUNT = 25
RADIUS = 8.0
SEED = 20261220
GROUPS = ("translation", "pan", "front", "middle")


def plan():
    old = [json.loads((source(c) / "scene.json").read_text()) for c in CODES]
    used = {r[k] for r in old for k in ("fg", "bg")}
    historical = manifest()
    previous = {v["source_id"] for row in historical.values() for v in row["objects"]}
    previous.update(row["background_source_id"] for row in historical.values())
    train = json.loads((DEST / "proxy/train/assets.json").read_text())
    previous.update(train["actors"])
    previous.update(train["backgrounds"])
    fg, bg = assets()

    def eligible(v):
        return v["asset_id"] not in used and v["key"] not in previous

    actors = [r for r in fg["dev"] if eligible(r)]
    earlier = {
        v["bg"]
        for v in json.loads(
            (DEST.parent / "route3-ff-motion-2026-12-17/shutter/dev/index.json").read_text()
        )
    }
    back = [r for r in bg["dev"] if eligible(r) and r["asset_id"] not in earlier]
    if len(actors) != 48 or len(back) < 96:
        raise ValueError((len(actors), len(back)))
    rng = np.random.default_rng(SEED)
    rng.shuffle(actors)
    rng.shuffle(back)
    rows = []
    for i, item in enumerate(actors):
        kind = GROUPS[i % 4]
        sign = 1 if (i // 4) % 2 else -1
        speed = (3, 7, 11)[(i // 8) % 3]
        v = [sign * speed, float(rng.choice([-1.5, -0.75, 0.75, 1.5]))]
        vb = [-sign * 4, 1.0] if kind == "pan" else [0.0, 0.0]
        vx = ((i // 8) % 3) - 1
        t = np.clip((np.arange(COUNT) - 4) / 16, 0, 1)
        rows.append(
            {
                "code": f"take-{i:02}",
                "kind": kind,
                "seed": SEED + i,
                "fg": item["asset_id"],
                "bg": back[i]["asset_id"],
                "texture": back[i + 48]["path"] if kind in ["front", "middle"] else None,
                "texture_id": back[i + 48]["asset_id"] if kind in ["front", "middle"] else None,
                "velocity": v,
                "bg_velocity": vb,
                "extra_velocity": [float(vx), 0.0],
                "exposure": 0.55,
                "height": int(rng.integers(375, 545)),
                "ro": 0.0,
                "k": RADIUS,
                "t": (t * t * (3 - 2 * t)).tolist(),
                "extra_width": int(rng.choice([8, 12, 18, 25])),
                "extra_x": float(W // 2 + rng.uniform(-45, 45)),
                "extra_slope": float(rng.uniform(-0.32, 0.32)),
                "depth_extra": 1.75 if kind == "front" else 0.45,
            }
        )
    if len({r["fg"] for r in rows}) != 48:
        raise ValueError("Duplicate actor")
    return rows


def specs():
    return json.loads((MORE / "plan.json").read_text())


def extra(row, root=ROOT):
    texture = cv2.imread(str(root / row["texture"]))
    patch = linear(cv2.resize(texture, (W, H), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype("f") / 255)
    y, x = np.mgrid[:H, :W].astype("f")
    line = x - row["extra_x"] + row["extra_slope"] * (y - H / 2)
    if row["kind"] == "front":
        distance = np.minimum(abs(line), abs(line - 127.0))
        a = np.clip(0.5 + row["extra_width"] * 0.5 - distance, 0, 1)
    else:
        # A secondary surface behind the tracked subject. Slotted top edge.
        dx = line - 34 * np.sin(y / 64)
        a = np.clip(0.5 + np.minimum(dx, np.maximum(0.5 * y - 66.0, np.cos(x / 22.0) * 27.0)), 0, 1)
    return np.concatenate([patch * a[..., None], a[..., None]], -1)


def material(row, *, root=ROOT, library=None):
    fg, canvas, _ = load_assets(row, root=root, library=library)
    colors = [fg, np.dstack([canvas, np.ones_like(canvas[:, :, 0])])]
    depth = [1.0, 0.0]
    motion = [row["velocity"], row["bg_velocity"]]
    if row["kind"] in ("front", "middle"):
        pos = 0 if row["kind"] == "front" else 1
        colors.insert(pos, extra(row, root))
        depth.insert(pos, float(row["depth_extra"]))
        motion.insert(pos, row["extra_velocity"])
    return colors, depth, motion


def sample_points(n):
    # Deterministic scrambled Sobol lens area and a separate shutter dimension.
    v = torch.quasirandom.SobolEngine(3, scramble=True, seed=SEED).draw(n)
    r, theta = v[:, 0].sqrt(), 2 * math.pi * v[:, 1]
    return torch.stack([r * theta.cos(), r * theta.sin(), v[:, 2] - 0.5], 1).cuda()


class Reference:
    def __init__(self, row, *, root=ROOT, library=None):
        self.row = row
        colors, self.d, self.motion = material(row, root=root, library=library)
        self.colors = [
            torch.as_tensor(a, device="cuda").permute(2, 0, 1)[None].contiguous() for a in colors
        ]
        if not all(m.shape[1] == 4 for m in self.colors):
            raise ValueError(row)
        y, x = torch.meshgrid(torch.arange(H, device="cuda"), torch.arange(W, device="cuda"), indexing="ij")
        self.xy = torch.stack([x, y], 2).float()
        self.motion = torch.tensor(self.motion, device="cuda", dtype=torch.float32)

    def integrate(self, j, points, focus, *, chunk=16, track=False):
        total = 0
        alpha = 0
        for u in points.split(chunk):
            image = 0
            transmission = 1
            time_at = j - (COUNT - 1) / 2 + u[:, 2:3] * self.row["exposure"]
            for k, (tex, d) in enumerate(zip(self.colors, self.d, strict=True)):
                h, w = tex.shape[2:]
                # A finite-aperture ray and a point in exposure time intersect
                # all ordered layers at the same aperture and shutter sample.
                shift = RADIUS * u[:, :2] * (d - focus) - time_at * self.motion[k]
                grid = (
                    self.xy + shift[:, None, None, :] - self.xy.new_tensor([(W - 1) / 2, (H - 1) / 2])
                ) * self.xy.new_tensor([2.0 / w, 2.0 / h])
                value = F.grid_sample(
                    tex.expand(len(u), -1, -1, -1), grid, padding_mode="border", align_corners=False
                )
                image = image + transmission * value[:, :3]
                if track and d == 1.0:
                    alpha = alpha + (transmission * value[:, 3:]).sum(0)
                transmission = transmission * (1 - value[:, 3:])
            total = total + image.sum(0)
        rgb = (display(total / len(points)) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
        if track:
            return rgb, (alpha / len(points))[0].cpu().numpy()
        return rgb

    def sensor(self, j):
        shutter = torch.zeros((24, 3), device="cuda")
        shutter[:, 2] = (torch.arange(24, device="cuda") + 0.5) / 24 - 0.5
        return self.integrate(j, shutter, 1.0, track=True)

    def label(self, j, points):
        rgb = self.integrate(j, points, 1 - self.row["t"][j])
        return cv2.resize(rgb, (1024, 576), interpolation=cv2.INTER_AREA)


def write(path, frame):
    if path.exists() or not cv2.imwrite(str(path), frame[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        raise OSError(path)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    MORE.mkdir(exist_ok=True)
    path = MORE / "plan.json"
    if path.exists():
        assert specs() == plan()
    else:
        dump(path, plan())
    points = sample_points(args.samples)
    more = sample_points(4 * args.samples)
    t0 = time.monotonic()
    for i, row in enumerate(specs()[: args.limit]):
        out = MORE / row["code"]
        if (out / "complete.json").exists():
            if json.loads((out / "complete.json").read_text())["samples"] != args.samples:
                raise ValueError(row["code"])
            continue
        ref = Reference(row)
        (out / "input").mkdir(parents=True, exist_ok=True)
        targets = []
        masks = []
        changes = []
        areas = []
        with ThreadPoolExecutor(3) as pool:
            writes = []
            for j in range(COUNT):
                x, alpha = ref.sensor(j)
                path = out / f"input/{j + 1:05d}.png"
                if path.exists():
                    np.testing.assert_array_equal(cv2.imread(str(path))[:, :, ::-1], x)
                else:
                    writes.append(pool.submit(write, path, x))
                if j == 0:
                    # Only a single visible positive point is passed to the tracker.
                    b = cv2.distanceTransform((alpha > 0.95).astype("uint8"), cv2.DIST_L2, 5)
                    if b.max() <= 0:
                        raise ValueError(row)
                    click = list(map(int, np.unravel_index(b.argmax(), b.shape)[::-1]))
                areas.append(int((alpha > 0.5).sum()))
                masks.append(np.packbits(alpha > 0.5, axis=-1))
                target = ref.label(j, points)
                targets.append(target)
                if i < 4 and j in (0, 12, 24):
                    better = ref.label(j, more)
                    e = (better.astype("f") - target) / 255
                    changes.append(
                        {
                            "frame": j + 1,
                            "db": float(-10 * np.log10(max((e * e).mean(), 1.0e-14))),
                            "p999": float(np.quantile(abs(e), 0.999)),
                        }
                    )
            for task in writes:
                task.result()
        if min(areas) < 100:
            raise ValueError(row)
        for name, val in [("target", np.stack(targets)), ("masks", np.stack(masks))]:
            file = out / (name + ".npy")
            if file.exists():
                np.testing.assert_array_equal(np.load(file), val)
            else:
                save(file, val)
        if (out / "click.json").exists():
            assert json.loads((out / "click.json").read_text()) == click
        else:
            dump(out / "click.json", click)
        dump(
            out / "complete.json",
            {
                "frames": COUNT,
                "samples": args.samples,
                "pinhole_samples": 24,
                "areas": areas,
                "convergence": changes,
            },
        )
        print(i + 1, row["code"], row["kind"], round(time.monotonic() - t0, 2), changes, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int)
    p.add_argument("--samples", type=int, default=256)
    run(p.parse_args())
