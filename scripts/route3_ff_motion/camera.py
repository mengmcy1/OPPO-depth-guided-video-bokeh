"""Inspect camera coordinates and the contribution of each front-end component.

Uses cached inputs as read-only observations. Scores are computed on the fly.
The 27 development videos, not any independent test assets, are accessible.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_atb import put
from route3_ff_controlled import RADIUS
from route3_ff_model import encode, load_frozen, load_layers, window
from route3_ff_video import DEFAULT
from route3_ovg_data import neighbors, srgb_to_linear

from route3_ff_motion.movie_render import WEIGHTS
from route3_ff_motion.render import Render
from route3_ff_motion.reveal import CATEGORIES, KEYS, RUN, SHAPE, TILTED, files
from route3_ff_motion.reveal import HOME as REVEAL
from src.ff_alpha import distance
from src.ff_detail import window_intrinsics
from src.ff_subject import distance_at, pair

HOME = RUN.parent / "route3-ff-camera-2026-12-17"
ROI = (0, 112, 512, 288)
NETS = {**WEIGHTS, "shutter": RUN / "shutter/plates/fit/net.pt"}
EXAMPLES = {
    "dog": (14, 24, 33, 34, 35),
    "goat": (18, 27),
    "swan": (16, 22, 23),
    "libby": (27,),
    "horse": (13,),
    "sequence-05": (6,),
    "tilt-10": (6,),
    "sequence-10": (6,),
}
METHODS = ("old", "fixed", "identity", "plane")


def read(p):
    return json.loads(Path(p).read_text())


def arrays(folder, idx):
    return np.load(folder / f"{idx:06d}.npy")


def camera_inputs(folder, row):
    start, stop = row["start"], row["end"]
    with np.load(folder / f"prior-{start:06d}.npz") as z:
        priors = dict(z)
    images = [srgb_to_linear(arrays(folder, i).astype("f") / 255.0) for i in range(start, stop)]
    assert len(images) == len(priors["pose"])
    old = np.repeat(np.median(priors["predicted_K"], axis=0)[None], len(images), axis=0)
    new = window_intrinsics(priors["predicted_K"], row["native_shape"], images[0].shape[:2])
    return images, priors, old, new


def project_rel(pixel, depth, ref, other, k):
    ray = pixel @ np.linalg.inv(k).T
    rel = np.linalg.inv(other) @ ref
    point = (ray * depth[:, None]) @ rel[:3, :3].T + rel[:3, 3]
    dest = point @ k.T
    return dest[:, :2] / np.maximum(dest[:, 2:], 1.0e-7)


def reprojection(da, i, k0, k1):
    # Compare the *same DA3 rays* in the 720p observation coordinate convention.
    # This measures the change in reprojection, not a ground-truth error.
    y, x = np.mgrid[116:400:8, 4:512:8]
    ok = da["confidence"][i, y, x] > 0
    depth = da["depth"][i, y, x][ok].astype("d")
    pixels = np.column_stack([x[ok] + 0.5, y[ok] + 0.5, np.ones(len(depth))])
    poses = da["pose"].astype("d")
    diff = []
    for j in neighbors(i, len(poses)):
        a, b = [project_rel(pixels, depth, poses[i], poses[j], k[i].astype("d")) for k in (k0, k1)]
        valid = ((np.minimum(a, b) > [0.0, 112.0]) & (np.maximum(a, b) < [512.0, 400.0])).all(1)
        diff.append(np.linalg.norm((a - b)[valid] * 2.5, axis=1))
    return np.concatenate(diff)


def geometry(net, images, da, i, k, reset=False):
    f, t, head = net
    record = window(images, da, i, k)
    if reset:
        # Do not re-estimate DA3 depth or change the chosen source images.
        record["neighbor_pose"] = record["pose"][:, None].expand_as(record["neighbor_pose"])
    feature, z, tears = encode(f, t, record)
    pred = head(feature)

    def cpu(y):
        return y[0].cpu().numpy()

    return {
        "K": k[i],
        "z": cpu(pred["front"]),
        "z2": cpu(pred["rear"]),
        "prob": cpu(pred["prob"]),
        "tears": cpu(tears > 0.5),
        "base": cpu(z),
        "rear": cpu(pred["color"].permute(0, 2, 3, 1)),
    }


def plain(rgb):
    # Null control for inherited geometry. Still uses VDA, the tracked mask
    # and the same learned shutter heads. No DA3 fields or intrinsics.
    h, w = rgb.shape[:2]
    z = np.ones((h, w), "f")
    return {
        "z": z,
        "z2": z,
        "base": z,
        "prob": np.zeros_like(z),
        "tears": np.zeros((4, h, w), bool),
        "rear": rgb,
        "K": np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], "f"),
    }


def geom_error(a, b):
    sl = np.s_[112:400]
    return {
        "log_z": float(np.abs(np.log(a["z"][sl] / b["z"][sl])).mean()),
        "log_ratio": float(np.abs(np.log((a["z2"][sl] / a["z"][sl]) / (b["z2"][sl] / b["z"][sl]))).mean()),
        "color": float(abs(a["rear"][sl] - b["rear"][sl]).mean()),
        "tear": float((a["tears"][:, sl] != b["tears"][:, sl]).mean()),
    }


class Clip:
    def __init__(self, code):
        self.code = code
        self.root, self.source, _, _ = files(code)
        self.synthetic = code in KEYS or code in TILTED
        self.masks = np.load(self.root / "track.npz")["masks"]
        self.n = len(self.masks)
        self.q = None
        with np.load(self.source / "input/controls.npz") as z:
            self.q = z["q"].astype("f") / 255.0
            self.focus = z["focus"]
        assert self.n == len(self.q) == len(self.focus)
        if self.synthetic:
            self.masks = np.stack(
                [
                    cv2.resize(m.astype("uint8"), SHAPE, interpolation=cv2.INTER_NEAREST_EXACT) > 0
                    for m in self.masks
                ]
            )
            self.q = np.stack([cv2.resize(plane, SHAPE, interpolation=cv2.INTER_AREA) for plane in self.q])
        self.strength = RADIUS * self.q.shape[2] / 1280
        self.dist = distance_at(self.masks)
        self.rows = read(self.root / "prior.json")
        assert not any("seam" in r for r in self.rows)

    def frame(self, j):
        bgr = cv2.imread(str(self.source / "input" / f"{j + 1:05d}.png"))
        return bgr, self.masks[j], self.q[j], float(self.focus[j]), pair(self.masks, j, self.dist)

    def old(self, j):
        with np.load(self.root / "gaussians" / f"{j:06d}.npz") as z:
            return dict(z)

    def score(self, imgs, i):
        assert self.synthetic
        with np.load(self.root / "frames" / f"{i:03}.npz") as ref:
            truth = cv2.resize(ref["ref"], SHAPE, interpolation=cv2.INTER_AREA)
            edge = cv2.resize(
                (abs(distance(ref["subject"].astype("f") > 0.5)) <= 4).astype("f"),
                SHAPE,
                interpolation=cv2.INTER_AREA,
            )

        def metrics(x):
            e = ((x.astype("f") - truth) / 255.0) ** 2
            return [
                e.size,
                float(e.sum(dtype="float64")),
                3 * float(edge.sum(dtype="float64")),
                float((e * edge[..., None]).sum(dtype="float64")),
            ]

        return {k: metrics(v) for k, v in imgs.items()}

    def reference(self, i, key="adaptive"):
        if self.synthetic:
            with np.load(self.root / "joint-vda-576" / f"{i:03}.npz") as f:
                return f[key]
        source = REVEAL / "cli" / self.code / "base/frames" / f"{i + 1:05}.png"
        if source.is_file():
            return cv2.imread(str(source))[:, :, ::-1]
        if self.code == "horse":
            return np.load(self.root / "joint-horse" / f"{i:03}.npz")[key]
        return np.load(RUN / "evidence" / self.code / f"{i + 1:03}.npz")[key]


def image_delta(a, b):
    err = cv2.absdiff(a, b)
    return [float(err.mean()), int(err.max()), int((err > 1).sum()), int((err > 5).sum()), int(err.size)]


def run_clip(code, models, gs, tag, arms, frames=None):
    clip = Clip(code)
    folder = HOME / tag / code
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "summary.json").exists():
        return read(folder / "summary.json")
    stats = []
    shifts = []
    for row in clip.rows:
        start, end = row["start"], row["end"]
        ids = [j for j in range(start, end) if frames is None or j + 1 in frames]
        if not ids:
            continue
        images, da, k0, k1 = camera_inputs(clip.root / "inputs", row)
        for idx in ids:
            bgr, m, q, focus, adj = clip.frame(idx)
            i = idx - start
            small = images[i]
            shifts.append(reprojection(da, i, k0, k1))
            geo = {}
            if "old" in arms:
                geo["old"] = clip.old(idx)
                np.testing.assert_allclose(geo["old"]["K"], k0[i])
            geo["fixed"] = geometry(models, images, da, i, k1)
            if "identity" in arms:
                geo["identity"] = geometry(models, images, da, i, k1, True)
            if "plane" in arms:
                geo["plane"] = plain(small)
            rendered = {}
            rec = {"j": idx + 1, "k_fixed": k1[i].tolist(), "k_old": k0[i].tolist()}
            if "old" in arms:
                rec["coordinate_delta"] = geom_error(geo["old"], geo["fixed"])
            if "identity" in arms:
                rec["pose_delta"] = geom_error(geo["fixed"], geo["identity"])
            for key in arms:
                params = (bgr, small, geo[key], m, q, focus)
                opts = {"strength": clip.strength, "adjacent": adj}
                if idx == ids[0]:
                    test = gs(*params, **opts, stop=float("inf"))
                    for v in test.values():
                        np.testing.assert_array_equal(
                            v, cv2.resize(bgr, m.shape[::-1], interpolation=cv2.INTER_AREA)[:, :, ::-1]
                        )
                z = gs(*params, **opts)
                rendered[key] = z["adaptive"]
                if "base" in z:
                    rendered[key + "-A"] = z["base"]
            old = clip.reference(idx)
            if "old" in arms and (clip.synthetic or code in CATEGORIES["old"][:4]):
                np.testing.assert_array_equal(rendered["old"], old)
            rendered["old"] = old
            if clip.synthetic:
                rendered["old-A"] = clip.reference(idx, "base")
                rec["loss"] = clip.score(rendered, idx)
            rec["change"] = {k: image_delta(x, rendered["fixed"]) for k, x in rendered.items() if k != "fixed"}
            if idx + 1 in EXAMPLES.get(code, ()):
                dest = folder / f"{idx + 1:03}.npz"
                if not dest.exists():
                    np.savez_compressed(dest, **rendered)
            stats.append(rec)
    assert len(stats) == (len(frames) if frames is not None else clip.n)
    put(folder / "frames.json", stats)
    sh = np.concatenate(shifts)
    summary = {
        "n": len(stats),
        "n_reprojected": len(sh),
        "reprojected_px720": np.percentile(sh, [50, 90, 99]).tolist() if len(sh) else None,
    }
    for kind in ["coordinate_delta", "pose_delta"]:
        if kind in stats[0]:
            summary[kind] = {k: float(np.mean([v[kind][k] for v in stats])) for k in stats[0][kind]}
    if clip.synthetic:
        summary["sse"] = {k: np.sum([v["loss"][k] for v in stats], 0).tolist() for k in stats[0]["loss"]}
        summary["psnr"] = {
            k: [float(10 * np.log10(p / q)), float(10 * np.log10(r / s))]
            for k, (p, q, r, s) in summary["sse"].items()
        }
    summary["change"] = {}
    for key in stats[0]["change"]:
        d = np.array([a["change"][key] for a in stats])
        summary["change"][key] = [
            float(d[:, 0].mean()),
            int(d[:, 1].max()),
            *d[:, 2:].sum(0).astype(int).tolist(),
        ]
    put(folder / "summary.json", summary)
    return summary


def nets():
    return (*load_frozen(), load_layers(DEFAULT / "layers-v3/step-2400.pt"))


@torch.inference_mode()
def main(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    start = time.monotonic()
    models = nets()
    gs = Render(RUN / "kernel", NETS, ("base", "adaptive"), device_controls=True, prune=True)
    items = ["dog", "sequence-05", "tilt-10"] if args.scope == "pilot" else CATEGORIES[args.scope]
    for code in items[args.start : args.stop]:
        frames = [34 if code == "dog" else 6] if args.scope == "pilot" else None
        summary = run_clip(code, models, gs, args.tag, args.arms, frames)
        print(
            code,
            round(time.monotonic() - start, 1),
            summary.get("psnr", {}),
            summary["change"]["old"],
            flush=True,
        )
    print("done", time.monotonic() - start, gs.fast.fallbacks, torch.cuda.max_memory_reserved() / 2**30)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("scope", choices=["pilot", *CATEGORIES])
    p.add_argument("tag")
    p.add_argument("--arms", nargs="+", choices=METHODS, default=METHODS)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int)
    main(p.parse_args())
