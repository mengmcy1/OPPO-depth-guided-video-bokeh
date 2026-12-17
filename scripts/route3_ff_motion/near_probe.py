"""Occluder error budget on 44 development frames with known sharp layers.

All arms using hidden foreground, reference masks, scene parameters or
object ids are diagnostic. Only ATB and S32 are ordinary prediction runs.
Use the same correlated 384-ray reference used in the motion study.
"""

import argparse
import math
from collections import defaultdict

import cv2
import numpy as np
import torch
from route3_ff_atb import put
from route3_ff_controlled import RADIUS

from route3_ff_motion.movies import MOVIE, H, N, W, load_assets
from route3_ff_motion.scene import expose, shift
from route3_ff_motion.stability import HOME, PREVIOUS, read
from src.ff_alpha import distance
from src.ff_motion import byte, srgb

CODES = [f"sequence-{j:02}" for j in (3, 7, 11, 15)]
SIZE = (1024, 576)


def marginal(image, radius, n=384):
    """Accumulate the same bilinear pupil stencil as scene.blocked, ignoring cross-layer correlation."""
    side = math.ceil(radius) + 1
    k = np.zeros((2 * side + 1,) * 2, "f")
    for i in range(n // 2):
        r = math.sqrt((i + 0.5) / (n // 2)) * radius
        a = i * math.pi * (3 - math.sqrt(5))
        for s in (-1, 1):
            x, y = np.rint(32 * r * s * np.array([math.cos(a), math.sin(a)])) / 32
            u, v = math.floor(x), math.floor(y)
            dx, dy = x - u, y - v
            k[side + v : side + v + 2, side + u : side + u + 2] += np.outer([1 - dy, dy], [1 - dx, dx]) / n
    assert abs(float(k.sum()) - 1) < 2e-6
    return cv2.filter2D(image, -1, k, borderType=cv2.BORDER_REPLICATE)


def extend(image, invalid):
    _, labels = cv2.distanceTransformWithLabels(
        invalid.astype("uint8"), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    lut = np.zeros((labels.max() + 1, 3), "f")
    lut[labels[~invalid]] = image[~invalid]
    return lut[labels]


def common(a):
    return cv2.resize(a, SIZE, interpolation=cv2.INTER_AREA)


def areas(occ, behind):
    d = distance(occ > 0.5)
    edge = abs(d) <= 8
    return {
        "near_edge": edge,
        "over_subject": edge & (behind > 0.5),
        "over_far": edge & (behind < 0.02),
        "interior": d > 8,
        "outside": (d < 0) & edge,
        "inside": (d > 0) & edge,
        "full": np.ones_like(d, bool),
    }


def oracle(row, assets):
    fg, canvas, pole = assets
    df = np.array(row["velocity"])
    bg = canvas[80 : 80 + H, 192 : 192 + W].copy()
    assert max(map(abs, row["bg_velocity"])) == 0
    near = marginal(pole, row["ro"])
    far = marginal(bg, row["k"])
    a = pole[..., 3:]
    with np.load(MOVIE / row["code"] / "input/controls.npz") as f:
        pred = (f["q"].astype("f") / 255 - f["focus"].astype("f")[:, None, None]) * RADIUS
    for j in range(N):
        obj = shift(fg, df, j - (N - 1) / 2)
        sharp, _, mean = expose(obj, bg, df * row["fraction"], (0, 0), 0)
        raw = byte(srgb(pole[..., :3] + (1 - a) * sharp))
        with np.load(MOVIE / row["code"] / f"frames/{j:03}.npz") as z:
            np.testing.assert_array_equal(raw, z["raw"])
            truth = common(z["ref"])
            background = z["ids"] == 0
        rn = max(0.0, float(np.median(pred[j][a[..., 0] >= 0.99])))
        rf = max(0.0, float(-np.median(pred[j][background])))
        est_near = marginal(pole, rn)
        far_est = marginal(bg, rf)
        clear = mean[..., :3] + (1 - mean[..., 3:]) * far
        clear_est = mean[..., :3] + (1 - mean[..., 3:]) * far_est
        # Restore the unobserved integrated color from the closest visible part.
        fill = extend(clear, a[..., 0] > 0)

        def compose(n, b):
            return common(byte(srgb(n[..., :3] + (1 - n[..., 3:]) * b)))

        planes = {
            "separate": compose(near, clear),
            "estimated_near": compose(est_near, clear),
            "estimated_far": compose(near, clear_est),
            "estimated_both": compose(est_near, clear_est),
            "extrapolated": compose(near, fill),
            "sharp_behind": compose(near, sharp),
        }
        yield j, truth, planes, areas(a[..., 0], mean[..., 3]), [rn, rf]


def metrics(truth, views, masks):
    result = {}
    for name, zone in masks.items():
        weights = common(zone.astype("f"))
        result[name] = [3 * weights.sum(dtype="d")]
    for img in views.values():
        e = np.square((img.astype("f") - truth) / 255).sum(2)
        for name, zone in masks.items():
            result[name].append((e * common(zone.astype("f"))).sum(dtype="d"))
    return result


def psnr(zones, keys):
    return {
        area: {
            k: float(10 * np.log10(row[0] / s)) if min(row[0], s) > 0 else None
            for k, s in zip(keys, row[1:], strict=True)
        }
        for area, row in zones.items()
    }


def display(code, views, stage):
    col = round(read(MOVIE / code / "scene.json")["pole_x"] * 0.8)
    crop = np.hstack([v[110:466, col - 40 : col + 41] for v in views.values()])
    name = HOME / "pole" / f"{code}-{stage}.png"
    if not name.exists():
        assert cv2.imwrite(str(name), crop[:, :, ::-1])


def actual(code, renderer):
    from route3_ff_motion.camera import Clip

    clip = Clip(code)
    row = read(clip.root / "scene.json")
    bins = np.rint(255 * (0.56 + np.array([-row["k"], 0, row["ro"]]) / RADIUS)).astype("uint8")
    for j in range(clip.n):
        x, m, q, fd, pair = clip.frame(j)
        with np.load(clip.root / f"frames/{j:03}.npz") as f:
            true_q = common(bins[f["ids"]].astype("f") / 255)
            ids = common((f["ids"] == 2).astype("f")) >= 0.5
            truth = common(f["ref"])

        def render(d, z, x=x, m=m, pair=pair):
            return renderer(
                x, None, None, m, d, z, adjacent=pair, strength=clip.strength, samples=32, scheme="split"
            )["adaptive"]

        views = {
            "ATB": cv2.imread(str(clip.source / f"atb/{j + 1:05}.png"))[:, :, ::-1],
            "S32": render(q, fd),
            "given_depth": render(true_q, 0.56),
        }
        yield j, truth, views, ids


@torch.inference_mode()
def run(stage):
    folder = HOME / "pole"
    folder.mkdir(parents=True, exist_ok=True)
    if stage == "observed":
        from route3_ff_motion.camera import NETS
        from route3_ff_motion.render import Render

        renderer = Render(
            HOME / "raster",
            {**NETS, "weights": PREVIOUS / "matched/net.pt"},
            ("adaptive",),
            device_controls=True,
            prune=True,
        )
    for code in CODES:
        dest = folder / f"{code}-{stage}.json"
        if dest.exists():
            continue
        row = read(MOVIE / code / "scene.json")
        if stage == "oracle":
            stream = oracle(row, load_assets(row))
        else:
            stream = actual(code, renderer)
        totals = defaultdict(float)
        detail = []
        for j, truth, views, *more in stream:
            path = folder / f"{code}-{j:02}.npz"
            if stage == "oracle":
                masks, radii = more
                # Save only a narrow strip of the Boolean support and the common areas.
                left = round(row["pole_x"]) - 72
                if not path.exists():
                    np.savez_compressed(
                        path, **{k: v[:, left : left + 144] for k, v in masks.items() if k != "full"}
                    )
            else:
                left = round(row["pole_x"]) - 72
                masks = {"full": np.ones((H, W), bool)}
                with np.load(path) as tmp:
                    for k in tmp.files:
                        masks[k] = np.pad(tmp[k], ((0, 0), (left, W - 144 - left)))
                radii = None
            if j == 5:
                display(code, {"ref": truth, **views}, stage)
            values = metrics(truth, views, masks)
            detail.append({"radii": radii, "sse": values})
            for k, z in values.items():
                totals[k] += np.asarray(z, dtype="d")
        assert len(detail) == N
        output = {
            "arms": list(views),
            "true": [row["ro"], row["k"]],
            "psnr": psnr(totals, views),
            "sse": {k: v.tolist() for k, v in totals.items()},
            "frames": detail,
        }
        put(dest, output)
        print(code, stage, np.round(list(output["psnr"]["near_edge"].values()), 3), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["oracle", "observed"])
    args = p.parse_args()
    cv2.setNumThreads(1)
    run(args.stage)
