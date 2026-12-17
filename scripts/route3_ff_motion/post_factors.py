"""Decompose the registered pillar error across four binary input switches.

Registration comes from the earlier 720p review; the synthetic hybrid
frames are diagnostics, never model inputs for the normal rendering path.
"""

import itertools
import math
import time

import cv2
import numpy as np
import torch
from route3_ff_atb import OUT, put

from route3_ff_motion.camera import NETS, Clip
from route3_ff_motion.camera_report import tidy
from route3_ff_motion.render import Render
from route3_ff_motion.stability import PREVIOUS, read

DEST = PREVIOUS.parent / "route3-ff-post-2026-12-17"
NAMES = ("image", "defocus", "subject", "position")
METHODS = ("base", "plain", "projected", "low", "adaptive")
ZONES = {"centre": slice(13, 28), "left": slice(13), "right": slice(28, None), "band": slice(None)}
TIMES = {"all": slice(None), "selected": slice(3, 5)}
COORDS = read(OUT / "post-align.json")["frames"]


def simulator(methods=METHODS):
    return Render(
        DEST / "kernel",
        {**NETS, "weights": PREVIOUS / "matched/net.pt"},
        methods,
        device_controls=True,
        prune=True,
        compact=True,
    )


def translated(values, point, reference):
    if point == reference:
        return values
    dy, dx = reference[2] - point[2], reference[1] - point[1]
    rgb, mask, q, f, (lo, hi, step) = values

    def offset(z):
        # The seam is >300 px from the registered crop. No interpolation.
        return np.roll(z, (dy, dx), (0, 1))

    return offset(rgb), offset(mask), offset(q), f, (offset(lo), offset(hi), step)


def crop(x, point, pad=0):
    _, u, v, _ = point
    return x[v - pad : v + 85 + pad, u - 20 - pad : u + 21 + pad].copy()


def luma(x):
    return cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype("d")


def optical(rgb, radius):
    """Pixel-integrated uniform disk in linear light, no predicted geometry."""
    v = np.arange(-radius, radius + 1, dtype=float)
    u = v[:, None] + (np.arange(12) - 5.5) / 12
    kernel = (u[:, None, :, None] ** 2 + u[None, :, None, :] ** 2 <= radius**2).mean((2, 3))
    x = rgb.astype(float) / 255
    linear = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    y = cv2.filter2D(linear, -1, kernel / kernel.sum()).clip(0, 1)
    y = np.where(y <= 0.0031308, 12.92 * y, 1.055 * y ** (1 / 2.4) - 0.055)
    return (y * 255 + 0.5).astype("uint8")


def controls(clip, point):
    j = point[0]
    image, _, _, _, _ = clip.frame(j - 1)
    rgb = image[:, :, ::-1]
    row = {"raw": crop(rgb, point)}
    author = cv2.imread(str(clip.source / f"atb/{j:05}.png"))
    row["ATB"] = crop(cv2.resize(author, (1280, 720), interpolation=cv2.INTER_CUBIC)[:, :, ::-1], point)
    for r in (2, 3, 4, 5, 6):
        row[f"disk{r}"] = optical(crop(rgb, point, 10), r)[10:-10, 10:-10]
    return row


def factor(net, clip, points, field):
    archive = DEST / f"exchange-{points[0][0]:02}.npz"
    if archive.exists():
        return
    rows = []
    for bits in range(16):
        k = bits >> 3
        a, b = (translated(v, p, points[k]) for v, p in zip(field, points, strict=True))
        inputs = (a, b)
        raw = inputs[bits & 1][0]
        q, f = inputs[(bits >> 1) & 1][2:4]
        m, adj = inputs[(bits >> 2) & 1][1::3]
        result = net(raw, None, None, m, q, f, adjacent=adj, strength=clip.strength, samples=32, scheme="split")
        u = {key: crop(z, points[k]) for key, z in result.items()}
        u["raw"] = crop(raw[:, :, ::-1], points[k])
        if bits in (0, 15) and 26 <= points[k][0] <= 28:
            j, x, y, _ = points[k]
            with np.load(PREVIOUS / f"show/libby-{j:03}.npz") as s:
                top, left, _, _ = s["box"]
                for key, old in (("raw", "raw"), ("adaptive", "S32")):
                    np.testing.assert_array_equal(
                        u[key], s[old][y - top : y - top + 85, x - left - 20 : x - left + 21]
                    )
        rows.append(u)
    with archive.open("xb") as fp:
        np.savez_compressed(fp, **{k: np.stack([z[k] for z in rows]) for k in rows[0]})


def decompose(x):
    changes = np.zeros((4, *x.shape[1:]), dtype="d")
    for perm in itertools.permutations(range(4)):
        bits = 0
        for i in perm:
            new = bits | (1 << i)
            changes[i] += x[new] - x[bits]
            bits = new
    changes /= math.factorial(4)
    np.testing.assert_allclose(changes.sum(0), x[-1] - x[0], rtol=0, atol=1e-10)
    return changes


def breakdown(rows):
    out = {}
    for k in METHODS:
        diff = np.stack([row[k] - row["raw"] for row in rows], axis=1)
        original = diff[-1] - diff[0]
        pieces = decompose(diff)
        detail = {}
        for tag, sl in TIMES.items():
            detail[tag] = {}
            for area, zones in ZONES.items():
                amount = original[sl, :, zones]
                c = pieces[:, sl, :, zones].reshape(4, -1)
                values = amount.ravel()
                excess = abs(values).mean()
                proj = (c * np.sign(values)).mean(1)
                np.testing.assert_allclose(proj.sum(), excess)
                detail[tag][area] = dict(
                    total=excess,
                    contribution=proj,
                    magnitude=abs(c).mean(1),
                    squared_fraction=c @ values / np.sum(values**2),
                )
        out[k] = detail
    return out


def scores(images):
    n = len(images)
    assert n == len(COORDS)
    src = np.stack([luma(x["raw"]) for x in images])
    out = {}
    for name in images[0]:
        y = np.stack([luma(x[name]) for x in images])
        temporal = np.diff(y, axis=0)
        residual = np.diff(y - src, axis=0)
        grad = np.stack([np.abs(a - cv2.blur(a, (5, 5))) for a in y])
        stats = {}
        for tag, sl in TIMES.items():
            stats[tag] = {}
            for area, zone in ZONES.items():
                d = residual[sl, :, zone]
                fr = slice(3, 6) if tag == "selected" else sl
                stats[tag][area] = dict(
                    changed=abs(d).mean(),
                    p95=np.percentile(abs(d), 95),
                    output=abs(temporal[sl, :, zone]).mean(),
                    acceleration=abs(np.diff(y[fr, :, zone], n=2, axis=0)).mean(),
                    level=abs(y[fr, :, zone] - src[fr, :, zone]).mean(),
                    detail=grad[fr, :, zone].mean(),
                )
        out[name] = stats
    return out


@torch.inference_mode()
def main():
    start = time.monotonic()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    DEST.mkdir(exist_ok=True)
    model = simulator()
    clip = Clip("libby")
    rows, crops = [], []
    for j in range(len(COORDS) - 1):
        pair = COORDS[j : j + 2]
        inputs = [clip.frame(row[0] - 1) for row in pair]
        factor(model, clip, pair, inputs)
        with np.load(DEST / f"exchange-{pair[0][0]:02}.npz") as data:
            row = {k: np.stack([luma(m) for m in data[k]]) for k in data.files}
            if rows:
                for k in rows[-1]:
                    np.testing.assert_array_equal(rows[-1][k][-1], row[k][0])
            rows.append(row)
            for b in [0, 15] if not j else [15]:
                frame = controls(clip, pair[b // 15])
                np.testing.assert_array_equal(frame["raw"], data["raw"][b])
                frame.update({k: data[k][b] for k in METHODS})
                crops.append(frame)
        print(j + 1, round(time.monotonic() - start, 2), flush=True)
    trial = tidy(
        dict(
            metric="change of the output-minus-input luma, signed marginal projections over 24 orders",
            factors=NAMES,
            attribution=breakdown(rows),
            comparisons=scores(crops),
            seconds=time.monotonic() - start,
        )
    )
    put(DEST / "decomposition.json", trial)
    print("near27", trial["attribution"]["adaptive"]["selected"])
    for k, r in trial["comparisons"].items():
        print(k, r["selected"]["centre"], flush=True)


if __name__ == "__main__":
    main()
