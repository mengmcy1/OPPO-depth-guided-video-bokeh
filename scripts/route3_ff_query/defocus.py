"""Score apparent defocus from the *input* disparities, before rendering.

The 48-clip generator has known planes. Exclude depth discontinuities where
the exposure integrates more than one appearance. The profile and the
nominal target have identical focus sweeps, so the signed CoC difference
(in the source grid) is constant for a given pair of disparities.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from route3_ff_optics.data import dump

from src.ff_disparity import RADIUS

from .inputs import DEST
from .more import MORE, specs


def clean_masks(row, visible):
    t, h, w = visible.shape
    actor = visible.astype("uint8")
    extra = np.zeros_like(actor)
    y, x = np.ogrid[:h, :w]
    if row["kind"] in ("front", "middle"):
        for j in range(t):
            shift = (j - (t - 1) / 2) * row["extra_velocity"][0]
            line = x - row["extra_x"] - shift + row["extra_slope"] * (y - h / 2)
            if row["kind"] == "front":
                extra[j] = np.minimum(abs(line), abs(line - 127.0)) < row["extra_width"] * 0.5
            else:
                extra[j] = (
                    np.minimum(
                        line - 34 * np.sin(y / 64),
                        np.maximum(0.5 * y - 66.0, np.cos((x - shift) / 22.0) * 27.0),
                    )
                    > 0
                )
        if row["kind"] == "front":
            actor[extra > 0] = 0
        else:
            extra[actor > 0] = 0
    labels = {"subject": (actor, 1.0), "far": (1 - actor - extra, 0.0)}
    if extra.any():
        labels[row["kind"]] = (extra, row["depth_extra"])
    # Four pixels protect the actor motion envelope (<=3.025 px), whereas
    # the foreground poles have <0.3 px motion and can be as narrow as 8 px.
    for key, (mask, depth) in labels.items():
        width = 5 if key == "front" else 11
        area = np.stack([cv2.erode(x, np.ones((width, width), "uint8")) > 0 for x in mask])
        if not area.any():
            continue
        yield key, area, depth


def audit(row, *, large=False):
    p = MORE / row["code"]
    dest = DEST / ("defocus-L" if large else "defocus") / (row["code"] + ".json")
    if dest.exists():
        return
    labels = np.unpackbits(np.load(p / "masks.npy"), axis=2)
    track = np.load(p / "track.npy", mmap_mode="r")
    data = {}
    reference_focus = 1.0 - np.asarray(row["t"])
    for key in ["dpL"] if large else ["vda", "dp", "mix"]:
        with np.load(p / f"camera-{key}.npz") as z:
            data[key] = z["q"]
            np.testing.assert_allclose(
                (z["focus"] - 0.5) * RADIUS, 8 * (reference_focus - 0.5), atol=1.0e-6
            )
    estimates = {}
    for name, mask, depth in clean_masks(row, labels):
        estimates[name] = {"n": int(mask.sum()), "track": float(track[mask].mean()), "prior": {}}
        for tag, q in data.items():
            bins = np.bincount(q[mask], minlength=256)
            residual = RADIUS * (np.arange(256) / 255 - 0.5) - 8.0 * (depth - 0.5)
            order = np.argsort(abs(residual))
            rank = np.searchsorted(np.cumsum(bins[order]), bins.sum() * np.array([0.5, 0.9]))
            values = abs(residual[order[rank]])
            estimates[name]["prior"][tag] = {
                "signed_px": float(np.average(residual, weights=bins)),
                "mae_px": float(np.average(abs(residual), weights=bins)),
                "abs50_px": float(values[0]),
                "abs90_px": float(values[1]),
                "within1": float(bins[abs(residual) <= 1.0].sum() / bins.sum()),
            }
    dump(dest, {"code": row["code"], "kind": row["kind"], "values": estimates})


def summary():
    a = [json.loads(f.read_text()) for f in sorted((DEST / "defocus").glob("*.json"))]
    assert len(a) == 48
    variants = ["vda", "dp", "mix"]
    new = DEST / "defocus-L"
    if len(list(new.glob("*.json"))) == 48:
        variants.append("dpL")
        for row in a:
            more = json.loads((new / (row["code"] + ".json")).read_text())
            for key, t in row["values"].items():
                alt = more["values"][key]
                assert t["n"] == alt["n"] and t["track"] == alt["track"]
                t["prior"].update(alt["prior"])
    out = {}
    for k in ("subject", "far", "front", "middle"):
        rows = [v["values"][k] for v in a if k in v["values"]]
        count = np.asarray([r["n"] for r in rows])
        q = {
            p: {m: np.array([z["prior"][p][m] for z in rows]) for m in rows[0]["prior"][p]}
            for p in variants
        }
        diff = q["dp"]["mae_px"] - q["vda"]["mae_px"]
        out[k] = {
            "n": len(rows),
            "pixels": int(count.sum()),
            "dp_better": int((diff < 0).sum()),
            "median_delta": float(np.median(diff)),
            "track": float(np.average([v["track"] for v in rows], weights=count)),
            "pooled": {
                p: {
                    m: float(np.average(v, weights=count))
                    for m, v in table.items()
                    if m in ("mae_px", "signed_px", "within1")
                }
                for p, table in q.items()
            },
        }
    return out


if __name__ == "__main__":
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--large", action="store_true")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=48)
    opts = p.parse_args()
    with ThreadPoolExecutor(3) as pool:
        for i, _ in enumerate(
            pool.map(lambda r: audit(r, large=opts.large), specs()[opts.start : opts.end])
        ):
            if i % 6 == 5:
                print(i + 1, flush=True)
    for k, v in summary().items():
        print(k, v)
