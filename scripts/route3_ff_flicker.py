"""Paired, motion-compensated review of tracked videos. DAVIS has no defocus target here."""

import argparse
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
from route3_ff_inspect import OUT as OLD
from route3_ff_inspect import raw
from route3_ff_visuals import video_frames

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/route3-ff-track-2026-12-16"


def luma(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def correspondence(x, y):
    """Use only the original views. Discard bad cycles and out-of-frame matches."""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow = dis.calc(x, y, None)
    back = dis.calc(y, x, None)
    h, w = x.shape
    p = flow + np.indices((h, w), dtype=np.float32)[::-1].transpose(1, 2, 0)
    loop = cv2.remap(back, p, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) + flow
    valid = (p[:, :, 0] >= 0) & (p[:, :, 1] >= 0) & (p[:, :, 0] <= w - 1) & (p[:, :, 1] <= h - 1)
    return p, valid & (np.square(loop).sum(2) <= 1.0)


def zones(mask, code):
    inner = cv2.distanceTransform(mask.astype("uint8"), cv2.DIST_L2, 5)
    outer = cv2.distanceTransform((~mask).astype("uint8"), cv2.DIST_L2, 5)
    area = {
        "core": inner > 3,
        "edge": inner + outer <= 2,
        "outside": (outer > 2) & (outer <= 12),
        "distant": outer > 24,
    }
    if code == "swan":
        # Slender neck below the head, relative to the tracked crown.
        y, x = np.ogrid[: mask.shape[0], : mask.shape[1]]
        dh = y - np.where(mask)[0].min()
        neck = (x > 550) & (x < 790) & (dh >= 110) & (dh < 240)
        area.update({"neck_" + k: v & neck for k, v in list(area.items())})
    return area


def motion(code, full=False, *, root=OUT, count=22):
    folder = root / ("flow-" + code)
    folder.mkdir(exist_ok=full)
    sequence = [luma(x) for x in raw(code, None if full else count)]
    for j, (a, b) in enumerate(itertools.pairwise(sequence), 1):
        if full and (folder / f"{j:02d}.npz").is_file():
            continue
        p, valid = correspondence(a, b)
        np.savez(folder / f"{j:02d}.npz", p=p, valid=valid)


def stats(v):
    return {
        "n": int(v.size),
        "mean": float(v.mean()),
        "p95": float(np.percentile(v, 95)),
        "p99": float(np.percentile(v, 99)),
    }


def score(code, folder, output, full=False, *, root=OUT, count=22, manual=None):
    """Compare both frame differences and changes in the added blur in 8-bit luma."""
    source = [luma(x).astype("f") for x in raw(code, None if full else count)]
    video = video_frames(folder / "bokeh.mp4", len(source))
    target = [luma(x).astype("f") for x in video]
    reference = OUT / ("full-B-" + code) if full else OLD / ("extend-" + code)
    if manual is None:
        with np.load(reference / "track.npz") as f:
            masks = f["masks"]
    else:
        masks = manual
    if not full and manual is None:
        with np.load(folder / "track.npz") as f:
            np.testing.assert_array_equal(masks, f["masks"])
    assert len(masks) == len(source)
    del video
    details = []
    series = {}
    prev = zones(masks[0], code)
    for j in range(1, len(source)):
        after = zones(masks[j], code)
        with np.load(root / ("flow-" + code) / f"{j:02d}.npz") as f:
            p, valid = f["p"], f["valid"]

        def warp(x, coords=p):
            return cv2.remap(x, coords, None, cv2.INTER_LINEAR)

        dsrc = source[j - 1] - warp(source[j])
        dout = target[j - 1] - warp(target[j])
        # Require both endpoints to belong to the zone. Also retain the whole
        # rim regardless of label changes, to catch silhouette instability.
        for name, area in prev.items():
            selected = valid & area
            if not name.endswith("edge"):
                selected &= warp(after[name].astype("f")) > 0.5
            row = {"pair": [j, j + 1], "zone": name}
            for label, array in [
                ("delta", abs(dout - dsrc)),
                ("temporal", abs(dout)),
                ("source", abs(dsrc)),
                ("difference", abs(target[j - 1] - source[j - 1])),
            ]:
                v = array[selected]
                row[label] = stats(v)
                series.setdefault(name, {}).setdefault(label, []).append(v)
            details.append(row)
        prev = after

    def combine(part):
        return {
            name: {label: stats(np.concatenate(items[part])) for label, items in fields.items()}
            for name, fields in series.items()
        }

    merged = combine(slice(None))
    record = {"code": code, "method": folder.name, "merged": merged, "pairs": details}
    if full:
        record.update(prefix=combine(slice(0, 21)), tail=combine(slice(22, None)))
    with output.open("x") as f:
        json.dump(record, f, indent=2)
    for zone, row in record.get("tail", merged).items():
        print(
            folder.name,
            zone,
            *[
                round(v, 3)
                for v in [
                    row["delta"]["mean"],
                    row["delta"]["p95"],
                    row["delta"]["p99"],
                    row["temporal"]["p95"],
                    row["difference"]["mean"],
                ]
            ],
            flush=True,
        )


def main():
    cv2.setNumThreads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("code", choices=["swan", "dog"])
    parser.add_argument("--flow", action="store_true")
    parser.add_argument("--full", action="store_true", help="Full sequences with common masks from the B run")
    parser.add_argument("folders", nargs="*", type=Path)
    args = parser.parse_intermixed_args()
    if args.flow:
        motion(args.code, args.full)
    for folder in args.folders:
        score(args.code, folder, OUT / (folder.name + ".json"), args.full)


if __name__ == "__main__":
    main()
