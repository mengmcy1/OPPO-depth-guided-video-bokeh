"""Describe development sets using manifests only, without crawling other partitions."""

import json
from collections import Counter
from itertools import combinations

import cv2
import numpy as np
from route3_ff_motion.rack_atb import source
from route3_ff_motion.scene import manifest as materials
from route3_ff_optics.data import ROOT, dump

from .inputs import DEST
from .metrics import CODES
from .more import specs
from .planes import WORK, manifest


def summarize():
    fg, bg = materials()
    people = {r["asset_id"]: r for r in fg["dev"]}
    textures = {r["asset_id"]: r for r in bg["dev"]}

    def video_assets(rows):
        more = [p["texture_id"] for p in rows if p.get("texture_id")]
        return {people[p["fg"]]["key"] for p in rows}, {
            textures[k]["key"] for k in [*(p["bg"] for p in rows), *more]
        }

    records = [json.loads((source(code) / "scene.json").read_text()) for code in CODES]
    old = manifest()
    train = json.loads((WORK / "train/assets.json").read_text())
    groups = {
        "training": (set(train["actors"]), set(train["backgrounds"])),
        "paired": video_assets(records),
        "additional": video_assets(specs()),
        "proxy": (
            {v["source_id"] for r in old.values() for v in r["objects"]},
            {r["background_source_id"] for r in old.values()},
        ),
    }
    size = {g: [len(s) for s in v] for g, v in groups.items()}
    overlap = {
        a + " " + b: [len(i & j) for i, j in zip(groups[a], groups[b], strict=True)]
        for a, b in combinations(groups, 2)
    }
    if (
        any(overlap["training proxy"])
        or any(overlap["paired additional"])
        or any(overlap["additional proxy"])
    ):
        raise ValueError(overlap)
    labels = []
    iou = {}
    disconnected = []
    support = []
    for item in specs():
        k = item["code"]
        a = cv2.imread(str(ROOT / people[item["fg"]]["alpha_original"]), cv2.IMREAD_GRAYSCALE) > 127
        contact = int(a[0].sum() + a[-1].sum() + a[1:-1, 0].sum() + a[1:-1, -1].sum())
        if contact > 0:
            disconnected.append(k)
        path = DEST / "more" / k
        p = json.loads((path / "complete.json").read_text())
        labels.extend(v["db"] for v in p["convergence"])
        m = np.load(path / "track.npy", mmap_mode="r")
        truth = np.unpackbits(np.load(path / "masks.npy"), axis=2).astype(bool)
        iou[k] = float(np.mean((m & truth).sum((1, 2)) / (m | truth).sum((1, 2))))
        support.append([k, contact])
    depth_files = [json.loads(p.read_text()) for p in sorted((WORK / "tracks").glob("*.json"))]
    return {
        "asset_counts": size,
        "overlap": overlap,
        "order": ["foreground", "background incl. extra texture"],
        "previous_categories": dict(Counter(r["kind"] for r in records)),
        "proxy_K": dict(Counter(r["K"] for r in old.values())),
        "proxy_foreground_types": dict(Counter(v["kind"] for r in old.values() for v in r["objects"])),
        "proxy_observation_slots": len(depth_files) * 25,
        "categories": dict(Counter(r["kind"] for r in specs())),
        "contact": disconnected,
        "contact_pixels": support,
        "track_iou": iou,
        "convergence": {"frames": len(labels), "minimum": min(labels), "median": float(np.median(labels))},
    }


if __name__ == "__main__":
    cv2.setNumThreads(1)
    a = summarize()
    dump(DEST / "materials.json", a)
    print(a["asset_counts"], a["overlap"], a["categories"], a["previous_categories"])
    print(a["convergence"], "touch border", len(a["contact"]))
    print(
        "trajectory IoU percentiles",
        np.quantile(list(a["track_iou"].values()), [0, 0.05, 0.1, 0.5, 0.9, 1]),
    )
