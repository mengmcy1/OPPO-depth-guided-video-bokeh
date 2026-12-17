"""How much of the annotation-union mismatch is already in the single click?"""

import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from route3_ff_atb import put

from route3_ff_motion.extra_camera import DATA, DEST, POINTS, N, track


def annotation(code, i):
    path = DATA / "Annotations/Full-Resolution" / code / f"{i:05d}.png"
    with Image.open(path) as f:
        return np.array(f)


def assess(code):
    source = json.loads((DEST / f"{code}-detail.json").read_text())
    x, y = POINTS[code]
    first = annotation(code, 0)
    h, w = first.shape
    label = int(first[round(y * (h - 1) / 287), round(x * (w - 1) / 511)])
    assert 0 < label < 255
    clicked, ids = [], set()
    for i in range(N):
        a = annotation(code, i)
        ids.update(int(t) for t in np.unique(a) if 0 < t < 255)
        clicked.append(cv2.resize(a, (1280, 720), interpolation=cv2.INTER_NEAREST_EXACT))
    single = len(ids) == 1
    union = np.array(source["iou"])
    if single:
        point = union
    else:
        # The replay uses the initial RGB click, with no access to annotations.
        with tempfile.TemporaryDirectory(dir=DEST) as name:
            track(code, Path(name))
            with np.load(Path(name) / "track.npz") as data:
                masks = data["masks"]
        np.testing.assert_array_equal(masks.mean((1, 2)), source["areas"])
        labels = np.stack(clicked)

        def iou(ref):
            overlap = (masks & ref).sum((1, 2))
            return overlap / np.maximum((masks | ref).sum((1, 2)), 1)

        np.testing.assert_array_equal(iou((labels > 0) & (labels < 255)), union)
        point = iou(labels == label)
    return {
        "label": label,
        "number_of_labels": len(ids),
        "union": float(union.mean()),
        "clicked": float(point.mean()),
        "minimum_clicked": float(point.min()),
        "source": "one object" if single else "replayed area and union IoU identical per frame",
    }


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    for key in POINTS:
        path = DEST / (key + "-target.json")
        if path.exists():
            continue
        out = assess(key)
        print(key, out, flush=True)
        put(path, out)
