"""Lossless, same-K, same-frame comparison with identical correction on both methods."""

import json
from pathlib import Path

import cv2
import numpy as np

from route3_ff_motion.camera_review import url
from route3_ff_motion.input_aperture_equal import DEST, SETS
from route3_ff_motion.input_aperture_integer import NAMES, SAVE
from route3_ff_motion.moving_source import CODES
from route3_ff_motion.stability import read

OUTPUT = DEST / "OPPO-integer-comparison.html"


def pack(name):
    d = read(SAVE / (name + ".json"))
    k = d["settings"]
    assert k["nominal"] >= k["small"]
    scores = {m: [d["metrics"][area][m][0] for area in ("full", "near_edge")] for m in NAMES}
    with np.load(SAVE / (name + "-f06.npz")) as z:
        arrays = []
        fields = {}
        for field in ["ref", *NAMES]:
            crop = z[field]
            assert crop.shape == (300, 224, 3) and crop.dtype == np.uint8
            shared = next((i for i, v in enumerate(arrays) if np.array_equal(crop, v)), None)
            if shared is None:
                shared = len(arrays)
                arrays.append(crop)
            fields[field] = shared
        return dict(
            image=url(np.vstack(arrays)),
            context=url(z["context"], ".jpg"),
            x=int(z["x"]),
            plan=k,
            fields=fields,
            scores=scores,
        )


def main():
    cv2.setNumThreads(1)
    path = Path(__file__)
    data = {k[-2:] + "-" + (k[5:7] if k in SETS else "65"): pack(k) for k in SETS + CODES}
    assert len(data) == 16
    style = path.with_name("near_review.html").read_text().split("<style>", 1)[1].split("</style>", 1)[0]
    page = path.with_suffix(".html").read_text().replace("__STYLE__", style)
    page = page.replace("__DATA__", json.dumps(data, allow_nan=False, separators=(",", ":")))
    with OUTPUT.open("x") as f:
        f.write(page)
    print(OUTPUT.name, OUTPUT.stat().st_size)


if __name__ == "__main__":
    main()
