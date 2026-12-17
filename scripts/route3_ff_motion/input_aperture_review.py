"""A lossless comparison of background and occluder crops using one image per exposure."""

import json
from pathlib import Path

import cv2
import numpy as np

from route3_ff_motion.camera_review import url
from route3_ff_motion.input_aperture_equal import DEST, OUT, SETS
from route3_ff_motion.stability import read

HTML = DEST / "OPPO-input-aperture.html"
KEYS = ["raw", "ref", "ATB", "S32", "aug", "mix", "shape", "given"]


def record(key):
    table = read(OUT / (key + "-metrics.json"))["metrics"]
    estimates = read(OUT / (key + ".json"))["estimates"]["aug"]
    extra = read(DEST / f"transfer/{key}.json")["metrics"]
    images = []
    quality = {}
    with np.load(OUT / (key + "-f06.npz")) as z, np.load(DEST / f"transfer/{key}-frame.npz") as t:
        for i, k in enumerate(KEYS):
            if k == "shape":
                image = t["est_shape"]
                metrics = [extra[m]["est_shape"][0] for m in ("full", "near_edge")]
            else:
                image = z[k]
                metrics = [] if k == "ref" else [table[m][k][0] for m in ("full", "near_edge")]
            assert image.shape == (300, 460, 3) and image.dtype == np.uint8
            quality[k] = metrics
            # Reversible modulo differences reduce the footprint of almost identical variants.
            part = image if i < 4 else image - z["S32"]
            if i >= 4:
                np.testing.assert_array_equal(part + z["S32"], image)
            images.append(part)
        return dict(
            data=url(np.vstack(images)),
            metrics=quality,
            x=int(z["x"]),
            context=url(z["context"], ".jpg"),
            value=estimates["ratio"],
        )


def main():
    cv2.setNumThreads(1)
    content = dict(keys=KEYS, cases={k: record(k) for k in SETS})
    template = Path(__file__).with_suffix(".html").read_text()
    style = (
        Path(__file__).with_name("near_review.html").read_text().split("<style>", 1)[1].split("</style>", 1)[0]
    )
    html = template.replace("__BASE_STYLE__", style).replace(
        "__DATA__", json.dumps(content, separators=(",", ":"), allow_nan=False)
    )
    with HTML.open("x") as f:
        f.write(html)
    print(len(content["cases"]), HTML.stat().st_size)


if __name__ == "__main__":
    main()
