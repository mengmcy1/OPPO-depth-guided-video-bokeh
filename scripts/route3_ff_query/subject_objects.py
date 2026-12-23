"""Disaggregate the PNG gradient correlation over DAVIS object IDs.

The usual union is scored separately. Per-object dilations overlap, so
these diagnostics must never be summed to reconstruct the union metric.
"""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.ff_video_io import dump

from .continuity_inputs import parser
from .continuity_render import reference
from .motion_variants import PRIORS, frame_path
from .stats import read


def edge(rgb):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    a = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3)
    b = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3)
    return np.sqrt(a * a + b * b)


def correlation(a, b, region):
    x = a[region]
    y = b[region]
    x = x - x.mean()
    y = y - y.mean()
    den = np.sqrt(np.sum(x * x) * np.sum(y * y))
    return float(np.sum(x * y) / den) if den else 0.0


def mask(a):
    m = cv2.resize(a.astype("uint8") * 255, (1024, 576), interpolation=cv2.INTER_LINEAR)
    return cv2.dilate(m, np.ones((5, 5), "uint8")) > 127


def audit(args, code):
    link = read(args.out / "links/first.json").get(code, {}).get("co_motion", False)
    cases = {"tracking": "person"}
    if link:
        cases["linked"] = "parts"
    rows = {p: {} for p in PRIORS}
    for j in range(25):
        raw = cv2.resize(cv2.imread(str(args.source / f"eval/{code}/rgb/{j:05}.jpg")), (1024, 576))
        ref = edge(raw[:, :, ::-1])
        with Image.open(args.davis / f"Annotations/Full-Resolution/{code}/{j:05}.png") as f:
            ids = np.array(f)
        assert ids.ndim == 2 and not (ids == 255).any()
        regions = {"all": mask(ids > 0), **{str(i): mask(ids == i) for i in np.unique(ids) if i != 0}}
        for p in PRIORS:
            base = reference(args, code, p, j)
            images = {"base": base}
            for folder, key in cases.items():
                with np.load(frame_path(args.out / folder / "real", code, p, j)) as saved:
                    images[key] = base + saved["both"]
                    images[key + "_layers"] = base + saved["live"]
            for name, im in images.items():
                g = edge(im)
                for tag, q in regions.items():
                    if q.any():
                        rows[p].setdefault(tag, {}).setdefault(name, []).append(correlation(ref, g, q))
    summary = {}
    for p, data in rows.items():
        summary[p] = {k: {t: float(np.mean(v)) for t, v in s.items()} for k, s in data.items()}
        expected = read(args.out / f"tracking-scores/real/{code}.json")[p]
        for name, key in [("base", "base"), ("person", "both"), ("person_layers", "live")]:
            np.testing.assert_allclose(summary[p]["all"][name], expected[key]["VEPI_png"], rtol=0, atol=1e-10)
        if link:
            score = read(args.out / f"linked-scores/real/{code}.json")[p]
            for name, key in [("parts", "both"), ("parts_layers", "live")]:
                np.testing.assert_allclose(
                    summary[p]["all"][name], score[key]["VEPI_png"], rtol=0, atol=1e-10
                )
    dest = args.out / f"objects/{code}.json"
    dump(dest, dict(clip=code, summary=summary, frames=rows))
    print(code, summary, flush=True)


if __name__ == "__main__":
    cli = parser()
    for name in ("davis", "poles"):
        cli.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args()
    cv2.setNumThreads(1)
    if args.series != "real":
        cli.error("Expected DAVIS")
    for code in args.clips:
        if not (args.out / f"objects/{code}.json").is_file():
            audit(args, code)
