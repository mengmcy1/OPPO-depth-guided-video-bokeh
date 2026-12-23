"""Create synchronized, lossless evidence and an intensity profile for the line test."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .edge_review import save_webp
from .motion_replay import images
from .motion_variants import frame_path
from .stats import read


def line(a, row):
    return np.round(a[row - 4 : row + 5].mean(axis=(0, 2)), 2).tolist()


def make(args):
    cv2.setNumThreads(1)
    args.page.mkdir(parents=True, exist_ok=True)
    rows = {}
    for row in read(args.plan):
        code = row["code"]
        if not (args.diag / code / "metrics.json").exists():
            continue
        gt = np.load(args.data / "more" / code / "target.npy", mmap_mode="r")
        rgb = images(args.data / "more" / code, [2, 12, 17, 22])
        for rec in read(args.diag / code / "metrics.json"):
            if not rec["blocker"]:
                continue
            p = rec["p"]
            j = rec["j"] - 1
            actual = rgb[j]
            path = frame_path(args.diag, code, p, j)
            with np.load(path) as z:
                ims = {"raw": actual, "gt": gt[j]}
                ims.update({k[3:]: actual + z[k] for k in z.files if k.startswith("im_")})
                for k in ("alpha", "pred", "local", "lower"):
                    ims["mask_" + k] = np.repeat(z[k][:, :, None], 3, axis=2)
            position = row["extra_x"] + row["extra_velocity"][0] * (j - 12)
            x = int(0.8 * position) - 72
            y = 192
            w, h = 252, 224
            s = f"{code}-{p}-{j + 1}"
            cuts = {k: m[y : y + h, x : x + w] for k, m in ims.items()}
            for k, pic in cuts.items():
                save_webp(args.page / (s + "-" + k + ".webp"), pic[:, :, ::-1])
            info = {k: line(pic, 112) for k, pic in cuts.items()}
            scores = {}
            for k, values in rec["metrics"].items():
                count, err, _ = values["band"]
                scores[k] = round(float(10 * np.log10(count / err)), 2)
            rows[s] = dict(
                key=s,
                scores=scores,
                lines=info,
                idx=j + 1,
                p=p,
                name=code,
                actual=rec["selected"],
                center=round(0.8 * (position + 127)) - x,
            )
    html = (
        Path(__file__)
        .with_suffix(".html")
        .read_text()
        .replace("__METADATA__", json.dumps(rows, ensure_ascii=False, separators=(",", ":")))
    )
    out = args.page / "index.html"
    if out.exists():
        assert out.read_text() == html
    else:
        out.write_text(html)
    print(len(rows))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("diag", "data", "page", "plan"):
        cli.add_argument("--" + name, type=Path, required=True)
    make(cli.parse_args())
