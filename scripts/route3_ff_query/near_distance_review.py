"""The same rope and same image area in each of 25 real frames.

All radii come from the independent appearance diagnostic. The forced
alignment is an intervention on the near layer, never the method.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .continuity_review import export_frame
from .extra_review import frame
from .motion_variants import PRIORS
from .near_distance_rope import CLIP
from .near_distance_score import frames
from .stats import read
from .surface_summary import once

BOX = (279, 103, 310, 310)


def action(args, j):
    folder = args.site / CLIP
    paths = {"raw": frame(args.root / f"source/eval/{CLIP}/rgb/{j:05}.jpg")}
    series = {}
    for name in args.studies:
        data = read(args.out / (name + "-rope.json"))
        home = args.out / name / "extra"
        arms = read(home / CLIP / "ready.json")["arms"]
        for p in PRIORS:
            variants = frames(args.root, home, CLIP, p, j, arms)
            variants["atb"] = frame(args.root / f"atb/{p}/{CLIP}/{j:05}.png")
            r = data["details"][p][j]
            if p not in series:
                series[p] = dict(motion=r["motion"], guide=abs(r["signed"]))
            for k, v in variants.items():
                field = p + "-" + k
                if field in paths:
                    np.testing.assert_array_equal(paths[field], v)
                else:
                    paths[field] = v
                series[p][k] = r["methods"][k]["radius"]
    row = export_frame(folder, j, paths, BOX)
    return dict(paths=row["path"], values=series)


def run(args):
    cv2.setNumThreads(1)
    folder = args.site / CLIP
    folder.mkdir(parents=True, exist_ok=True)
    meta = args.site / "frames.json"
    if meta.is_file():
        data = read(meta)
        if data["studies"] != args.studies:
            raise FileExistsError("Use a new site for different methods")
    else:
        with ThreadPoolExecutor(4) as pool:
            rows = list(pool.map(lambda j: action(args, j), range(25)))
        data = dict(box=BOX, rows=rows, studies=args.studies)
        once(meta, json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    if not args.frames_only:
        template = Path(__file__).with_suffix(".html").read_text()
        once(args.site / "index.html", template.replace("__DATA__", meta.read_text()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("site", "out", "root"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--studies", nargs="+", default=["distance", "shape"])
    cli.add_argument("--frames-only", action="store_true")
    run(cli.parse_args())
