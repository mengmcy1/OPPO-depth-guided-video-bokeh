"""Sensitivity to missing registered neighbors on the 40 additional real clips.

Both alternatives share the same image, camera, frame-specific surface set
and reference colors. Select a whole frame's geometry treatment before
opening the stored byte delta; no result, label or score enters the rule.
"""

import argparse
from pathlib import Path

import numpy as np

from src.ff_video_io import dump

from .motion_variants import PRIORS, frame_path
from .order_replay import save
from .stats import read


def choose(components):
    mass = sum(x["count"] for x in components)
    confident = sum(x["count"] for x in components if x["votes"] >= 2)
    return "consensus" if 2 * confident >= mass else "instant"


def run(args):
    for item in read(args.root / "controls/plan.json"):
        k = item["code"]
        home = args.out / "contact" / "extra"
        out = args.out / "missing" / "extra"
        marker = out / k / "ready.json"
        if marker.is_file():
            continue
        meta = read(home / k / "ready.json")
        count = {}
        used = {}
        for p in PRIORS:
            n = 0
            used[p] = []
            for row in meta["info"][p]:
                j = row["j"] - 1
                option = choose(row["components"])
                if option == "instant":
                    used[p].append(j)
                with np.load(frame_path(home, k, p, j)) as z:
                    data = z[option]
                n += int(data.any())
                save(frame_path(out, k, p, j), dict(fallback=data))
            count[p] = dict(fallback=n)
        dump(marker, dict(meta, arms=["fallback"], changes=count, instant=used))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--root", type=Path, required=True)
    run(cli.parse_args())
