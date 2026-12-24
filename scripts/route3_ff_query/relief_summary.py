"""Pool squared errors over scenes and compare every arm with a chosen baseline."""

import argparse
import json
import math
import random
from pathlib import Path

ZONES = [("near", "full"), ("near", "edge"), ("far", "full"), ("far", "weighted"), ("far", "edge"), ("middle", "full")]


def db(n, e):
    return -10 * math.log10(max(e, 1e-12) / n)


def load(root):
    return {p.stem: json.loads(p.read_text()) for p in sorted(Path(root).glob("*.json"))}


def cell(row, tag, arm, zone):
    return row["scores"][tag][arm][zone]


def table(rows, base, arms=None, show=True):
    arms = arms or list(next(iter(rows.values()))["scores"]["near"])
    out = {}
    for arm in arms:
        out[arm] = {}
        for tag, zone in ZONES:
            v = [cell(r, tag, arm, zone) for r in rows.values()]
            b = [cell(r, tag, base, zone) for r in rows.values()]
            v, b = zip(*[(p, q) for p, q in zip(v, b) if p[0] > 0])
            pooled = db(sum(a[0] for a in v), sum(a[1] for a in v))
            gain = pooled - db(sum(a[0] for a in b), sum(a[1] for a in b))
            rng = random.Random(1220)
            draws = []
            for _ in range(2000):
                pick = [rng.randrange(len(v)) for _ in v]
                draws.append(10 * math.log10(max(sum(b[i][1] for i in pick), 1e-12) / max(sum(v[i][1] for i in pick), 1e-12)))
            draws.sort()
            wins = sum(p[1] < q[1] for p, q in zip(v, b))
            out[arm][f"{tag}_{zone}"] = dict(db=pooled, gain=gain, ci=[draws[50], draws[1949]], wins=wins, n=len(v))
    if show:
        keys = [f"{t}_{z}" for t, z in ZONES]
        print("%-16s" % f"vs {base}" + "".join("%26s" % k for k in keys))
        for arm in arms:
            print("%-16s" % arm + "".join("%8.2f %+6.2f [%+.2f,%+.2f]" % (o["db"], o["gain"], *o["ci"]) for o in (out[arm][k] for k in keys)))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--base", default="video")
    a = p.parse_args()
    r = load(a.root)
    print(len(r), "scenes")
    table(r, a.base)
