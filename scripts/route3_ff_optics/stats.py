"""Scene-paired optical statistics. Never substitute a failed prediction with the input."""

import json

import numpy as np

from route3_ff_optics.data import OUT

ALL = (0, 1, 2, 3)
PARTS = {"all": ALL, "near": (0, 1), "far": (2, 3), "wide": (0, 2), "narrow": (1, 3)}


def rows(*folders):
    results = {}
    for folder in folders:
        path = OUT / folder
        if (path / "scores.json").exists():
            values = json.loads((path / "scores.json").read_text())["rows"]
        else:
            values = [json.loads(p.read_text()) for p in sorted((path / "scores").glob("*.json"))]
        for v in values:
            key = v["meta"]["scene"]
            if key not in results:
                results[key] = v
            else:
                assert results[key]["meta"] == v["meta"]
                results[key]["results"].update(v["results"])
    return list(results.values())


def pooled(cases, method, zone="all", ids=ALL):
    raw = [c["results"][method][zone] for c in cases]
    sse = sum(sum(v["sse"][k] for k in ids) for v in raw)
    n = len(ids) * sum(v["n"] for v in raw)
    return 10 * np.log10(n / max(sse, 1e-14)) if n else None


def pairs(values, a, b, zone="all", ids=ALL):
    sel = [r for r in values if all(r["results"].get(k) and r["results"][k][zone]["n"] for k in [a, b])]
    if not sel:
        return None
    d = np.array([pooled([r], a, zone, ids) - pooled([r], b, zone, ids) for r in sel])
    rng = np.random.default_rng(1217)
    interval = np.percentile(rng.choice(d, (5000, len(d))).mean(1), [2.5, 97.5])
    tol = 1e-4
    return {
        "n": len(sel),
        "pooled": float(pooled(sel, a, zone, ids) - pooled(sel, b, zone, ids)),
        "mean": float(d.mean()),
        "median": float(np.median(d)),
        "wins": int((d > tol).sum()),
        "losses": int((d < -tol).sum()),
        "ties": int((abs(d) <= tol).sum()),
        "mean95": interval.tolist(),
        "worst": sel[d.argmin()]["meta"]["scene"],
        "worst_db": float(d.min()),
        "best": sel[d.argmax()]["meta"]["scene"],
        "best_db": float(d.max()),
    }


def summary(values, k):
    v = [r for r in values if r["results"].get(k)]
    if not v:
        return {}
    scores = {p: pooled(v, k, "all", idx) for p, idx in PARTS.items()}
    scores.update({s: pooled(v, k, s, ALL) for s in ["edge", "fg", "bg"]})
    scores.update({"edge_" + p: pooled(v, k, "edge", idx) for p, idx in PARTS.items() if p != "all"})
    scores["n"] = len(v)
    scores["scene_mean"] = float(np.mean([pooled([r], k) for r in v]))
    if "closed_db" in v[0]["results"][k]:
        for key in ["closed_db", "alpha_mae", "density_depth_mae"]:
            scores[key] = float(np.mean([r["results"][k][key] for r in v]))
        for limit in [50, 60]:
            scores["zero_" + str(limit)] = sum(r["results"][k]["closed_db"] >= limit for r in v)
    return scores


def report(*folders):
    v = rows(*folders)
    keys = list(dict.fromkeys(k for r in v for k in r["results"]))
    names = ["n", "all", "scene_mean", "edge", "edge_near", "edge_far", "closed_db", "zero_50"]
    print("variant".ljust(23), *names)
    for k in keys:
        s = summary(v, k)
        print(k.ljust(23), *[round(s[p], 4) if p in s else "-" for p in names])


if __name__ == "__main__":
    import sys

    report(*sys.argv[1:])
