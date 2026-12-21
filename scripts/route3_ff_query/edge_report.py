"""Export an offline, paired before/after and system-level comparison."""
import argparse
import json
from pathlib import Path

import numpy as np

from src.ff_edge_repair import SELECTED
from src.ff_video_io import dump

from .davis import EXAMPLES
from .more_inputs import codes
from .motion_variants import PRIORS
from .stats import compare_sse, db, paired, read

FIELDS = ("PSNR", "boundary", "visible", "SSIM", "LPIPS", "RM", "FD")
PAIRS = (("after", "before"), ("after", "ATB"), ("after", "query"),
         ("before", "query"), ("query", "off"), ("before", "ATB"), ("query", "ATB"))
ARCHIVE = {"off": "off", "query": "on", "before": "motion_gs", "ATB": "ATB"}


def load(row, old, prior, rays):
    if not (row["code"] == rays["code"] == old["code"] and old["prior"] == prior
            and row["method"] == SELECTED and row["kind"] == rays["kind"]):
        raise ValueError("Clip or prior mismatch")
    rec = row[prior]
    if rec["before"] != old["values"]["motion_gs"]:
        raise ValueError(row["code"])
    entries = {}
    for name, archive in {**ARCHIVE, "after": None}.items():
        if archive:
            item = old["values"][archive]
            aperture = [r[prior]["scores"][archive] for r in rays["frames"]]
        else:
            item = rec["after"]
            aperture = [z["after"] for z in rec["weights"]]
        if len(aperture) != 25:
            raise ValueError(row["code"])
        entries[name] = dict(**item["mean"], boundary=item["sse"]["boundary"],
                             visible=np.sum(aperture, 0)[:2].tolist())
    return entries


def contrast(rows, left, right):
    result = {}
    for kind in FIELDS:
        a, b = [np.asarray([r["arms"][k][kind] for r in rows]) for k in (left, right)]
        if kind in ("boundary", "visible"):
            values = compare_sse(a, b)
            result[kind] = {"left": db(*a.sum(0)), "right": db(*b.sum(0)), "delta": values["pooled"],
                            "interval": values["ci95_pooled"], "median": values["median"]}
        else:
            values = paired(a, b, tol=1e-7, bootstrap=True)
            result[kind] = {"left": a.mean(), "right": b.mean(), "delta": values["mean"],
                            "interval": values["ci95_mean"], "median": values["median"]}
        result[kind]["counts"] = [values[k] for k in ("greater", "less", "tie")]
    return result


def timing(folder):
    """Retain only paired repeats on the same device and input."""
    result = {}
    seen = set()
    for p in PRIORS:
        result[p] = {}
        for arm in ("before", "after", "ATB"):
            rows = []
            for name in EXAMPLES:
                for repeat in range(2):
                    item = read(folder / arm / f"{p}-{name}-{repeat}.json")
                    if ((item["prior"], item["clip"], item["arm"], item["repeat"]) != (p, name, arm, repeat)
                            or item["frames"] != 25 or item["max_delta"] > 1 or item["mean_delta"] > .001
                            or item["checks"] <= 0 or item["seconds"] <= 0):
                        raise ValueError("Invalid timing row")
                    seen.add((item["device"]["index"], item["device"]["name"]))
                    rows.append(item)
            t = [r["seconds"] for r in rows]
            result[p][arm] = dict(
                count=len(t), seconds=np.mean(t), std=np.std(t), fps=25/np.mean(t),
                **{k: max(r[k] for r in rows) for k in ("allocated", "reserved", "device_sample", "max_delta")},
                clips={k: np.mean([r["seconds"] for r in rows if r["clip"] == k]) for k in EXAMPLES},
            )
    if len(seen) != 1:
        raise ValueError("Timings from multiple devices")
    return dict(device=seen.pop(), priors=result)


def build(args):
    samples = {k: [] for k in PRIORS}
    for code in codes():
        item = read(args.scored / (code + ".json"))
        rays = read(args.archive / "sequence-exposure" / (code + ".json"))
        for prior in PRIORS:
            old = read(args.archive / "sequence-scores" / code / (prior + ".json"))
            arms = load(item, old, prior, rays)
            samples[prior].append(dict(code=code, kind=item["kind"], arms=arms))
    output = {}
    for prior, rows in samples.items():
        if len(rows) != 48:
            raise ValueError(prior)
        scopes = dict(all=rows, front=[r for r in rows if r["kind"] == "front"],
                      other=[r for r in rows if r["kind"] != "front"])
        summary = {group: {a + "-" + b: contrast(items, a, b) for a, b in PAIRS}
                   for group, items in scopes.items()}
        for item in rows:
            for values in item["arms"].values():
                for area in ("boundary", "visible"):
                    values[area] = db(*values[area])
        output[prior] = dict(rows=rows, summary=summary)
    dump(args.out / "pairs.json", output)
    raw = dict(runs=output, fields=list(FIELDS), comparisons=PAIRS)
    if args.real:
        raw["real"] = read(args.real / "results/summary.json")
    if args.timing:
        raw["timing"] = timing(args.timing)
        dump(args.out / "timing.json", raw["timing"])
    s = Path(__file__).with_suffix(".html").read_text()
    with (args.out / "scores.html").open("x") as f:
        f.write(s.replace("__PAIRED__", json.dumps(raw, separators=(",", ":"), allow_nan=False)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("scored", "archive", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--real", type=Path, help="Optional matched four-clip results")
    p.add_argument("--timing", type=Path, help="Optional isolated two-repeat deployment measurements")
    build(p.parse_args())
