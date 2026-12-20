"""Clip-level fallback when several prompts select another object."""

import argparse

import numpy as np
from route3_ff_optics.data import dump

from src.ff_semantic_seed import consistent_support

from .davis import RUN, names
from .inputs import DEST
from .more_inputs import MORE, codes
from .stats import paired, read


def compare(group):
    selected = {}
    for key in names() if group == "davis" else codes():
        motion = group == "more"
        p = MORE / key if motion else RUN / "controls" / key
        one = "semantic-vda" if motion else "semantic"
        single = np.load(p / (one + ".npy"), mmap_mode="r")
        expanded = np.load(p / "cluster.npy", mmap_mode="r")
        selected[key] = consistent_support(
            single, expanded, read(p / (one + ".json"))["lost"], read(p / "cluster.json")["lost"]
        )
    return selected


def evaluate(group):
    results = read(DEST / f"guard-{group}.json")
    data = read(RUN / "metrics" / f"cluster-{group}.json")
    samples = data["clips"]
    stats = data["summary"]
    alias = {key: ("multi" if v["use_expanded"] else "single") for key, v in results.items()}
    m = np.array([samples[k][v] for k, v in alias.items()])
    values = {
        "n": len(m),
        "multi_count": sum(v == "multi" for v in alias.values()),
        "mean_iou": m.mean(),
        "median_iou": np.median(m),
        "under_0.1": int((m < 0.1).sum()),
        "missing": sum(samples[k]["lost_" + v] for k, v in alias.items()),
        "vs": {v: paired(m, [samples[k][v] for k in alias], bootstrap=True) for v in ("single", "multi")},
    }
    if group == "davis":
        home = RUN / "metrics"

        def metric(track, k):
            return read(home / "vepi" / track / (k + ".json"))

        for col in ("VEPI_public_mp4", "VEPI_png"):
            a = np.array(
                [metric("cluster" if v == "multi" else "automatic", k)[col] for k, v in alias.items()]
            )
            b = np.array([metric("automatic", k)[col] for k in alias])
            values[col] = a.mean()
            values[col + "_vs_single"] = paired(a, b, bootstrap=True)

        def changes(arm, k):
            z = read(home / "regional" / arm / (k + ".json"))["areas"]["boundary"][arm]
            return z["change"]

        values["boundary_change"] = np.mean(
            [changes("cluster" if v == "multi" else "automatic", k) for k, v in alias.items()]
        )
    return {**stats, "conservative": values}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("group", choices=("davis", "more"))
    p.add_argument("--score", action="store_true")
    args = p.parse_args()
    if args.score:
        stats = evaluate(args.group)
        print(stats, flush=True)
        dump(DEST / "statistics" / f"guard-{args.group}.json", stats)
    else:
        result = compare(args.group)
        print("retained single", [k for k, v in result.items() if not v["use_expanded"]])
        dump(DEST / f"guard-{args.group}.json", result)
