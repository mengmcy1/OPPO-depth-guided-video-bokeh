"""Inspect a clip-level risk of a poorly anchored requested focus.

Only pre-render estimates are used for the choice. Output clips were
computed independently before this exploratory analysis. This is a post-hoc
development experiment, not an independently evaluated depth selector.
"""

import argparse

import numpy as np
from route3_ff_optics.data import dump

from src.ff_disparity import RADIUS
from src.ff_video_priors import choose_prior, focus_cost

from .fixed import observations, optics, prepare
from .inputs import DEST
from .metrics import CODES
from .more_inputs import MORE, codes
from .stats import paired, read, video_rows, video_summary

HERE = DEST / "subject-spread"


def select(task):
    path = HERE / (task + ".json")
    if path.exists():
        raise FileExistsError(path)
    results = {}
    for name in codes() if task == "pull" else CODES:
        costs = {}
        if task == "pull":
            location = MORE / name
            mask = np.load(location / "track.npy", mmap_mode="r")
        else:
            observed = observations(name)
        for prior in ("vda", "dpL"):
            if task == "pull":
                with np.load(location / f"camera-{prior}.npz") as controls:
                    q = controls["q"]
                strength = RADIUS
                anchor = np.full(len(q), (1 + 8.0 / RADIUS) / 2)
            else:
                q, anchor, mask = prepare(name, prior, observed)
                # The track's assigned radius is a supplied camera control.
                # Never open the output images or the score JSON for a decision.
                strength = RADIUS
                if task == "request":
                    command = read(observed[0] / "scene.json")["k"]
                    _, strength, _ = optics(q, anchor, mask, float(command))
            costs[prior] = focus_cost(q, mask, anchor, strength)
        results[name] = {"cost_px": costs, **choose_prior(costs)}
    dump(path, results)


def audit(task):
    decisions = read(HERE / (task + ".json"))
    if task == "pull":
        source = video_rows(["large", "more"])
        pair = {"vda": "mv", "dpL": "point-dpL-query"}
    else:
        source = video_rows(["fixed", "request", "sizes"])
        prefix = "request-" if task == "request" else ""
        pair = {"vda": prefix + "vda", "dpL": prefix + "dpL"}
    data = {n: source[v] for n, v in pair.items()}
    chosen = {}
    for method in ("primary", "secondary"):
        data[method] = {k: data[v[method]][k] for k, v in decisions.items()}
        chosen[method] = sum(v[method] == "dpL" for v in decisions.values())
    out = video_summary(data, comparisons=[(m, p) for m in chosen for p in pair])
    out["chosen_DP2L"] = chosen
    return out


def interaction(rows, methods, names):
    """Change the prior at both renderers on exactly the same clips.

    A difference of paired differences describes an empirical interaction,
    not a causal identification of the underlying physical error. Aperture
    conversion and the estimated focal surface may change with the prior.
    """
    out = {}
    for score in ("PSNR", "LPIPS", "RM", "FD"):
        diff = {}
        for tag, arms in methods.items():
            value = {}
            for prior, arm in arms.items():
                if not set(names).issubset(rows[arm]):
                    raise ValueError((arm, "incomplete evaluation"))
                value[prior] = np.array([rows[arm][n]["mean"][score] for n in names])
            diff[tag] = value["dpL"] - value["vda"]
        summary = {"DP2L_minus_VDA": {tag: paired(v, 0, bootstrap=True) for tag, v in diff.items()}}
        for tag in [name for name in methods if name != "ATB"]:
            equal = np.sign(diff[tag]) == np.sign(diff["ATB"])
            joint = paired(diff[tag], diff["ATB"], bootstrap=True)
            joint["same_sign"] = int(equal.sum())
            joint["both_increase"] = int(((diff[tag] > 0) & (diff["ATB"] > 0)).sum())
            joint["both_decrease"] = int(((diff[tag] < 0) & (diff["ATB"] < 0)).sum())
            if tag == "query":
                without = np.asarray([n not in {"take-19", "take-46"} for n in names])
                joint["without_19_46"] = paired(diff[tag][without], diff["ATB"][without])
            summary[tag + "_minus_ATB"] = joint
        out[score] = summary
    return out


def matched_camera():
    """Transfer identical clip decisions to the comparison methods including ATB."""
    options = {}
    for task in ("pull", "fixed", "request"):
        decisions = read(HERE / (task + ".json"))
        if task == "pull":
            rows = video_rows(["more", "large", "large-ATB"])
            methods = {
                "ATB": {"dpL": "ATB-dpL", "vda": "ATB-vda"},
                "base": {"dpL": "point-dpL-rack", "vda": "auto"},
                "query": {"dpL": "point-dpL-query", "vda": "mv"},
            }
        else:
            rows = video_rows(["fixed", "sizes", "request", "large-fixed", "fixed-atb"])
            requested = task == "request"
            methods = {
                "ATB": {
                    "vda": "ATB-request-vda" if requested else "ATB",
                    "dpL": "ATB-request-dpL" if requested else "ATB-dpL",
                },
                "base": {
                    "vda": "request-vda" if requested else "vda",
                    "dpL": "request-dpL" if requested else "dpL",
                },
            }
        src = {
            m: {k: rows[versions[d["primary"]]][k] for k, d in decisions.items()}
            for m, versions in methods.items()
        }
        pairs = [("base", "ATB")]
        if task == "pull":
            pairs.extend([("query", "base"), ("query", "ATB")])
        options[task] = video_summary(src, comparisons=pairs)
        options[task]["interaction"] = interaction(rows, methods, sorted(decisions))
    return options


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["select", "audit", "matched"])
    args = p.parse_args()
    groups = ("pull", "fixed", "request")
    if args.task == "matched":
        dump(HERE / "matched.json", matched_camera())
    elif args.task == "select":
        for k in groups:
            select(k)
            print(k, flush=True)
    else:
        dump(HERE / "stats.json", {k: audit(k) for k in groups})
