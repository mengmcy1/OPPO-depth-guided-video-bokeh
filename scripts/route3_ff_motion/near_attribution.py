"""Check local distinguishability and the complete RGB/track/disparity factorial.

Only use the pure rear-visible positions defined in the matched-pair diagnostic.
The crossed inputs are interventions, never used for rendering real footage.
"""

import math
from itertools import permutations

import numpy as np
import torch
from route3_ff_atb import put

from route3_ff_motion.near_balance import DEST
from route3_ff_motion.near_pairs import paired_data
from route3_ff_motion.near_train import DATA, load, synth
from route3_ff_motion.rack_weak import networks
from route3_ff_motion.render import restore
from route3_ff_motion.stability import read
from src.ff_near import NearLayer, maximum

CUES = ("rgb", "track", "disparity")


def marginal(p):
    """Mean change over the six cue orders. Slots encode three binary factors."""
    result = np.zeros(3)
    for order in permutations(range(3)):
        state = 0
        for i in order:
            after = state | (1 << i)
            result[i] += p[after] - p[state]
            state = after
    result /= math.factorial(3)
    np.testing.assert_allclose(p[7] - p[0], result.sum(), atol=1.0e-10)
    return dict(zip(CUES, result.tolist(), strict=True))


def supports(front, back, visible):
    rgb = ((front[0] * 255).round() - (back[0] * 255).round()).abs().amax(1, keepdim=True)
    mask = front[1] != back[1]
    field = front[2] != back[2]
    similar = (rgb <= 1) & (~mask) & (~field)

    def same(near, w):
        return maximum(near.float(), w) == 0

    return dict(
        all=visible,
        exact=visible & (rgb == 0) & (~mask) & (~field),
        similar=visible & similar,
        patch9=visible & same(~similar, 9),
        patch33=visible & same(~similar, 33),
        same_d=visible & ~field,
        same_d33=visible & same(field, 33),
        same_mask33=visible & same(mask, 33),
        different_d=visible & field,
        evidence=visible & (front[2] > 1),
        no_evidence=visible & (front[2] <= 1),
    )


@torch.inference_mode()
def measure():
    torch.set_num_threads(2)
    dest = DEST / "counter"
    if (dest / "intervention.json").exists():
        raise FileExistsError(dest)
    refs = read(dest / "coverage-pr.json")
    sample = paired_data(load("dev", "cuda"), DATA, "dev")
    rng = torch.Generator("cuda").manual_seed(refs["seed"])
    neg = torch.Generator("cuda").manual_seed(refs["negative_seed"])
    nets = {"old": networks()["old"]}
    for k in ("balanced", "empty", "rear"):
        nets[k] = restore(NearLayer(infer_missing=True), DEST / k / "net.pt")
    total = {}
    for _ in range(40):
        main, other, strip = synth(
            sample, rng, 32, weak=True, negative="rear", negative_rng=neg, return_region=True
        )
        groups = supports(main, other, strip)
        for label, region in groups.items():
            if label not in total:
                total[label] = dict(n=0, counts={k: np.zeros(12) for k in nets})
            total[label]["n"] += int(region.sum())
        for k, net in nets.items():
            estimates = []
            for bits in range(8):
                args = tuple(main[i] if bits & (1 << i) else other[i] for i in range(3))
                estimates.append(net(*args).opacity)
            front, back = estimates[-1], estimates[0]
            # The last four values are binary decisions and direct within-pair order.
            features = torch.cat(
                [
                    *estimates,
                    (front > 0.5).float(),
                    (back > 0.5).float(),
                    (front > back).float(),
                    (front == back).float(),
                ],
                dim=1,
            )
            for label, region in groups.items():
                total[label]["counts"][k] += (
                    (features * region).sum((0, 2, 3), dtype=torch.float64).cpu().numpy()
                )
    summary = {}
    for name, values in total.items():
        n = values["n"]
        result = {}
        if n:
            for model, array in values["counts"].items():
                p = array / n
                if name == "all":
                    ref = refs["summary"][model]["same_strip"]
                    assert n == ref["positive"] == ref["negative"]
                    np.testing.assert_allclose(
                        p[8:10], [ref["recall_at_half"], ref["false_positive_at_half"]], atol=1.0e-7
                    )
                result[model] = dict(
                    cube=p[:8].tolist(),
                    sensitivity=marginal(p),
                    difference=float(p[7] - p[0]),
                    recall=float(p[8]),
                    fp=float(p[9]),
                    front_higher=float(p[10]),
                    ties=float(p[11]),
                )
        summary[name] = dict(n=n, fraction=n / total["all"]["n"], methods=result)
    assert summary["same_d"]["n"] + summary["different_d"]["n"] == summary["all"]["n"]
    put(dest / "intervention.json", dict(bits=list(CUES), one="use near case", groups=summary))
    for label in ("all", "patch33", "same_d33", "evidence", "no_evidence"):
        v = summary[label]
        print(
            label,
            v["n"],
            v["fraction"],
            [
                (k, round(r["difference"], 3), [round(x, 3) for x in r["sensitivity"].values()])
                for k, r in v["methods"].items()
            ],
            flush=True,
        )


if __name__ == "__main__":
    measure()
