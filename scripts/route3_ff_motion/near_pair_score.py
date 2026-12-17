"""Precision-recall of unthresholded near coverage on paired development crops.

The occupancy mask and rear-order annotations are never passed to a model.
Use an independent negative-only generator. Check the original samples
at their original decision threshold before inspecting any curves.
"""

import numpy as np
import torch
from route3_ff_atb import put

from route3_ff_motion.near_balance import DEST
from route3_ff_motion.near_pairs import paired_data
from route3_ff_motion.near_train import DATA, load, synth
from route3_ff_motion.rack_weak import networks
from route3_ff_motion.render import restore
from route3_ff_motion.stability import read
from src.ff_near import NearLayer

BINS = 4096
CUT = 0.80


def histogram(x):
    # Reserve bin zero for structurally unattainable foreground predictions.
    return np.bincount(np.ceil(x * BINS).astype(np.int32), minlength=BINS + 1)


def diagnostic(pos, neg):
    # Stepwise AP. An unattainable target without admitting exact zeros
    # has no false-positive rate. Bins are a numerical integration device.
    tp = pos[::-1].cumsum()
    fp = neg[::-1].cumsum()
    tpr = tp / tp[-1]
    fpr = fp / fp[-1]
    prec = tp / np.maximum(1, tp + fp)
    i = int(np.searchsorted(tpr, CUT))
    mid = BINS // 2 - 1
    return dict(
        positive=int(tp[-1]),
        negative=int(fp[-1]),
        ap=float(np.sum(prec * pos[::-1]) / tp[-1]),
        recall_at_half=float(tpr[mid]),
        false_positive_at_half=float(fpr[mid]),
        recall_at_positive=float(tpr[-2]),
        fpr_at_80=float(fpr[i]) if i < BINS else None,
        achieved_recall=float(tpr[i]) if i < BINS else None,
    )


@torch.inference_mode()
def rank():
    torch.set_num_threads(2)
    folder = DEST / "counter"
    path = folder / "coverage-pr.json"
    if path.exists():
        raise FileExistsError(path)
    nets = networks()
    del nets["weak"]
    for key in ("balanced", "empty", "rear"):
        nets[key] = restore(NearLayer(infer_missing=True), DEST / key / "net.pt")
    sample = load("dev", "cuda")
    data = paired_data(sample, DATA, "dev")
    labels = read(folder / "validation.json")["weak"]
    rng = torch.Generator("cuda").manual_seed(labels["seed"])
    neg = torch.Generator("cuda").manual_seed(710019)
    baseline = torch.Generator("cuda").manual_seed(labels["seed"])
    groups = ["positive", "negative", "weak_positive", "weak_negative", "absent", "rear", "front"]
    sums = {k: {v: np.zeros(BINS + 1, np.int64) for v in groups} for k in nets}
    soft = {k: [] for k in nets}
    cases = 0
    for _ in range(40):
        orig = synth(sample, baseline, 32, weak=True)
        main, other, strip = synth(
            data, rng, 32, weak=True, negative="rear", negative_rng=neg, return_region=True
        )
        for a, b in zip(orig, main, strict=True):
            assert torch.equal(a, b)
        pos = main[3] > 0.5
        count = pos.sum((1, 2, 3))
        poor = (count > 0) & ((pos & (main[2] > 1)).sum((1, 2, 3)) / count.clamp_min(1) < 0.25)
        cases += int(poor.sum())
        region = strip.cpu().numpy()
        # Thresholded support is only used in these diagnostics.
        truth = pos.cpu().numpy()
        weak = poor.cpu().numpy()
        absent = (count == 0).cpu().numpy()
        for name, net in nets.items():
            a = net(*main[:3]).opacity
            b = net(*other).opacity
            assert torch.isfinite(a).all() and torch.isfinite(b).all()
            soft[name].append(float(abs(a - main[3]).mean()))
            pred = a.cpu().numpy()
            values = [
                pred[truth],
                pred[~truth],
                pred[weak][truth[weak]],
                pred[weak][~truth[weak]],
                pred[absent].ravel(),
                b.cpu().numpy()[region],
                pred[region],
            ]
            for k, v in zip(groups, values, strict=True):
                sums[name][k] += histogram(v)
    assert cases == labels["summary"]["old"]["weak"]["n"]
    table = {}
    for name, v in sums.items():
        exact = labels["summary"][name]["absent"]["output_fraction"]
        np.testing.assert_allclose(
            v["absent"][BINS // 2 + 1 :].sum() / v["absent"].sum(), exact, atol=1.0e-6, rtol=0
        )
        table[name] = dict(
            all=diagnostic(v["positive"], v["negative"]),
            poor=diagnostic(v["weak_positive"], v["weak_negative"]),
            same_strip=diagnostic(v["front"], v["rear"]),
            poor_vs_empty=diagnostic(v["weak_positive"], v["absent"]),
            opacity_mae=float(np.mean(soft[name])),
        )
        print(name, table[name], flush=True)
    with (folder / "histograms.npz").open("xb") as f:
        np.savez_compressed(f, **{name + "_" + k: x for name, v in sums.items() for k, x in v.items()})
    put(
        path,
        dict(
            samples=labels["n"],
            weak_cases=cases,
            seed=labels["seed"],
            negative_seed=710019,
            recall=CUT,
            bins=BINS,
            summary=table,
        ),
    )


if __name__ == "__main__":
    rank()
