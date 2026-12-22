"""Verify hidden point colors with future RGB not used in the four-donor update.

Relative motion comes from visible surfaces, so measurements are proxy errors.
VDA, SAM and the original clip prior may already use frames across the sequence.
The diagnostic does not define an independent test set.
"""

from pathlib import Path

import numpy as np
import torch

from src.ff_hidden_transport import transport
from src.ff_optical_gs import display, pull_views
from src.ff_query_flow import raw_flow
from src.ff_video_io import dump

from .stats import db, read


def witness(rgb, j, ids, views, raft, fit, bank, plates, masks, disk, r):
    # Use other, strictly later RGB. No frame used by the four-source update
    # or a causal state can supply a witness for the same update.
    indices = [j + q for q in (2, 6, 8, 10) if j + q < len(rgb) and j + q not in ids]
    record = {"frame": j, "tested": indices, "accepted": [], "groups": {}}
    if not indices:
        return record
    ref = views[j]
    flow = raw_flow(*raft, rgb[j], rgb[indices])
    records = []
    for i, pair in zip(indices, flow, strict=True):
        move, _ = fit(ref, views[i], pair[:, rgb.shape[1] - bank.alpha.shape[0] :, : bank.alpha.shape[1]])
        if not move:
            continue
        y = views[i]
        shift = move[-1]
        observed = transport(y.clean[None].float(), shift)[0] > 0.99
        depth = transport(y.depth[None], shift)[0] + y.anchor - ref.anchor
        rgb_i = transport(y.raw, shift)
        ok = observed & ((depth - bank.far).abs() < 0.10) & masks["hidden"]
        records.append((rgb_i, ok))
        record["accepted"].append(i)
    if not records:
        return record
    images, good = [torch.stack(m) for m in zip(*records, strict=True)]
    n = good.sum(0)
    # At most one vote per current point, irrespective of donor count.
    target = (images * good[:, None]).sum(0) / n.clamp_min(1)
    diffs = (display(images) - display(target)).abs().mean(1)
    agree = ((diffs * good).amax(0) < 0.05) & (n >= 2)
    gap = (bank.near - bank.far).clamp_min(0)
    cover = pull_views(bank.alpha[None], gap, disk * r, disk.new_zeros(len(disk)))[:, 0]
    weight = (1.0 - cover.mean(0)).clamp(0.0, 1.0)
    valid = (n > 0) & (weight > 0.001)
    active = masks["memory"] | masks["direct"] | masks["gradient"]
    sets = {
        "seen": valid,
        "overlap": valid & active,
        "consistent": valid & active & agree,
        "memory_only": valid & masks["additional"],
        "shared": valid & masks["gradient"] & masks["direct"],
    }
    err = {k: (display(v) - display(target)).square().mean(0) for k, v in plates.items()}
    for k, which in sets.items():
        use = which * weight
        if not which.any():
            continue
        record["groups"][k] = dict(
            n=int(which.sum()),
            mass=float(use.sum()),
            sse={k: float((use * value).double().sum()) for k, value in err.items()},
        )
    return record


def summarize(folder):
    rows = [read(p) for p in sorted(Path(folder).glob("?????.json"))]
    assert len(rows) == 25
    result = dict(
        n=len(rows),
        accepted=sum(len(r["accepted"]) for r in rows),
        attempted=sum(len(r["tested"]) for r in rows),
        groups={},
    )
    for k in sorted(set(k for r in rows for k in r["groups"])):
        valid = [r["groups"][k] for r in rows if k in r["groups"]]
        den = sum(q["mass"] for q in valid)
        scores = {name: db(den, sum(q["sse"][name] for q in valid)) for name in valid[0]["sse"]}
        per = np.array([[db(q["mass"], q["sse"][name]) for name in scores] for q in valid])
        delta = per - per[:, 0:1]
        result["groups"][k] = dict(
            frames=len(valid),
            points=sum(q["n"] for q in valid),
            mass=den,
            psnr=scores,
            median_vs_local=dict(zip(scores, np.median(delta, 0))),
            wins=dict(zip(scores, (delta > 1.0e-6).sum(0).tolist())),
        )
    dump(folder / "ready.json", result)
