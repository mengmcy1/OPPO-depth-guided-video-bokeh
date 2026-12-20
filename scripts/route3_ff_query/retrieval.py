"""Which colours were available, preferred, used, and changed the hidden plate?

Analysis only on the B training partition's 30 held-out scenes. Peeling labels
are read *after* the two forward passes and play no part in selection.
"""

import argparse
import json
import time

import numpy as np
import torch
from route3_ff_optics.data import OUT, dump, split
from route3_ff_optics.hidden import label

from src.aperture_renderer import srgb_to_linear
from src.ff_optical_gs import display

from .data import DEST, load_bank, load_base, load_trained


def record(surface, base, truth, masks, source, x, mask):
    observed = source[0, :, :3].float() / 255
    valid = source[0, :, 5] > 0
    allowed = valid & (source[0, :, :3] != x[0, :3]).any(1)
    err = (observed - display(truth)).square().mean(1)
    match = err < (0.05**2)
    raw = (valid & match).any(0)
    candidate = (allowed & match).any(0)
    prob = surface.weights[0, :, 0]
    mass = prob.sum(0)
    prob = prob / mass.clamp_min(1.0e-7)
    pick = surface.logits[0, :-1].argmax(0)
    best = (allowed & match).gather(0, pick[None])[0]
    logits = surface.logits[0].argmax(0)
    front = logits != len(source[0])
    amount = surface.opacity[0, 0]
    current = surface.background()[0]
    intended = (prob[:, None] * srgb_to_linear(observed)).sum(0)
    unmodified = surface.base.bg[0]
    expanded = torch.lerp(unmodified, intended, amount[None])

    def error(plane):
        return (display(plane) - display(truth[0])).square().mean(0)

    before = error(base.bg[0])
    after = error(current)
    values = {
        "available": raw,
        "usable": candidate,
        "has_any": allowed.any(0),
        "selected": best,
        "winner": front,
        "winner_hit": best & front,
        "learned_probability": (prob * match).sum(0),
        "uniform_probability": (match & allowed).sum(0) / allowed.sum(0).clamp_min(1),
        "blend": amount,
        "blend_gt_0.05": amount > 0.05,
        "clipped": ((current - expanded).abs().amax(0) > 0.001) & (amount > 0.05),
        "changed": (display(current) - display(base.bg[0])).abs().amax(0) > 2 / 255,
        "improved": after + 1.0e-6 < before,
        "worse": before + 1.0e-6 < after,
        "before": before,
        "after": after,
    }
    regions = {
        "edge": mask,
        "accessible": mask & candidate,
        "no_match": mask & ~candidate,
        "far_target": mask & masks[1],
    }
    # Keep the edge definition identical to the source-support audit.
    return {
        name: {"n": int(zone.sum()), **{k: float(v[zone].double().sum()) for k, v in values.items()}}
        for name, zone in regions.items()
    }


def summarize(root):
    files = [root / (name + ".json") for name in split()[1]]
    if not all(v.exists() for v in files):
        return
    rows = [json.loads(v.read_text()) for v in files]
    summary = {}
    for model in rows[0]:
        summary[model] = {}
        for region in rows[0][model]:
            vals = [r[model][region] for r in rows]
            n = sum(z["n"] for z in vals)
            entry = {k: sum(z[k] for z in vals) / max(n, 1) for k in vals[0] if k != "n"}
            for k in ("before", "after"):
                entry["psnr_" + k] = -10 * np.log10(max(1.0e-10, entry.pop(k)))
            entry["n"] = n
            summary[model][region] = entry
        reference = json.loads((DEST / "hold-exact-support.json").read_text())
        main = summary[model]["edge"]
        assert main["n"] == reference["n"]
        assert abs(main["available"] - reference["summary"]["reader8"]["ratio"][1]) < 1.0e-4
        print(model, main, flush=True)
    if not (root / "totals.json").exists():
        dump(root / "totals.json", summary)


@torch.inference_mode()
def run(args):
    root = DEST / "retrieval"
    start = time.monotonic()
    nets = {}
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    for name in split()[1][args.start : args.end]:
        dest = root / (name + ".json")
        if dest.is_file():
            continue
        if not nets:
            for key, seed in (("coherent", 1217), ("coherent17", 17)):
                nets[key] = (load_base(seed), load_trained(key)[0])
        x = (
            torch.as_tensor(np.load(OUT / "batch" / name / "x.npy")[:, :, :5].copy(), device="cuda")
            .permute(2, 0, 1)[None]
            .contiguous()
        )
        source = load_bank(name, (0, 0, 512, 0), x, "long")
        predictions = {}
        for key, (encoder, reader) in nets.items():
            base = encoder(x)
            predictions[key] = (reader(base, x, source), base)
        gt, regions = label(name)
        alpha, z, b, edge = np.load(OUT / "batch" / name / "labels.npy").astype("f").transpose(2, 0, 1)
        mask = torch.as_tensor((alpha > 0.98) & (b > 0) & (b < 0.97 * z) & (edge > 0), device="cuda")
        result = {
            k: record(surface, base, gt, regions, source, x, mask)
            for k, (surface, base) in predictions.items()
        }
        dump(dest, result)
        print(name, round(time.monotonic() - start, 3), flush=True)
    summarize(root)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=30)
    run(p.parse_args())
