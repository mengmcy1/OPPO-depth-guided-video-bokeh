"""Score a finished edge_sequence render against its same-machine baseline."""
import argparse
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_motion.scene import manifest

from src.ff_edge_repair import SELECTED
from src.ff_video_io import dump
from src.ff_video_models import load_raft, require_file

from .metrics import metric, metrics_setup, regions, tensor
from .more import COUNT, Reference, sample_points
from .more_inputs import codes
from .more_score import load_extra
from .motion_report import METRICS
from .motion_sequence import unpack
from .motion_sequence_exposure import exposure
from .motion_variants import PRIORS, TIMES, frame_path
from .occlusion_motion import render_mask
from .stats import compare_sse, db, paired, read


def load_frames(args, code, j, prior):
    source = frame_path(args.archive / "sequence", code, prior, j)
    base = unpack(source)[0]["motion_gs"]
    with np.load(frame_path(args.frames, code, prior, j)) as z:
        out = base + z[SELECTED]
    return dict(before=base, after=out)


@torch.inference_mode()
def score(args):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    metric_dir = args.assets / "models/metrics"
    require_file(metric_dir / "hub/checkpoints/squeezenet1_1-b8a52dc0.pth")
    raft = load_raft()
    os.environ["TORCH_HOME"] = str(metric_dir)
    library = manifest(args.assets / "data/processed/route3-v2data-2026-11-20/A/manifest.json")
    plan = read(args.plan)
    refs = {s["code"]: s for s in plan}
    rays = sample_points(256)
    models = (*metrics_setup(False)[:2], raft)
    start = time.monotonic()
    for code in args.clips:
        dest = args.out / (code + ".json")
        if dest.exists():
            continue
        status = read(args.frames / code / "complete.json")
        if status != dict(clip=code, frames=COUNT, samples=32, method=SELECTED, priors=list(PRIORS)):
            raise ValueError(status)
        ref, edge, zones, static = load_extra(code, more=args.data / "more", plan=plan, library=library,
                                              assets=args.assets)
        valid = regions(edge, zones, static)
        target = tensor(ref)
        camera = Reference(refs[code], root=args.assets, library=library)
        old = read(args.archive / "sequence-exposure" / f"{code}.json")
        past = {}
        outputs = {p: [] for p in PRIORS}
        weights = {p: [] for p in PRIORS}
        for j in range(COUNT):
            _, w, _ = render_mask(camera, j, rays, check=j not in TIMES)
            for p in PRIORS:
                images = load_frames(args, code, j, p)
                outputs[p].append(images["after"])
                table = exposure(images, ref[j], w, past.get(p))
                prior = old["frames"][j][p]["scores"]["motion_gs"]
                np.testing.assert_allclose(table["before"], prior, rtol=2e-4, atol=2e-5)
                past[p] = w, ref[j], images
                weights[p].append(table)
        result = dict(code=code, kind=refs[code]["kind"], method=SELECTED)
        for p in PRIORS:
            base = read(args.archive / "sequence-scores" / code / (p + ".json"))["values"]["motion_gs"]
            revised = metric(target, tensor(np.stack(outputs[p])), valid, models, use_flow=True)
            for area in ("full", "boundary", "core"):
                assert base["sse"][area][0] == revised["sse"][area][0]
            result[p] = dict(before=base, after=revised, weights=weights[p])
        dump(dest, result)
        print(code, round(time.monotonic() - start, 1), flush=True)


def table(items, p):
    result = {}
    for k in ("before", "after"):
        whole = {m: float(np.mean([r[p][k]["mean"][m] for r in items])) for m in METRICS}
        for area in ("full", "boundary", "core", "background", "noncut_boundary"):
            value = np.sum([r[p][k]["sse"][area] for r in items], axis=0)
            whole["pooled_" + area] = db(*value)
        mass, error, pairs, temporal = np.sum([f[k] for r in items for f in r[p]["weights"]], axis=0)
        whole.update(visible=db(mass, error), visible_rm=temporal / pairs)
        result[k] = whole
    contrasts = {}
    for m in METRICS:
        left, right = [[r[p][k]["mean"][m] for r in items] for k in ("after", "before")]
        contrasts[m] = paired(left, right, tol=1e-7, bootstrap=True)
    for area in ("full", "boundary", "core", "background", "noncut_boundary"):
        left, right = [np.array([r[p][k]["sse"][area] for r in items]) for k in ("after", "before")]
        contrasts["pooled_" + area] = compare_sse(left, right)
    for name, indices in (("visible", range(COUNT)), ("visible_other22", [j for j in range(COUNT) if j not in TIMES])):
        left, right = [np.array([np.sum([r[p]["weights"][j][k][:2] for j in indices], axis=0)
                                 for r in items]) for k in ("after", "before")]
        contrasts[name] = compare_sse(left, right)
    result["after_minus_before"] = contrasts
    return result


def summarize(out):
    rows = [read(out / (code + ".json")) for code in codes()]
    if len(rows) != 48 or not all(r["method"] == SELECTED and r["code"] == c for r, c in zip(rows, codes())):
        raise ValueError("Different model or clip")
    groups = dict(all=rows, front=[r for r in rows if r["kind"] == "front"],
                  other=[r for r in rows if r["kind"] != "front"])
    result = {p: {g: table(items, p) for g, items in groups.items()} for p in PRIORS}
    dump(out / "summary.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "assets", "frames", "archive", "plan", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--clips", nargs="+", choices=codes(), default=codes())
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.summary:
        summarize(args.out)
    else:
        score(args)
