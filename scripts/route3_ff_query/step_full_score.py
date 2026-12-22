"""Score true unsigned RGB8 changes against the previous 48-clip run.

Every frame in a clip with any changed pixel is scored. An unchanged clip
copies its matched measurements, including the moving aperture visibility.
"""

import argparse
import os
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from route3_ff_motion.scene import manifest

from src.ff_video_io import dump
from src.ff_video_models import load_raft, require_file

from .edge_sequence_score import load_frames, table
from .metrics import metric, metrics_setup, regions, tensor
from .more import COUNT, Reference, sample_points
from .more_inputs import codes
from .more_score import load_extra
from .motion_sequence_exposure import exposure
from .motion_variants import PRIORS, TIMES, frame_path
from .occlusion_motion import render_mask
from .stats import read

ARMS = ("net", "checked")


def summary(root, arms=ARMS):
    rows = [read(root / f"{k}.json") for k in codes()]
    result = {}
    for a in arms:
        group = [z[a] for z in rows]
        result[a] = {}
        for p in PRIORS:
            result[a][p] = {
                "all": table(group, p),
                "front": table([r for r in group if r["kind"] == "front"], p),
                "other": table([r for r in group if r["kind"] != "front"], p),
                "changed_frames": int(sum(r[p]["changed_frames"] for r in group)),
                "changed_clips": int(sum(r[p]["changed_frames"] > 0 for r in group)),
            }
    dump(root / "summary.json", result)


@torch.inference_mode()
def score(args):
    arms = args.arms
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    source = SimpleNamespace(archive=args.archive, frames=args.baseline / "sequence")
    raft = load_raft()
    metric_dir = args.assets / "models/metrics"
    require_file(metric_dir / "hub/checkpoints/squeezenet1_1-b8a52dc0.pth")
    os.environ["TORCH_HOME"] = str(metric_dir)
    models = (*metrics_setup(False)[:2], raft)
    library = manifest(args.assets / "data/processed/route3-v2data-2026-11-20/A/manifest.json")
    plan = read(args.plan)
    refs = {s["code"]: s for s in plan}
    rays = sample_points(256)
    start = time.monotonic()
    for code in args.clips:
        out = args.out / f"{code}.json"
        if out.is_file():
            continue
        if not (args.frames / code / "ready.json").is_file():
            if args.available:
                continue
            raise FileNotFoundError(code)
        meta = read(args.frames / code / "ready.json")
        if (meta["frames"], meta["clip"], meta["samples"]) != (COUNT, code, 32):
            raise ValueError(code)
        old = read(args.baseline / "sequence-scores" / f"{code}.json")
        assert old["code"] == code and old["kind"] == refs[code]["kind"]
        changed = {}
        for p in PRIORS:
            for a in arms:
                changed[p, a] = 0
            for j in range(COUNT):
                with np.load(frame_path(args.frames, code, p, j)) as f:
                    if f["active"]:
                        for a in arms:
                            assert f[a].shape == (576, 1024, 3) and f[a].dtype == np.uint8
                            changed[p, a] += int(f[a].any())
        outputs = {(p, a): [] for p in PRIORS for a in arms}
        weights = {k: [] for k in outputs}
        if any(changed.values()):
            ref, edge, zones, static = load_extra(
                code, more=args.data / "more", plan=plan, library=library, assets=args.assets
            )
            valid = regions(edge, zones, static)
            target = tensor(ref)
            camera = Reference(refs[code], root=args.assets, library=library)
            past = {}
            for j in range(COUNT):
                _, w, _ = render_mask(camera, j, rays, check=j not in TIMES)
                for p in PRIORS:
                    if not any(changed[p, k] for k in arms):
                        continue
                    base = load_frames(source, code, j, p)["after"]
                    imgs = {"before": base}
                    with np.load(frame_path(args.frames, code, p, j)) as f:
                        for a in arms:
                            if changed[p, a]:
                                pic = base + f[a] if f["active"] else base
                                outputs[p, a].append(pic)
                                imgs[a] = pic
                    values = exposure(imgs, ref[j], w, past.get(p))
                    past[p] = (w, ref[j], imgs)
                    stable = old[p]["weights"][j]["after"]
                    np.testing.assert_allclose(values["before"], stable, rtol=2e-4, atol=2e-5)
                    for a in arms:
                        if changed[p, a]:
                            weights[p, a].append(dict(before=stable, after=values[a]))
        result = {a: dict(code=code, kind=old["kind"]) for a in arms}
        for (p, a), count in changed.items():
            prev = old[p]["after"]
            if count:
                img = tensor(np.stack(outputs[p, a]))
                new = metric(target, img, valid, models, use_flow=True)
                for group in ("full", "boundary", "core"):
                    assert new["sse"][group][0] == prev["sse"][group][0]
                probes = weights[p, a]
                del img
            else:
                new = prev
                probes = [dict(before=r["after"], after=r["after"]) for r in old[p]["weights"]]
            result[a][p] = dict(before=prev, after=new, weights=probes, changed_frames=count)
        dump(out, result)
        print(code, list(changed.values()), round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "archive", "assets", "plan", "frames", "baseline", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--available", action="store_true")
    parser.add_argument(
        "--arms", nargs="+", choices=(*ARMS, "fixed", "flat", "deep", "collapse"), default=ARMS
    )
    parser.add_argument("--clips", nargs="+", choices=codes(), default=codes())
    args = parser.parse_args()
    if args.summary:
        summary(args.out, args.arms)
    else:
        score(args)
