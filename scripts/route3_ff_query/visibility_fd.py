"""Investigate the largest increase in RAFT disagreement under matched translations."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .edge_sequence_score import load_frames
from .metrics import tensor
from .motion_flow_probe import fields
from .motion_variants import frame_path
from .stats import read


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    raft = load_raft()
    refsource = SimpleNamespace(archive=args.archive, frames=args.baseline / "sequence")
    results = {}
    for p in ("vda", "dpL"):
        rows = [read(path)["fixed"] for path in sorted(args.scores.glob("take-??.json"))]
        assert len(rows) == 48
        deltas = np.asarray([np.subtract(x[p]["after"]["pair_fd"], x[p]["before"]["pair_fd"]) for x in rows])
        clip, j = np.unravel_index(deltas.argmax(), deltas.shape)
        j = int(j)
        code = rows[clip]["code"]
        gt = np.load(args.data / "more" / code / "target.npy", "r")[j : j + 2].copy()
        a, b = [], []
        for ii in (j, j + 1):
            im = load_frames(refsource, code, ii, p)["after"]
            a.append(im)
            with np.load(frame_path(args.frames, code, p, ii)) as z:
                b.append(im + z["fixed"] if z["active"] else im)
        a, b = map(np.stack, (a, b))
        motions = {}
        for tag, im in (("before", a), ("after", b)):
            probes = [fields(tensor(gt), tensor(im), raft, dx) for dx in (0, -1, 1)]
            baseline = rows[clip][p][tag]
            np.testing.assert_allclose(probes[0]["fd"], baseline["pair_fd"][j], atol=3.0e-5, rtol=3.0e-5)
            motions[tag] = dict(views=probes, mean=baseline["mean"], pair_rm=baseline["pair_rm"][j])
        # Determine what fraction of the anomalous field is outside pixels
        # changed by the renderer in either frame.
        z = tensor(gt)
        change = np.any(a != b, axis=(0, 3))
        native = {}
        for tag, im in (("before", a), ("after", b)):
            model, transform = raft
            candidate = tensor(im)
            x, y = transform(torch.stack([z[0], candidate[0]]), torch.stack([z[1], candidate[1]]))
            motion = model(x, y)[-1]
            error = (motion[1] - motion[0]).abs().mean(0)
            native[tag] = error.cpu().numpy()
        delta = native["after"] - native["before"]
        gain = np.maximum(0.0, delta)
        results[p] = dict(
            code=code,
            frames=[j + 1, j + 2],
            rows=motions,
            mean_increase=float(deltas.mean()),
            omit_pair=float((deltas.sum() - deltas.max()) / (deltas.size - 1)),
            omit_clip=float(np.delete(deltas, clip, axis=0).mean()),
            delta=float(deltas.max()),
            edited_fraction=float(change.mean()),
            positive_extra_outside=float(gain[~change].sum() / max(float(gain.sum()), 1.0e-9)),
        )
        print(p, code, j, results[p]["positive_extra_outside"], flush=True)
        diffs = (abs(b.astype("i2") - a) * 4).clip(0, 255).astype("uint8")
        panels = []
        for t in range(2):
            panels.append(np.hstack([gt[t], a[t], b[t], diffs[t]]))
        args.out.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.out / (p + ".png")), np.vstack(panels)[:, :, ::-1])
    dump(args.out / "summary.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("frames", "data", "archive", "baseline", "scores", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    run(p.parse_args())
