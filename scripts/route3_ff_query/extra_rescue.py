"""Post-hoc negative-space diagnostic for an automatic background selection.

Never writes to controls/, render/ or scores/. The trigger and the point
generation use only the selected track. Evaluate after all retries are stored.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_subject_vote import spans_frame
from src.ff_video_io import dump
from src.ff_video_models import sammodel
from src.ff_video_subjects import track

from .davis import rgb_only, scaled
from .extra_metrics import reference, signals
from .motion_variants import PRIORS
from .stats import read
from .subject_windows import save


def islands(mask):
    """Keep large interior components. Do not invert the entire frame."""
    if mask.ndim != 2 or mask.dtype != bool:
        raise ValueError("Expected a Boolean mask")
    count, labels, stats, _ = cv2.connectedComponentsWithStats((~mask).astype("uint8"))
    bounds = np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    area = stats[:, cv2.CC_STAT_AREA].copy()
    area[bounds] = 0
    area[0] = 0
    cutoff = max(mask.size / 1024, float(area.max()) * 0.25)
    keep = np.argsort(-area, kind="stable")[:3]
    keep = keep[area[keep] >= cutoff]
    valid = np.zeros(count, bool)
    valid[keep] = True
    return valid[labels], labels, keep


def seeds(mask):
    sel, labels, ids = islands(mask)
    if not len(ids):
        return []
    distance = cv2.distanceTransform(sel.astype("uint8"), cv2.DIST_L2, 5)
    targets = []
    for k in ids:
        y, x = np.unravel_index(np.where(labels == k, distance, -1).argmax(), mask.shape)
        targets.append([int(x), int(y)])
    return targets


def scan(root):
    keys = []
    for row in read(root / "controls/plan.json"):
        for p in PRIORS:
            code = row["code"]
            with np.load(root / f"controls/{p}/{code}/accepted.npz") as f:
                x = np.unpackbits(f["m"], axis=2) > 0
            if spans_frame(x):
                keys.append((code, p))
    return keys


@torch.inference_mode()
def infer(args):
    home = args.root / "rescue"
    cases = scan(args.root)
    model = None
    for code, p in cases:
        dest = home / code / p
        if (dest / "done.json").is_file():
            continue
        masks, meta = signals(args.root, code, p)
        x = masks["linked"]
        # A single prompt per large hole. An ambiguous second segmentation
        # stays in the diagnostic even if its candidate is poor.
        locations = seeds(x[0])
        raw = np.stack([islands(q)[0] for q in x])
        rgb = scaled(rgb_only(code, source=args.root / "source"))
        accepted = []
        details = []
        dest.mkdir(exist_ok=True, parents=True)
        if model is None:
            model = sammodel()
        for xy in locations:
            try:
                y, missing = track(model, dest, rgb, xy)
            except ValueError as exc:
                if str(exc) != "No detected subject in any frame":
                    raise
                details.append(dict(xy=xy, kept=False, lost=len(x)))
                continue
            area = y.sum((1, 2))
            precision = (y & ~x).sum((1, 2)) / np.maximum(area, 1)
            clear = precision > 0.5
            clear[missing] = False
            ok = bool(clear.sum() * 2 > len(x) and not spans_frame(y))
            details.append(dict(xy=xy, kept=ok, support_frames=int(clear.sum()), lost=len(missing)))
            if ok:
                accepted.append(y)
        new = np.logical_or.reduce(accepted) if accepted else x
        alternative = masks["single"] if meta["use_expanded"] else masks["multiple"]
        results = dict(old=x, inverse=~x, other=alternative, islands=raw, retry=new)
        save(dest / "tracks.npz", **{k: np.packbits(v, axis=2) for k, v in results.items()})
        dump(dest / "done.json", dict(clip=code, prior=p, seeds=details, used=len(accepted)))
        print(code, p, details, flush=True)
    path = home / "cases.json"
    if path.is_file():
        assert read(path) == [list(c) for c in cases]
    else:
        dump(path, cases)


def measure(args):
    home = args.root / "rescue"
    cases = read(home / "cases.json")
    rows = []
    for code, p in cases:
        with np.load(home / code / p / "tracks.npz") as z:
            raw = {k: np.unpackbits(z[k], axis=2) > 0 for k in z.files}
        stats = {k: [] for k in raw}
        for j in range(25):
            label = reference(args.root / "source/eval" / code, j)
            for k, item in raw.items():
                y = (
                    cv2.resize(item[j].astype("uint8"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT)
                    > 0
                )
                stats[k].append((y & label).sum() / max(1, (y | label).sum()))
        means = {k: float(np.mean(v)) for k, v in stats.items()}
        np.testing.assert_allclose(
            means["old"], read(args.root / f"selection/{p}/{code}.json")["levels"]["linked"][0]
        )
        rows.append(dict(clip=code, p=p, means=means))
        print(code, p, means)
    path = home / "spatial.json"
    if path.exists():
        assert read(path) == rows
    else:
        dump(path, rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("select", "score"))
    cli.add_argument("--root", type=Path, required=True)
    args = cli.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    (infer if args.mode == "select" else measure)(args)
