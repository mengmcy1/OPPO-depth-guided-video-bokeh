"""Contact versus co-motion for complementary objects, with fixed proposals."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.ff_subject_vote import associated_part
from src.ff_video_io import dump

from .davis import rgb_only, scaled
from .stats import paired, read
from .subject_vote import tracks
from .subject_windows import images, masks


def predict(args):
    root = args.root
    rows = {}
    if args.pool == "first":
        for name, entry in read(root / "veto-subject/choice.json").items():
            if entry["previous"] or not entry["use_expanded"]:
                continue
            rgb = scaled(rgb_only(name, source=args.source))
            a, b = tracks(args.data / "davis/controls" / name)
            rows[name] = associated_part(rgb, a, b, entry)
    else:
        for r in read(root / "windows/plan.json"):
            base = root / "windows" / args.pool / r["code"]
            entry = read(base / "track.json")["decision"]
            if entry["previous"] or not entry["use_expanded"]:
                continue
            a, b = masks(base)
            rows[r["code"]] = associated_part(images(args, r), a, b, entry)
    print(args.pool, rows)
    dump(root / f"links/{args.pool}.json", rows)


def evaluate(args):
    root = args.root
    associations = read(root / f"links/{args.pool}.json")
    first = args.pool == "first"
    if first:
        stored = read(root / "veto-subject/iou.json")["by_clip"]
        table = {
            c: dict(clip=c, previous=a["previous"][0], baseline=a["vote"][0], start=0)
            for c, a in stored.items()
        }
    else:
        offsets = {r["code"]: r["start"] for r in read(root / "windows/plan.json")}
        saved = read(root / "windows" / args.pool / "scores.json")["by_window"]
        table = {
            a["window"]: dict(
                clip=a["clip"], previous=a["previous"], baseline=a["veto"], start=offsets[a["window"]]
            )
            for a in saved
        }
    for name, row in table.items():
        a = row["baseline"]
        row["contact"] = a
        row["co_motion"] = a
        if name not in associations:
            continue
        if first:
            old, new = tracks(args.data / "davis/controls" / name)
        else:
            old, new = masks(root / "windows" / args.pool / name)
        labels = args.davis / "Annotations/Full-Resolution" / row["clip"]
        iou = []
        for j in range(25):

            def resize(m):
                return cv2.resize(m.astype("uint8"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 0

            with Image.open(labels / f"{row['start'] + j:05}.png") as im:
                truth = resize(np.asarray(im) > 0)
            q = resize(old[j] | new[j])
            union = (truth | q).sum()
            iou.append(float((truth & q).sum() / union) if union else 1.0)
        row["blind_union"] = float(np.mean(iou))
        for k in ("contact", "co_motion"):
            if associations[name][k]:
                row[k] = row["blind_union"]
        print(name, row)
    keys = ("previous", "baseline", "contact", "co_motion")
    by_video = {}
    for c in sorted(set(v["clip"] for v in table.values())):
        by_video[c] = {k: float(np.mean([t[k] for t in table.values() if t["clip"] == c])) for k in keys}
    series = {k: [row[k] for row in by_video.values()] for k in keys}
    summary = {k: float(np.mean(values)) for k, values in series.items()}
    print(args.pool, len(by_video), summary)
    dump(
        root / f"links/{args.pool}-score.json",
        dict(
            by_window=table,
            by_video=by_video,
            mean=summary,
            paired={k: paired(v, series["previous"], bootstrap=True) for k, v in series.items()},
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("choose", "score"))
    cli.add_argument("--pool", choices=("first", "vda", "dpL"), required=True)
    for key in ("root", "source", "davis", "data"):
        cli.add_argument("--" + key, type=Path, required=True)
    opt = cli.parse_args()
    cv2.setNumThreads(1)
    (predict if opt.mode == "choose" else evaluate)(opt)
