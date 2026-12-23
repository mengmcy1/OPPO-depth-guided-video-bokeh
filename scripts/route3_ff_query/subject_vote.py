"""Resolve archived automatic subject alternatives before reading DAVIS labels.

Run choose and score in separate processes. The labels assess agreement
with the annotated region, not a missing human preference for this video.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_subject_vote import confirm_movement, vote
from src.ff_video_io import dump
from src.ff_video_models import image_encoder

from .davis import scaled
from .stats import paired, read


def tracks(folder):
    return tuple(np.load(folder / f"{name}.npy", mmap_mode="r") for name in ("semantic", "cluster"))


def choose(args):
    expected = read(args.guard)
    start = time.monotonic()
    model = None

    def initialize():
        nonlocal model
        if model is None:
            model = image_encoder("cpu")
        return model

    results = {}
    for key, old in sorted(expected.items()):
        folder = args.data / "davis/controls" / key
        single, expanded = tracks(folder)
        missing = [read(folder / f"{k}.json")["lost"] for k in ("semantic", "cluster")]

        class Frames:
            def __len__(self):
                return len(single)

            def __getitem__(self, j):
                src = args.source / f"eval/{key}/rgb/{j:05}.jpg"
                image = cv2.imread(str(src))
                if image is None:
                    raise FileNotFoundError(src)
                return scaled([image])[0]

        decision = vote(Frames(), single, expanded, *missing, initialize)
        if args.motion or args.veto:
            decision = confirm_movement(Frames(), single, expanded, decision, veto=args.veto)
        assert (
            decision["previous"] == old["use_expanded"] and abs(decision["retained"] - old["retained"]) < 1e-7
        )
        results[key] = decision
        if not old["use_expanded"]:
            print(
                key,
                decision["reason"],
                np.round([[v["single"], v["multiple"]] for v in decision["votes"]], 3).tolist(),
                flush=True,
            )
    assert len(results) == 50
    dump(args.dest / "choice.json", results)
    print("seconds", time.monotonic() - start)


def score(args):
    decisions = read(args.dest / "choice.json")
    assert len(decisions) == 50
    metrics = {}
    for name, decision in decisions.items():
        single, multi = tracks(args.data / "davis/controls" / name)
        samples = []
        for j in range(25):
            label = cv2.imread(str(args.source / f"eval/{name}/mask/{j:05}.png"), 0)
            valid = cv2.resize(label, (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 127
            pair = []
            for proposal in (single[j], multi[j]):
                q = (
                    cv2.resize(proposal.astype("uint8"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT)
                    > 0
                )
                overlap = int((q & valid).sum())
                pair.append(
                    [
                        overlap / max(1, (q | valid).sum()),
                        overlap / max(1, valid.sum()),
                        overlap / max(1, q.sum()),
                    ]
                )
            samples.append(pair)
        values = np.asarray(samples)
        a = values.mean(0)
        result = dict(
            single=a[0].tolist(),
            multiple=a[1].tolist(),
            previous=a[int(decision["previous"])].tolist(),
            vote=a[int(decision["use_expanded"])].tolist(),
        )
        metrics[name] = result
        if not decision["previous"]:
            print(name, decision["reason"], np.round(a[:, 0], 5))
    summary = {k: np.mean([v[k] for v in metrics.values()], 0).tolist() for k in next(iter(metrics.values()))}
    stats = paired(
        [r["vote"][0] for r in metrics.values()], [r["previous"][0] for r in metrics.values()], bootstrap=True
    )
    print(summary, stats)
    dump(
        args.dest / "iou.json",
        dict(by_clip=metrics, order=["IoU", "recall", "precision"], mean=summary, paired=stats),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("choose", "score"))
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--motion", action="store_true")
    group.add_argument("--veto", action="store_true")
    for key in ("source", "data", "guard", "dest"):
        cli.add_argument("--" + key, type=Path, required=True)
    opts = cli.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    (choose if opts.mode == "choose" else score)(opts)
