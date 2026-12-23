"""Render only the old-set ATB controls affected by a new automatic track.

Exactly reuse other clips. Supply the changed track's own focus at the same
fixed strength. The masks are RGB outputs and do not enter the ATB network.
"""

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_video_io import dump
from src.ff_video_priors import focus_curve

from .edge_profile import baseline
from .motion_variants import PRIORS, frame_path
from .order_replay import save
from .overall_real import comparison_frame, control, parser
from .stats import read


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    renderer = baseline(args)
    tic = time.monotonic()
    decisions = read(args.new / "veto-subject/choice.json")
    parts = read(args.new / "links/first.json")
    for name, decision in decisions.items():
        if decision["use_expanded"] == decision["previous"]:
            continue
        dest = args.new / "atb-control/real" / name / "ready.json"
        if dest.exists():
            continue
        m = np.load(args.data / f"davis/controls/{name}/cluster.npy")
        linked = parts[name]["co_motion"]
        changed = {}
        focal = {}
        for p in PRIORS:
            old_label, old, q, _ = control(args, name, p)
            assert old_label == "semantic"
            mask = (m | old) if linked else m
            focus = focus_curve(q, mask)
            torch.manual_seed(0)
            rendered = renderer(name, ("linked", mask, q, focus), "ATB")
            assert rendered.shape == (25, 576, 1024, 3) and rendered.dtype == np.uint8
            focal[p] = focus.tolist()
            differences = 0
            from .overall_real import version_frames

            for j in range(25):
                ref = version_frames(args, name, p, j)["latest"]
                previous = comparison_frame(args, name, p, j)
                save(
                    frame_path(args.new / "atb-control/real", name, p, j),
                    dict(matched=rendered[j] - ref, original=previous - ref),
                )
                differences += int(not np.array_equal(rendered[j], ref))
            changed[p] = dict(matched=differences, original=25)
            print(name, p, round(time.monotonic() - tic, 1), flush=True)
        dump(
            dest,
            dict(
                frames=25,
                clip=name,
                arms=["matched", "original"],
                changes=changed,
                k=16,
                focus=focal,
                linked=linked,
                window=4,
                overlap=2,
                decode=2,
            ),
        )


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--new", type=Path, required=True)
    run(cli.parse_args())
