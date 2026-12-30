"""The current default on the three video benchmarks, against Any-to-Bokeh under the same controls.

pulls   48 synthetic focus pulls, exact optical reference
order   24 synthetic clips with occluders that change their order, held and pulled focus
real    50 DAVIS clips, focus held on the subject, no reference

Every method gets the same track, disparity, focus command and blur strength. The focus
command is the mean of the subject, as Any-to-Bokeh takes it, so relief is seen by the same
lens. near is the official command, which focuses on the near part of the subject. moved lets the
other frames correct opacity and hidden scenery of a moving subject (ff_layer_motion).
render writes one array of bytes per clip and arm, atb fills in missing reference runs.
"""

import argparse
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_quadrature import pupil
from src.ff_query_inference import RADIUS, decode, motion_scenes
from src.ff_rack import pull_curve
from src.ff_rack_near import use_blocker
from src.ff_video_io import dump
from src.ff_video_priors import lens_profile

from .assets import DEFAULT, MODELS

RELIEF = MODELS / "ours/relief/soft17-20261224/relief.pt"
COVER = MODELS / "ours/query/surfaces-20261223/motion_gs.pt"
UPDATE = MODELS / "ours/update/neighbours-20261226/update.pt"
ARMS = ("flat", "net70", "near", "cover", "moved")
SETS = {"pulls": 48, "order": 24, "real": 50}


def clip_names(args):
    from .stats import read

    if args.set == "real":
        return sorted(read(args.guard))
    return [("take" if args.set == "pulls" else "path") + f"-{i:02}" for i in range(SETS[args.set])]


def load(args, name):
    """RGB at 1024 x 576, disparity and track on the control grid, blur radius, lens commands."""
    if args.set == "real":
        from .cover_eval import prepare_tracked
        from .overall_real import control

        tag, masks, q, focus = control(args, name, "dpL")
        rgb, c, *_ = prepare_tracked(args.source, name, tag, masks, q, focus)
        return rgb, q, masks, c.scale, {"hold": np.zeros(len(rgb))}
    from .motion_replay import images

    folder = args.data / "more" / name if args.set == "pulls" else args.order / "dev" / name
    seen = images(folder, range(25))
    q, masks = np.load(folder / "dpL.npy"), np.load(folder / "track-cluster-dpL.npy")
    _, near, end = lens_profile(q, masks)
    pull = pull_curve(near, end, 5, 21)[1]
    with np.load(folder / "camera-cluster-dpL.npz") as z:
        np.testing.assert_allclose(z["focus"], pull_curve(near, end, 5, 21)[0], atol=1e-9)
    return np.stack([seen[j] for j in range(25)]), q, masks, RADIUS, {"pull": pull} | ({"hold": np.zeros(25)} if args.set == "order" else {})


def built(args, rgb, q, masks, cover, moved=False):
    """Frame, scene before relief, scene with it, and the depth of the near part. One pass serves flat, net70 and near."""
    from src import ff_relief
    from src.ff_focus import Focus, in_focus

    profile, near, _ = lens_profile(q, masks)
    raise_front, before = ff_relief.apply, []

    def tap(scene, *rest):
        before.append(scene)
        return raise_front(scene, *rest)

    focus = Focus()
    ff_relief.apply = tap  # motion_scenes looks it up when it starts
    try:
        scenes = motion_scenes(
            rgb, q, masks, profile, near, motion_weights=DEFAULT / "motion.pt", plate_weights=DEFAULT / "plate.pt",
            near_weights=DEFAULT / "near.pt" if use_blocker(profile, masks, near)[0] else None,
            raft_checkpoint=None, reuse=True, refine=True, focus=focus, relief_weights=RELIEF, cover_weights=COVER if cover else None,
            update_weights=UPDATE if moved else None,
        )
        for j, scene, flat, depth in in_focus(scenes, focus, lambda: before[-1]):
            yield j, flat, scene, depth
    finally:
        ff_relief.apply = raise_front


@torch.inference_mode()
def render(args):
    disk, start = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split"), time.monotonic()
    for name in clip_names(args)[args.start :: args.step]:
        todo = [a for a in args.arms if not (args.out / args.set / a / f"{name}.json").exists()]
        if not todo:
            continue
        rgb, q, masks, radius, lenses = load(args, name)
        for group in ([a for a in todo if a not in ("cover", "moved")], [a for a in todo if a == "cover"], [a for a in todo if a == "moved"]):
            if not group:
                continue
            frames = {(a, k): np.zeros((len(rgb), 576, 1024, 3), "u1") for a in group for k in lenses}
            for j, flat, scene, depth in built(args, rgb, q, masks, group == ["cover"], group == ["moved"]):
                for (a, k), out in frames.items():
                    amount = 1 - (1 - float(lenses[k][j])) * (depth if a == "near" else 1.0)
                    out[j] = decode(flat if a == "flat" else scene, amount, disk, "adaptive", True, radius=radius)
                if scene.blocker is None and cv2.absdiff(decode(scene, 0.0, disk[:1] * 0, "adaptive", True, radius=0.0), rgb[j]).max() > 0:
                    raise ValueError(("Closed aperture changed", name, group, j))
            for (a, k), v in frames.items():
                folder = args.out / args.set / a
                folder.mkdir(parents=True, exist_ok=True)
                np.save(folder / f"{name}-{k}.npy", v)
            for a in group:
                dump(args.out / args.set / a / f"{name}.json", dict(clip=name, arm=a, radius=float(radius), frames=len(rgb)))
            print(name, group, round(time.monotonic() - start, 1), flush=True)


@torch.inference_mode()
def atb(args):
    """Any-to-Bokeh where no archive exists, with the runner and settings of the archived runs."""
    from .atb_static import predictor

    pipe, run_clip = predictor(args)
    folder = args.out / args.set / "ATB"
    folder.mkdir(parents=True, exist_ok=True)
    for name in clip_names(args)[args.start :: args.step]:
        dev = args.order / "dev" / name
        with np.load(dev / "camera-cluster-dpL.npz") as z:
            q, pull = z["q"], z["focus"]
        near = lens_profile(np.load(dev / "dpL.npy"), np.load(dev / "track-cluster-dpL.npy"))[1]
        for k, focus in (("pull", pull), ("hold", near)):
            path = folder / f"{name}-{k}.npy"
            if path.exists():
                continue
            torch.manual_seed(0)
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                frames, _ = run_clip(pipe, Path(tmp), [dev / f"input/{j:05}.png" for j in range(1, 26)], q, focus, [16.0] * 25, 4, 2, range(1, 26))
            np.save(path, np.stack([frames[j] for j in range(1, 26)]))
            print(name, k, flush=True)


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    c.add_argument("action", choices=("render", "atb"))
    c.add_argument("--set", choices=list(SETS), required=True)
    c.add_argument("--arms", nargs="+", choices=ARMS, default=["flat", "net70"])
    for k in ("data", "order", "guard", "source", "real", "visibility", "repo", "tree", "checkpoint", "svd"):
        c.add_argument("--" + k, type=Path)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--start", type=int, default=0)
    c.add_argument("--step", type=int, default=1)
    options = c.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    {"render": render, "atb": atb}[options.action](options)
