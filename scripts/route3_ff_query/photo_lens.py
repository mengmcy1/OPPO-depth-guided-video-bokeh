"""Ours and Any-to-Bokeh against photographs through a real large aperture (light fields, see real_aperture).

The walk over the camera grid is the video, given to both methods with the same track, Depth Pro 2 L
disparity, focus and blur strength. The reference is the mean of the other photographs inside the lens.
atb    writes the reference method, at several multiples of the strength
score  renders ours and scores every third of the 25 frames (--every)
fixed is net70 after ff_joint_motion.correct_frame, which reads the other frames of the video only.
"""

import argparse
import json
import os
import tempfile
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch

from src.aperture_renderer import srgb_to_linear
from src.ff_alpha import distance as signed_distance
from src.ff_disparity import RADIUS as CONTROL
from src.ff_joint_motion import correct_frame
from src.ff_optical_gs import display
from src.ff_quadrature import pupil
from src.ff_query_inference import RADIUS
from src.ff_relief_shape import render
from src.ff_video_io import dump
from src.ff_video_priors import lens_profile

from .real_aperture import FOCUS, MIDDLE, WALK, Clip, cuda, shifted, tally

UNIT = RADIUS / (0.8 * CONTROL)  # calibrated disparity between the subject and the plane d=0


def disparity(args, name):
    return np.load(args.depth / f"{name}-dpL.npy")


@torch.inference_mode()
def atb(args, name, case, runner):
    pipe, run_clip = runner
    with np.load(args.before / name / "controls.npz") as z:
        masks = z["masks"]
    profile, near, end = lens_profile(disparity(args, name), masks)
    inputs = sorted((args.before / name / "input").glob("*.png"))
    if not inputs:  # the walk itself, as prepare writes it
        from .real_aperture import crop, photographs

        grid, folder = photographs(args.data / case["scene"]), args.out / "input" / name
        folder.mkdir(parents=True, exist_ok=True)
        for i, place in enumerate(WALK):
            cv2.imwrite(str(folder / f"{i:05}.png"), crop(grid[place][0], case["box"]))
        inputs = sorted(folder.glob("*.png"))
    for shot, focus in (("near", near), ("far", near - UNIT)):
        if focus.min() < 0:
            print(name, shot, "focus clipped", float(focus.min()), flush=True)
        for gain in args.gains:
            path = args.out / "atb" / f"{name}-{shot}-{gain:g}.npy"
            if path.exists():
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.manual_seed(0)
            with tempfile.TemporaryDirectory(dir=args.out) as tmp:
                frames, _ = run_clip(pipe, Path(tmp), inputs, profile, np.clip(focus, 0, 1), [16.0 * case["span"] / RADIUS * gain] * len(WALK), 4, 2, range(1, len(WALK) + 1))
            np.save(path, np.stack([frames[j] for j in range(1, len(WALK) + 1)]))
            print(name, shot, gain, flush=True)


def neighbours(clip, motion, frame, reach, count=4):
    """Photographs beside the frame that the video does not hold, as (picture, pupil position), at reach times the lens radius."""
    near, far = np.array(motion["subject"]), np.array(motion["scenery"])
    found = {p: (near - far) @ clip.at(p, frame) for p in clip.grid if p not in WALK}
    found = sorted((p for p, v in found.items() if reach[0] * clip.span <= np.linalg.norm(v) <= reach[1] * clip.span), key=lambda p: np.arctan2(*((near - far) @ clip.at(p, frame))))
    used = [found[i] for i in np.linspace(0, len(found) - 1, min(count, len(found))).round().astype(int)] if found else []
    return [(shifted(cuda(clip.photo[p]), near @ clip.at(p, frame)).clamp(0, 1), -torch.as_tensor((near - far) @ clip.at(p, frame), device="cuda", dtype=torch.float32)) for p in used]


def views(clip, motion, frame, scenes, distance):
    """New sharp views beside the camera against real photographs, held on the subject. still is the frame itself, moved with the subject."""
    out = {}
    for tag, reach in (("lens", (0.6, 1.0)), ("wide", (1.5, 2.5))):
        for photo, place in neighbours(clip, motion, frame, reach):
            seen = {a: display(render(s, torch.tensor([[1.0, 1.0]], device="cuda"), place[None], fill=True, **d)[0]).reshape(photo.shape).clamp(0, 1) for a, (s, d) in scenes.items()}
            for a, im in (seen | {"still": cuda(clip.rgb[frame])}).items():
                got = tally(im, photo, distance)
                total = out.setdefault(tag, {}).setdefault(a, {k: [0.0, 0.0] for k in got})
                for k, v in got.items():
                    total[k] = [total[k][0] + v[0], total[k][1] + v[1]]
    return out


def score(args, name, case):
    from .current_video import built
    from .metrics import metrics_setup

    clip = Clip(argparse.Namespace(out=args.before, data=args.data), name, case)  # the track is kept there
    home = os.environ.get("TORCH_HOME")
    os.environ["TORCH_HOME"] = str(args.metrics)
    lpips, ssim, _ = metrics_setup(False)
    os.environ.pop("TORCH_HOME") if home is None else os.environ.update(TORCH_HOME=home)
    q = disparity(args, name)
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    with torch.no_grad():
        copy = lambda s: replace(s, blocker=None, **{k: getattr(s, k).detach().clone().float() for k in ("fg", "bg", "alpha", "d", "gs")})
        scenes = {j: (copy(flat), copy(scene)) for j, flat, scene, _ in built(args, clip.rgb, q, clip.masks, False)}
        far = {j: torch.as_tensor(signed_distance(cv2.resize(clip.masks[j].astype("u1"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 0), device="cuda").float() for j in scenes}
        motion = clip.measure(scenes[MIDDLE][0], far[MIDDLE])
    pictures, rows = {i: cuda(v) for i, v in enumerate(clip.rgb)}, []
    for j in range(0, len(WALK), args.every):
        flat, net = scenes[j]
        with torch.no_grad():
            pairs = {i: clip.flow(clip.rgb[j], clip.rgb[i]) for i in range(len(WALK)) if i != j}
        fixed, log = correct_frame(net, far[j], j, pictures, {i: v[0] for i, v in pairs.items()}, {i: v[1] for i, v in pairs.items()}, clip.span)
        log = {k: v for k, v in log.items() if k not in ("change", "positions")}
        log["doubt"] = log["doubt"] if log["doubt"] is not None and np.isfinite(log["doubt"]) else None
        row = dict(frame=j, log=log, scores={})
        with torch.no_grad():
            best = fixed if log["accepted"] else net
            row["views"] = views(clip, motion, j, {"flat": (flat, {}), "net70": (net, {}), "fixed": (best, {}), "fixed_splat": (best, dict(tent=True, back="tent"))}, far[j])
            truth, shoot = clip.lens(motion, j)
            for shot, f in FOCUS.items():
                command = torch.tensor([[f, clip.span]], device="cuda")
                seen = {}
                for arm, s in (("flat", flat), ("net70", net), ("fixed", best), ("fixed_always", fixed)):
                    seen[arm] = display(render(s, command, disk, fill=True)[0]).clamp(0, 1)
                    seen[arm + "_rays"] = shoot(s, shot)
                for gain in args.gains:
                    seen[f"atb{gain:g}"] = cuda(np.load(args.out / "atb" / f"{name}-{shot}-{gain:g}.npy", mmap_mode="r")[j])
                for arm, im in seen.items():
                    im = im.reshape(truth[shot].shape)
                    extra = dict(lpips=float(lpips(im[None] * 2 - 1, truth[shot][None] * 2 - 1)), ssim=float(ssim(im[None], truth[shot][None], data_range=1.0)))
                    row["scores"].setdefault(arm, {})[shot] = tally(im, truth[shot], far[j]) | extra
                if j == args.show:
                    keep = {k: v for k, v in seen.items() if "_" not in k} | {"truth": truth[shot]}
                    (args.out / "frames").mkdir(exist_ok=True)
                    np.savez_compressed(args.out / "frames" / f"{name}-{shot}.npz", **{k: (v.reshape(truth[shot].shape) * 255).round().byte().permute(1, 2, 0).cpu().numpy() for k, v in keep.items()})
        rows.append(row)
    dump(args.out / "scores" / f"{name}.json", dict(clip=name, span=clip.span, motion=motion, rows=rows, unseen=case["unseen"]))
    db = lambda v: -10 * np.log10(v[1] / v[0])
    print(name, "accepted", sum(r["log"]["accepted"] for r in rows), {a: [round(float(np.mean([db(r["scores"][a][s]["full"]) for r in rows])), 2) for s in FOCUS] for a in rows[0]["scores"] if "rays" not in a}, flush=True)


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    c.add_argument("action", choices=("atb", "score"))
    c.add_argument("--cases", type=Path, default=Path("configs/route3-real-aperture.json"))
    c.add_argument("--data", type=Path, default=Path("data/raw/stanford-lightfield-20261225"))
    for k in ("before", "depth", "out"):
        c.add_argument("--" + k, type=Path, required=True)
    for k in ("repo", "tree", "checkpoint", "svd", "metrics"):
        c.add_argument("--" + k, type=Path)
    c.add_argument("--gains", type=float, nargs="*", default=[0.7, 1.0, 1.3])
    c.add_argument("--every", type=int, default=3)
    c.add_argument("--show", type=int, default=12)
    c.add_argument("--start", type=int, default=0)
    c.add_argument("--step", type=int, default=1)
    a = c.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    table = {k: v for k, v in json.loads(a.cases.read_text())["cases"].items() if "excluded" not in v}
    if a.action == "atb":
        from .atb_static import predictor

        tool = predictor(a)
    for key in list(table)[a.start :: a.step]:
        if a.action == "atb":
            atb(a, key, table[key], tool)
        elif not (a.out / "scores" / f"{key}.json").exists():
            score(a, key, table[key])
