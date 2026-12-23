"""Paired aperture references with exactly the same pinhole observations.

For the 12 physical foreground-post clips, only vary the normalized distance
between the actor and the occluder. Its projected texture and image motion
stay fixed. This is a sensitivity test on those 12 scenes, not extra data.
"""

import time
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_motion.scene import manifest

from src.ff_video_io import dump

from .continuity_inputs import parser
from .continuity_render import reference
from .more import Reference, sample_points
from .motion_variants import PRIORS, frame_path
from .near_distance import ARMS
from .stats import read

GAPS = (0.125, 0.25, 0.5, 0.75, 1.0, 1.25)


def psnr(error):
    return -10 * np.log10(max(1.0e-15, float(error)))


def meter(x, y):
    return float(np.square((x.astype("f") - y) / 255.0).mean(dtype="d"))


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    lib = manifest(args.assets / "data/processed/route3-v2data-2026-11-20/A/manifest.json")
    source = [r for r in read(args.plan) if r["kind"] == "front"]
    assert len(source) == 12 and all(s["depth_extra"] == 1.75 for s in source)
    rays = sample_points(256)
    begin = time.monotonic()
    path = args.out / "ambiguity"
    for s in source:
        k = s["code"]
        if k not in args.clips:
            continue
        dst = path / k
        if (dst / "results.json").exists():
            continue
        dst.mkdir(exist_ok=True, parents=True)
        camera = Reference(s, root=args.assets, library=lib)
        assert camera.d == [1.75, 1.0, 0.0]
        path0 = args.data / "more" / k
        original = np.load(path0 / "target.npy", mmap_mode="r")
        frames = []
        errors = [0, 0, 0]
        for j in range(25):
            raw = cv2.imread(str(path0 / f"input/{j + 1:05}.png"))[:, :, ::-1]
            paired = []
            for idx, gap in enumerate((min(GAPS), max(GAPS))):
                camera.d[0] = 1.0 + gap
                sensor = camera.sensor(j)[0]
                diff = cv2.absdiff(raw, sensor)
                if diff.max() > 1 or diff.mean() > 0.001:
                    raise ValueError((k, j, "Historical sensor mismatch", diff.max(), diff.mean()))
                errors[idx] = max(errors[idx], int(diff.max()))
                paired.append(sensor)
            np.testing.assert_array_equal(*paired)
            targets = {}
            for gap in GAPS:
                camera.d[0] = 1.0 + gap
                target = camera.label(j, rays)
                targets[str(gap)] = target
                if gap == 0.75:
                    diff = cv2.absdiff(original[j], target)
                    if diff.max() > 1 or diff.mean() > 0.001:
                        raise ValueError((k, j, "Original reference has drifted", diff.max(), diff.mean()))
                    errors[2] = max(errors[2], int(diff.max()))
                    # The anchor column reproduces the archived old score;
                    # keep local same-device renders for the ambiguity bound.
                    targets[str(gap)] = original[j]
                    fresh_anchor = target
            low, high = targets["0.125"], fresh_anchor
            record = dict(j=j + 1, mse_between=meter(low, high), score={})
            for p in PRIORS:
                old = reference(args, k, p, j)
                names = {"base": old}
                updated = frame_path(args.out / "distance/synth", k, p, j)
                if updated.is_file():
                    with np.load(updated) as f:
                        names.update({key: old + f[key] for key in ARMS})
                else:
                    names.update(dict.fromkeys(ARMS, old))
                record["score"][p] = {
                    z: {name: meter(x, y) for name, x in names.items()} for z, y in targets.items()
                }
            if k in ("take-30", "take-26", "take-38") and j in (2, 12, 22):
                from .order_replay import save

                save(dst / f"case-{j + 1:02}.npz", targets)
            frames.append(record)
        out = {}
        for p in PRIORS:
            expected = read(args.out / f"distance-scores/synth/{k}.json")
            val = {}
            for gap in GAPS:
                data = {
                    name: float(psnr(np.mean([r["score"][p][str(gap)][name] for r in frames])))
                    for name in ["base", *ARMS]
                }
                if gap == 0.75:
                    for key, v in data.items():
                        check = expected["median" if key == "base" else key][p][
                            "before" if key == "base" else "after"
                        ]["mean"]["PSNR"]
                        np.testing.assert_allclose(v, check, atol=0.0001, rtol=0.0)
                val[str(gap)] = data
            out[p] = val
        dump(dst / "results.json", dict(clip=k, maximum_difference=errors, means=out, frames=frames))
        print(k, errors, round(time.monotonic() - begin, 2), flush=True)


if __name__ == "__main__":
    cli = parser()
    for key in ("poles", "assets", "plan"):
        cli.add_argument("--" + key, type=Path, required=True)
    opt = cli.parse_args()
    if opt.series != "synth":
        cli.error("Only controlled synthetic sequences are supported")
    run(opt)
