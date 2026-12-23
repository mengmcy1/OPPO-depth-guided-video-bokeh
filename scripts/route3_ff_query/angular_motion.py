"""Run only the current video plate and ExposureQuery on the B optical controls.

Use the same four RGB frames / eight candidate slots as the static method.
No motion occluder, post-fill, synthetic clock, explicit camera poses or
ground-truth object IDs enter this bridge. This deliberately isolates the
transfer between two network families, not the full video code path.
"""

import time
from pathlib import Path

import cv2
import torch

from src.ff_disparity import RADIUS as STRENGTH
from src.ff_exposure_query import ExposureQuery
from src.ff_optical_gs import unpack
from src.ff_quadrature import pupil
from src.ff_query_inference import layers, restore
from src.ff_rack import split_image
from src.ff_shutter import ShutterPlate
from src.ff_video_priors import lens_profile

from . import data as queries
from . import pupil_eval
from .angular_eval import inspect
from .assets import PORTABLE
from .static_width import parser, ray_ground, setup, train
from .stats import read


def calibration(x):
    """Match the video prior using one anchor mask, independent of camera command."""
    q = x[None, :, :, 3]
    tracked = x[None, :, :, 4] > 128
    profile, near, _ = lens_profile(q, tracked)
    return profile[0], float(near[0])


def prepare(plate, x, guide, anchor):
    raw, _, dist, _ = unpack(x)
    strength = 0.8 * STRENGTH
    signed = (guide.float() / 255.0 - anchor) * strength
    exposure = split_image(plate, raw, dist, signed, anchor, strength, extend=False)
    return layers(exposure)


def learned_plates(root, names):
    """Load updated shutter parameters only when requested by a fit."""
    result = {}
    for k in names:
        folder = root / f"motion/{k}"
        cfg = read(folder / "config.json")
        if not (folder / "complete.json").is_file():
            raise ValueError("Incomplete training")
        path = folder / "plate.pt"
        if bool(cfg.get("update_plate")) != path.is_file():
            raise ValueError("Shutter checkpoint mismatch")
        if path.is_file():
            result[k] = restore(ShutterPlate(), path)
    return result


def check(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    _, names = setup(args)
    queries.DEST = args.banks
    plate = restore(ShutterPlate(), args.portable / "plate.pt")
    extras = {name: restore(ExposureQuery(), args.out / f"motion/{name}/ema.pt") for name in args.motion}
    plates = learned_plates(args.out, args.motion)
    if not extras:
        extras = {"video": restore(ExposureQuery(), args.portable / "motion.pt")}
    unit = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    where = args.out / "evaluation" / args.study / "1217"
    t0 = time.monotonic()
    with torch.inference_mode():
        for k in names[args.start : args.stop]:
            if (where / "metrics" / (k + ".json")).exists():
                continue
            item = train.Data(k)
            profile, near = calibration(item.x)
            q = torch.as_tensor(profile, device="cuda")[None, None]
            batch = item.crop()
            x = batch[0][:, :5].contiguous()
            bank = queries.load_bank(k, (0, 0, 512, 0), x, "long")
            base = prepare(plate, x, q, near)
            scenes = {}
            for key, net in extras.items():
                plate_result = prepare(plates[key], x, q, near) if key in plates else base
                scenes[key] = (net(plate_result, x, bank)[0], "adaptive")
            if not args.motion:
                scenes["no_reader"] = base, "adaptive"
                scenes["shuffle"] = (
                    extras["video"](base, x, queries.ablate(bank, "shuffle", x))[0],
                    "adaptive",
                )
                scenes["fixed_axes"] = extras["video"](base, x, bank, mode="no_shape")[0], "adaptive"
                scenes["aligned_tent"] = scenes["video"][0], "push_gated"
            disk = pupil_eval.labels(k, "cuda")[0]
            gt = ray_ground(args, item, disk, k)
            inspect(args, where, k, 1217, batch, item, scenes, unit, disk, gt, True)
            print(k, round(time.monotonic() - t0, 2), flush=True)


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--study", default="video")
    cli.add_argument("--portable", type=Path, default=PORTABLE)
    cli.add_argument("--motion", nargs="*", default=[])
    check(cli.parse_args())
