"""Where does the deployed video scene lose quality on real 3D geometry?

Swap one component at a time between the video scene and the stronger static
scene, on identical inputs. The video path places the whole tracked subject on
one plane, so also test the measured subject relief, which needs no labels.
Diagnosis on the 30 internal B scenes. Labels are used for scoring only.
"""

import time
from dataclasses import replace

import cv2
import torch
from torch.nn import functional as F

from src.ff_exposure_query import ExposureQuery
from src.ff_optical_gs import unpack
from src.ff_quadrature import pupil
from src.ff_query_inference import restore
from src.ff_shutter import ShutterPlate, feasible

from . import data as queries
from . import occlusion_b, pupil_eval, static
from .angular_eval import inspect
from .angular_motion import calibration, prepare
from .assets import PORTABLE
from .static_width import parser, ray_ground, setup, train


def relief(scene, x, *, smooth=0):
    """Measured disparity on the subject, in the scene's own gauge (subject mean = 1)."""
    q = x[:, 3:4].float()
    profile, near = calibration(x[0].permute(1, 2, 0).cpu().numpy())
    from src.ff_disparity import RADIUS as STRENGTH
    from src.ff_query_inference import RADIUS

    v = torch.as_tensor(profile, device=q.device)[None, None].float() / 255 - near
    v = 1 + v * 0.8 * STRENGTH / RADIUS
    # Interior samples only, extended to the silhouette by normalized averaging.
    inside = (unpack(x)[2] > 3).float()
    k = max(smooth, 9)
    total = F.avg_pool2d(inside, k, 1, k // 2)
    mean = F.avg_pool2d(v * inside, k, 1, k // 2) / total.clamp_min(1e-4)
    v = mean if smooth else torch.where(inside > 0, v, mean)
    front = torch.where(total > 0.004, v, torch.ones_like(v))
    return replace(scene, d=torch.cat([torch.maximum(front, scene.d[:, 1:] + 0.02), scene.d[:, 1:]], 1))


def recolor(scene, alpha, back):
    raw = scene.fg + (1 - scene.alpha) * scene.bg
    bg, fg = feasible(raw, back, alpha)
    return replace(scene, alpha=alpha, bg=bg, fg=fg)


def constant(scene, value):
    """One plane for the whole front surface, never behind its own backing."""
    front = torch.full_like(scene.d[:, :1], float(value))
    return replace(scene, d=torch.cat([torch.maximum(front, scene.d[:, 1:]), scene.d[:, 1:]], 1))


def offsets(video, ref, y, meta):
    """Separate a wrong plane position from missing surface relief. Uses labels: diagnosis only."""
    base = meta["lens"] / meta["focus"][1]
    truth = ((y[1] - base) / meta["strength"])[None, None]
    solid = (y[0] > 0.98)[None, None] & (y[1] > 0)[None, None]
    level = truth[solid].median()
    weight = ref.alpha * (ref.alpha > 0.5)
    guess = (ref.d[:, :1] * weight).sum() / weight.sum().clamp_min(1)
    inside = torch.where(solid, truth, torch.full_like(truth, float(level)))
    exact = torch.maximum(inside, video.d[:, 1:])
    return {
        "video": video,
        "static": ref,
        "video_shift": constant(video, guess),
        "video_relief": replace(video, d=torch.cat([torch.maximum(ref.d[:, :1], video.d[:, 1:]), video.d[:, 1:]], 1)),
        "static_shift": constant(ref, guess),
        "static_plane1": constant(ref, 1.0),
        "video_gt_shift": constant(video, level),
        "video_gt_relief": replace(video, d=torch.cat([exact, video.d[:, 1:]], 1)),
        "static_gt_shift": constant(ref, level),
        "static_gt_relief": replace(ref, d=torch.cat([torch.maximum(inside, ref.d[:, 1:]), ref.d[:, 1:]], 1)),
    }


def aligned(video, x, y, meta):
    """Deployment-like gauge. Two scalars (subject mean, background median) are shared by every arm.

    In use the focus is defined on the tracked subject, so an absolute offset
    between the internal B focus plane and that subject is not a model error.
    """
    base = meta["lens"] / meta["focus"][1]
    truth = ((y[1] - base) / meta["strength"])[None, None]
    valid = (y[1] > 0)[None, None]
    solid = (y[0] > 0.98)[None, None] & valid
    open_ = (y[0] < 0.02)[None, None] & valid
    top, floor = truth[solid].mean(), truth[open_].median()

    def place(scene):
        return replace(scene, d=(floor + scene.d * (top - floor)).clamp(-6, 9))

    near = torch.where(solid, truth, torch.full_like(truth, float(top)))
    flat = place(constant(video, 1.0))
    out = {"flat": flat}
    for name, k in (("measured", 0), ("measured_s9", 9), ("measured_s25", 25)):
        out[name] = place(relief(video, x, smooth=k))
    out["gt_relief"] = replace(flat, d=torch.cat([torch.maximum(near, flat.d[:, 1:]), flat.d[:, 1:]], 1))
    measured = out["measured"].d[:, :1]
    for w in (0.5, 0.75):
        mix = torch.lerp(flat.d[:, :1], measured, w)
        out[f"measured_x{w}"] = replace(flat, d=torch.cat([torch.maximum(mix, flat.d[:, 1:]), flat.d[:, 1:]], 1))
    out["measured_tent"] = out["measured"]
    out["flat_tent"] = flat
    out["gt_tent"] = out["gt_relief"]
    return out


def variants(video, ref, x):
    d, e = video.d, ref.d
    return {
        "video": video,
        "static": ref,
        "flat_static": replace(ref, d=torch.cat([torch.ones_like(e[:, :1]), e[:, 1:]], 1)),
        "front_depth": replace(video, d=torch.cat([torch.maximum(e[:, :1], d[:, 1:]), d[:, 1:]], 1)),
        "back_depth": replace(video, d=torch.cat([torch.maximum(d[:, :1], e[:, 1:]), e[:, 1:]], 1)),
        "both_depth": replace(video, d=e),
        "alpha": recolor(video, ref.alpha, video.bg),
        "color": recolor(video, video.alpha, ref.bg),
        "alpha_color": recolor(video, ref.alpha, ref.bg),
        "shape": replace(video, gs=ref.gs),
        "relief": relief(video, x),
        "relief_smooth": relief(video, x, smooth=41),
    }


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    _, names = setup(args)
    kit = static.Arms([occlusion_b.METHODS[1217]["on"]])
    queries.DEST = args.banks
    plate = restore(ShutterPlate(), args.portable / "plate.pt")
    net = restore(ExposureQuery(), args.portable / "motion.pt")
    unit = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    t0 = time.monotonic()
    for k in names[args.start : args.stop]:
        item = train.Data(k)
        batch = item.crop()
        x = batch[0][:, :5].contiguous()
        profile, near = calibration(item.x)
        q = torch.as_tensor(profile, device="cuda")[None, None]
        video = net(prepare(plate, x, q, near), x, queries.load_bank(k, (0, 0, 512, 0), x, "long"))[0]
        _, value, _ = next(kit.predict(k, x))
        ref = value.merged()
        if args.study == "parts":
            chosen = variants(video, ref, x)
        elif args.study == "offsets":
            chosen = offsets(video, ref, batch[1], item.meta)
        else:
            chosen = aligned(video, x, batch[1], item.meta)
        scenes = {n: (v, "push_gated" if n.endswith("_tent") else "adaptive") for n, v in chosen.items()}
        disk = pupil_eval.labels(k, "cuda")[0]
        inspect(args, args.out / ("probe" if args.study == "parts" else "probe-" + args.study), k, 1217, batch, item, scenes, unit, disk, ray_ground(args, item, disk, k), True)
        print(k, round(time.monotonic() - t0, 2), flush=True)


if __name__ == "__main__":
    from pathlib import Path

    cli = parser()
    cli.add_argument("--portable", type=Path, default=PORTABLE)
    cli.add_argument("--study", choices=("parts", "offsets", "aligned"), default="parts")
    run(cli.parse_args())
