"""Static 3D transfer diagnostic, with oracle focus support.

With --estimate-mask, no oracle silhouette enters the renderer. The specified
P2 point still comes from the archived common support. Neither is RGB-only.
The nominal signed CoC follows the registered sensor, P2 and chosen depth.
All local variants keep their ordinary *virtual* camera mapping and output
format (8-bit sRGB). They have no motion cues on these isolated frames.
The old archived K64 scores are contextual references, not equal-input arms.
No frame or ray labels are regenerated.
"""

import argparse
import time

import cv2
import numpy as np
import torch
from route3_ff_atb import put
from route3_v2data_h2_inputs import jobs, sam_rgb, source, tag
from route3_v2data_h2_optics import depth_truth, optical_data, score_path
from route3_v2data_stage1_evaluate import p2_focus

from route3_ff_motion.camera import HOME, NETS, RUN, read
from route3_ff_motion.render import Render
from src.c1_bokehme import region_sse


def control(depth, focus, k):
    if not np.isfinite(depth).all() or depth.min() <= 0 or not np.isfinite(focus) or focus <= 0:
        raise ValueError("Positive axial depth and focus required")
    lens = float(k[0, 0]) * 0.025 / 1.4
    inverse = 1.0 / depth.astype("d")
    mx = max(inverse.max(), 1.0 / focus)
    strength = mx * lens
    q = (inverse / mx).astype("f")
    fd = float(1.0 / focus / mx)
    np.testing.assert_allclose((q - fd) * strength, lens * (inverse - 1.0 / focus), rtol=1e-6, atol=2e-5)
    return q, fd, float(strength)


def arch(name, frame, arm):
    return score_path(name, frame, "E0" if arm == "GT" else arm, "GT" if arm == "GT" else "A")


def render_job(job, arm, dest, plain, local, alt, *, extra=False, estimate_mask=False):
    _, name, frame, unit, _, _ = job
    assert name.startswith("development-")
    stem = tag(name) + "-" + str(frame)
    dst = dest / (stem + ".json")
    if dst.exists():
        return
    with np.load(source(name, frame, "E0" if arm == "GT" else arm)) as z:
        k = z["K"]
        rgb = sam_rgb(z["rgb"])
        depth = z["depth"]
    if arm == "GT":
        depth, _, ok = depth_truth(unit, frame)
        invalid = int((~ok).sum())
    else:
        invalid = 0
    entry = arch(name, frame, arm)
    stored = read(entry / "report.json")
    table = []
    bgr = rgb[:, :, ::-1].copy()
    codes = []
    for case, subject, truth, masks in optical_data(job, k):
        stop = float(case["fstop"])
        key = case["id"]
        plane = case["focus_index"]
        previous = next(d for d in stored["scores"] if d["key"] == key and d["mode"] == "P")
        p = previous["focus"]
        if not estimate_mask:
            assert abs(p2_focus(depth, subject) - p) < 1e-5
        q, fd, strength = control(depth, p, k)
        # Foreground definition in the archive is fixed at f/1.4 for both apertures.
        guide = (np.abs(q - fd) * strength <= 1.0) if estimate_mask else subject
        args = (bgr, None, None, guide, q, fd)
        imgs = local(*args, strength=strength, stop=stop)
        if extra:
            filled = local(*args, strength=strength, stop=stop, occluder="behind")
            for which in ("base", "joint", "protected"):
                imgs["fill_" + which] = filled[which]
        else:
            imgs["untracked"] = plain(
                bgr, None, None, np.zeros_like(subject), q, fd, strength=strength, stop=stop
            )["base"]
            imgs["disk32"] = alt(*args, strength=strength, stop=stop, samples=32, scheme="disk")["joint"]
        s = {
            n: {reg: region_sse(y.astype("f") / 255.0, truth, m) for reg, m in masks.items()}
            for n, y in imgs.items()
        }
        for reg, y in s["base"].items():
            assert y["pixels"] == previous["scores"][reg]["pixels"] and y["excluded_nonfinite_pixels"] == 0
        s["archive_K64"] = previous["scores"]
        if not codes:
            close = alt(*args, strength=strength, stop=float("inf"), samples=32, scheme="disk")["joint"]
            np.testing.assert_array_equal(close, rgb)
        codes.append(key)
        table.append(
            {
                "key": key,
                "stop": stop,
                "plane": plane,
                "focus": p,
                "nominal": case["focus_m"],
                "strength": strength,
                "subject": int(subject.sum()),
                "guide": int(guide.sum()),
                "iou": float(np.count_nonzero(guide & subject) / np.count_nonzero(guide | subject)),
                "scores": s,
            }
        )
        if frame == 30 and stop == 1.4 and tag(name) in ("002", "004", "005", "010"):
            old = np.load(entry / (key + "-P.npy"))
            for reg, m in masks.items():
                a = region_sse(old, truth, m)
                assert abs(a["sse"] - previous["scores"][reg]["sse"]) < max(1.0e-4, 0.001 * a["sse"])

            def byte(x):
                return np.rint(np.clip(x, 0.0, 1.0) * 255).astype(np.uint8)

            names = (
                ("joint", "protected", "fill_joint", "fill_protected")
                if extra
                else ("untracked", "joint", "disk32")
            )
            panel = np.hstack((rgb, byte(truth), byte(old), *(imgs[a] for a in names)))
            if not cv2.imwrite(str(dest / (stem + f"-{plane}.png")), panel[:, :, ::-1]):
                raise OSError
    put(
        dst, {"scene": tag(name), "frame": frame, "depth": arm, "missing": invalid, "cases": table, "closed": 1}
    )


@torch.inference_mode()
def run(opt):
    cv2.setNumThreads(1)
    if opt.estimate_mask:
        if opt.mode == "GT":
            raise ValueError("Use predicted E0 or E1 geometry")
        opt.extra = True
    dest = HOME / ("cycles-mask" if opt.estimate_mask else "cycles-ext" if opt.extra else "cycles") / opt.mode
    dest.mkdir(exist_ok=True, parents=True)
    plain = Render(RUN / "kernel", {}, ("base",), device_controls=True, prune=True)
    variants = ("base", "low", "joint", "protected") if opt.extra else ("base", "low", "joint")
    local = Render(RUN / "kernel", NETS, variants, device_controls=True, prune=True)
    alt = Render(RUN / "kernel", NETS, ("joint",), device_controls=True, prune=True)
    todo = jobs()
    assert len(todo) == 45
    start = time.monotonic()
    for item in todo[opt.start : opt.stop]:
        render_job(item, opt.mode, dest, plain, local, alt, extra=opt.extra, estimate_mask=opt.estimate_mask)
        print(tag(item[1]), item[2], round(time.monotonic() - start, 2), flush=True)
    print(
        "done",
        torch.cuda.max_memory_reserved() / 2**30,
        plain.fast.fallbacks,
        local.fast.fallbacks,
        alt.fast.fallbacks,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("GT", "E0", "E1"))
    p.add_argument(
        "--estimate-mask", action="store_true", help="Derive the 1px support from predicted depth and fixed P"
    )
    p.add_argument("--extra", action="store_true", help="Test explicit backing behind closer occluders")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int)
    run(p.parse_args())
