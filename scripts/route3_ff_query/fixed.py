"""Replace only the depth backbone in the archived 27 fixed-focus clips.

A separate set of arms accepts a requested far-side blur radius in pixels.
Keep that request out of all the native-strength arms.
"""

import argparse
import json
import time

import cv2
import numpy as np
import torch
from route3_ff_motion.camera_report import CODES
from route3_ff_motion.edge_validate import evaluate, fields, read_input, simulator
from route3_ff_motion.input_aperture_train import DEST as TRAIN
from route3_ff_motion.rack_atb import REAL, source
from route3_ff_motion.render import restore
from route3_ff_optics.data import dump

from src.ff_disparity import RADIUS, background_gain
from src.ff_input_aperture import InputAperture, estimate, patches
from src.ff_video_priors import focus_curve, fuse

from .inputs import DEST, save
from .sizes import ADDITIONAL

MAIN = ("vda", "dp", "aligned", "mix", "detail", "back", "strict")
COMMANDED = ("vda", "dp", "mix", "detail")


def observations(code):
    root = source(code)
    with np.load(root / "input/controls.npz") as z:
        q, f = z["q"], z["focus"]
    with np.load(root / "track.npz") as z:
        m = z["masks"]
    np.testing.assert_allclose(focus_curve(q, m), f, rtol=0, atol=1.0e-5)
    return root, q, m


def prepare(code, version, inputs):
    _root, vda, m = inputs
    if version in ("back", "strict"):
        m = m.copy()
        m[0] = np.load(DEST / "revisit" / (code + ".npy"))[int(version == "strict")]
        q = vda
    elif version == "vda":
        q = vda
    elif version in ADDITIONAL:
        q = np.load(DEST / "priors" / version / (code + ".npy"), mmap_mode="r")
    else:
        dp = np.load(DEST / "depthpro" / (code + ".npy"), mmap_mode="r")
        q = fuse(vda, dp, version)
    return q, focus_curve(q, m), m


def optics(q, f, m, target=None):
    info = background_gain(q, f, m, RADIUS, 8 if target is None else target)
    k = 16 if target is None else int(np.clip(round(info["gain"] * 16), 4, 32))
    return k, RADIUS * k / 16, info["native_px"] * k / 16


def existing(rgb, m, q, f, strength, net):
    ids = np.rint(np.linspace(0, len(q) - 1, min(11, len(q)))).astype(int)
    p = [patches(rgb[i][:, :, ::-1], m[i], q[i], float(f[i]), strength) for i in ids]
    return estimate(net, p)["used"]


@torch.inference_mode()
def run(args):
    alg = simulator(("adaptive",))
    net = restore(InputAperture(), TRAIN / "aug/net.pt")
    tic = time.monotonic()
    for ordinal, code in enumerate(args.codes):
        root, qv, mv = observations(code)
        real = code in REAL
        directory = DEST / ("real" if real else "fixed") / code
        directory.mkdir(exist_ok=True, parents=True)
        request = None
        if args.command:
            # This branch receives a user-supplied physical control. Other arms
            # do not read settings from the scene metadata.
            request = 8.0 if real else float(json.loads((root / "scene.json").read_text())["k"])
        rgb = [read_input(root, j) for j in range(len(qv))]
        reports = {}
        for key in args.arms:
            arm = ("request-" if args.command else "") + key
            path = directory / (arm + ".npy")
            if path.exists():
                if not path.with_suffix(".json").exists():
                    raise ValueError(path)
                continue
            start = time.monotonic()
            q, f, m = prepare(code, key, (root, qv, mv))
            k, strength, radius = optics(q, f, m, request)
            used = existing(rgb, m, q, f, strength, net)
            if key == "vda" and not args.command:
                old = json.loads((TRAIN / f"augmented/{code}.json").read_text())["estimates"]["aug"]["used"]
                if abs(old - used) > 1e-4:
                    raise ValueError((code, old, used))
            init = key in ("back", "strict") and not real
            result = []
            for i, mask, z, adj in fields(q, m):
                if init and i >= 2:
                    break
                images, _ = evaluate(
                    alg,
                    rgb[i],
                    mask,
                    z,
                    float(f[i]),
                    adj,
                    0.8 * strength,
                    0.8 * radius,
                    used,
                    ["single"],
                    i,
                )
                result.append(images["single"])
            out = np.stack(result)
            if init:
                base = np.load(
                    directory / ("request-vda.npy" if args.command else "vda.npy"), mmap_mode="r"
                )
                old = json.loads(
                    (directory / ("request-vda.json" if args.command else "vda.json")).read_text()
                )
                # If a global statistic changes, reuse would be invalid.
                if abs(old["used"] - used) > 1.0e-8 or abs(old["radius"] - radius) > 1.0e-8:
                    for i, mask, z, adj in fields(q, m):
                        if i < 2:
                            continue
                        images, _ = evaluate(
                            alg,
                            rgb[i],
                            mask,
                            z,
                            float(f[i]),
                            adj,
                            0.8 * strength,
                            0.8 * radius,
                            used,
                            ["single"],
                            i,
                        )
                        result.append(images["single"])
                    out = np.stack(result)
                else:
                    out = np.concatenate([out, base[2:]], axis=0)
            dt = time.monotonic() - start
            if out.shape != (len(rgb), 576, 1024, 3):
                raise ValueError(out.shape)
            info = {
                "code": code,
                "mode": key,
                "request": request,
                "k": k,
                "strength": strength,
                "radius": radius,
                "used": used,
                "seconds": dt,
                "focus": f.tolist(),
                "calculated": len(result),
                "n": len(rgb),
            }
            if not real:
                with np.load(root / "frames/000.npz") as s:
                    truth = s["subject"].astype("f") > 0.5
                info["iou"] = float((truth & m[0]).sum() / (truth | m[0]).sum())
            save(path, out)
            dump(path.with_suffix(".json"), info)
            reports[arm] = [round(dt, 1), round(radius, 1)]
        print(ordinal + 1, code, reports, round(time.monotonic() - tic, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--codes", nargs="+", default=CODES, choices=CODES + REAL)
    p.add_argument("--command", action="store_true")
    p.add_argument("--arms", nargs="+", choices=MAIN + ADDITIONAL)
    args = p.parse_args()
    if not args.arms:
        args.arms = COMMANDED if args.command else MAIN
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    run(args)
