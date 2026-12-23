"""Recover missing B endpoint priors and compare paired camera settings.

The source observations, SAM click, optical flow and the candidate bank are
formed before evaluation labels are loaded. Evaluate the same fixed camera
programs at two other times of the same development sequences.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_optics.data import image, srgb, windows

from src.ff_video_io import dump

from .stats import read


def names(args):
    d = read(args.split)
    keys = d["validation"]
    if (
        len(keys) != 30
        or set(keys) & set(d["train"])
        or not all(k.startswith("training-") and Path(k).name == k for k in keys)
    ):
        raise ValueError("Only development scenes from the training partition")
    return keys[args.start : args.stop]


def batch(path, frames):
    return np.stack([image(path, k) for k in frames])


@torch.inference_mode()
def depth(args):
    from route3_ff_optics.context import FRAMES, calibrate

    from src.ff_video_models import load_video_depth_model, vda_disparity

    net, commit = load_video_depth_model(repo=args.vda_repo)

    def inverse(data):
        raw = vda_disparity(net, data).astype("d")
        lo, hi = raw.min(), raw.max()
        if not np.isfinite(raw).all() or not hi > lo:
            raise ValueError("Depth prior failed")
        return ((raw - lo) / (hi - lo) * 255).astype("u1")

    start = time.monotonic()
    for k in names(args):
        dest = args.root / "priors" / (k + ".npz")
        if dest.is_file():
            continue
        unit = args.data / "units/training" / k
        if read(unit / "scene-spec.json")["partition"] != "training":
            raise ValueError(k)
        meta = read(args.optics / "context" / (k + ".json"))
        if list(FRAMES) != meta["frames"] or meta["author_commit"] != commit:
            raise ValueError("Archived VDA differs")
        x = np.load(args.batch / f"batch/{k}/x.npy", mmap_mode="r")
        wide = batch(unit, FRAMES)
        np.testing.assert_array_equal(x[..., :3], wide[6])
        std, diagnostics = calibrate(inverse(wide), x[..., 3])
        # Historical VDA inputs are not available on this machine. Report
        # cross-device calibration drift; both arms below always see the
        # same newly inferred byte values. Never select a model by drift.
        if not all(np.isfinite(v) for v in diagnostics.values()):
            raise ValueError(k)
        if abs(diagnostics["mae"] - meta["mae"]) > 0.5 or abs(diagnostics["bias"] - meta["bias"]) > 4:
            print("Input drift", k, diagnostics, meta, flush=True)
        q = {}
        for _, frames, f, _ in list(windows(k))[1:]:
            q[f"center_{f:03}"] = inverse(batch(unit, frames))[frames.index(f)]
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as g:
            np.savez_compressed(g, revision=commit, wide=std, **q)
        print(k, round(time.monotonic() - start, 2), flush=True)


@torch.inference_mode()
def sensors(args):
    from route3_ff_optics.context import FRAMES
    from route3_ff_optics.masks import load_model

    from src.ff_query_flow import raw_flow
    from src.ff_query_observations import sensor_channels, view
    from src.ff_video_models import load_raft
    from src.ff_video_priors import click

    from .cross import positions
    from .inputs import save

    model = load_model()
    flow, tf = load_raft()
    start = time.monotonic()
    for k in names(args):
        unit = args.data / "units/training" / k
        with np.load(args.root / f"priors/{k}.npz") as z:
            wide = z["wide"]
            for key, _, j, _ in list(windows(k))[1:]:
                path = args.root / f"source/{key}.npy"
                if path.is_file():
                    continue
                q = z[f"center_{j:03}"]
                img = image(unit, j)
                point = np.asarray([click(q)], "f")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    model.set_image(img)
                    masks, score, _ = model.predict(
                        point_coords=point, point_labels=np.ones(1, "i"), multimask_output=True
                    )
                mask = masks[np.argmax(score)] > 0
                x = np.concatenate(sensor_channels(img, mask, q), axis=-1)
                source = positions(j)
                origin = wide[FRAMES.index(j)]
                a, b = np.percentile(origin, [5, 95])
                lo, hi = np.percentile(q.astype("f"), [5, 95])
                slope = (hi - lo) / max(b - a, 1.0)
                others = batch(unit, source)
                movements = raw_flow(flow, tf, img, others).cpu().numpy()
                witnesses = []
                for frame, raw, offset in zip(source, others, movements, strict=True):
                    d = wide[FRAMES.index(frame)].astype("f")
                    val = np.rint((d - a) * slope + lo).clip(0, 255).astype("f") / 255
                    witnesses.append(view(img, q.astype("f") / 255, mask, raw, val, offset))
                sensor = args.root / f"sensor/{key}.npy"
                if sensor.exists():
                    np.testing.assert_array_equal(np.load(sensor), x)
                else:
                    save(sensor, x)
                save(path, np.stack(witnesses))
        print(k, round(time.monotonic() - start, 2), flush=True)


def references(args, name, t):
    unit = args.data / "units/training" / name
    base = unit / "labels"
    case = read(unit / "scene-spec.json")
    with np.load(base / f"f{t:03}-pinhole.npz") as z:
        boundary = z["depth_boundary"]
        fg = z["foreground_alpha"] > 0.5
    edge = cv2.dilate(boundary.astype("u1"), np.ones((9, 9), "u1")) > 0
    edge |= cv2.morphologyEx(fg.astype("u1"), cv2.MORPH_GRADIENT, np.ones((9, 9), "u1")) > 0
    masks = []
    gt = []
    for i in (0, 1):
        with np.load(base / f"f{t:03}-focus{i}-K16.npz") as z:
            weighted = (z["hidden"] & z["recoverable"] & z["known"]).mean(0)
        for num in ("1.4", "2"):
            with np.load(args.data / f"optical/{name}/labels/f{t:03}-focus{i}-N{num}-optics.npz") as z:
                gt.append(srgb(z["rgb_linear"]).astype("f") / 255.0)
            d = {"edge": edge, "full": np.ones_like(edge)}
            if num == "1.4":
                d.update(weighted=weighted)
            masks.append(d)
    return np.stack(gt), masks, fg, case


@torch.inference_mode()
def evaluate(args):
    from copy import copy

    from route3_ff_optics.train import settings

    from src.ff_optical_gs import display
    from src.ff_quadrature import pupil
    from src.ff_query_surfaces import render

    from . import data, occlusion_b, static
    from .angular_eval import fitted, load_runs
    from .occlusion import measurements
    from .order_replay import save
    from .static_width import setup

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    setup(args)
    earlier = copy(args)
    earlier.out = args.control
    new = copy(args)
    new.out = args.out
    old = {(z["name"], z["frame"]): z for z in read(args.weights / "static/endpoints/scores.json")["rows"]}
    nets = {}
    for s in (1217, 17):
        frozen = static.Arms([occlusion_b.METHODS[s]["on"]])
        opts = load_runs(earlier, s, ["camera", "ray", "both", "tent", "single"])
        opts.update(load_runs(new, s, args.methods))
        nets[s] = (frozen, opts)
    data.DEST = args.root
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    start = time.monotonic()
    for k in names(args):
        for key, _, j, _ in list(windows(k))[1:]:
            dest = args.root / args.tag / "scores" / (key + ".json")
            if dest.is_file():
                continue
            x = (
                torch.tensor(np.load(args.root / f"sensor/{key}.npy"), device="cuda")
                .permute(2, 0, 1)
                .contiguous()[None]
            )
            rec = old[k, j]
            meta = rec["meta"]
            cmd = torch.tensor(settings(meta), device="cuda")
            predictions = {}
            for s, (kit, opts) in nets.items():
                _, prev, _ = next(kit.predict(key, x))
                out = fitted(opts, key, x)
                out["original"] = (prev.merged(), "adaptive")
                for tag, (pred, method) in out.items():
                    static.check(pred, {"base_mode": method}, cmd, disk, x)
                    pictures = display(render(pred, cmd, disk, base_mode=method, chunk=8))
                    if not pictures.isfinite().all():
                        raise ValueError((k, j, tag))
                    predictions[str(s) + "_" + tag] = pictures.movedim(1, -1).cpu().numpy()
            gt, masks, fg, case = references(args, k, j)
            np.testing.assert_allclose(
                meta["focus"], [case["near_anchor_m"], case["near_anchor_m"] * case["depth_ratio"]]
            )
            actual = (x[0, 4] > 128).cpu().numpy()
            scores = {}
            save_values = {}
            for i, tag in enumerate(("near", "near2", "far", "far2")):
                current = {name: m[i] for name, m in predictions.items()}
                rows = measurements(gt[i], current, masks[i], base="1217_original", ssim=False)
                scores[tag] = {code: {n: list(v[:2]) for n, v in obs.items()} for code, obs in rows.items()}
                if i == 2 or i == 0:
                    save_values[tag + "-target"] = np.rint(gt[i] * 255).astype("u1")
                    for method, img in current.items():
                        if method.startswith("1217_"):
                            save_values[tag + "-" + method[5:]] = np.rint(img * 255).astype("u1")
            verify = {}
            for seed, archive in ((1217, "query"), (17, "query17")):
                z = rec["results"][archive]["all"]["sse"]
                err = [
                    scores[l][str(seed) + "_original"]["full"][1] * 3
                    for l in ("near", "near2", "far", "far2")
                ]
                verify[str(seed)] = (10 * np.log10(np.asarray(z) / err)).tolist()
            if k[9:12] in ("030", "041", "091", "142", "203", "255"):
                save_values["input"] = x[0, :3].movedim(0, -1).cpu().numpy()
                save(args.root / args.tag / "frames" / (key + ".npz"), save_values)
            dump(
                dest,
                dict(
                    scene=k,
                    frame=j,
                    category=meta["category"],
                    actors=[meta["actor_mask_iou"], float((fg & actual).sum() / max(1, (fg | actual).sum()))],
                    zero=len(predictions),
                    scores=scores,
                    archive_db_difference=verify,
                ),
            )
        print(k, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__)
    c.add_argument("mode", choices=("depth", "sensors", "evaluate"))
    for tag in ("data", "optics", "split", "batch", "root"):
        c.add_argument("--" + tag, type=Path, required=True)
    for tag in ("vda-repo", "weights", "banks", "out", "control"):
        c.add_argument("--" + tag, type=Path)
    c.add_argument("--start", type=int, default=0)
    c.add_argument("--stop", type=int, default=30)
    c.add_argument("--tag", default="main")
    c.add_argument("--methods", nargs="+", default=["ray_color", "box_rays", "box_all"])
    args = c.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    globals()[args.mode](args)
