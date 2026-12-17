"""Common requested 8 px background radius. New sources at 0%, 50% and 85% aperture.

The 720p reference and RGB exposures use the earlier shutter evaluator.
The aperture fraction in the source identifier is read only while generating
the input, and in a separate privileged variance ablation.
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_atb import ROOT, put

from route3_ff_motion.rack_atb import POLE, source
from route3_ff_motion.rack_stress import depth, track, worker
from src.ff_disparity import RADIUS, background_gain

DEST = ROOT / "outputs/route3-ff-input-aperture-2026-12-17"
OUT = DEST / "equal"
MODULE = "route3_ff_motion.input_aperture_equal"
REQUEST = 8.0
# Training prior: one zero and two uniform radii in [0.1,1].
PRIOR_VARIANCE = (2 / 3) * (1 + 0.1 + 0.1**2) / 3
SETS = [f"input{p}-{name[-2:]}" for name in POLE for p in ("00", "50", "85")]


def parent(key):
    return source("sequence-" + key[-2:])


def aperture(key):
    assert key in SETS
    return int(key[5:7]) * 0.01


def row(key):
    config = json.loads((parent(key) / "scene.json").read_text())
    assert config["ro"] == REQUEST
    return dict(config, k=REQUEST)


def write_rgb(path, rgb):
    if path.exists() or not cv2.imwrite(str(path), rgb[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        raise OSError(path)


def simulate(base, name, todo):
    from route3_ff_motion.movies import N, load_assets, render_frame
    from route3_ff_motion.scene import expose, shift

    clip_keys = [k for k in todo if k.endswith(name[-2:])]
    if not clip_keys:
        return
    sample = row(clip_keys[0])
    gt = base / name
    gt.mkdir()
    for key in clip_keys:
        (base / key / "input").mkdir(parents=True)
    fields = load_assets(sample)
    v = np.asarray(sample["velocity"])
    fg, canvas, bar = fields
    for j in range(N):
        rgb, truth, _, _ = render_frame(sample, j, fields)
        with np.load(source(name) / f"frames/{j:03}.npz") as old:
            np.testing.assert_array_equal(rgb, old["raw"])
        write_rgb(gt / f"{j + 1:05}.png", truth)
        obj = shift(fg, v, j - 5)
        # Store only the 720p reference masks temporarily, shared between exposures.
        _, _, subject = expose(obj, canvas[80:800, 192:1472], v * sample["fraction"], (0, 0), 0)
        np.save(gt / f"{j + 1:05}.npy", subject[..., 3])
        for key in clip_keys:
            ratio = aperture(key)
            image = rgb
            if ratio:
                sub = dict(sample, k=sample["k"] * ratio, ro=sample["ro"] * ratio)
                same, image, _, _ = render_frame(sub, j, fields)
                np.testing.assert_array_equal(same, rgb)
            write_rgb(base / key / f"input/{j + 1:05}.png", image)
    print("input", name, flush=True)


def optics(key):
    if key.startswith("input00-"):
        main = parent(key)
        with np.load(main / "input/controls.npz") as z, np.load(main / "track.npz") as v:
            q, focus, m = z["q"], z["focus"], v["masks"]
    else:
        with np.load(OUT / f"{key}.npz") as z:
            q, focus, m = z["q"], z["focus"], z["masks"]
    scale = background_gain(q, focus, m, RADIUS, REQUEST)
    return q, focus, m, scale


def prepare(base, todo):
    pending = [s for s in todo if not s.startswith("input00-") and not (OUT / (s + ".npz")).exists()]
    if not pending:
        return
    for key in pending:
        track(key, base / key, row=row(key))
    torch.cuda.empty_cache()
    worker("magicbokeh", "depth", pending, base, entry=MODULE)
    for key in pending:
        with np.load(base / key / "input/controls.npz") as z, np.load(base / key / "track.npz") as t:
            with (OUT / (key + ".npz")).open("xb") as f:
                np.savez_compressed(f, q=z["q"], focus=z["focus"], masks=t["masks"])


@torch.inference_mode()
def external(todo, base, *, fields=optics):
    import route3_v2data_baseline_dev3_video as video
    from route3_v2data_bokeh_dev15 import configure_gpu

    rev = subprocess.check_output(["git", "-C", str(video.REPO), "rev-parse", "HEAD"], text=True).strip()
    assert rev == video.FROZEN["author_commit"]
    configure_gpu(30)
    torch.manual_seed(0)
    pipe = video.get_pipeline()
    for code in todo:
        q, focus, _, calibration = fields(code)
        ids = range(1, len(q) + 1)
        rgb = [base / code / f"input/{j:05d}.png" for j in ids]
        strength = 16.0 * calibration["gain"]
        torch.manual_seed(0)
        frames, info = video.run_clip(
            pipe, base / code / "adapter", rgb, q, focus, [strength] * len(q), 4, 2, ids
        )
        np.save(base / code / "atb.npy", np.stack([frames[j] for j in ids]))
        print("external", code, strength, info["clip_render_s"], flush=True)


@torch.inference_mode()
def score(key, base, nets, model, angular):
    from route3_ff_motion.camera_report import tidy
    from route3_ff_motion.input_aperture_eval import adjust, blade, predict, read_input
    from route3_ff_motion.movies import load_assets
    from route3_ff_motion.post_eval import infer
    from route3_ff_motion.rack_probe import (
        SIZE,
        measure,
        pole_masks,
        resize,
        stats,
        zones,
    )
    from src.ff_rack_near import use_blocker
    from src.ff_subject import distance_at, pair

    q, focus, mask, scale = optics(key)
    start = time.monotonic()
    active, counts = use_blocker(q, mask, focus)
    size = RADIUS * scale["gain"]
    est = predict(key, nets, base / key, q, focus, mask, group="equal", strength=size)
    masks = np.stack(
        [cv2.resize(m.astype("uint8"), SIZE, interpolation=cv2.INTER_NEAREST_EXACT) > 0 for m in mask]
    )
    distances = distance_at(masks)
    atb = np.load(base / key / "atb.npy", mmap_mode="r")
    rows = []
    last = None
    target = base / ("sequence-" + key[-2:])
    definition = row(key)
    side = load_assets(definition)[-1]
    cx = round(0.8 * definition["pole_x"])
    aug_used = est["aug"]["used"]
    extra = {"near": angular} if active else {}
    for j in range(len(q)):
        bgr = read_input(base / key, j)
        args = (
            bgr,
            masks[j],
            resize(q[j].astype("f") / 255),
            float(focus[j]),
            pair(masks, j, distances),
            size * 0.8,
        )
        base_output, _ = infer(model, extra, *args)
        values = dict(
            raw=resize(bgr)[:, :, ::-1],
            ATB=atb[j],
            S32=base_output["S32"],
            near=base_output.get("near", base_output["S32"]),
        )
        values["constant"] = infer(model, {}, *args, stop=blade(PRIOR_VARIANCE))[0]["S32"]
        for name, v in est.items():
            result, _ = infer(model, extra if name == "aug" else {}, *args, stop=blade(v["used"]))
            values[name] = result["S32"]
            if name == "aug":
                values["aug_near"] = result.get("near", result["S32"])
        # Same estimated variance. Replace the optical intervention by blending output RGB.
        values["mix"] = adjust(values["raw"], values["S32"], aug_used)
        values["mix_near"] = adjust(values["raw"], values["near"], aug_used)
        # Privileged diagnostic only. A radius ratio of zero requires no change.
        r = aperture(key)
        values["given"] = infer(model, {}, *args, stop=blade(r * r))[0]["S32"] if r else values["S32"]
        ref = resize(cv2.imread(str(target / f"{j + 1:05}.png"))[:, :, ::-1])
        subject = np.load(target / f"{j + 1:05}.npy")
        area = zones(subject * (1 - side[..., 3]))
        area.update(
            {
                k: w
                for k, w in pole_masks(side, subject).items()
                if k in ("near_edge", "over_subject", "over_far")
            }
        )
        scores, last = measure(values, ref, area, last)
        rows.append(scores)
        if j == 5:
            region = np.s_[138:438, cx - 115 : cx + 115]
            # Include a separate backing crop so the foreground does not hide global regressions.
            outer = np.s_[90:390, 65:295]
            keep = ("raw", "ATB", "S32", "rgb", "guided", "aug", "mix", "aug_near", "given", "boundary")
            data = {k: np.hstack([values[k][region], values[k][outer]]) for k in keep}
            data["ref"] = np.hstack([ref[region], ref[outer]])
            data["context"] = cv2.resize(values["raw"], (384, 216), interpolation=cv2.INTER_AREA)
            data["x"] = cx - 115
            sample = OUT / f"{key}-f06.npz"
            if not sample.exists():
                with sample.open("xb") as stream:
                    np.savez_compressed(stream, **data)
    metrics = stats(rows, list(values))
    print("quality", key, round(scale["applied_px"], 3), tidy(metrics["full"]), flush=True)
    put(
        OUT / f"{key}-metrics.json",
        dict(
            n=len(q),
            keys=list(values),
            gate=active,
            counts=counts,
            scale=scale,
            atb_strength=16 * scale["gain"],
            prior_variance=PRIOR_VARIANCE,
            seconds=time.monotonic() - start,
            metrics=metrics,
            totals={k: np.sum([x[k] for x in rows], 0).tolist() for k in rows[0]},
        ),
    )


def run(todo, *, diagnostics=False):
    OUT.mkdir(exist_ok=True)
    pending = [key for key in todo if not (OUT / f"{key}-metrics.json").exists()]
    if diagnostics and (pending != SETS or any((OUT / (key + ".npz")).exists() for key in SETS)):
        raise ValueError("--diagnostics runs all twelve cases together in a fresh evaluation directory")
    if not pending:
        return
    root = Path("/dev/shm")
    if not root.is_dir() or shutil.disk_usage(root).free < 4 * 1024**3:
        root = OUT
    with tempfile.TemporaryDirectory(dir=root, prefix="ff-same-radius-") as tmp:
        base = Path(tmp)
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda k: simulate(base, k, pending), POLE))
        prepared(base, pending)
        if diagnostics:
            # These checks need the same lossless inputs, reference and ATB
            # outputs. Keep them only for the lifetime of this temporary tree.
            torch.cuda.empty_cache()
            for name in ("quality", "transfer", "entry", "codec", "edge", "budget", "pairs", "local", "fast"):
                command = [sys.executable, "-u", "-m", f"route3_ff_motion.input_aperture_{name}"]
                if name in ("quality", "pairs", "fast"):
                    command.append("--folder")
                subprocess.run([*command, str(base)], check=True)


def prepared(base, pending):
    from route3_ff_motion.input_aperture_train import models
    from route3_ff_motion.post_factors import DEST as LAST
    from route3_ff_motion.post_factors import simulator
    from route3_ff_motion.render import restore
    from src.ff_aperture_response import Response
    from src.ff_input_aperture import InputAperture

    prepare(base, pending)
    worker("any2bokeh", "atb", pending, base, entry=MODULE)
    nets = models()
    nets["aug"] = restore(InputAperture(), DEST / "aug/net.pt")
    nets["boundary"] = nets["aug"]
    model = simulator(("adaptive",))
    angular = restore(Response(True, normalize=True), LAST / "supervised/angular/net.pt")
    for key in pending:
        score(key, base, nets, model, angular)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["run", "depth", "atb"])
    p.add_argument("--folder", type=Path)
    p.add_argument("--cases", choices=SETS, nargs="+")
    p.add_argument(
        "--diagnostics", action="store_true", help="Include all checks before releasing temporary images"
    )
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    todo = args.cases or SETS
    if args.mode == "run":
        run(todo, diagnostics=args.diagnostics)
    elif args.mode == "depth":
        depth(todo, args.folder)
    else:
        external(todo, args.folder)
