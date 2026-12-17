"""Fixed 65% source aperture, moving narrow post, no parameter fitting.

The shutter and lens share the exact same foreground and blocker positions at
each sampled exposure. Only RGB and first-frame click go to tracking and VDA.
"""

import argparse
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_atb import put

from route3_ff_motion.input_aperture_equal import DEST, REQUEST, external, write_rgb
from route3_ff_motion.moving_source import CODES
from route3_ff_motion.rack_stress import depth, track, worker
from src.ff_disparity import RADIUS, background_gain

SAVE = DEST / "moving"
MODULE = "route3_ff_motion.input_aperture_moving"
LEVEL = 0.65


def camera(key):
    with np.load(SAVE / f"{key}.npz") as row:
        q, f, m = row["q"], row["focus"], row["masks"]
    return q, f, m, background_gain(q, f, m, RADIUS, REQUEST)


@torch.inference_mode()
def stage(keys, base):
    from route3_ff_motion.moving_reference import shutter
    from route3_ff_motion.moving_source import planes
    from route3_ff_motion.rack_probe import resize

    need = []
    for key in keys:
        cfg = planes(key)
        row = cfg[0]
        assert row["ro"] == REQUEST == row["k"]
        small = (dict(row, ro=LEVEL * REQUEST, k=LEVEL * REQUEST), *cfg[1:])
        work = base / key
        (work / "input").mkdir(parents=True)
        for j in range(11):
            raw, source, _, _, _, _ = shutter(small, j, 0, native=True)
            before, ref, _, _, _, _ = shutter(cfg, j, 0, native=True)
            np.testing.assert_array_equal(before, raw)
            if key == CODES[0] and j == 5:
                checked = shutter(cfg, j, 0)[1]
                np.testing.assert_array_equal(resize(ref), checked)
            write_rgb(work / "input" / f"{j + 1:05}.png", source)
            write_rgb(work / f"ref-{j + 1:05}.png", resize(ref))
        if not (SAVE / f"{key}.npz").exists():
            track(key, work, row=row)
            need.append(key)
        print("input", key, flush=True)
    torch.cuda.empty_cache()
    if need:
        worker("magicbokeh", "depth", need, base, entry=MODULE)
        for key in need:
            with np.load(base / key / "input/controls.npz") as z, np.load(base / key / "track.npz") as t:
                with (SAVE / f"{key}.npz").open("xb") as f:
                    np.savez_compressed(f, q=z["q"], focus=z["focus"], masks=t["masks"])
    worker("any2bokeh", "atb", keys, base, entry=MODULE)


@torch.inference_mode()
def score(key, base, net, estimator):
    from route3_ff_motion.input_aperture_budget import aggregate, fields, variants
    from route3_ff_motion.input_aperture_eval import predict, read_input
    from route3_ff_motion.moving_source import expose_frame, planes
    from route3_ff_motion.rack_probe import measure, pole_masks, zones

    scene = planes(key)
    q, f, m, s = camera(key)
    work = base / key
    estimates = predict(key, {"aug": estimator}, work, q, f, m, group="moving", strength=RADIUS * s["gain"])
    used = estimates["aug"]["used"]
    old = np.load(work / "atb.npy", mmap_mode="r")
    times = []
    scores = []
    last = None
    for j, mask, z, adj in fields(q, m):
        raw = read_input(work, j)
        pred, t = variants(net, raw, mask, z, float(f[j]), RADIUS * 0.8 * s["gain"], REQUEST, used, adj)
        pred["ATB"] = old[j]
        reference = cv2.imread(str(work / f"ref-{j + 1:05}.png"))[:, :, ::-1]
        _, (fg, bar, _, _, cx) = expose_frame(scene, j, components=True)
        regions = zones(fg[..., 3] * (1 - bar[..., 3]))
        regions.update(
            {
                k: w
                for k, w in pole_masks(bar, fg[..., 3]).items()
                if k in ("near_edge", "over_subject", "over_far")
            }
        )
        data, last = measure(pred, reference, regions, last)
        scores.append(data)
        times.append(t)
        if j in (2, 5, 8):
            strip = np.s_[134:434, round(cx * 0.8) - 112 : round(cx * 0.8) + 112]
            path = SAVE / f"{key}-{j + 1:02}.npz"
            if not path.exists():
                with path.open("xb") as f0:
                    np.savez_compressed(f0, ref=reference[strip], **{k: v[strip] for k, v in pred.items()})
    result = aggregate(scores, pred, times)
    print(
        key,
        s["applied_px"],
        estimates["aug"]["ratio"],
        np.round([v[0] for v in result["metrics"]["near_edge"].values()], 3),
        flush=True,
    )
    put(SAVE / f"{key}-scores.json", dict(scale=s, atb_strength=16 * s["gain"], **result))


def run(keys):
    from route3_ff_motion.post_factors import simulator
    from route3_ff_motion.render import restore
    from src.ff_input_aperture import InputAperture

    SAVE.mkdir(exist_ok=True)
    pending = [k for k in keys if not (SAVE / (k + "-scores.json")).exists()]
    if not pending:
        return
    path = Path("/dev/shm")
    if not path.is_dir() or shutil.disk_usage(path).free < 2**30:
        path = SAVE
    with tempfile.TemporaryDirectory(dir=path, prefix="moving-lens-") as tmp:
        base = Path(tmp)
        stage(pending, base)
        net = simulator(("adaptive",))
        estimator = restore(InputAperture(), DEST / "aug/net.pt")
        for key in pending:
            score(key, base, net, estimator)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["run", "atb", "depth"])
    p.add_argument("--folder", type=Path)
    p.add_argument("--cases", nargs="+", choices=CODES)
    opt = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    keys = opt.cases or CODES
    if opt.mode == "run":
        run(keys)
    elif opt.mode == "atb":
        external(keys, opt.folder, fields=camera)
    else:
        depth(keys, opt.folder)
