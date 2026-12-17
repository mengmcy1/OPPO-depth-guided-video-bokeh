"""Apply the same discrete control to the frozen ATB and the Gaussian lens.

Two settings per method are enough to give both methods exactly the
same compensation and the same RGB mixture at depth transitions. No
prediction uses the reference frame or the synthetic aperture fraction.
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_atb import ROOT, put

from route3_ff_motion.input_aperture_equal import DEST, SETS, optics, write_rgb
from route3_ff_motion.input_aperture_moving import LEVEL, camera
from route3_ff_motion.moving_source import CODES
from route3_ff_motion.rack_atb import POLE
from route3_ff_motion.rack_stress import worker
from src.ff_disparity import RADIUS

SAVE = DEST / "integer"
MODULE = "route3_ff_motion.input_aperture_integer"
NAMES = ["raw", "ATB", "S32", "ATB_comp", "S32_comp", "ATB_edge", "S32_edge"]


def read(path):
    return json.loads(path.read_text())


def fields(key):
    return optics(key) if key in SETS else camera(key)


def path(key, stage, base):
    return (base if key in SETS else stage) / key


@torch.inference_mode()
def replay(key, stage):
    from route3_ff_motion.moving_reference import shutter
    from route3_ff_motion.moving_source import planes
    from route3_ff_motion.rack_probe import resize

    big = planes(key)
    small = (dict(big[0], ro=big[0]["ro"] * LEVEL, k=big[0]["k"] * LEVEL), *big[1:])
    root = stage / key
    (root / "input").mkdir(parents=True)
    for j in range(11):
        raw = shutter(small, j, 0, native=True)[1]
        ref = shutter(big, j, 0)[1]
        write_rgb(root / "input" / f"{j + 1:05d}.png", raw)
        write_rgb(root / f"ref-{j + 1:05d}.png", ref)
        if j == 5:
            x = round(0.8 * int(big[0]["pole_x"]))
            window = np.s_[134:434, x - 112 : x + 112]
            with np.load(DEST / f"moving/{key}-06.npz") as z:
                np.testing.assert_array_equal(resize(raw)[window], z["raw"])
                np.testing.assert_array_equal(ref[window], z["ref"])
    print("regenerated", key, flush=True)


@torch.inference_mode()
def parameters(keys, stage, base):
    from route3_ff_motion.input_aperture_eval import read_input
    from route3_ff_motion.render import restore
    from src.ff_input_aperture import InputAperture, estimate, patches

    net = restore(InputAperture(), DEST / "aug/net.pt")
    for key in keys:
        if key in SETS:
            folder = stage / key
            folder.mkdir()
            (folder / "input").symlink_to((base / key / "input").resolve(), target_is_directory=True)
        else:
            replay(key, stage)
        q, f, m, s = fields(key)
        nominal = int(np.clip(round(16 * s["gain"]), 4, 32))
        source = path(key, stage, base)
        samples = (
            patches(read_input(source, j)[:, :, ::-1], m[j], q[j], float(f[j]), RADIUS * nominal / 16)
            for j in range(11)
        )
        est = estimate(net, samples)
        small = int(np.clip(round(nominal * est["remaining"]), 4, nominal))
        put(
            stage / key / "plan.json",
            dict(
                nominal=nominal,
                small=small,
                matched_px=nominal * s["native_px"] / 16,
                used=est["used"],
                ratio=est["ratio"],
            ),
        )
        print("settings", key, nominal, small, round(est["ratio"], 4), flush=True)


@torch.inference_mode()
def atb(keys, stage):
    import route3_v2data_baseline_dev3_video as video
    from route3_v2data_bokeh_dev15 import configure_gpu

    rev = subprocess.check_output(["git", "-C", str(video.REPO), "rev-parse", "HEAD"], text=True).strip()
    assert rev == video.FROZEN["author_commit"]
    configure_gpu(30)
    torch.manual_seed(0)
    pipe = video.get_pipeline()
    for key in keys:
        plan = read(stage / key / "plan.json")
        q, f, _, _ = fields(key)
        ids = range(1, len(q) + 1)
        images = [stage / key / f"input/{j:05d}.png" for j in ids]
        for k in dict.fromkeys((plan["nominal"], plan["small"])):
            torch.manual_seed(0)
            results, meta = video.run_clip(
                pipe, stage / key / ("adapter-" + str(k)), images, q, f, [float(k)] * len(q), 4, 2, ids
            )
            np.save(stage / key / f"atb-{k}.npy", np.stack([results[j] for j in ids]))
            print(key, "ATB", k, round(meta["clip_render_s"], 2), flush=True)


def region(key, base, j, definition):
    from route3_ff_motion.moving_source import expose_frame
    from route3_ff_motion.rack_probe import pole_masks, resize, zones

    if key in SETS:
        target = base / ("sequence-" + key[-2:])
        ref = resize(cv2.imread(str(target / f"{j + 1:05}.png"))[:, :, ::-1])
        fg = np.load(target / f"{j + 1:05}.npy")
        bar, cx = definition
    else:
        ref = cv2.imread(str(base / f"ref-{j + 1:05}.png"))[:, :, ::-1]
        _, (subject, bar, _, _, cx) = expose_frame(definition, j, components=True)
        fg = subject[..., 3]
    mask = zones(fg * (1 - bar[..., 3]))
    mask.update(
        {k: w for k, w in pole_masks(bar, fg).items() if k in ("near_edge", "over_subject", "over_far")}
    )
    return ref, mask, round(cx * 0.8)


@torch.inference_mode()
def evaluate(key, stage, base, net):
    from route3_ff_motion.input_aperture_budget import fields as inputs
    from route3_ff_motion.input_aperture_equal import row
    from route3_ff_motion.input_aperture_eval import read_input
    from route3_ff_motion.movies import load_assets
    from route3_ff_motion.moving_source import planes
    from route3_ff_motion.rack_probe import measure, resize, stats
    from src.ff_input_aperture import discontinuity, dual

    cfg = read(stage / key / "plan.json")
    q, f, m, _ = fields(key)
    directory = path(key, stage, base)
    if key in SETS:
        scene = row(key)
        definition = (load_assets(scene)[-1], scene["pole_x"])
    else:
        definition = planes(key)
    k0, k1 = cfg["nominal"], cfg["small"]
    v0, v1 = (np.load(stage / key / f"atb-{k}.npy", mmap_mode="r") for k in (k0, k1))
    scale = RADIUS * (k0 / 16) * 0.8
    batch = np.empty((11, len(NAMES) + 1, 576, 1024, 3), dtype="uint8")
    last = None
    scores = []
    for j, mask, z, adj in inputs(q, m):
        bgr = read_input(directory, j)
        raw = resize(bgr)[:, :, ::-1]
        ref, areas, x = region(key, base if key in SETS else directory, j, definition)
        channels = (bgr, None, None, mask, z, float(f[j]))
        options = dict(adjacent=adj, samples=32, strength=scale, scheme="split")
        orig = net(*channels, **options)["adaptive"]
        comp = net(*channels, stop=1.4 * k0 / k1, **options)["adaptive"] if k0 != k1 else orig
        gate = discontinuity((z - float(f[j])) * scale, mask, 0.8 * cfg["matched_px"])
        a = dual(raw, v0[j], v1[j], cfg["used"], gate)
        b = dual(raw, orig, comp, cfg["used"], gate)
        views = dict(zip(NAMES, [raw, v0[j], orig, v1[j], comp, a, b], strict=True))
        batch[j] = np.stack([ref, *views.values()])
        d, last = measure(views, ref, areas, last)
        scores.append(d)
        if j == 5:
            clip = np.s_[134:434, x - 112 : x + 112]
            sample = SAVE / f"{key}-f06.npz"
            if not sample.exists():
                with sample.open("xb") as fp:
                    np.savez_compressed(
                        fp,
                        context=cv2.resize(raw, (384, 216), interpolation=cv2.INTER_AREA),
                        x=x - 112,
                        ref=ref[clip],
                        **{k: v[clip] for k, v in views.items()},
                    )
    result = dict(
        keys=NAMES,
        metrics=stats(scores, NAMES),
        settings=cfg,
        totals={k: np.sum([a[k] for a in scores], 0).tolist() for k in scores[0]},
    )
    before = read(DEST / (f"equal/{key}-metrics.json" if key in SETS else f"moving/{key}-scores.json"))
    for area in ("full", "near_edge"):
        np.testing.assert_allclose(
            result["metrics"][area]["raw"], before["metrics"][area]["raw"], rtol=0, atol=1e-6
        )
    put(stage / key / "regions.json", result)
    return batch


@torch.inference_mode()
def meter(keys, stage):
    from route3_ff_motion.metrics import models, quality

    nets = models()
    batch = np.empty((11, len(NAMES) + 1, 576, 1024, 3), dtype="uint8")
    for key in keys:
        if sys.stdin.buffer.readinto(batch) != batch.nbytes:
            raise RuntimeError("Missing images " + key)
        result = read(stage / key / "regions.json")
        result["quality"] = quality(batch, nets, NAMES)
        for k in NAMES:
            np.testing.assert_allclose(
                result["quality"][k]["PSNR"], result["metrics"]["full"][k][0], rtol=0, atol=0.0001
            )
        put(SAVE / f"{key}.json", result)
        print(key, [round(v[0], 2) for v in result["metrics"]["full"].values()], flush=True)


def prepare(keys, stage, base):
    from route3_ff_motion.input_aperture_equal import simulate
    from route3_ff_motion.post_factors import simulator

    if base is None:
        base = stage / "clean"
        base.mkdir()
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda k: simulate(base, k, keys), POLE))
    parameters(keys, stage, base)
    torch.cuda.empty_cache()
    worker("any2bokeh", "atb", keys, stage, entry=MODULE)
    net = simulator(("adaptive",))
    exe = ROOT.parent / "envs/conda-magicbokeh/bin/python"
    child = subprocess.Popen(
        [str(exe), "-u", "-m", MODULE, "meter", "--folder", str(stage), "--cases", *keys], stdin=subprocess.PIPE
    )
    try:
        with child.stdin as pipe:
            for key in keys:
                frames = evaluate(key, stage, base, net)
                pipe.write(memoryview(frames).cast("B"))
                del frames
    finally:
        rc = child.wait()
    if rc:
        raise RuntimeError(f"Meter returned {rc}")


def run(keys, base):
    SAVE.mkdir(exist_ok=True)
    todo = [k for k in keys if not (SAVE / f"{k}.json").exists()]
    if not todo:
        return
    root = Path("/dev/shm")
    if not root.is_dir() or shutil.disk_usage(root).free < 3 * 1024**3:
        root = SAVE
    with tempfile.TemporaryDirectory(dir=root, prefix="discrete-lens-") as tmp:
        prepare(todo, Path(tmp), base)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["run", "atb", "meter"])
    p.add_argument("--folder", type=Path)
    p.add_argument("--base", type=Path)
    p.add_argument("--cases", choices=SETS + CODES, nargs="+")
    args = p.parse_args()
    keys = args.cases or SETS + CODES
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    if args.mode == "run":
        run(keys, args.base)
    elif args.mode == "atb":
        atb(keys, args.folder)
    else:
        meter(keys, args.folder)
