"""Two indistinguishable colored strips at opposite depths in one exposure.

Use four existing motion-development clips outside the previous bar study.
Swap which column occludes the subject while retaining the camera and color.
No truth enters the model, its controls or its automatic activation.
"""

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_atb import put

from route3_ff_motion.rack_atb import CONTROL_RADIUS, OUT, source
from route3_ff_motion.rack_stress import atb, depth, specs, stage, track, worker
from src.ff_disparity import RADIUS

DEST = OUT.parent / "route3-ff-balance-2026-12-17" / "mixed"
IDS = [f"pair-{j:02d}-{w:02d}-{side}" for w in (6, 16) for j in (1, 5, 9, 13) for side in ("L", "R")]
ENTRY = "route3_ff_motion.near_mixed"
SHOTS = ("pair-01-06-R", "pair-09-06-R", "pair-13-06-L")


def assets(code):
    from route3_ff_motion.movies import H, W, load_assets
    from src.ff_motion import linear

    if code not in IDS:
        raise ValueError(code)
    _, key, width, direction = code.split("-")
    row = json.loads((source("sequence-" + key) / "scene.json").read_text())
    assert row["kind"] == "motion" and max(map(abs, row["bg_velocity"])) == 0
    fg, canvas, pole = load_assets(row)
    assert pole is None
    y, x = np.indices((H, W), dtype="f")
    color = linear(np.random.default_rng(row["seed"]).uniform(0.10, 0.95, (1, 1, 3)).astype("f"))

    def bar(mid):
        axis = x - mid + 0.04 * (y - H / 2)
        amount = np.clip(0.5 * (int(width) + 1) - np.abs(axis), 0, 1)
        tone = 0.64 + 0.26 * np.cos(axis / 10)
        return np.dstack((color * (amount * tone)[..., None], amount))

    near, far = (560, 720) if direction == "L" else (720, 560)
    row.update(pole_x=near, far_x=far, ro=8.0, k=CONTROL_RADIUS)
    objects = bar(near), bar(far)
    x0, y0 = row["click"]
    if any(a[y0, x0, 3] != 0 for a in objects):
        raise ValueError("Original point is occluded")
    return row, (fg, canvas, objects[0]), objects[1]


def inputs(code):
    from route3_ff_motion.movies import H, N, W
    from route3_ff_motion.scene import expose, shift
    from src.ff_motion import byte, srgb

    row, (fg, canvas, top), back = assets(code)
    velocity = np.array(row["velocity"])
    plate = canvas[80 : 80 + H, 192 : 192 + W].copy()
    bottom = back[..., :3] + (1 - back[..., 3:]) * plate
    for j in range(N):
        subject = shift(fg, velocity, j - (N - 1) / 2)
        _, _, mid = expose(subject, plate, velocity * row["fraction"], (0, 0), 0.0)
        together = mid[..., :3] + (1 - mid[..., 3:]) * bottom
        yield byte(srgb(top[..., :3] + (1 - top[..., 3:]) * together))


def build(codes, base):
    from concurrent.futures import ThreadPoolExecutor

    def writer(c):
        return stage(c, base, generator=inputs)

    with ThreadPoolExecutor(min(len(codes), 3)) as executor:
        list(executor.map(writer, codes))
    missing = [c for c in codes if not (DEST / (c + ".npz")).exists()]
    if not missing:
        return
    for code in missing:
        row, _, _ = assets(code)
        track(code, base / code, row=row)
        print("tracked", code, flush=True)
    torch.cuda.empty_cache()
    worker("magicbokeh", "depth", missing, base, entry=ENTRY)
    for code in missing:
        folder = base / code
        with np.load(folder / "input/controls.npz") as z, np.load(folder / "track.npz") as m:
            with (DEST / (code + ".npz")).open("xb") as f:
                np.savez_compressed(f, q=z["q"], focus=z["focus"], masks=m["masks"])
        dec = specs(code, folder=DEST)[-1]
        print(code, dec["auto"], max(dec["crossing"]), flush=True)


def check_separation(row, layers, back, gold, frame, t):
    """The supports are disjoint, even at maximum aperture. Join two single-pole integrals."""
    from route3_ff_motion.rack_probe import ground_truth

    front = ground_truth(row, layers, frame, t)[1]
    rear = ground_truth({**row, "rear_strip": True, "ro": -row["k"] / 2}, (*layers[:2], back), frame, t)[1]
    left, right = (front, rear) if row["pole_x"] < row["far_x"] else (rear, front)
    split = gold.shape[1] // 2
    np.testing.assert_array_equal(gold, np.concatenate([left[:, :split], right[:, split:]], axis=1))


def associate(images, q, m, f, model):
    from route3_ff_motion.rack_probe import SIZE, resize
    from src.ff_near_track import LayerTracks

    history = LayerTracks()
    for j, rgb in enumerate(images):
        d = resize(q[j].astype("f") / 255)
        mask = cv2.resize(m[j].astype("uint8"), SIZE, interpolation=cv2.INTER_NEAREST_EXACT) > 0
        field = (d - float(f[j])) * (RADIUS * 0.8)
        raw = torch.as_tensor(resize(rgb).copy(), device="cuda").float().permute(2, 0, 1)[None] / 255
        track = torch.as_tensor(mask, device="cuda").float()[None, None]
        radius = torch.as_tensor(field, device="cuda")[None, None]
        layer = model(raw, track, radius)
        history.observe(mask, layer.opacity[0, 0].cpu().numpy(), field, layer.radius[0, 0].cpu().numpy())
    history.finish()
    return history


def projection(raw, m, d, f, lens, nets, plate, enabled, schedule):
    from route3_ff_motion.near_balance import decision
    from route3_ff_motion.rack_probe import colors
    from route3_ff_motion.rack_video import predict
    from src.ff_rack import observation, transport
    from src.ff_rack_near import block

    scene = predict(plate, raw[:, :, ::-1], m, d, f, RADIUS * 0.8)
    input = torch.as_tensor(raw.copy(), device="cuda").float().permute(2, 0, 1)[None] / 255
    track = torch.as_tensor(m, device="cuda").float()[None, None]
    radius = torch.as_tensor((d - f) * scene.strength, device="cuda")[None, None]
    layers = decision(nets, input, track, radius, schedule=schedule)
    arms = {"two": scene}
    zero = 0.0
    identity = observation(scene)
    for name, v in layers.items():
        layer = block(scene, v.opacity, v.radius, inferred=v.sharp)
        zero = max(zero, float((observation(layer) - identity).abs().max()))
        arms[name] = layer
    assert zero < 1.0e-5
    views = {}
    actual = "tracked" if enabled else "two"
    for name, value in arms.items():
        out = transport(value, lens, methods=("forward", "pull") if name == actual else ("forward",))
        views[name] = colors(out["forward"])
        if name == actual:
            other = colors(out["pull"])
    views.update(
        auto=views["old"] if enabled else views["two"],
        local=views["thin"] if enabled else views["two"],
        select=views[actual],
        lookup=other,
    )
    return views, {k: z.opacity[0, 0].cpu().numpy() for k, z in layers.items()}, zero


def crop(image):
    return image[104:472, 344:680]


def panel(code, raw, gold, views):
    # Crops for direct visual comparison. All frames scored before lossy encoding.
    selected = [
        raw,
        gold,
        *[views[k] for k in ("ATB", "two", "old", "balanced", "witness", "select", "lookup")],
    ]
    grid = np.vstack([np.hstack([crop(x) for x in selected[i : i + 3]]) for i in (0, 3, 6)])
    path = DEST / (code + ".png")
    if not path.exists():
        assert cv2.imwrite(str(path), grid[:, :, ::-1])


@torch.inference_mode()
def score(codes, base):
    from route3_ff_motion.camera_report import R3
    from route3_ff_motion.rack_probe import (
        SIZE,
        ground_truth,
        measure,
        pole_masks,
        resize,
        stats,
    )
    from route3_ff_motion.rack_video import NEAR_WEIGHTS
    from route3_ff_motion.render import restore
    from src.ff_near import NearLayer
    from src.ff_shutter import ShutterPlate

    plate = restore(ShutterPlate(), R3 / "shutter/plates/fit/net.pt")
    nets = {
        "old": restore(NearLayer(), NEAR_WEIGHTS),
        "balanced": restore(NearLayer(infer_missing=True), DEST.parent / "balanced/net.pt"),
    }
    for code in codes:
        start = time.monotonic()
        row, assets_front, back = assets(code)
        q, m, f, focus, t, plan = specs(code, folder=DEST)
        frames = np.load(base / code / "atb.npy", mmap_mode="r")
        assert frames.shape == (len(q), 576, 1024, 3)
        images = (cv2.imread(str(base / code / f"input/{j + 1:05d}.png"))[:, :, ::-1] for j in range(len(q)))
        if code in SHOTS:
            preview = DEST.parent / "inspect" / (code + ".npz")
            preview.parent.mkdir(exist_ok=True)
            details = frames[:, 104:472, 344:680]
            if not preview.exists():
                with preview.open("xb") as stream:
                    np.savez_compressed(stream, atb=details)
            else:
                with np.load(preview) as z:
                    np.testing.assert_array_equal(details, z["atb"])
        history = associate(images, q, m, f, nets["balanced"])
        plan["tracks"] = history.summary()
        logs = []
        previous = None
        for j, ref in enumerate(frames):
            raw = cv2.imread(str(base / code / f"input/{j + 1:05d}.png"))[:, :, ::-1]
            x = resize(raw)
            d = resize(q[j].astype("f") / 255)
            mask = cv2.resize(m[j].astype("uint8"), SIZE, interpolation=cv2.INTER_NEAREST_EXACT) > 0
            images, alphas, zero = projection(
                x, mask, d, float(f[j]), float(focus[j]), nets, plate, plan["auto"], (history, j)
            )
            views = {"ATB": ref, **images}
            original, gold, subject = ground_truth(
                row, assets_front, j, float(t[j]), behind=True, back_strip=back
            )
            np.testing.assert_array_equal(original, raw)
            if code in (IDS[0], IDS[-1]) and j in (0, 5, 10):
                check_separation(row, assets_front, back, gold, j, float(t[j]))
            zones = pole_masks(assets_front[-1], subject)
            strips = pole_masks(back, subject)
            zones.update(
                back_edge=strips["near_edge"],
                back_exposed=strips["over_far"],
                back_hidden=strips["over_subject"],
            )
            fields, previous = measure(views, gold, zones, previous)
            front = resize(assets_front[-1][..., 3]) > 0.75
            rear = (resize(back[..., 3]) > 0.75) & (resize(subject) < 0.02)
            count = {}
            for name, valid in (("front", front), ("rear", rear)):
                count[name] = {
                    "n": int(valid.sum()),
                    **{k: int(((a > 0.5) & valid).sum()) for k, a in alphas.items()},
                }
            logs.append(dict(sums=fields, coverage=count, pinhole=zero))
            if j == 5:
                panel(code, x, gold, views)
        full = stats([r["sums"] for r in logs], list(views))
        put(
            DEST / (code + ".json"),
            dict(
                keys=list(views),
                decision=plan,
                n=len(q),
                scores=full,
                frames=logs,
                seconds=time.monotonic() - start,
            ),
        )
        print("score", code, plan["auto"], [round(v[0], 2) for v in full["near_edge"].values()], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("depth", "atb", "run"))
    p.add_argument("--cases", nargs="+", choices=IDS)
    p.add_argument("--folder", type=Path)
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    DEST.mkdir(exist_ok=True)
    codes = args.cases or IDS
    if args.mode == "depth":
        return depth(codes, args.folder)
    if args.mode == "atb":
        return atb(codes, args.folder, controls=DEST)
    pending = [c for c in codes if not (DEST / (c + ".json")).exists()]
    if not pending:
        return
    tmp = Path("/dev/shm")
    if not tmp.is_dir() or shutil.disk_usage(tmp).free < 3 * 1024**3:
        tmp = DEST
    if shutil.disk_usage(tmp).free < 3 * 1024**3:
        raise OSError("Insufficient scratch space for paired mixed orders")
    with tempfile.TemporaryDirectory(dir=tmp, prefix="mixed-lens-") as work:
        folder = Path(work)
        build(pending, folder)
        worker("any2bokeh", "atb", pending, folder, entry=ENTRY)
        score(pending, folder)


if __name__ == "__main__":
    main()
