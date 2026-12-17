"""Velocity-dependent tests of conservative near-component association."""

import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_atb import put

from route3_ff_motion.camera_report import R3
from route3_ff_motion.moving_reference import shutter
from route3_ff_motion.moving_source import CODES, DEST, MODULE, inputs, planes
from route3_ff_motion.rack_probe import SIZE, colors, measure, pole_masks, resize, stats
from route3_ff_motion.rack_stress import specs, stage, worker
from route3_ff_motion.rack_video import NEAR_WEIGHTS, THIN_WEIGHTS, predict
from route3_ff_motion.render import restore
from src.ff_disparity import RADIUS
from src.ff_near import NearLayer
from src.ff_near_track import LayerTracks
from src.ff_rack import observation, transport
from src.ff_rack_near import block
from src.ff_shutter import ShutterPlate


def models():
    return (
        restore(ShutterPlate(), R3 / "shutter/plates/fit/net.pt"),
        restore(NearLayer(), NEAR_WEIGHTS),
        restore(NearLayer(infer_missing=True), THIN_WEIGHTS),
    )


def fields(rgb, disp, mask, anchor):
    image = resize(rgb)
    d = resize(disp.astype("f") / 255)
    m = cv2.resize(mask.astype("uint8"), SIZE, interpolation=cv2.INTER_NEAREST_EXACT) > 0
    signed = (d - float(anchor)) * (RADIUS * 0.8)
    raw = torch.as_tensor(image.copy(), device="cuda").float().permute(2, 0, 1)[None] / 255
    supports = torch.as_tensor(m, device="cuda").float()[None, None]
    r = torch.as_tensor(signed, device="cuda")[None, None]
    return image, d, m, signed, (raw, supports, r)


def translate(x, dx):
    m = np.array([[1, 0, dx], [0, 1, 0]], dtype="f")
    a = cv2.warpAffine(x.astype("f"), m, (x.shape[1], x.shape[0]), flags=cv2.INTER_NEAREST)
    return a.astype(x.dtype)


def traces(images, q, m, f, net, *, digital=False):
    branches = {k: LayerTracks(compensate=k.endswith("aligned")) for k in ("fixed", "aligned")}
    if digital:
        branches.update(displaced=LayerTracks(), displaced_aligned=LayerTracks(compensate=True))
    for j, x in enumerate(images):
        _, _, mask, depth, data = fields(x, q[j], m[j], f[j])
        layer = net(*data)
        alpha = layer.opacity[0, 0].cpu().numpy()
        r = layer.radius[0, 0].cpu().numpy()
        for key, tube in branches.items():
            tensors = (mask, alpha, depth, r)
            if key.startswith("displaced"):
                tensors = tuple(translate(u, 5 * (j - 5)) for u in tensors)
            tube.observe(*tensors)
    return branches


def summary(tube):
    brief = tube.summary()
    links = [(j, key, dy, dx) for j, key, dy, dx in tube.translated if tube.weights[key] > 0]
    brief.update(
        translated=len(tube.translated),
        active_links=len(links),
        dx=float(np.median([x[3] for x in links])) if links else None,
        dy=float(np.median([x[2] for x in links])) if links else None,
    )
    return brief


def render(scene, focus, values):
    result = {}
    z = 0.0
    for key, state in values.items():
        layer = scene if state is None else block(scene, state.opacity, state.radius, inferred=state.sharp)
        z = max(z, float((observation(layer) - observation(scene)).abs().max()))
        view = transport(layer, focus, methods=("forward", "pull") if key == "aligned" else ("forward",))
        result[key] = colors(view["forward"])
        if key == "aligned":
            result["lookup"] = colors(view["pull"])
    assert z < 1e-5
    return result, z


def evaluate(code, base, nets):
    start = time.monotonic()
    scene = planes(code)
    plate, old, extra = nets
    q, m, anchors, focus, t, plan = specs(code, folder=DEST)
    atb = np.load(base / code / "atb.npy", mmap_mode="r")

    def image(j):
        return cv2.imread(str(base / code / f"input/{j + 1:05d}.png"))[:, :, ::-1]

    histories = traces((image(j) for j in range(11)), q, m, anchors, extra)
    tracks = {k: summary(v) for k, v in histories.items()}
    print(code, plan["auto"], tracks, flush=True)
    prev = None
    logs = []
    crops = []
    for j in range(len(q)):
        x = image(j)
        rgb, d, mask, _, bundle = fields(x, q[j], m[j], anchors[j])
        pred = predict(plate, rgb[:, :, ::-1], mask, d, float(anchors[j]), RADIUS * 0.8)
        states = {"two": None, "old": old(*bundle), "balanced": extra(*bundle)}
        for k, tube in histories.items():
            states[k] = tube.predictor(j, old, extra)(*bundle)
        views, zero = render(pred, float(focus[j]), states)
        views["auto"] = views["old"] if plan["auto"] else views["two"]
        views["tracked"] = views["fixed"] if plan["auto"] else views["two"]
        views["motion"] = views["aligned"] if plan["auto"] else views["two"]
        views["ATB"] = atb[j]
        obs, gold, subject, bar, uncoupled, err = shutter(scene, j, t[j])
        np.testing.assert_array_equal(x, obs)
        views["independent_time"] = uncoupled
        areas = pole_masks(bar, subject)
        areas["elsewhere"] = resize((cv2.dilate(bar[..., 3], np.ones((49, 49), "uint8")) < 0.01).astype("f"))
        sums, prev = measure(views, gold, areas, prev)
        core = resize(bar[..., 3]) > 0.75
        other = resize(bar[..., 3]) < 0.01
        rates = {}
        for name, obj in states.items():
            if obj is not None:
                a = obj.opacity[0, 0].cpu().numpy() > 0.5
                rates[name] = [float(a[core].mean()), float(a[other].mean())]
        logs.append(dict(sums=sums, pinhole=zero, coordinates=err, occupancy=rates))
        center = round(scene[0]["pole_x"] * 0.8)
        cut = np.s_[132:444, center - 132 : center + 132]
        crop = np.hstack(
            [y[cut] for y in (rgb, gold, atb[j], views["auto"], views["tracked"], views["motion"])]
        )
        crops.append(crop)
    table = stats([u["sums"] for u in logs], list(views))
    for j in (0, 5, 10):
        loc = DEST / f"{code}-{j + 1:02d}.png"
        if not loc.exists():
            assert cv2.imwrite(str(loc), crops[j][:, :, ::-1])
    if tracks["aligned"]["used"]:
        with (DEST / (code + "-reel.npz")).open("xb") as fp:
            np.savez_compressed(fp, views=np.stack(crops))
    put(
        DEST / (code + ".json"),
        dict(
            keys=list(views),
            decision=plan,
            tracks=tracks,
            velocity=scene[-1].tolist(),
            scores=table,
            frames=logs,
            seconds=time.monotonic() - start,
        ),
    )
    print("edge", code, [round(v[0], 2) for v in table["near_edge"].values()], flush=True)


@torch.inference_mode()
def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    tmp = Path("/dev/shm")
    if not tmp.is_dir() or shutil.disk_usage(tmp).free < 1024**3:
        tmp = DEST
    todo = [code for code in CODES if not (DEST / (code + ".json")).exists()]
    if not todo:
        return
    with tempfile.TemporaryDirectory(dir=tmp, prefix="moving-reference-") as s:
        base = Path(s)
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda c: stage(c, base, generator=inputs), todo))
        worker("any2bokeh", "atb", todo, base, entry=MODULE)
        nets = models()
        for code in todo:
            evaluate(code, base, nets)


if __name__ == "__main__":
    main()
