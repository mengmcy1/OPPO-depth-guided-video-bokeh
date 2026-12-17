"""Input-only temporal candidates for B. Labels are read only after the input is assembled."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from route3_ff_optics.data import DATA, OUT, dump, image, split, srgb, vda, windows

STOPS = (1.4, 2.0)


def flow_candidates(raw, q, other, d):
    """Two matches per neighbour. Propagate back motion under likely occluders.

    The extrapolated match is only a candidate. Its cycle score can legitimately
    be low at a disocclusion. No camera, target blur or true layer enters here.
    """
    a = cv2.cvtColor(raw, cv2.COLOR_RGB2GRAY)
    b = cv2.cvtColor(other, cv2.COLOR_RGB2GRAY)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    f = dis.calc(a, b, None)
    inv = dis.calc(b, a, None)
    h, w = q.shape
    y, x = np.mgrid[:h, :w].astype("f")

    def sample(v, u, value=0.0):
        return cv2.remap(
            v,
            x + u[..., 0],
            y + u[..., 1],
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=value,
        )

    cycle = np.linalg.norm(f + sample(inv, f), axis=2)
    prior = np.exp(-q.astype("f") * (9 / 255)) / (1 + cycle)

    def box(v):
        return cv2.boxFilter(v, -1, (49, 49), normalize=True)

    rear = box(prior[..., None] * f) / np.maximum(box(prior)[..., None], 1.0e-7)
    result = []
    for flow in (f, rear):
        valid = (
            (x + flow[..., 0] >= 0)
            & (x + flow[..., 0] <= w - 1)
            & (y + flow[..., 1] >= 0)
            & (y + flow[..., 1] <= h - 1)
        )
        discrepancy = np.linalg.norm(flow + sample(inv, flow), axis=2)
        confidence = np.where(valid, np.maximum(1, np.rint(255 / (1 + discrepancy))), 0).astype("uint8")
        result.extend([sample(other, flow), sample(d, flow)[..., None], confidence[..., None]])
    return np.concatenate(result, axis=2)


def fields(raw, mask, q, neighbours):
    m = mask.astype("uint8")
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
    dist = (128 + np.rint(5 * dist)).clip(0, 255).astype("uint8")
    bank = [flow_candidates(raw, q, img, v) for img, v in neighbours]
    return np.concatenate([raw, q[..., None], dist[..., None], *bank], axis=2)


def prepare_one(args):
    name, specs, key, frames, target, source_ids = args
    directory = OUT / "batch" / key
    if (directory / "settings.json").is_file():
        return json.loads((directory / "settings.json").read_text())
    unit = DATA / "units/training" / name
    scene = json.loads((unit / "manifest.json").read_text())
    assert scene["partition"] == "training"
    raw = image(unit, target)
    qs = vda(key, frames)
    with np.load(OUT / "sam" / (key + ".npz")) as z:
        mask = z["mask"]
    sources = [(image(unit, frames[i]), qs[i]) for i in source_ids]
    x = fields(raw, mask, qs[frames.index(target)], sources)
    assert x.shape == (512, 512, 25)
    k = np.asarray(json.loads((unit / "observations/cameras.json").read_text())["K"])
    # Ground truth camera settings used by the renderer, not by the scene encoder.
    lens = float(k[0, 0]) * 0.025 / 1.4
    cases = [s for s in specs if s["frame"] == target]
    assert len(cases) == 4 and [s["fstop"] for s in cases] == list(STOPS) * 2
    focus = [float(s["focus"]) for s in cases]
    assert focus[0] == focus[1] and focus[2] == focus[3] and focus[0] < focus[2]
    strength = lens * (1 / focus[0] - 1 / focus[2])
    truth = []
    for s in cases:
        with np.load(s["truth"]) as z:
            t = z["rgb_linear"].astype("f")
            assert np.isfinite(t).all()
            truth.append(srgb(t))
    with np.load(unit / f"labels/f{target:03}-pinhole.npz") as z:
        front = z["depth_axial_m"].astype("f")
        valid = z["valid"] & z["center_visible"] & (front > 0.05) & np.isfinite(front)
        edge = z["depth_boundary"].astype(bool)
        fg = z["foreground_alpha"].astype("f")
    with np.load(unit / f"labels/f{target:03}-peeled.npz") as z:
        rear = z["depth_axial_m"].astype("f")
        good = valid & z["center_visible"] & (rear > 0.05) & np.isfinite(rear)
    assert np.isfinite(fg).all() and valid.mean() > 0.5
    # Physical coordinates in pixels of inverse depth, calibrated at f/1.4.
    z0 = np.divide(lens, front, out=np.zeros_like(front), where=valid)
    z1 = np.divide(lens, rear, out=np.zeros_like(rear), where=good)
    bound = cv2.dilate(edge.astype("uint8"), np.ones((9, 9), "uint8"))
    # Include thin structures that have no mixed central pixel.
    fg_edge = cv2.morphologyEx((fg > 0.5).astype("uint8"), cv2.MORPH_GRADIENT, np.ones((9, 9), "uint8"))
    bound = np.maximum(bound, fg_edge)
    labels = np.stack([fg.clip(0, 1), z0, z1, bound], 2).astype(np.float16)
    overlap = (mask & (fg > 0.5)).sum() / max(1, (mask | (fg > 0.5)).sum())
    row = {
        "scene": key,
        "category": scene["category"],
        "focus": focus[::2],
        "lens": lens,
        "strength": strength,
        "actor_mask_iou": float(overlap),
        "edge_pixels": int(bound.sum()),
        "valid": float(valid.mean()),
    }
    directory.mkdir(parents=True, exist_ok=True)
    for key, v in [("x", x), ("labels", labels), ("optics", np.concatenate(truth, axis=-1))]:
        with (directory / (key + ".npy")).open("xb") as f:
            np.save(f, v, allow_pickle=False)
    dump(directory / "settings.json", row)
    return row


def prepare(endpoints=False):
    from route3_v2data_loader import b_optical_cases, registered_b

    start = time.monotonic()
    train, hold = split()
    units, _ = registered_b()
    assert set(units) == set(train + hold)
    sets = [hold] if endpoints else [train, hold]
    tasks = [
        (s, b_optical_cases(units[s]), key, frames, target, ids)
        for group in sets
        for s in group
        for key, frames, target, ids in windows(s)
        if (target != 30) == endpoints
    ]
    rows = []
    with ThreadPoolExecutor(6) as pool:
        for row in pool.map(prepare_one, tasks):
            rows.append(row)
            if len(rows) % 20 == 0:
                print(len(rows), round(time.monotonic() - start, 1), flush=True)
    dump(OUT / "batch" / ("endpoints.json" if endpoints else "index.json"), rows)
    for group in sets:
        selected = [r for r in rows if r["scene"].split("_")[0] in group]
        print(
            len(group),
            {
                k: np.percentile([r[k] for r in selected], [0, 25, 50, 75, 100])
                for k in ["actor_mask_iou", "strength", "edge_pixels"]
            },
        )
    print("seconds", time.monotonic() - start)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--endpoints", action="store_true")
    prepare(p.parse_args().endpoints)
