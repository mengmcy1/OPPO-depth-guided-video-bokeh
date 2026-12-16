"""Build supervised scene pairs from the original train/validation split only."""

from concurrent.futures import ThreadPoolExecutor
from time import monotonic

import cv2
import numpy as np
import torch
from route3_ff_data import ABLATION, TRAIN_FRAMES, observed_rgb, setup
from route3_ff_model import encode, load_frozen, load_layers, window
from route3_ff_optical_cache import MODEL, OUT, SPLIT
from route3_ovg_data import neighbors
from route3_ovg_subpixel import save_json
from route3_v2data_loader import b_k16_cases, registered_b

FRAMES = (26, 30, 35)
SIDE = 512
Y, X = np.indices((SIDE, SIDE))
PIXELS = np.stack((X + 0.5, Y + 0.5, np.ones_like(X)), -1).reshape(-1, 3)


def geometry(unit, frame):
    with np.load(unit / "labels" / f"f{frame:03d}-pinhole.npz") as f:
        z = f["depth_axial_m"].astype("f")
        valid = f["valid"] & f["center_visible"] & np.isfinite(z) & (z > 0.05)
        oid = f["object_id"]
        k = f["K"].astype("f")
        pose = f["camera_c2w"]
    with np.load(unit / "labels" / f"f{frame:03d}-peeled.npz") as f:
        back = f["depth_axial_m"].astype("f")
        known = valid & f["center_visible"] & np.isfinite(back) & (back > 0.05)
        hidden = known & (f["object_id"] != oid) & (back > 1.03 * z)
    rho = np.where(valid, 1 / np.maximum(z, 0.05), 0.0)
    back_inv = np.where(hidden, 1 / np.maximum(back, 0.05), rho)
    mask = cv2.morphologyEx(hidden.astype("uint8"), cv2.MORPH_GRADIENT, np.ones((7, 7), "uint8"))
    cases = b_k16_cases(unit, frame)
    assert len(cases) == 2
    focus = [float(row["focus"]) for row in cases]
    p = [valid & (np.abs(rho - 1 / d) * k[0, 0] * 0.025 / 1.4 <= 1.0) for d in focus]
    fields = np.stack([rho, back_inv, valid, known, hidden, mask, *p], axis=0).astype("f")
    return {"z": z, "k": k, "pose": pose, "oid": oid, "valid": valid, "fields": fields, "focus": focus}


def corresponding(first, second):
    """Single nearest sensor sample, rejecting occluded or different surfaces."""
    ids = np.flatnonzero(first["valid"])
    z = first["z"].ravel()[ids]
    pose = first["pose"]
    xyz = (PIXELS[ids] @ np.linalg.inv(first["k"].astype("d")).T) * z[:, None]
    world = xyz @ pose[:3, :3].T + pose[:3, 3]
    other = second["pose"]
    local = (world - other[:3, 3]) @ other[:3, :3]
    uvz = local @ second["k"].T
    xy = np.floor(uvz[:, :2] / np.maximum(1.0e-6, uvz[:, 2:])).astype(int)
    ok = (xy >= 0).all(1) & (xy < SIDE).all(1) & (local[:, 2] > 0.05)
    flat = xy[:, 1] * SIDE + xy[:, 0]
    dest = flat.clip(0, SIDE * SIDE - 1)
    ok &= second["valid"].ravel()[dest]
    ok &= second["oid"].ravel()[dest] == first["oid"].ravel()[ids]
    ok &= abs(second["z"].ravel()[dest] - local[:, 2]) <= 0.01 * local[:, 2]
    links = np.full(SIDE * SIDE, -1, np.int32)
    links[ids[ok]] = flat[ok]
    return links.reshape((SIDE, SIDE))


def read_triplet(unit):
    assert unit.parent.name == "training"
    items = [geometry(unit, f) for f in FRAMES]
    links = [corresponding(items[1], items[i]) for i in [0, 2]]
    indexes = [TRAIN_FRAMES.index(i) for i in FRAMES]
    idx = set(indexes)
    for j in indexes:
        idx.update(neighbors(j, len(TRAIN_FRAMES)))
    rgb = {j: observed_rgb(unit, TRAIN_FRAMES[j]) for j in idx}
    with np.load(ABLATION / "da3/B" / unit.name / "estimated.npz") as f:
        data = dict(f)
    assert np.array_equal(data["indices"], np.arange(len(TRAIN_FRAMES)))
    return items, np.stack(links), indexes, rgb, data


@torch.inference_mode()
def prepare():
    setup(6)
    cv2.setNumThreads(1)
    units, _ = registered_b()
    a, t = load_frozen()
    v3 = load_layers(MODEL)
    started = monotonic()
    root = OUT / "pairs"
    names = [s for s in SPLIT["validation"] + SPLIT["train"] if not (root / s / "meta.json").exists()]
    with ThreadPoolExecutor(5) as executor:
        queue = {}
        for index in range(len(names) + 6):
            if index < len(names):
                queue[index] = executor.submit(read_triplet, units[names[index]])
            if index < 6:
                continue
            name = names[index - 6]
            dest = root / name
            dest.mkdir(exist_ok=True, parents=True)
            items, links, indices, rgb, prior = queue.pop(index - 6).result()
            np.save(dest / "links.npy", links)
            for frame, i, item in zip(FRAMES, indices, items, strict=True):
                K = np.repeat(item["k"][None], len(TRAIN_FRAMES), axis=0)
                x = window(rgb, prior, i, K)
                features, _, _ = encode(a, t, x)
                pred = v3(features)
                fields = torch.cat(
                    [features[0], torch.stack([pred[v][0] for v in ("front", "rear", "logits", "gap")])]
                )
                sample = np.concatenate((fields.cpu().numpy(), item["fields"])).astype(np.float16)
                assert sample.shape == (28, SIDE, SIDE) and np.isfinite(sample).all()
                np.save(dest / f"f{frame:03}.npy", sample)
            save_json(
                dest / "meta.json",
                {
                    "focus": [r["focus"] for r in items],
                    "fx": float(items[1]["k"][0, 0]),
                    "coverage": (links >= 0).mean((1, 2)).tolist(),
                },
            )
            if (index - 6) % 10 == 0 or index == len(names) + 5:
                print(index - 5, name, round(monotonic() - started, 1), flush=True)


if __name__ == "__main__":
    prepare()
