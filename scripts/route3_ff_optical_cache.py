"""Render only registered B training views for optical supervision and internal validation."""

import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from route3_ff_data import FF, load_training, setup
from route3_ff_model import encode, load_frozen, load_layers, window
from route3_ovg_subpixel import save_json
from route3_v2data_loader import b_optical_cases, registered_b
from route3_v2data_stage1_evaluate import near_subject, p2_focus

from src.ff_radiance import evidence
from src.ff_splat import build_frame, integrate

OUT = FF.parent / "route3-ff-optical-2026-12-16"
SPLIT = json.loads((FF / "train-cache/split.json").read_text())
MODEL = FF / "layers-v3/step-2400.pt"


def read_case(unit):
    i, rgb, prior, k, _ = load_training(unit)
    with np.load(unit / "labels/f030-pinhole.npz") as a:
        z = a["depth_axial_m"].astype("f")
        valid = a["valid"] & a["center_visible"] & (z > 0) & np.isfinite(z)
    labels = []
    for row in b_optical_cases(unit):
        if row["frame"] != 30:
            continue
        subject = near_subject(z, valid, k[i], row["focus"])
        with np.load(row["truth"]) as f:
            truth = f["rgb_linear"].astype("f").clip(0, 1)
        labels.append((row, subject, truth))
    assert len(labels) == 4
    return i, rgb, prior, k, labels


@torch.inference_mode()
def prepare():
    setup(9)
    units, _ = registered_b()
    assert not set(SPLIT["train"]).intersection(SPLIT["validation"])
    assert set(units) == set(SPLIT["train"] + SPLIT["validation"])
    names = [
        name
        for name in SPLIT["validation"] + SPLIT["train"]
        if not (OUT / "optical" / name / "meta.json").exists()
    ]
    a, tear = load_frozen()
    layers = load_layers(MODEL)
    begin = time.monotonic()
    with ThreadPoolExecutor(3) as pool:
        pending = {}
        for j in range(len(names) + 3):
            if j < len(names):
                pending[j] = pool.submit(read_case, units[names[j]])
            if j < 3:
                continue
            name = names[j - 3]
            i, imgs, prior, k, cases = pending.pop(j - 3).result()
            samples = 64 if name in SPLIT["validation"] else 16
            x = window(imgs, prior, i, k)
            features, _, tears = encode(a, tear, x)
            pred = layers(features)
            frame = build_frame(
                x["rgb"][0].movedim(0, -1),
                x["K"][0],
                pred["front"][0],
                pred["rear"][0],
                pred["color"][0].movedim(0, -1),
                tears[0].cpu().numpy() > 0.5,
            )
            dest = OUT / "optical" / name
            dest.mkdir(exist_ok=True, parents=True)
            depth = pred["front"][0].cpu().numpy()
            rows = []
            for row, subject, truth in cases:
                focus = p2_focus(depth, subject)
                key = row["truth"].name.split("-optics")[0]
                rows.append(
                    {
                        "id": key,
                        "focus": focus,
                        "target_focus": row["focus"],
                        "stop": row["fstop"],
                        "samples": samples,
                    }
                )
                if focus is None:
                    continue
                rendered = integrate(frame, focus, row["fstop"], samples, diagnostics=True)
                feature = evidence(frame, rendered, pred["prob"][0], focus, row["fstop"])
                packed = torch.cat((feature, torch.as_tensor(truth, device="cuda").movedim(-1, 0))).half()
                assert packed.shape == (19, 512, 512) and torch.isfinite(packed).all()
                tmp = dest / (key + ".part.npy")
                np.save(tmp, packed.cpu().numpy())
                tmp.replace(dest / (key + ".npy"))
            save_json(dest / "meta.json", rows)
            print(j - 2, name, samples, round(time.monotonic() - begin, 2), flush=True)
            del frame


if __name__ == "__main__":
    prepare()
