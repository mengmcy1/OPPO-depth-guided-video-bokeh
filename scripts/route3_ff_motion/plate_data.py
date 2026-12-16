"""Recover the shutter-averaged latent plates, with source and split parity checks."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import cv2
import numpy as np
from route3_ff_atb import put

from route3_ff_motion.data import DATA
from route3_ff_motion.scene import BORDER, SEED, create, manifest
from src.ff_alpha import distance

PLATES = DATA / "plates"


def sample(job, *, fg, bg):
    split, index, round_id = job
    base_seed = 0 if split == "dev" else 10000 * (1 + round_id)
    items = create(fg[split][index], split, SEED + base_seed + index, bg[split], return_plate=True)
    out = []
    for raw, ref, a, mask, rad, pole, meta, plate in items:
        # Compact sRGB8 input, target, and background plate. Supervision
        # ignores a padded region occupied by glass or foreground strips.
        valid = cv2.dilate(pole, np.ones((31, 31), "uint8")) < 0.001
        dist = distance(mask).clip(-20, 20)
        packed = np.dstack([raw, ref, plate, np.rint((dist + 20) * 6), np.rint(a * 255), valid * 255])
        out.append((packed[BORDER:-BORDER, BORDER:-BORDER].astype("uint8"), meta))
    return out


def prepare():
    fg, bg = manifest()
    start = time.monotonic()
    cv2.setNumThreads(1)
    for split in ("dev", "train"):
        src = DATA / split
        dest = PLATES / split
        if (dest / "info.json").exists():
            continue
        dest.mkdir(exist_ok=True, parents=True)
        index = json.loads((src / "index.json").read_text())
        jobs = [(split, i, r) for r in range(2 if split == "train" else 1) for i in range(len(fg[split]))]
        output = []
        checked = 0
        extra = 0
        with ThreadPoolExecutor(7) as pool:
            for l in range(0, len(jobs), 8):
                chunk = jobs[l : l + 8]
                save = dest / f"{l // 8:04}.npz"
                if save.exists():
                    with np.load(save) as f:
                        output.extend(json.loads(str(f["info"])))
                        checked += int(f["same"])
                    continue
                items = [row for data in pool.map(partial(sample, fg=fg, bg=bg), chunk) for row in data]
                images, info = zip(*items, strict=True)
                x = np.stack(images)
                offset = len(output)
                same = min(len(x), max(len(index) - offset, 0))
                if same:
                    for j in range(0, same, 16):
                        length = min(same - j, 16)
                        with np.load(src / f"{(offset + j) // 16:04d}.npz") as f:
                            np.testing.assert_array_equal(f["raw"][:length], x[j : j + length, :, :, :3])
                            np.testing.assert_array_equal(f["ref"][:length], x[j : j + length, :, :, 3:6])
                        assert all(index[offset + j + t]["name"] == info[j + t]["name"] for t in range(length))
                    checked += same
                extra += len(x) - same
                temp = save.with_suffix(".part.npz")
                np.savez(
                    temp,
                    images=x,
                    radii=np.array([m["k"] for m in info], "f"),
                    info=json.dumps(info),
                    same=same,
                )
                temp.replace(save)
                output.extend(info)
                if l % 80 == 0:
                    print(split, len(output), round(time.monotonic() - start, 2), flush=True)
        assert checked == len(index)
        put(
            dest / "info.json",
            {
                "elapsed": time.monotonic() - start,
                "checked": checked,
                "extra": len(output) - checked,
                "cases": output,
            },
        )
        print(split, checked, len(output) - checked, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    prepare()
