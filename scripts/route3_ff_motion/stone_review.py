"""Controlled rendering of untracked edge decisions; no training or frame mixing."""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_atb import put

from route3_ff_motion.edge_cards import POLICIES, refine
from route3_ff_motion.full_review import DEST, LENGTH, camera, control
from route3_ff_motion.input_aperture_eval import read_input, source
from route3_ff_motion.post_factors import simulator
from src.ff_disparity import RADIUS
from src.ff_input_aperture import single
from src.ff_subject import distance_at, pair

NAME = "goat"
STONES = {"left": (0, 360), "middle": (360, 730), "right": (730, 1280)}


def gray(image):
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def bright(image):
    a = gray(image)
    return a.astype("i") - cv2.medianBlur(a, 5)


def outside(coc, subject):
    # Diagnostic ONLY, based on the same pre-decision depth for all versions.
    dist = cv2.distanceTransform((coc < -3).astype("uint8"), cv2.DIST_L2, 5)
    far = cv2.dilate(subject.astype("uint8"), np.ones((35, 35), "uint8")) == 0
    return (dist >= 2) & (dist <= 8) & (np.arange(len(coc))[:, None] >= 300) & far


def impulses(residual, valid):
    selected = np.where(valid, residual, 0)
    y, x = np.unravel_index(selected.argmax(), selected.shape)
    return dict(
        pixels=int(valid.sum()),
        max=int(selected[y, x]),
        location=[int(x), int(y)],
        count={str(k): int((selected > k).sum()) for k in (10, 20, 30, 40)},
        dark=int((selected < -20).sum()),
        energy=int(np.sum(np.maximum(selected - 10, 0) ** 2, dtype=np.int64)),
    )


def areas(region):
    for tag, (left, right) in STONES.items():
        mask = np.zeros_like(region)
        mask[:, left:right] = region[:, left:right]
        yield tag, mask
    yield "all", region


def measure(image, region):
    r = bright(image)
    return {k: impulses(r, v) for k, v in areas(region)}


def summary(rows):
    table = {}
    for key in rows[0]["scores"]:
        table[key] = {}
        for zone in rows[0]["scores"][key]:
            values = [r["scores"][key][zone] for r in rows]
            table[key][zone] = dict(
                count={k: sum(z["count"][k] for z in values) for k in ("10", "20", "30", "40")},
                frames=sum(z["count"]["20"] > 0 for z in values),
                max=max(z["max"] for z in values),
                dark=sum(z["dark"] for z in values),
                energy=sum(z["energy"] for z in values),
                pixels=sum(z["pixels"] for z in values),
            )
    return table


@torch.inference_mode()
def run(net, base, policy, *, filter_plate=False):
    t = time.monotonic()
    folder, q, f, mask = source(NAME)
    assert len(q) == LENGTH[NAME]
    distance = distance_at(mask)
    used, radius = camera(NAME)
    store = base / NAME
    tag = policy + ("_filtered" if filter_plate else "")
    records = []
    # Render the user-identified cases first for early visual inspection.
    priority = [12, 13, 10, 9, 14, 19, 26, 29]
    for j in priority + [n for n in range(1, len(q) + 1) if n not in priority]:
        i = j - 1
        bgr = read_input(folder, i)
        raw = bgr[:, :, ::-1]
        z = q[i].astype("f") / 255.0
        focus = float(f[i])
        gate, d = control(z, focus, mask[i], RADIUS, radius, used)
        opts = dict(
            adjacent=pair(mask, i, distance),
            strength=RADIUS,
            samples=32,
            scheme="split",
            filter_plate=filter_plate,
        )
        hard, aa, step = refine(net, (bgr, None, None, mask[i], d, focus), opts, policy)
        values = step.data
        hard = single(raw, hard, used, gate)
        mixed = single(raw, aa, used, gate)
        old = np.load(store / f"{j:03}-single.npy", mmap_mode="r")
        atb = cv2.imread(str(folder / f"atb/{j:05}.png"))
        atb = cv2.resize(atb, (1280, 720), interpolation=cv2.INTER_CUBIC)[:, :, ::-1]
        for suffix, image in (("", hard), ("-aa", mixed)):
            with (store / f"{j:03}-{tag}{suffix}.npy").open("xb") as fp:
                np.save(fp, image)
        coc = values["coc"].cpu().numpy()
        region = outside(coc, mask[i])
        hot = (bright(old) > 20) & region
        near = (values["edited"] & (values["original"] > 0.5)).cpu().numpy()
        drop = values["drop"].cpu().numpy()
        assert not (mask[i] & drop).any()
        record = dict(
            frame=j,
            dropped=int(drop.sum()),
            promoted_peaks=int((near & hot).sum()),
            removed_peaks=int((drop & hot).sum()),
            changed_subject=int((np.any(old != mixed, axis=2) & mask[i]).sum()),
            scores={
                k: measure(a, region)
                for k, a in (("current", old), ("ATB", atb), ("hard", hard), ("mixed", mixed))
            },
        )
        records.append(record)
        if len(records) <= 8 or len(records) % 10 == 0:
            print(
                tag,
                j,
                record["dropped"],
                [r["all"]["count"]["20"] for r in record["scores"].values()],
                flush=True,
            )
    records.sort(key=lambda z: z["frame"])
    result = summary(records)
    target = DEST / NAME / (tag + ".json")
    if target.exists():
        raise FileExistsError(target)
    put(target, dict(seconds=time.monotonic() - t, summary=result, frames=records))
    print(tag, {k: v["all"]["count"] for k, v in result.items()}, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("arms", nargs="+", choices=POLICIES)
    p.add_argument("--filter-plate", action="store_true")
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    net = simulator(("adaptive",))
    for policy in args.arms:
        run(net, args.base, policy, filter_plate=args.filter_plate)


if __name__ == "__main__":
    main()
