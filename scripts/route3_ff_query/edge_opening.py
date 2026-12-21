"""Does binary closure cause a sharp background patch in the goat clip?

These coordinates and artificial edits belong only to the diagnosis. Intervene
on the target distance map, freezing RGB, the query bank, VDA and the lens.
Measure topology on the full raster, never on the cropped image boundary.
"""
import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_alpha import distance
from src.ff_quadrature import pupil
from src.ff_query_flow import stream_banks
from src.ff_query_inference import decode, layers, predict
from src.ff_query_observations import sensor_channels
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .cover_eval import prepare_real
from .edge_review import open_trace
from .edge_score import residual, zones
from .motion_replay import Models
from .motion_variants import store_arrays

PROBES = {12: (656, 152), 13: (666, 150)}


def enclosed(foreground, connectivity=8):
    if foreground.dtype != bool or foreground.ndim != 2 or connectivity not in (4, 8):
        raise ValueError("Require a boolean foreground and a 4- or 8-neighbour test")
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        (~foreground).astype("uint8"), connectivity=connectivity
    )
    inner = np.ones(n, bool)
    inner[0] = False
    inner[np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]]] = False
    return inner[labels], labels, stats[:, cv2.CC_STAT_AREA]


def topology(mask, x, y):
    result = {}
    for k in (4, 8):
        inside, labels, areas = enclosed(mask, k)
        assert not mask[y, x]
        result[k] = int(areas[labels[y, x]]) if inside[y, x] else 0
    return result


def variants(mask, number):
    yield "original", mask
    if number == 12:
        close = mask.copy()
        close[169, 633:635] = True
        yield "close2", close
    if number == 13:
        for width in (1, 3, 5):
            opened = mask.copy()
            opened[165-width//2:166+width//2, 640:654] = False
            yield "cut" + str(width), opened


def matched(a, support, hole):
    """For each enclosed pixel take the mean comparator in the same distance bin."""
    fields = np.stack([a["alpha0"], a["alpha1"], abs(residual(a["v15"], 1.15))])
    total = np.zeros((3, 2))
    n = 0
    for v in range(3, 13):
        same = support & (np.floor(-a["dist"]) == v)
        left, right = same & hole, same & ~hole
        if not left.any() or not right.any():
            continue
        count = int(left.sum())
        total[:, 0] += fields[:, left].mean(axis=1, dtype="d") * count
        total[:, 1] += fields[:, right].mean(axis=1, dtype="d") * count
        n += count
    return {"n": n, "sums": total.tolist()}


def summarize(rows):
    weights = np.array([r["n"] for r in rows])
    values = np.asarray([r["sums"] for r in rows])
    w = weights.sum()
    return dict(frames=int((weights > 0).sum()), pixels=int(w),
                mean_inside_outside=(values.sum(0) / w).tolist() if w else None,
                higher_inside=(values[:, :, 0] > values[:, :, 1]).sum(0).tolist())


def analyse(args, masks):
    rows = defaultdict(list)
    shape = np.zeros((3, 3), np.uint8)
    shape[1] = shape[:, 1] = 1
    sizes = {}
    for j, m in enumerate(masks):
        a = open_trace(args.root, "goat", j + 1)
        _, _, left, top = a["box"]
        h, w = a["dist"].shape
        roi = np.s_[top:top+h, left:left+w]
        label = cv2.imread(str(args.source / "eval/goat/mask" / f"{j:05}.png"), 0)
        truth = cv2.resize(label, (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 127
        support = zones(a, distance(truth), "goat")["horn"]
        grown = cv2.dilate(m.astype("uint8"), shape) > 0
        for key, track in (("closed8", m), ("closed4", m), ("after_1px_growth", grown)):
            inside, _, _ = enclosed(track, 4 if key == "closed4" else 8)
            rows[key].append(matched(a, support, inside[roi]))
        if j + 1 in PROBES:
            xy = PROBES[j + 1]
            sizes[j+1] = dict(track=topology(m, *xy), annotation=topology(truth, *xy),
                              dilated=topology(grown, *xy))
    dump(args.out / "paired.json", rows)
    return {k: summarize(v) for k, v in rows.items()}, sizes


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    rgb, cam, _, _ = prepare_real(args, "goat")
    disk = pupil(32, 1., device="cuda", dtype=torch.float32, scheme="split")
    nets = Models()
    raft, transform = load_raft()
    report = {}
    for j, bank in stream_banks(rgb, cam.q, cam.masks, raft, transform, compact=True):
        number = j + 1
        if number not in PROBES:
            continue
        u, v = PROBES[number]
        a = open_trace(args.root, "goat", number)
        _, _, left, top = a["box"]
        h, w = a["dist"].shape
        roi = np.s_[top:top+h, left:left+w]
        report[number] = {}
        for label, m in variants(cam.masks[j], number):
            observed = predict(nets.plate, rgb[j][:, :, ::-1].copy(), m, cam.guide[j],
                               float(cam.anchors[j]), cam.radius)
            base = layers(observed, radius=cam.radius)
            source = np.concatenate(sensor_channels(rgb[j], m, cam.z[j]), 2)
            x = torch.as_tensor(source, device="cuda").permute(2, 0, 1)[None]
            state = nets.query(base, x, bank)[0]
            image = decode(state, 0, disk, "adaptive", True, radius=cam.radius)
            np.testing.assert_array_equal(decode(state, 0, disk[:1], "adaptive", True, radius=0), rgb[j])
            initial = base.alpha[0, 0].cpu().numpy()
            refined = state.alpha[0, 0].cpu().numpy()
            if label == "original":
                np.testing.assert_array_equal(initial[roi], a["alpha0"])
                np.testing.assert_array_equal(refined[roi], a["alpha1"])
                np.testing.assert_array_equal(image[roi], a["v15"])
            store_arrays(args.out / f"{number}-{label}.npz",
                         dict(track=m[roi], first=initial[roi], second=refined[roi], rgb=image[roi]))
            report[number][label] = dict(x=u, y=v, hole_area=topology(m, u, v),
                changed=int((m != cam.masks[j]).sum()), distance=float(distance(m)[v, u]),
                first=float(initial[v, u]), second=float(refined[v, u]), rgb=image[v, u].tolist(),
                mean_delta=float(abs(image[roi].astype("f") - a["v15"]).mean()))
    paired, sizes = analyse(args, cam.masks)
    dump(args.out / "opening.json", dict(probes=report, paired=paired, labels=sizes))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "source", "guard", "root", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    run(p.parse_args())
