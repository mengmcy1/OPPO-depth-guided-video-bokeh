"""Read the frozen public proxy. Inference consumes only RGB, byte disparity, focus and K.

Register in measurement space before estimating any hidden colour. Plane identities
follow ordered disparities across frames; source motion is estimated from the input
images, without reading alpha, affine transforms or scene metadata.
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations, pairwise

import cv2
import numpy as np
from route3_ff_optics.data import ROOT, dump

from .inputs import DEST

ARCHIVE = ROOT / "outputs/any2bokeh-mpib-public-proxy-200-20260928/clips"
WORK = DEST / "proxy"


def manifest():
    items = json.loads((ARCHIVE / "config.json").read_text())["scenes"]
    return {r["id"]: r for r in items}


def videos():
    result = sorted(p.name for p in ARCHIVE.glob("repro_???") if p.is_dir())
    if len(result) != 200:
        raise ValueError("The 200 legacy scene folders are required")
    return result


def inputs(name):
    root = ARCHIVE / name
    paths = sorted((root / "disparity").glob("*_zf_*.png"))
    if len(paths) != 25 or [p.name[:5] for p in paths] != [f"{i:05}" for i in range(25)]:
        raise ValueError(name)
    focus = np.array([float(f.stem.split("_zf_")[-1]) for f in paths], "f")
    strength = json.loads((root / "pred_any2bokeh/input_check.json").read_text())["K"]
    if strength not in (4, 8, 16, 32):
        raise ValueError((name, strength))
    q = np.stack([cv2.imread(str(f), 0) for f in paths])
    rgb = np.stack([cv2.imread(str(root / f"rgb/{j:05}.png"))[:, :, ::-1] for j in range(25)])
    if q.shape != (25, 576, 1024) or rgb.shape != (*q.shape, 3):
        raise ValueError(name)
    return rgb, q, focus, strength


def ranks(disparity):
    """Missing visible levels use neighbouring frames only to keep layer ids stable."""
    active = [np.flatnonzero(np.bincount(image.ravel(), minlength=256))[::-1] for image in disparity]
    n = max(map(len, active))
    if n > 12:
        raise ValueError("This input is not a discrete stack of planes")
    ref = np.median([x for x in active if len(x) == n], 0)
    values = np.broadcast_to(ref, (len(active), n)).copy()
    index = np.empty_like(disparity)
    for j, disp in enumerate(active):
        order = min(combinations(range(n), len(disp)), key=lambda idx: abs(ref[list(idx)] - disp).sum())
        values[j, list(order)] = disp
        mapping = np.zeros(256, "uint8")
        mapping[disp] = order
        index[j] = mapping[disparity[j]]
        np.testing.assert_array_equal(values[j][index[j]], disparity[j])
    return index, (values.astype("f") / 255)


def translation(a, b, ra, rb, n):
    """Adjacent translation and reliability, one robust fit per layer."""
    pts = cv2.goodFeaturesToTrack(a, 1100, 0.003, 8, blockSize=5)
    if pts is None:
        return np.zeros((n, 3), "f")
    opts = {
        "winSize": (19, 19),
        "maxLevel": 3,
        "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 18, 0.02),
    }
    u, fs, e = cv2.calcOpticalFlowPyrLK(a, b, pts, None, **opts)
    z, bs, _ = cv2.calcOpticalFlowPyrLK(b, a, u, None, **opts)
    fwd = (u - pts).reshape(-1, 2)
    valid = (
        fs.ravel().astype(bool)
        & bs.ravel().astype(bool)
        & (e.ravel() < 16)
        & (np.linalg.norm((z - pts).reshape(-1, 2), axis=1) < 1.35)
    )
    x, y = pts.reshape(-1, 2).round().astype("i").T
    xx, yy = u.reshape(-1, 2).round().astype("i").T
    h, w = a.shape
    valid &= (xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)
    ids = ra[y, x]
    valid &= ids == rb[yy.clip(0, h - 1), xx.clip(0, w - 1)]
    result = []
    for k in range(n):
        flow = fwd[valid & (ids == k)]
        if len(flow) >= 4:
            d = np.median(flow, axis=0)
            residual = np.linalg.norm(flow - d, axis=1)
            sd = float(np.median(residual))
            keep = residual <= max(1.0, 2 * sd)
            d = np.median(flow[keep], axis=0)
            if sd < 0.15:
                d = np.rint(d)
            conf = keep.mean() * min(1.0, len(flow) / 12) / (1.0 + sd * 0.4)
        else:
            aa, bb = [
                cv2.resize((t == k).astype("f"), (w // 2, h // 2), interpolation=cv2.INTER_AREA)
                for t in (ra, rb)
            ]
            if aa.std() < 0.01 or bb.std() < 0.01:
                d, conf = np.zeros(2), 0.0
            else:
                diff, c = cv2.phaseCorrelate(aa, bb)
                d = 2 * np.asarray(diff)
                conf = np.clip(c, 0, 0.5)
        if not np.isfinite(d).all() or np.linalg.norm(d) > min(h, w) / 4:
            d, conf = np.zeros(2), 0.0
        result.append([*d, float(conf)])
    return np.array(result, "f")


def estimate(rgb, index, levels):
    grey = [cv2.cvtColor(z, cv2.COLOR_RGB2GRAY) for z in rgb]
    v = [
        translation(a, b, index[i], index[i + 1], levels.shape[1])
        for i, (a, b) in enumerate(pairwise(grey))
    ]
    return np.stack(v)


def moving(name):
    out = WORK / "tracks" / (name + ".json")
    if out.exists():
        return
    rgb, q, _focus, k = inputs(name)
    index, planes = ranks(q)
    motion = estimate(rgb, index, planes)
    dump(
        out,
        {
            "clip": name,
            "k": int(k),
            "frames": len(q),
            "planes": planes.tolist(),
            "translation": motion.tolist(),
        },
    )


def run(workers):
    t0 = time.monotonic()
    (WORK / "tracks").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(moving, videos())):
            if i < 2 or (i + 1) % 10 == 0:
                print(i + 1, time.monotonic() - t0, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=5)
    opts = parser.parse_args()
    cv2.setNumThreads(1)
    run(opts.workers)
