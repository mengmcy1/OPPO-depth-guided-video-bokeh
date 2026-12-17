"""Screen-static witness only. No insertion into inference or use of depth to select a component."""

import math
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from route3_ff_atb import put

from route3_ff_motion.camera_report import CODES
from route3_ff_motion.near_mixed import DEST as MIXED
from route3_ff_motion.near_mixed import IDS, assets, inputs
from route3_ff_motion.rack_atb import OUT, POLE
from route3_ff_motion.rack_stress import CASES
from route3_ff_motion.rack_stress import assets as single
from route3_ff_motion.rack_stress import inputs as modified
from route3_ff_motion.reveal import CATEGORIES, files

DEST = MIXED.parent / "evidence"
REAL = [c for c in CATEGORIES["old"] + CATEGORIES["new"] if c != "horse"]


def persistent(x):
    return (x[:-2] & x[1:-1] & x[2:]).any(0)


def static_support(rgb, mask):
    """A fixed color between changing neighbors, straddled by a passing subject.

    Coordinates use the sampling grid. Requiring a stationary site rules
    out a claim that the test works under arbitrary camera motion.
    """
    if len(rgb) != len(mask) or rgb.shape[:3] != mask.shape or rgb.dtype != np.uint8:
        raise ValueError("Mismatched masks and frames")
    variation = np.ptp(rgb, axis=0).max(-1)
    centre = (variation <= 2) & (mask.max(0) <= 0.25)
    evidence = np.zeros_like(centre)
    if not centre.any() or len(rgb) < 6:
        return evidence
    height, width = centre.shape
    high = np.pad((mask >= 0.75) & (variation > 8), ((0, 0), (16, 16), (16, 16)))
    low = np.pad((mask <= 0.25) & (variation > 8), ((0, 0), (16, 16), (16, 16)))
    for span in (2, 4, 8, 16):
        for j in range(8):
            y, x = np.rint(span * np.array([np.sin(j * np.pi / 8), np.cos(j * np.pi / 8)])).astype(int)
            a = np.s_[:, 16 + y : 16 + y + height, 16 + x : 16 + x + width]
            b = np.s_[:, 16 - y : 16 - y + height, 16 - x : 16 - x + width]
            evidence |= persistent(high[a] & high[b]) & persistent(low[a] & low[b])
    return evidence & centre


def grid(x):
    return cv2.resize(x, (320, 180), interpolation=cv2.INTER_NEAREST_EXACT)


def size(mask):
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"), connectivity=8)
    return int(stats[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0


def observations(code):
    if code in IDS or code in CASES:
        with np.load((MIXED if code in IDS else OUT / "stress") / (code + ".npz")) as z:
            track = z["masks"]
        path = DEST / (code + "-grid.npz")
        if path.is_file():
            with np.load(path) as z:
                raw = z["rgb"]
        else:
            create = inputs if code in IDS else modified
            raw = np.stack([grid(im) for im in create(code)])
    elif code in CODES + REAL:
        root, folder, _, _ = files(code)
        with np.load(root / "track.npz") as z:
            track = z["masks"]
        raw = np.stack(
            [grid(cv2.imread(str(folder / f"input/{j + 1:05d}.png")))[:, :, ::-1] for j in range(len(track))]
        )
    else:
        raise ValueError(code)
    masks = np.stack([cv2.resize(m.astype("f"), (320, 180), interpolation=cv2.INTER_AREA) for m in track])
    return raw, masks


def check(code):
    dest = DEST / (code + ".json")
    if dest.exists():
        return
    frames, masks = observations(code)
    seen = static_support(frames, masks)
    area = size(seen)
    # Assign GT roles only after the photometric decision.
    near = far = None
    if code in IDS:
        _, (_, _, near), far = assets(code)
    elif code in CASES:
        _, (_, _, obj) = single(code)
        if code.startswith("behind"):
            far = obj
        else:
            near = obj
    elif code in POLE:
        from route3_ff_motion.movies import load_assets
        from route3_ff_motion.rack_atb import source
        from route3_ff_motion.stability import read

        _, _, near = load_assets(read(source(code) / "scene.json"))
    counts = {}
    other = seen.copy()
    for label, obj in (("front", near), ("rear", far)):
        if obj is None:
            continue
        region = grid(obj[..., 3]) > 0.5
        other &= ~region
        counts[label] = size(seen & region)
    result = dict(frames=len(masks), total=area, active=area >= 4 * math.pi, off=size(other), **counts)
    print(code, result, flush=True)
    put(dest, result)


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    assert len(REAL) == 12
    with ThreadPoolExecutor(3) as executor:
        list(executor.map(check, IDS + CODES + REAL + CASES))
