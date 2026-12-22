"""Paired strength estimates from saved DAVIS pictures. Does not alter the method.

The reported radius is a best-fitting uniform disk, not a physical calibration.
Compare RGB from the same tracked clip, on exactly the same pixels for both
priors. Include both absolute lightness and spatial-derivative fits.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from route3_ff_motion.scene import disk_kernel

from src.ff_alpha import distance
from src.ff_video_io import dump
from src.ff_video_priors import focus_curve

from .davis import EXAMPLES, N
from .motion_variants import PRIORS, read_frames
from .stats import read

RADII = np.arange(0, 20.1, .5)
KERNELS = [disk_kernel(r) for r in RADII]


def gray(rgb):
    return cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.float32), cv2.COLOR_RGB2GRAY)


def raw_maps(data, real, code):
    metadata = {p: read(real / p / code / "ready.json") for p in PRIORS}
    v, d = (metadata[p] for p in PRIORS)
    assert v["track"] == d["track"] and v["k"] == d["k"] == 16
    root = data / "davis/controls" / code
    track = np.load(root / (v["track"] + ".npy"), "r")
    priors = {"vda": np.load(root / "vda.npy", "r")}
    with np.load(real / "depth" / code / "disparity.npz") as z:
        priors["dpL"] = z["q"]
    for p, q in priors.items():
        np.testing.assert_array_equal(focus_curve(q, track), metadata[p]["focus"])
        assert metadata[p]["frames"] == len(q) == N
        assert metadata[p]["snapshot"] == 12
    return metadata, track, priors


def coc_map(q, focus, radius):
    """Positive behind the focus, in 1024 x 576 pixels, following prepare_tracked."""
    return (focus - cv2.resize(q.astype("d") / 255, (1024, 576), interpolation=cv2.INTER_LINEAR)) * radius


def fit(rgb, variants, valid, j):
    """Use the same deterministic subset for all outputs and all hypothetical radii."""
    yy, xx = np.where(valid)
    if len(yy) < 256:
        raise ValueError("Insufficient common background")
    picks = np.random.default_rng(532+j).choice(len(yy), min(8000, len(yy)), replace=False)
    y, x = yy[picks], xx[picks]

    def samples(im):
        base = im[y, x]
        return np.stack((base, im[y+2, x]-base, im[y, x+2]-base), axis=0)

    views = np.stack([samples(im) for im in variants.values()])
    table = []
    for kernel in KERNELS:
        reference = samples(cv2.filter2D(rgb, -1, kernel, borderType=cv2.BORDER_REFLECT_101))
        loss = np.square(views - reference).mean(axis=2, dtype="d")
        table.append(np.column_stack((loss[:, 0], loss[:, 1:].mean(1))))
    return {name: RADII[np.argmin(np.asarray(table)[:, n], axis=0)].tolist()
            for n, name in enumerate(variants)}


def common_region(track, cameras):
    outside = distance(cv2.resize(track.astype("uint8"), (1024, 576),
                                 interpolation=cv2.INTER_NEAREST_EXACT) > 0) < -24
    outside[:24] = outside[-24:] = False
    outside[:, :24] = outside[:, -24:] = False
    far = outside & (cameras["vda"] > 0) & (cameras["dpL"] > 0)
    common = cv2.erode(far.astype("uint8"), np.ones((5, 5), "uint8")).astype(bool)
    return outside, common


def clip(args, code):
    metadata, track, q = raw_maps(args.data, args.real, code)
    scores = []
    for j in range(N):
        moments = {}
        cameras = {}
        images = {}
        base = None
        for p in PRIORS:
            info = metadata[p]
            atb = args.real / "atb" / p / code
            cfg = read(atb / "complete.json")
            if info["focus"] != cfg["focus"] or cfg["k"] != info["k"] or info["track"] != cfg["track"]:
                raise ValueError("Mismatched ATB")
            out = read_frames(args.real / p / code / f"{j:05}.npz")
            if base is not None:
                np.testing.assert_array_equal(base, out["off"])
            base = out["off"]
            f = info["focus"][j]
            cameras[p] = coc_map(q[p][j], f, info["radius"])
            images[p] = gray(out["after"])
            images[p + "_atb"] = gray(cv2.imread(str(atb / f"{j:05}.png"))[:, :, ::-1])
            moments[p] = {"nominal_gap": (f - info["far"]) * info["radius"]}
        raw = gray(base)
        outside, common = common_region(track[j], cameras)
        for p, c in cameras.items():
            moments[p]["far_px"] = np.percentile(c[common], [10, 50, 90]).tolist()
            moments[p]["exterior_px"] = np.percentile(abs(c[outside]), [10, 50, 90]).tolist()
        stats = {}
        hf = {key: abs(a - cv2.GaussianBlur(a, (0, 0), 1.15)) for key, a in dict(input=raw, **images).items()}
        for name, mask in (("exterior", outside), ("far", common)):
            ref = hf["input"][mask].mean(dtype="d")
            if ref <= 0:
                raise ValueError("No texture")
            stats[name] = {key: float(h[mask].mean(dtype="d")/ref) for key, h in hf.items()}
        scores.append(dict(frame=j+1, n=int(common.sum()), fit=fit(raw, images, common, j),
                           camera=moments, retention=stats))
    dump(args.out / f"{code}.json", scores)
    result = {"common_pixel_count_range": [min(r["n"] for r in scores), max(r["n"] for r in scores)]}
    for p in PRIORS:
        result[p] = {
            "median_gap": float(np.median([z["camera"][p]["nominal_gap"] for z in scores])),
            "median_far": float(np.median([z["camera"][p]["far_px"][1] for z in scores])),
            "median_exterior": float(np.median([z["camera"][p]["exterior_px"][1] for z in scores])),
        }
        for name, k in (("ours", p), ("ATB", p+"_atb")):
            result[p][name] = dict(
                fit_median=np.median([a["fit"][k] for a in scores], axis=0).tolist(),
                fit_q25_q75=np.percentile([a["fit"][k] for a in scores], [25, 75], axis=0).tolist(),
                retention={g: float(np.mean([r["retention"][g][k] for r in scores]))
                           for g in ("far", "exterior")})
    deltas = np.array([np.subtract(a["fit"]["dpL"], a["fit"]["vda"]) for a in scores])
    result["dpL_stronger_equal_weaker"] = [[int((x > 0).sum()), int((x == 0).sum()), int((x < 0).sum())]
                                           for x in deltas.T]
    print(code, result["vda"]["ours"], result["dpL"]["ours"], flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("real", "data", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda c: clip(args, c), EXAMPLES))
    dump(args.out / "summary.json", dict(zip(EXAMPLES, results, strict=True)))
