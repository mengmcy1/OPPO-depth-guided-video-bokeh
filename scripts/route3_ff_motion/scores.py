"""Independent real-frame diagnostics. No score against synthetic GT enters inference."""

import argparse

import cv2
import numpy as np
from route3_ff_atb import OUT, origin, put
from route3_ff_atb_review import SIZES

from route3_ff_motion.cache import CODES, RUN, load, previous
from route3_ff_motion.probe import extra, lum
from src.ff_motion import byte, screened, srgb


def average(rows):
    keys = rows[-1].keys()
    return {m: {k: float(np.mean([r[m][k] for r in rows if k in r[m]])) for k in rows[-1][m]} for m in keys}


def full_measure(raw, mask, candidates, prev, flow):
    ref = lum(raw)
    refhp = ref - cv2.blur(ref, (3, 3))
    edge = abs(mask) <= 2
    bg = mask < -24
    fg = mask > 4
    core = mask > 12
    ring = (mask >= -10) & (mask <= -3)
    boundary = abs(mask) <= 8
    res = {}
    change = {}
    if prev is not None:
        p, valid = flow
        support = valid & prev[0]
        assert support.any()
    for k, v in candidates.items():
        y = lum(v)
        hp = y - cv2.blur(y, (3, 3))
        delta = y - ref
        change[k] = delta
        vals = extra(v, raw, mask)
        for name, area in [("far", bg), ("subject", fg), ("core", core)]:
            vals[name] = float(abs(hp[area]).mean() / max(abs(refhp[area]).mean(), 0.02))
        vals["edge_excess"] = float(np.maximum(0, hp - np.maximum(0, refhp))[edge].mean())
        vals["broad_excess"] = float(np.maximum(0, abs(hp) - abs(refhp))[boundary].mean())
        vals["inner_mae"] = float(abs(delta[fg]).mean())
        vals["outer_mae"] = float(abs(delta[ring]).mean())
        if prev is not None:
            warp = cv2.remap(delta, p, None, cv2.INTER_LINEAR)
            diff = abs(prev[1][k] - warp)
            vals["temporal"] = float(diff[support].mean())
            vals["p95"] = float(np.percentile(diff[support], 95))
        res[k] = vals
    return res, (edge, change)


def scan(code, methods, folders):
    output = []
    prev = None
    for j in range(1, SIZES[code] + 1):
        d = load(code, j)
        mask = d["distance"]
        raw = d["raw"]
        atb = cv2.resize(
            cv2.imread(str(OUT / code / f"atb/{j:05d}.png")), (1280, 720), interpolation=cv2.INTER_CUBIC
        )[:, :, ::-1]
        base = srgb(d["base"])
        candidates = {"atb": atb, "base": byte(base)}
        for m in methods:
            if m in ("excess", "jump", "source"):
                candidates[m] = byte(screened(raw.astype("f") / 255, base, mask, mode=m))
            else:
                with np.load(folders[m] / code / f"{j:03d}.npz") as v:
                    for k in v.files:
                        if k in candidates:
                            raise ValueError(f"Duplicate {k}")
                        candidates[k] = v[k]
                        assert candidates[k].shape == raw.shape and candidates[k].dtype == np.uint8
        flow = None
        if j > 1:
            with np.load(origin(code).parent / ("flow-" + code) / f"{j - 1:02d}.npz") as f:
                flow = f["p"], f["valid"]
        scores, prev = full_measure(raw, mask, candidates, prev, flow)
        output.append(scores)
        if j % 20 == 0:
            print(code, j, flush=True)
    return output


def process(tag, methods):
    dest = RUN / tag
    dest.mkdir(exist_ok=True, parents=True)
    result = {}
    for code in CODES:
        rows = scan(code, methods, {m: RUN / m for m in methods})
        hold = [v for j, v in enumerate(rows, 1) if j not in previous(code)]
        other_pairs = [v for j, v in enumerate(rows, 1) if j > 1 and not ({j, j - 1} & previous(code))]
        stats = average(hold)
        for name, v in average(other_pairs).items():
            for k in ("temporal", "p95"):
                stats[name][k] = v[k]
        result[code] = {
            "n": len(rows),
            "unused": len(hold),
            "other_pairs": len(other_pairs),
            "all": average(rows),
            "other": stats,
        }
        put(dest / (code + ".json"), rows)
        for k, r in result[code]["all"].items():
            print(
                code,
                k,
                " ".join(
                    f"{n}={r[n]:.3f}"
                    for n in ("jump", "outer_detail", "temporal", "broad_excess", "subject", "far")
                ),
                flush=True,
            )
    put(dest / "summary.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("methods", nargs="+")
    options = parser.parse_args()
    cv2.setNumThreads(1)
    process(options.tag, options.methods)
