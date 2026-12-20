"""Localize changes in four real videos. No optical reference exists.

Compare in an identical 576p input coordinate frame, on the stored focus
sweeps. Warped changes include intentional refocusing: diagnostics only.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from route3_ff_motion.rack_atb import source
from route3_ff_optics.data import OUT, dump

from src.ff_alpha import distance

from .davis_score import temporal, texture
from .inputs import DEST

ROOT = DEST / "real-rack"


def load(name, extra=()):
    path = ROOT / name
    return {
        "ATB": np.load(OUT / "real-atb" / (name + ".npy"), mmap_mode="r"),
        **{
            k: np.load(path / (k + ".npy"), mmap_mode="r")
            for k in ["auto", "mv", "mv-push", "auto-dp", *extra]
        },
    }


def frame(x):
    return cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)


def check(name, extra=()):
    folder = source(name)
    with np.load(folder / "track.npz") as z:
        track = z["masks"]
    movies = load(name, extra)
    if not all(len(seq) == len(track) for seq in movies.values()):
        raise ValueError(name)
    history = None
    areas = {"full": {}, "edge": {}, "core": {}, "back": {}}
    rows = []
    for j, m in enumerate(track):
        x = cv2.cvtColor(
            cv2.resize(
                cv2.imread(str(folder / "input" / f"{j + 1:05}.png")),
                (1024, 576),
                interpolation=cv2.INTER_AREA,
            ),
            cv2.COLOR_BGR2GRAY,
        )
        pix = {k: t[j] for k, t in movies.items()}
        y = {k: frame(v) for k, v in pix.items()}
        subject = cv2.resize(m.astype("uint8"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT).astype(
            bool
        )
        d = distance(subject)
        zones = {"edge": abs(d) <= 4, "core": d > 6, "back": d < -12, "full": np.ones_like(d, dtype=bool)}
        if history:
            prev, old, prevzone = history
            xy, ok = temporal(prev, x)
        err = cv2.absdiff(pix["auto"], pix["mv"])
        y0, x0 = np.unravel_index(cv2.blur(err.mean(2).astype("f"), (21, 21)).argmax(), x.shape)
        rows.append(
            {
                "frame": j + 1,
                "yx": [int(y0), int(x0)],
                "max": int(err.max()),
                "mean": float(err.mean()),
                "roi": float(err[max(0, y0 - 10) : y0 + 11, max(0, x0 - 10) : x0 + 11].mean()),
            }
        )
        hi = texture(x)
        for arm, img in y.items():
            residual = img.astype("f") - x
            delta = cv2.absdiff(pix[arm], pix["auto"]).mean(2, dtype="f")
            energy = texture(img)
            if history:
                defect = abs(
                    (old[arm].astype("f") - prev) - cv2.remap(residual, xy, None, cv2.INTER_LINEAR)
                )
            for zone, active in zones.items():
                v = areas[zone].setdefault(arm, np.zeros(8, "d"))
                v[:6] += [
                    active.sum(),
                    delta.sum(where=active, dtype="d"),
                    ((delta > 2) & active).sum(),
                    hi.sum(where=active, dtype="d"),
                    energy.sum(where=active, dtype="d"),
                    abs(residual).sum(where=active, dtype="d"),
                ]
                if history:
                    accept = prevzone[zone] & ok
                    v[6:] += [accept.sum(), defect.sum(where=accept, dtype="d")]
        history = x, y, zones
    out = {
        key: {
            k: {
                "n": int(a[0]),
                "vs_previous": a[1] / max(a[0], 1),
                "over2": a[2] / max(a[0], 1),
                "texture": a[4] / max(a[3], 1),
                "vs_input": a[5] / max(a[0], 1),
                "pairs": int(a[6]),
                "warped": a[7] / max(a[6], 1),
            }
            for k, a in data.items()
        }
        for key, data in areas.items()
    }
    worst = max(rows, key=lambda x: x["roi"])
    return name, {"areas": out, "worst": worst, "length": len(rows)}, rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--consensus", action="store_true")
    enhanced = p.parse_args().consensus
    extra = ["mv-check", "mv-half"] if enhanced else []
    prefix = "consensus-" if enhanced else ""
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(4) as pool:
        values = list(pool.map(lambda n: check(n, extra), ["swan", "goat", "dog", "libby"]))
    for name, s, rows in values:
        dest = ROOT / name / (prefix + "temporal.json")
        if not dest.exists():
            dump(dest, {"stats": s, "rows": rows})
        else:
            assert json.loads(dest.read_text())["stats"] == s
        print(name, s["length"], s["worst"], round(s["areas"]["full"]["mv"]["vs_previous"], 5))
    if not (ROOT / (prefix + "diagnostics.json")).exists():
        dump(ROOT / (prefix + "diagnostics.json"), {name: s for name, s, _ in values})
