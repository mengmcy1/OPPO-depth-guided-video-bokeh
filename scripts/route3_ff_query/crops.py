"""Layer crops from the training split, disjoint from both development protocols."""

import json
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from route3_ff_motion.scene import manifest as assets
from route3_ff_optics.data import ROOT, dump

from src.ff_motion import byte

from .inputs import save
from .planes import WORK, manifest

SIZE = 208
SEED = 122019


def groups():
    fg, bg = assets()
    legacy = manifest()
    allfg = {v["source_id"] for s in legacy.values() for v in s["objects"]}
    allbg = {s["background_source_id"] for s in legacy.values()}
    actors = [a for a in fg["train"] if a["key"] not in allfg]
    scenes = [b for b in bg["train"] if b["key"] not in allbg]
    assert not allfg.intersection({q["key"] for q in actors})
    assert not allbg.intersection({q["key"] for q in scenes})
    assert not {a["identity_group"] for a in fg["train"] if a["key"] in allfg}.intersection(
        a["identity_group"] for a in actors
    )
    assert not {b["sha256"] for b in bg["train"] if b["key"] in allbg}.intersection(
        b["sha256"] for b in scenes
    )
    rng = np.random.default_rng(SEED)
    rng.shuffle(scenes)
    return actors, scenes[:1600]


def foreground(item):
    i, r = item
    rng = np.random.default_rng(SEED + i)
    rgb = cv2.imread(str(ROOT / r["foreground_original"]))[:, :, ::-1]
    alpha = cv2.imread(str(ROOT / r["alpha_original"]), cv2.IMREAD_GRAYSCALE)
    valid = alpha > 127
    y, x = np.nonzero(valid)
    box = rgb[y.min() : y.max() + 1, x.min() : x.max() + 1]
    a = alpha[y.min() : y.max() + 1, x.min() : x.max() + 1]
    h, w = box.shape[:2]
    cuts = []
    for _ in range(3):
        scale = rng.uniform(225.0, 700.0) / max(h, w)
        shape = (max(2, round(w * scale)), max(2, round(h * scale)))
        # Premultiplied interpolation prevents black source margins.
        m = a.astype("f") / 255
        pm = cv2.resize(
            np.dstack([box.astype("f") * m[..., None] / 255, m]), shape, interpolation=cv2.INTER_AREA
        )
        rgba = byte(np.dstack([pm[:, :, :3] / np.maximum(pm[:, :, 3:], 1.0e-6), pm[:, :, 3]]))
        rgba = cv2.copyMakeBorder(rgba, SIZE, SIZE, SIZE, SIZE, cv2.BORDER_CONSTANT)
        binary = (rgba[:, :, 3] > 127).astype("uint8")
        candidates = np.argwhere(cv2.morphologyEx(binary, cv2.MORPH_GRADIENT, np.ones((3, 3), "uint8")) > 0)
        if len(candidates) == 0:
            raise ValueError(r["asset_id"])
        for _ in range(2):
            y, x = candidates[rng.integers(len(candidates))] + rng.integers(-28, 29, 2) - SIZE // 2
            patch = rgba[y : y + SIZE, x : x + SIZE]
            cuts.append(patch.copy())
    return np.stack(cuts)


def background(item):
    i, r = item
    rng = np.random.default_rng(SEED + 3000 + i)
    img = cv2.imread(str(ROOT / r["path"]))[:, :, ::-1]
    h, w = img.shape[:2]
    n = int(min(h, w, rng.uniform(208, 510)))
    y, x = rng.integers(h - n + 1), rng.integers(w - n + 1)
    return cv2.resize(img[y : y + n, x : x + n], (SIZE, SIZE), interpolation=cv2.INTER_AREA).copy()


def assemble(which, rows, fn):
    folder = WORK / "train"
    dest = folder / (which + ".npy")
    if dest.exists():
        raise FileExistsError(dest)
    start = time.monotonic()
    with ThreadPoolExecutor(5) as pool:
        z = np.stack(list(pool.map(fn, enumerate(rows))))
    save(dest, z)
    print(which, z.shape, z.nbytes, time.monotonic() - start, flush=True)


def build():
    a, b = groups()
    print("training sources", len(a), len(b))
    spec = {
        "actors": [x["key"] for x in a],
        "backgrounds": [x["key"] for x in b],
        "seed": SEED,
        "size": SIZE,
    }
    assert not set(spec["actors"]) & set(spec["backgrounds"])
    for label, rows, fn in (("actors", a, foreground), ("backgrounds", b, background)):
        if not (WORK / "train" / (label + ".npy")).exists():
            assemble(label, rows, fn)
    path = WORK / "train" / "assets.json"
    if path.exists():
        assert json.loads(path.read_text()) == spec
    else:
        dump(path, spec)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    build()
