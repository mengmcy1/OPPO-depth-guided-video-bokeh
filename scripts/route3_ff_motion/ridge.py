"""Test oriented ridge preservation and measure where added detail is introduced."""

import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from route3_ff_atb import OUT, origin, put
from route3_ff_controlled import RADIUS

from route3_ff_motion.cache import CODES, RUN
from route3_ff_motion.conflict import array
from route3_ff_motion.movie_inputs import KEYS, MOVIE
from route3_ff_motion.new import NEW, POINTS
from route3_ff_motion.validation import check_annotation
from src.ff_alpha import distance
from src.ff_ridge import ridge


def run(code):
    movie = code in KEYS
    horse = code == "horse"
    root = MOVIE / code if movie else RUN / code if horse else NEW / code if code in POINTS else origin(code)
    source = root if movie or horse or code in POINTS else OUT / code
    masks = array(root / "track.npz", "masks")
    with np.load(source / "input/controls.npz") as f:
        q, fd = f["q"], f["focus"]
    folder = (root / "vda/ridge") if movie else RUN / "ridge" / code
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "coverage.json").exists():
        return
    stats = []
    for i, m in enumerate(masks):
        raw = cv2.imread(str(source / f"input/{i + 1:05d}.png"))[:, :, ::-1]
        name = f"{i if movie else i + 1:03d}.npz"
        d = distance(m)
        signed = RADIUS * (q[i].astype("f") / 255 - float(fd[i]))
        if movie:
            original = array(root / "vda/evidence" / name, "adaptive")
        elif horse:
            original = array(root / "joint-horse" / f"{i:03}.npz", "adaptive")
        else:
            original = array(RUN / "evidence" / code / name, "adaptive")
        pred, w = ridge(raw, signed, d, original)
        newfile = folder / name
        if not newfile.exists():
            tmp = newfile.with_suffix(".part.npz")
            np.savez(tmp, ridge=pred)
            tmp.replace(newfile)
        if movie:
            fg = array(root / "frames" / name, "subject").astype("f") > 0.5
        else:
            fg = check_annotation("horsejump-low" if horse else code, i + 1)[0]
        sd = distance(fg)
        changed = abs(pred.astype("f") - original).max(-1) > 10
        stats.append(
            {
                "n": int(changed.sum()),
                "outside": int((changed & (sd < -2)).sum()),
                "inside": int((changed & (sd > 2)).sum()),
                "weight": float(w.sum()),
            }
        )
    put(folder / "coverage.json", stats)
    print(code, len(stats), sum(x["n"] for x in stats), sum(x["outside"] for x in stats), flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    start = time.monotonic()
    for names in [["horse"], CODES, list(POINTS), KEYS]:
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(run, names))
    put(RUN / "ridge/time.json", {"seconds": time.monotonic() - start})
