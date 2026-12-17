"""Foreground and background detail in two previously registered real crops.

Measurements use lossless pre-encode frames. The higher sample-count render
is a convergence check on the *same* predicted layers, not a target.
"""

import argparse

import cv2
import numpy as np
import torch
from route3_ff_atb import put
from route3_ff_pupil_report import DEST, PROBES

from route3_ff_motion.camera import HOME, NETS, RUN, Clip
from route3_ff_motion.render import Render


@torch.inference_mode()
def main(split):
    folder = HOME / ("probes-split" if split else "probes")
    folder.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    method = Render(
        RUN / "kernel",
        {**NETS, "weights": HOME / "matched/net.pt"},
        ("adaptive",),
        device_controls=True,
        prune=True,
    )
    for code, (j, (y, x, h, w)) in PROBES.items():
        dest = folder / (code + ".json")
        if dest.exists():
            continue
        c = Clip(code)
        bgr, m, q, fd, adj = c.frame(j - 1)
        sl = np.s_[y : y + h, x : x + w]
        im = cv2.imread(str(c.source / f"atb/{j:05}.png"))
        images = {
            "raw": bgr[sl][:, :, ::-1],
            "ATB": cv2.resize(im, (1280, 720), interpolation=cv2.INTER_CUBIC)[sl][:, :, ::-1],
            "old": c.reference(j - 1)[sl],
        }
        for s, n in [("legacy", 32), ("disk", 32), ("disk", 48), ("legacy", 96), ("disk", 96), ("legacy", 512)]:
            view = method(bgr, None, None, m, q, fd, strength=c.strength, adjacent=adj, samples=n, scheme=s)[
                "adaptive"
            ]
            images[s + str(n)] = view[sl].copy()
        if split:
            for n in [32, 48]:
                image = method(
                    bgr, None, None, m, q, fd, strength=c.strength, adjacent=adj, samples=n, scheme="split"
                )["adaptive"]
                images["split" + str(n)] = image[sl].copy()
        a = np.s_[25:170, 30:382] if code == "swan" else np.s_[25:145, 30:420]
        stats = {}
        if code == "goat":
            col = np.arange(25, 225)
            with np.load(DEST / "ablation/goat.npz") as v:
                top = np.argmax(v["coc"][:, col] > -4, axis=0)
            assert np.all((top > 165) & (top < 240))
        for k, v in images.items():
            mono = cv2.cvtColor(v.astype("f"), cv2.COLOR_RGB2GRAY)
            error = abs(v.astype("f") - images["legacy512"])
            row = {
                "detail": float(abs(mono - cv2.blur(mono, (3, 3)))[a].mean()),
                "mae512": float(error[a].mean()),
                "mae512_full": float(error.mean()),
                "p95_512": float(np.percentile(error[a], 95)),
            }
            if code == "goat":
                near = mono[top[:, None] - np.arange(4, 9), col[:, None]]
                away = mono[top[:, None] - np.arange(12, 17), col[:, None]]
                row["rim"] = float((near - away).mean())
            stats[k] = row
        keys = [["raw", "ATB", "old"], ["legacy32", "disk32", "disk48"], ["legacy96", "disk96", "legacy512"]]
        if split:
            keys.append(["split32", "split48", "legacy512"])
        panel = np.vstack([np.hstack([images[z] for z in row]) for row in keys])
        if not cv2.imwrite(str(folder / (code + ".png")), panel[:, :, ::-1]):
            raise OSError
        put(dest, {"frame": j, "stats": stats, "layout": keys})
        print(code, [(k, round(v["detail"], 3), round(v["mae512"], 3)) for k, v in stats.items()])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", action="store_true")
    main(p.parse_args().split)
