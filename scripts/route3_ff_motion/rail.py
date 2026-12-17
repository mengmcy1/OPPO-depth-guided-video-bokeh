"""Where does the extra change on the previously registered post come from?"""

import cv2
import numpy as np
import torch
from route3_ff_atb import OUT, put

from route3_ff_motion.camera import (
    HOME,
    NETS,
    RUN,
    Clip,
    camera_inputs,
    geometry,
    nets,
    plain,
    read,
)
from route3_ff_motion.render import Render


def panels(cases):
    x = np.asarray([[row[key] for key in row] for row in cases])
    table = {}
    for key, seq in zip(cases[0], x.transpose(1, 0, 2, 3, 4), strict=True):
        y = np.stack([cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype("f") for img in seq])
        if key == "raw":
            a = y
        err = abs(np.diff(y - a, axis=0))
        table[key] = {}
        for k, part in {
            "centre": slice(13, 28),
            "left": slice(13),
            "right": slice(28, None),
            "band": slice(None),
        }.items():
            change = err[..., part]
            table[key][k] = [float(change.mean()), float(np.percentile(change, 95))]
    return table


@torch.inference_mode()
def audit():
    clip = Clip("libby")
    archive = read(OUT / "post-align.json")
    model = nets()
    gs = Render(RUN / "kernel", NETS, ("plain", "base", "low", "adaptive"), device_controls=True, prune=True)
    r = next(k for k in clip.rows if k["start"] <= 25 and k["end"] >= 28)
    images, da, _, ks = camera_inputs(clip.root / "inputs", r)
    cases = []
    frames = []
    for n, x, y, conf in archive["frames"][3:6]:
        j = n - 1
        ix = n - 1 - r["start"]
        raw, m, q, focus, adj = clip.frame(j)

        def crop(img, x=x, y=y):
            return img[y : y + 85, x - 20 : x + 21].copy()

        result = {"raw": crop(raw[:, :, ::-1])}
        result["ATB"] = crop(
            cv2.resize(
                cv2.imread(str(OUT / f"libby/atb/{n:05}.png")), (1280, 720), interpolation=cv2.INTER_CUBIC
            )[:, :, ::-1]
        )
        result["old"] = crop(clip.reference(j))
        rgb = images[ix]
        f = geometry(model, images, da, ix, ks)
        p = plain(rgb)
        variants = {
            "fixed": f,
            "virtual": dict(f, K=p["K"]),
            "neutral": dict(p, K=f["K"]),
            "no_tear": dict(f, tears=p["tears"]),
            "no_color": dict(f, rear=rgb, prob=p["prob"]),
            "no_separation": dict(f, z2=f["z"]),
            "local": None,
        }
        for key, fields in variants.items():
            views = gs(raw, rgb if fields else None, fields, m, q, focus, strength=clip.strength, adjacent=adj)
            for out, a in views.items():
                result[key + "_" + out] = crop(a)
        with np.load(HOME / f"films/libby-{n:03}.npz") as img:
            y0, x0, _, _ = img["box"]
            for tag, method in [("L96", "local_adaptive"), ("fixed", "fixed_adaptive"), ("old", "old")]:
                np.testing.assert_array_equal(
                    img[tag][y - y0 : y + 85 - y0, x - 20 - x0 : x + 21 - x0], result[method]
                )
        roi = np.s_[y : y + 85, x - 7 : x + 8]
        radius = (q[roi] - focus) * clip.strength
        frames.append(
            {
                "j": n,
                "x": x,
                "y": y,
                "ncc": conf,
                "focus": focus,
                "mask": m[roi].mean().item(),
                "radius": np.percentile(radius, [5, 50, 95]).tolist(),
            }
        )
        cases.append(result)
    table = panels(cases)
    for k in ("centre", "left", "band"):
        assert abs(table["ATB"][k][0] - archive["summaries"][k]["atb"]["excess27"]["avg"]) < 1e-5
    put(HOME / "rail.json", {"frames": frames, "out": table})
    print({k: round(r["band"][0], 3) for k, r in table.items()})


if __name__ == "__main__":
    cv2.setNumThreads(1)
    audit()
