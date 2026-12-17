"""Full-frame fixed-focus review at the exact controls of the previous crop viewer.

Lossless intermediate frames are temporary. Keep only the compressed movies,
the measurements and selected crops needed to examine a specific defect.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_atb import OUT, ROOT, put

from route3_ff_motion.input_aperture_eval import read_input, source
from route3_ff_motion.input_aperture_strength import SAVE, SHOTS, key, rect
from route3_ff_motion.post_factors import simulator
from route3_ff_motion.stability import read
from src.ff_disparity import RADIUS
from src.ff_input_aperture import adjusted, discontinuity, single
from src.ff_subject import distance_at, pair

DEST = ROOT / "outputs/route3-ff-full-review-2026-12-17"
LABELS = {"dog": "跑犬", "swan": "天鹅", "goat": "山羊"}
LENGTH = {"dog": 60, "swan": 50, "goat": 33}
FPS = 24
PANEL = ["raw", "ATB", "S32", "single"]


def picture(path):
    x = cv2.imread(str(path))
    if x is None:
        raise FileNotFoundError(path)
    return x[:, :, ::-1].copy()


def views(name, j, base):
    raw = picture(OUT / name / f"input/{j:05}.png")
    atb = picture(OUT / name / f"atb/{j:05}.png")
    assert raw.shape == (720, 1280, 3) and atb.shape == (576, 1024, 3)
    return {
        "raw": raw,
        "ATB": cv2.resize(atb, (1280, 720), interpolation=cv2.INTER_CUBIC),
        **{k: np.load(base / name / f"{j:03}-{k}.npy", mmap_mode="r") for k in ("S32", "single")},
    }


def camera(name):
    info = read(SAVE / f"{name}-16.json")
    assert info["k"] == 16 and not info["angular"]
    used = read(SAVE / f"estimate-{name}-16.json")["estimates"]["aug"]["used"]
    assert abs(info["ratio"] ** 2 - used) < 1.0e-6
    return used, info["radius"]


def control(z, focus, m, level, radius, used):
    gate = discontinuity((z - focus) * level, m, radius)
    return gate, adjusted(z, focus, used, gate)


@torch.inference_mode()
def process(net, name, base):
    t = time.monotonic()
    out = DEST / name
    out.mkdir(parents=True, exist_ok=True)
    work = base / name
    work.mkdir()
    folder, q, f, m = source(name)
    assert len(q) == LENGTH[name] == len(m) == len(f)
    stills = (
        ROOT
        / "data/raw/DAVIS-2017/DAVIS/JPEGImages/Full-Resolution"
        / ("blackswan" if name == "swan" else name)
    )
    source_count = len(list(stills.glob("*.jpg")))
    if name != "goat":
        assert len(q) == source_count
    prior = read(folder / "atb/run.json")
    assert prior["K"] == 16 and prior["clip_frames"] == len(q)
    dist = distance_at(m)
    used, radius = camera(name)
    errors = []
    checked = 0
    for i in range(len(q)):
        j = i + 1
        bgr = read_input(folder, i)
        raw = bgr[:, :, ::-1]
        np.testing.assert_array_equal(
            raw, cv2.resize(picture(stills / f"{i:05}.jpg"), (1280, 720), interpolation=cv2.INTER_AREA)
        )
        z = q[i].astype("f") / 255.0
        focus = float(f[i])
        gate, d = control(z, focus, m[i], RADIUS, radius, used)
        conf = dict(adjacent=pair(m, i, dist), strength=RADIUS, samples=32, scheme="split")
        normal = net(bgr, None, None, m[i], z, focus, **conf)["adaptive"]
        changed, x = net(bgr, None, None, m[i], d, focus, keep_input=True, **conf)
        new = single(raw, changed["adaptive"], used, gate)
        for mode, v in (("S32", normal), ("single", new)):
            with (work / f"{j:03}-{mode}.npy").open("xb") as fp:
                np.save(fp, v)
        dif = abs(normal.astype("i") - new)
        errors.append([float(dif.mean()), float((dif > 1).mean()), int(dif.max())])
        if abs(j - SHOTS[name]) <= 1:
            u, v, w, h = rect(name, j)
            region = np.s_[v : v + h, u : u + w]
            with np.load(key(name, 16, j)) as reference:
                render = views(name, j, base)
                for k in PANEL:
                    np.testing.assert_array_equal(render[k][region], reference[k])
                checked += 1
            layers = {k: a[region] for k, a in changed.items()}
            layers.update(
                mask=m[i][region],
                disparity=q[i][region],
                focus=focus,
                gate=gate[region],
                fields=x[0, 12:, v : v + h, u : u + w].cpu().numpy(),
            )
            diagnostic = out / f"components-{j:03}.npz"
            if not diagnostic.exists():
                with diagnostic.open("xb") as fp:
                    np.savez_compressed(fp, **layers)
        if j == 1 or j % 10 == 0 or j == len(q):
            print(name, j, round(time.monotonic() - t, 2), flush=True)
    assert checked == 3
    result = dict(
        n=len(q),
        source_count=source_count,
        seconds=time.monotonic() - t,
        used=used,
        radius=radius,
        reference_crops=checked * len(PANEL),
        input_matches=len(q),
        mean_change=float(np.mean(errors, 0)[0]),
        changed_over_1=float(np.mean(errors, 0)[1]),
        max_change=int(np.max(errors, 0)[2]),
    )
    if not (out / "render.json").exists():
        put(out / "render.json", result)
    put(work / "complete.json", result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("names", nargs="+", choices=[*LABELS])
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    net = simulator(("adaptive", "base", "plain", "joint", "offset", "low", "projected"))
    for name in args.names:
        process(net, name, args.base)


if __name__ == "__main__":
    main()
