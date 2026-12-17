"""Test whether a focus-pull improvement also transfers to the original fixed-focus task.

Use the actual original VDA depth and focus, no prescribed radius. Inspect
the registered 720p post separately from the matched native 576p scores.
The existing local32 path and the earlier camera scores remain unchanged.
"""

import time

import cv2
import numpy as np
import torch
from route3_ff_atb import put
from route3_ff_flicker import correspondence, luma

from route3_ff_motion.camera import Clip
from route3_ff_motion.camera_report import CODES
from route3_ff_motion.near_probe import areas
from route3_ff_motion.rack_atb import OUT, POLE
from route3_ff_motion.rack_probe import (
    SIZE,
    colors,
    measure,
    network,
    resize,
    stats,
    zones,
)
from route3_ff_motion.rack_video import NEAR_WEIGHTS, predict
from route3_ff_motion.rail import panels
from route3_ff_motion.render import restore
from route3_ff_motion.scores import average, full_measure
from route3_ff_motion.stability import HOME as PREV
from route3_ff_motion.stability import PREVIOUS as CAMERA
from route3_ff_motion.stability import read
from route3_ff_motion.validation import check_annotation
from src.ff_alpha import distance
from src.ff_near import NearLayer
from src.ff_rack import transport
from src.ff_rack_near import use_blocker
from src.ff_subject import distance_at, pair

DEST = OUT / "fixed"


def cases(clip):
    with np.load(clip.source / "input/controls.npz") as z, np.load(clip.root / "track.npz") as state:
        return use_blocker(z["q"], state["masks"], z["focus"])


def render(plate, near, raw, m, q, f, scale):
    views = {}
    for label, blocker in (("two", None), ("threshold", "depth"), ("net", near)):
        scene = predict(plate, raw, m, q, f, scale, blocker=blocker)
        views[label] = colors(transport(scene, f)["forward"])
    return views


def align(clip, plate, near):
    cases = []
    strips = []
    for row in read(CAMERA / "rail.json")["frames"]:
        i, x, y = (row[k] for k in ("j", "x", "y"))
        raw, mask, q, f, _ = clip.frame(i - 1)
        atb = cv2.imread(str(clip.source / f"atb/{i:05d}.png"))[:, :, ::-1].copy()
        l = render(plate, near, raw, mask, q, f, clip.strength)
        all_views = {
            "raw": raw[:, :, ::-1],
            "ATB": cv2.resize(atb, (1280, 720), interpolation=cv2.INTER_CUBIC),
            **l,
        }
        with np.load(CAMERA / f"show/libby-{i:03d}.npz") as z:
            top, left, h, w = z["box"]
            v = {k: im[top : top + h, left : left + w] for k, im in all_views.items()}
            np.testing.assert_array_equal(v["raw"], z["raw"])
            v["S32"] = z["S32"]
        loc = np.s_[y - top : y + 85 - top, x - 20 - left : x + 21 - left]
        cases.append({k: im[loc].copy() for k, im in v.items()})
        strips.append(np.hstack([v[k] for k in ["raw", "ATB", "S32", "two", "threshold", "net"]]))
    report = panels(cases)
    np.testing.assert_allclose(report["S32"]["centre"][0], 2.91450977, atol=1.0e-5)
    path = DEST / "post.png"
    if not path.exists():
        assert cv2.imwrite(str(path), np.vstack(strips)[:, :, ::-1])
    return report


def evaluate(code, model, near):
    path = DEST / f"{code}.json"
    if path.exists():
        return
    clip = Clip(code)
    enabled, counts = cases(clip)
    if not enabled and code not in POLE and code != "libby":
        put(path, dict(enabled=False, counts=counts, n=clip.n))
        print(code, "preserve local32", max(counts), flush=True)
        return
    if not clip.synthetic:
        masks = np.stack(
            [cv2.resize(m.astype("uint8"), SIZE, interpolation=cv2.INTER_NEAREST_EXACT) > 0 for m in clip.masks]
        )
        geo = distance_at(masks)
    else:
        from route3_ff_motion.movies import load_assets

        row = read(clip.root / "scene.json")
        if code in POLE:
            fg, canvas, bar = load_assets(row)
            velocity = np.array(row["velocity"])
    prev = last = None
    logs = []
    start = time.monotonic()
    for j in range(clip.n):
        raw, m, q, fd, adj = clip.frame(j)
        source = resize(raw)
        image = source[:, :, ::-1]
        if not clip.synthetic:
            m, q, adj = masks[j], resize(q), pair(masks, j, geo)
        strength = clip.strength * (1 if clip.synthetic else 0.8)
        s32 = model(raw, None, None, m, q, fd, adjacent=adj, strength=strength, samples=32, scheme="split")[
            "adaptive"
        ]
        author = cv2.imread(str(clip.source / f"atb/{j + 1:05}.png"))[:, :, ::-1].copy()
        outputs = {"S32": s32, "ATB": author, **render(model.plate, near, source, m, q, fd, strength)}
        if clip.synthetic:
            with np.load(clip.root / f"frames/{j:03}.npz") as z:
                ref = resize(z["ref"])
                regions = zones(z["subject"].astype("f"))
            if code in POLE:
                from route3_ff_motion.scene import expose, shift

                obj = shift(fg, velocity, j - 5)
                _, _, subject = expose(obj, canvas[80:800, 192:1472], velocity * row["fraction"], (0, 0), 0.0)
                regions.update(
                    {
                        k: resize(v.astype("f"))
                        for k, v in areas(bar[..., 3], subject[..., 3]).items()
                        if k in ("near_edge", "over_subject", "over_far")
                    }
                )
            score, prev = measure(outputs, ref, regions, prev)
        else:
            a, _ = check_annotation(code, j + 1)
            target = cv2.resize(a.astype("uint8"), SIZE, interpolation=cv2.INTER_NEAREST_EXACT) > 0
            now = luma(image)
            flow = correspondence(last, now) if j else None
            score, prev = full_measure(image, distance(target), outputs, prev, flow)
            last = now
        logs.append(score)
    keys = list(outputs)
    original = read(PREV / f"common/{code}.json")
    if clip.synthetic:
        metrics = stats(logs, keys)
        for k in ("ATB", "S32"):
            np.testing.assert_allclose(metrics["full"][k][0], original["mean"][k]["PSNR"], atol=0.0001)
    else:
        metrics = average(logs)
        for k, old in (("ATB", "ATB"), ("S32", "S32_native")):
            np.testing.assert_allclose(
                metrics[k]["temporal"], original["metrics"][old]["temporal"], atol=0.00001
            )
    post = align(clip, model.plate, near) if code == "libby" else None
    put(
        path,
        dict(
            keys=keys,
            enabled=enabled,
            n=clip.n,
            counts=counts,
            metrics=metrics,
            post=post,
            seconds=time.monotonic() - start,
            details=logs,
        ),
    )
    print(
        code,
        enabled,
        round(time.monotonic() - start, 2),
        post if post else metrics.get("near_edge", ""),
        flush=True,
    )


@torch.inference_mode()
def main():
    DEST.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model = network()
    near = restore(NearLayer(), NEAR_WEIGHTS)
    real = sorted(
        p.stem
        for p in (CAMERA / "show").glob("*.json")
        if not p.stem.endswith("-detail") and p.stem not in ("head", "methods", "horse")
    )
    assert len(real) == 12
    for code in [*CODES, *real]:
        evaluate(code, model, near)


if __name__ == "__main__":
    main()
