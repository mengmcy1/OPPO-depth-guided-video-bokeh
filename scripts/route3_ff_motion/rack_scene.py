"""Matched libby lens pull with overlapping foreground layers and phase-specific evidence."""

import time
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_atb import put
from route3_ff_flicker import correspondence, luma

from route3_ff_motion.camera_report import R3
from route3_ff_motion.camera_review import check_mp4
from route3_ff_motion.rack_atb import OUT, REAL, external, load, path_specs, scratch
from route3_ff_motion.rack_probe import SIZE, colors, resize
from route3_ff_motion.rack_real import film, layout
from route3_ff_motion.rack_video import predict
from route3_ff_motion.rack_weak import networks, parts
from route3_ff_motion.render import restore
from route3_ff_motion.scores import full_measure
from route3_ff_motion.stability import read
from route3_ff_motion.validation import check_annotation
from src.ff_alpha import distance
from src.ff_disparity import RADIUS
from src.ff_rack import transport
from src.ff_rack_near import block, local_variants, use_blocker
from src.ff_shutter import ShutterPlate

DEST = OUT / "layer-review"
FILM = DEST / "OPPO-post-rack.mp4"
CODE = "libby"
FOCUS = (336, 140, 270, 334)
LEAVES = (403, 58, 316, 168)


@torch.inference_mode()
def run(temp):
    ref, meta = load(temp, CODE)
    source, d, anchors, m, focus, amount, control = path_specs(CODE, "profile")
    use, counts = use_blocker(d, m, anchors)
    assert use and len(ref) == 33
    np.testing.assert_array_equal(meta["focus"], focus)
    shutter = restore(ShutterPlate(), R3 / "shutter/plates/fit/net.pt")
    nets = networks()
    prev = last = None
    logs = []
    start = time.monotonic()
    with film(FILM) as stream:
        for j, rgb in enumerate(ref):
            bgr = resize(cv2.imread(str(source / f"input/{j + 1:05d}.png")))
            raw = bgr[:, :, ::-1].copy()
            mask = cv2.resize(m[j].astype("uint8"), SIZE, interpolation=cv2.INTER_NEAREST_EXACT) > 0
            field = resize(d[j].astype("f") / 255)
            scene = predict(shutter, bgr, mask, field, float(anchors[j]), RADIUS * 0.8)
            im = torch.as_tensor(raw, device="cuda").permute(2, 0, 1)[None].float() / 255
            s = torch.as_tensor((field - scene.anchor) * scene.strength, device="cuda")[None, None]
            track = torch.as_tensor(mask, device="cuda").float()[None, None]
            estimates = parts(nets, im, track, s)
            branch = {
                "three": estimates["old"],
                "free": estimates["free"],
                **dict(local_variants(track, im, estimates["old"], estimates["free"])),
            }
            images = {"ATB": rgb, "two": colors(transport(scene, float(focus[j]))["forward"])}
            for k, v in branch.items():
                layers = block(scene, v.opacity, v.radius, inferred=v.sharp)
                images[k] = colors(transport(layers, float(focus[j]))["forward"])
            stream.send(
                layout(CODE, j, len(ref), amount[j], [raw, rgb, images["two"], images["three"]], layers=True)
            )
            label, _ = check_annotation(CODE, j + 1)
            true = cv2.resize(label.astype("uint8"), SIZE, interpolation=cv2.INTER_NEAREST_EXACT) > 0
            light = luma(raw)
            flow = None if last is None else correspondence(last, light)
            stat, prev = full_measure(raw, distance(true), images, prev, flow)
            last = light
            logs.append(
                {
                    k: {m: v[m] for m in ("temporal", "core", "far", "broad_excess") if m in v}
                    for k, v in stat.items()
                }
            )
            if j + 1 in [26, 27, 28]:
                for name, (x, y, w, h) in (("post", FOCUS), ("leaves", LEAVES)):
                    stack = np.vstack([v[y : y + h, x : x + w] for v in [raw, *images.values()]])
                    fn = DEST / f"{name}-{j + 1:02d}.png"
                    with fn.open("xb") as out:
                        ok, data = cv2.imencode(".png", stack[:, :, ::-1])
                        assert ok
                        out.write(data)
            check = OUT / "real" / f"libby-{j + 1:02d}.png"
            if check.exists():
                original = cv2.imread(str(check))[:, :, ::-1]
                for i, v in enumerate((raw, rgb, images["two"])):
                    x, y = i % 2 * 674, i // 2 * 477
                    np.testing.assert_array_equal(original[y : y + 477, x : x + 674], v[58:535, 150:824])
    check_mp4(FILM, len(ref))
    old = read(OUT / "blocker/real/libby.json")["frames"]
    for j in range(1, len(ref)):
        np.testing.assert_allclose(
            logs[j]["three"]["temporal"], old[j]["hf"]["diagnostic"]["net"]["temporal"], atol=1.0e-5
        )
    put(
        DEST / "libby.json",
        dict(
            keys=["raw", *images],
            n=len(ref),
            control=control,
            crossing=counts,
            stats=logs,
            seconds=time.monotonic() - start,
        ),
    )
    print("mean", [(k, round(np.mean([x[k]["temporal"] for x in logs[1:]]), 3)) for k in images], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    DEST.mkdir(exist_ok=True)
    assert CODE in REAL
    with scratch([CODE]) as folder:
        path = Path(folder)
        external([CODE], path, "profile")
        run(path)
