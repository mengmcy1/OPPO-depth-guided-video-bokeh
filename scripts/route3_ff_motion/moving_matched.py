"""Complete same-geometry pull controls where a moving clip never entered the third layer."""

import cv2
import numpy as np
import torch
from route3_ff_atb import put

from route3_ff_motion.camera_report import R3
from route3_ff_motion.moving_eval import fields
from route3_ff_motion.moving_reference import shutter
from route3_ff_motion.moving_source import CODES, DEST, planes
from route3_ff_motion.rack_probe import colors, measure, pole_masks, resize, stats
from route3_ff_motion.rack_stress import specs
from route3_ff_motion.rack_video import predict
from route3_ff_motion.render import restore
from route3_ff_motion.stability import read
from src.ff_disparity import RADIUS
from src.ff_rack import transport
from src.ff_shutter import ShutterPlate


@torch.inference_mode()
def collect():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    net = restore(ShutterPlate(), R3 / "shutter/plates/fit/net.pt")
    for code in CODES:
        known = read(DEST / (code + ".json"))
        if known["decision"]["auto"]:
            continue
        output = DEST / (code + "-matched.json")
        if output.exists():
            continue
        q, m, f, focus, t, _ = specs(code, folder=DEST)
        scene = planes(code)
        prev = None
        rows = []
        for j in range(len(q)):
            image, ref, subject, post, _, _ = shutter(scene, j, t[j])
            rgb, d, mask, _, _ = fields(image, q[j], m[j], f[j])
            obj = predict(net, rgb[:, :, ::-1], mask, d, float(f[j]), RADIUS * 0.8)
            views = transport(obj, float(focus[j]), methods=("forward", "pull"))
            images = {"motion": colors(views["forward"]), "lookup": colors(views["pull"])}
            zones = pole_masks(post, subject)
            zones["elsewhere"] = resize(
                (cv2.dilate(post[..., 3], np.ones((49, 49), "uint8")) < 0.01).astype("f")
            )
            sums, prev = measure(images, ref, zones, prev)
            rows.append(sums)
        levels = stats(rows, list(images))
        for name, area in levels.items():
            np.testing.assert_allclose(area["motion"], known["scores"][name]["motion"], rtol=0, atol=1e-5)
        put(
            output,
            dict(
                keys=list(images),
                scores=levels,
                totals={k: np.sum([r[k] for r in rows], axis=0).tolist() for k in rows[0]},
            ),
        )
        print(code, levels["near_edge"], flush=True)


if __name__ == "__main__":
    collect()
