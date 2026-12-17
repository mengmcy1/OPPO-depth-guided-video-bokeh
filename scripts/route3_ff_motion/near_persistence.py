"""Replay only changed clips to test off-axis error at local decision changes."""

import time

import cv2
import numpy as np
import torch
from route3_ff_atb import put

from route3_ff_motion.camera_report import R3
from route3_ff_motion.near_balance import DEST, decision, real
from route3_ff_motion.near_mixed import associate
from route3_ff_motion.rack_atb import POLE, REAL, path_specs
from route3_ff_motion.rack_stress import CASES
from route3_ff_motion.rack_video import NEAR_WEIGHTS, THIN_WEIGHTS
from route3_ff_motion.rack_weak import evaluate, profile
from route3_ff_motion.render import restore
from route3_ff_motion.stability import read
from src.ff_near import NearLayer
from src.ff_shutter import ShutterPlate

FOLDER = DEST / "trajectory"


def run(code, nets, plate):
    meta = FOLDER / (code + "-track.json")
    if meta.exists():
        return
    start = time.monotonic()
    real_footage = code in REAL
    if real_footage:
        root, q, f, m, _, _, _ = path_specs(code, "profile")
        images = (cv2.imread(str(root / f"input/{j + 1:05d}.png"))[:, :, ::-1] for j in range(len(q)))
    else:
        images, _, _, q, m, f, _, _ = profile(code)
    history = associate(images, q, m, f, nets["balanced"])
    info = history.summary()
    previous = read(DEST / "local" / (code + ".json"))
    if info["used"]:
        events = iter(range(len(q)))

        def decode(models, raw, track, signed):
            j = next(events)
            # Compare the same frame's local and clip-wide control. The
            # original trained layer and the plate are shared.
            r = decision(models, raw, track, signed, schedule=(history, j))
            # The optional application entry must return the same layer.
            fn = history.predictor(j, models["old"], models["balanced"])
            deployed = fn(raw, track, signed)
            for k in ("opacity", "radius", "sharp"):
                torch.testing.assert_close(getattr(r["tracked"], k), getattr(deployed, k), rtol=0, atol=0)
            return {k: r[k] for k in ("old", "balanced", "thin", "tracked")}

        if real_footage:
            real(code, plate, nets, FOLDER, decoder=decode)
        else:
            evaluate(code, plate, nets, decoder=decode, directory=FOLDER)
        current = read(FOLDER / (code + ".json"))
        for k in ("old", "balanced", "thin"):
            if real_footage:
                a, b = [r["metrics"][k]["temporal"] for r in (previous, current)]
            else:
                a, b = [r["scores"]["near_edge"][k] for r in (previous, current)]
            np.testing.assert_allclose(a, b, rtol=0, atol=0.0001)
    else:
        # There is no affected frame. This path passes the registered
        # primary head straight through; reuse its previous error sums.
        for j in range(len(q)):
            assert history.predictor(j, nets["old"], nets["balanced"]) is nets["old"]
    info.update(n=len(q), seconds=time.monotonic() - start, unchanged=not info["used"])
    put(meta, info)
    print(code, info, flush=True)


@torch.inference_mode()
def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    FOLDER.mkdir(exist_ok=True)
    models = {
        "old": restore(NearLayer(), NEAR_WEIGHTS),
        "balanced": restore(NearLayer(infer_missing=True), THIN_WEIGHTS),
    }
    plate = restore(ShutterPlate(), R3 / "shutter/plates/fit/net.pt")
    for code in CASES + POLE + REAL:
        run(code, models, plate)


if __name__ == "__main__":
    main()
