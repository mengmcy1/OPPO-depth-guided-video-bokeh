"""Recheck the optical conventions on real input and a diagnostic frame."""

import cv2
import numpy as np
import torch
from route3_ff_optical_cache import FF, OUT, save_json, setup
from route3_ff_optical_eval import outputs
from route3_ff_temporal import cpu, display
from route3_ff_video import from_cache
from route3_v2data_h2_inputs import hg, jobs, source

from src.c1_bokehme import region_sse
from src.ff_detail import lift
from src.ff_radiance import load_center
from src.ff_splat import build_frame, integrate


@torch.inference_mode()
def run():
    setup(10)
    rows = {}
    for code, root in (("swan", FF / "auto-near"), ("dog", OUT / "dog")):
        _, rgb, pack = next(from_cache(root, 1))
        raw_dir = (
            FF.parents[1]
            / "data/raw/DAVIS-2017/DAVIS/JPEGImages/Full-Resolution"
            / ("blackswan" if code == "swan" else "dog")
        )
        raw = cv2.imread(str(min(raw_dir.glob("*.jpg"))))
        crop = (0, 112, 512, 288)
        size = (1280, 720)
        sensor, x = lift(raw, rgb, pack, crop, size)
        a, b, w, h = crop
        q = np.array([[0.01, 0.05, 1.0], [0.0, 0.0, 1.0], [-0.15, -0.1, 1.0]])
        uv = q @ pack["K"].T
        expected = (uv[:, :2] - [a, b]) * np.array([size[0] / w, size[1] / h])
        error = float(np.max(abs(expected - (q @ x["K"].T)[:, :2])))
        assert error < 1.0e-3
        assert (x["z2"] >= x["z"]).all()
        tensors = [torch.as_tensor(v, device="cuda") for v in (sensor, x["K"], x["z"], x["z2"], x["rear"])]
        frame = build_frame(*tensors, x["tears"])
        z = integrate(frame, 2.0, float("inf"), 1, diagnostics=True)
        stats = {
            k: region_sse(display(cpu(z[k])), display(sensor), np.ones(sensor.shape[:2], bool))["psnr"]
            for k in ["layers", "visible"]
        }
        assert stats["visible"] >= 50 and stats["layers"] >= 60 and torch.equal(z["layers"], z["plate"])
        rows[code] = dict(**stats, projection_px=error, points=[len(frame.front.means), len(frame.rear.means)])
        del frame
    _, name, f, *_ = jobs()[0]
    base = hg.array(source(name, f, "E1"))
    pred = hg.array(FF / "evaluation-v3" / name / f"f{f:03d}" / "layers.npz")
    frame = build_frame(
        *(
            torch.as_tensor(v, device="cuda")
            for v in (base["rgb"], base["K"], pred["front"], pred["rear"], pred["color"].transpose(1, 2, 0))
        ),
        base["tear"],
    )
    prob = frame.K.new_tensor(pred["prob"])
    gates = {
        "global": load_center(OUT / "center/global.pt"),
        "conditional": load_center(OUT / "sharp/conditional.pt"),
    }
    scan = []
    for power in (0.0, 0.001, 0.01, 0.05, 0.25, 0.5, 1.0):
        stop = 1.4 / power if power else float("inf")
        ims, _, _ = outputs(frame, prob, 1.5, stop, gates, 64, visibility=True)
        delta = {
            k: float((img - ims["layers"]).abs().max()) for k, img in ims.items() if k not in ("pin", "plate")
        }
        if power == 0:
            assert not any(delta.values())
        scan.append({"pupil_fraction": power, "max_linear_change": delta})
    rows["scan"] = scan
    save_json(OUT / "checks.json", rows)
    print(rows, flush=True)


if __name__ == "__main__":
    run()
