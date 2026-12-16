"""Cache frozen 720p linear-light controls for paired motion-boundary comparisons."""

import time

import cv2
import numpy as np
import torch
from route3_ff_alpha_score import model
from route3_ff_atb import OUT, ROOT, put
from route3_ff_controlled import RADIUS
from route3_ff_edge_review import EDGE, WINDOWS
from route3_ff_pupil import encode, inputs, render_frame

from src.ff_alpha import distance, predict
from src.ff_small_splat import SmallSplat

RUN = ROOT / "outputs/route3-ff-motion-2026-12-17"
CODES = ["dog", "goat", "swan", "libby"]


def previous(code):
    return {j for a, b, _ in WINDOWS[code] for j in range(a, b + 1)}


def check_frame(code, j, rgb):
    with np.load(EDGE / code / f"{j:02d}.npz") as ref:
        y, x, h, w = ref["box"]
        diff = abs(rgb[y : y + h, x : x + w].astype("f") - ref["hq"])
        return {"mae": float(diff.mean()), "maximum": float(diff.max()), "over_one": int((diff > 1).sum())}


def direct(plain, back, silhouette):
    if silhouette is None:
        return plain
    proposal = silhouette.foreground + silhouette.transmittance * back
    return plain + (proposal - plain) * silhouette.confidence[..., None]


def frame_path(code, j):
    return RUN / "cache" / code / f"{j:03}.npz"


def load(code, j, external=False):
    with np.load(frame_path(code, j)) as d:
        obs = {k: v.astype("f") if v.dtype == np.float16 else v for k, v in d.items()}
    if external:
        obs["external"] = np.load(RUN / "external-fill" / code / f"{j:03}.npy").astype("f")
    return obs


@torch.inference_mode()
def run(codes=CODES, workspace=None):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    fast = SmallSplat(RUN / "kernel")
    head = model()
    t = time.monotonic()
    stats = []
    # Start with the six historical windows. Remaining frames provide broader evaluation.
    for priority in (True, False):
        for code in codes:
            data = (OUT if workspace is None else workspace) / code / "input"
            with np.load(data / "controls.npz") as c:
                q, fd = c["q"], c["focus"]
            folder = RUN / "cache" / code
            folder.mkdir(parents=True, exist_ok=True)
            window = previous(code) if code in WINDOWS else set()
            ids = window if priority else set(range(1, len(q) + 1)) - window
            ids = {j for j in ids if not frame_path(code, j).exists()}
            if not ids:
                continue
            for i, rgb, f, focus, m, matte in inputs(code, ids, workspace=workspace):
                j = i + 1
                lens = float(f["K"][0, 0]) * 0.025 / 1.4
                radius = lens * (1 / f["z"] - 1 / focus)
                raw = cv2.imread(str(data / f"{j:05}.png"))[:, :, ::-1]
                d = distance(m).clip(-120, 120)
                alpha = predict(head, raw, m)
                out = {}
                image, _ = render_frame(
                    rgb, f, focus, m, matte, front_raster=fast, refine_depth=fast.subdivide, exported=out
                )
                plain = out["before_silhouette"].cpu().numpy()
                rear = out["rear_image"].cpu().numpy()
                base = image.cpu().numpy()
                err = np.abs(direct(plain, rear, matte) - base)
                assert err.max() < 2.0e-6, err.max()
                row = {"clip": code, "frame": j, "max": float(err.max())}
                if priority:
                    row["archive"] = check_frame(code, j, encode(image))
                radii = (q[i].astype("f") / 255 - float(fd[i])) * RADIUS
                pack = {
                    "raw": raw,
                    "distance": d,
                    "model": alpha,
                    "plain": plain,
                    "rear": rear,
                    "base": base,
                    "radius": radius,
                    "free": radii,
                    "rear_radius": lens * (1 / f["z2"] - 1 / focus),
                }
                target = frame_path(code, j)
                tmp = target.with_suffix(".part.npz")
                np.savez(tmp, **{k: v.astype("float16") if v.dtype != np.uint8 else v for k, v in pack.items()})
                tmp.replace(target)
                stats.append(row)
                if priority or not len(stats) % 12:
                    print(code, j, len(stats), round(time.monotonic() - t, 1), row, flush=True)
        print("historical" if priority else "full", "complete", flush=True)
    put(
        RUN / "cache" / ("summary.json" if workspace is None else "new-summary.json"),
        {"rows": stats, "seconds": time.monotonic() - t, "calls": fast.calls, "fallbacks": fast.fallbacks},
    )


if __name__ == "__main__":
    run()
