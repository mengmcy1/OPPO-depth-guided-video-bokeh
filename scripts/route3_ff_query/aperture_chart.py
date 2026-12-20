"""External, deterministic two-plane calibration for the ATB motion control.

This produces a single integer K without opening any developer images,
their indicated trajectories, regional labels, predictions or scores.
A separate, opt-in camera mode transfers this K to all 48 clips.
"""

import argparse
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_optics.data import dump

from src.ff_disparity import RADIUS
from src.ff_motion import byte, linear
from src.ff_rack import pull_curve

from .inputs import DEST
from .stats import read

ROOT = DEST / "aperture-chart"
CANDIDATES = (8, 12, 16, 20, 24, 28, 32)
FRAMES = (2, 12, 22)
SEED = 1220


def pattern():
    # Identical multi-frequency patterns on the two halves, one in
    # front at left and one in the background at right.
    rng = np.random.default_rng(SEED)
    raw = np.zeros((720, 640, 3), "f")
    for scale, gain in [(1, 0.09), (3, 0.13), (8, 0.16), (22, 0.22), (53, 0.29)]:
        layer = rng.standard_normal((int(np.ceil(720 / scale)), int(np.ceil(640 / scale)), 1)).astype("f")
        layer = np.repeat(layer, 3, axis=2)
        layer += 0.15 * rng.standard_normal(layer.shape).astype("f")
        raw += gain * cv2.resize(layer, (640, 720), interpolation=cv2.INTER_CUBIC)
    image = byte(0.5 + 0.43 * np.tanh(1.9 * raw))
    return np.tile(image, (1, 2, 1))


def setup():
    from route3_ff_motion.scene import disk_kernel

    from .blur_strength import RADII, sample_area

    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / "pattern.png"
    source = pattern()
    if path.is_file():
        np.testing.assert_array_equal(source, cv2.imread(str(path))[:, :, ::-1])
    elif not cv2.imwrite(str(path), source[:, :, ::-1]):
        raise OSError(path)
    points = np.random.default_rng(SEED + 1).integers([40, 40], [530, 469], size=(4096, 2))
    points = np.concatenate([points, points + [0, 512]])
    pixels = points[:, None] + np.array([[0, 0], [3, 0], [0, 3]])[None]
    raw = linear(source.astype("f") / 255)
    templates = np.stack(
        [
            sample_area(
                cv2.filter2D(raw, -1, disk_kernel(float(r)), borderType=cv2.BORDER_REPLICATE), pixels
            )
            for r in RADII
        ]
    )
    # Offset by 512 output pixels should preserve both textures exactly.
    np.testing.assert_array_equal(templates[:, :4096], templates[:, 4096:])
    with (ROOT / "templates.npz").open("xb") as f:
        np.savez(f, radii=RADII * 0.8, points=pixels, templates=templates)


@torch.inference_mode()
def render():
    import route3_v2data_baseline_dev3_video as video
    from route3_v2data_bokeh_dev15 import configure_gpu

    rev = subprocess.check_output(["git", "-C", str(video.REPO), "rev-parse", "HEAD"], text=True).strip()
    if rev != video.FROZEN["author_commit"]:
        raise ValueError(rev)
    configure_gpu(30)
    pipe = video.get_pipeline()
    far = (1 - 8.0 / RADIUS) * 0.5
    near = 1 - far
    q = np.full((25, 720, 1280), round(255 * far), "uint8")
    q[:, :, :640] = round(255 * near)
    focus, position = pull_curve(np.full(25, near), far, 5, 21)
    np.testing.assert_allclose(position[list(FRAMES)], [0, 0.5, 1])
    source = ROOT / "pattern.png"
    for k in CANDIDATES:
        path = ROOT / f"sample-{k}.npy"
        if path.exists():
            continue
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            torch.manual_seed(0)
            arr, _ = video.run_clip(
                pipe, Path(folder), [source] * 25, q, focus, [float(k)] * 25, 4, 2, range(1, 26)
            )
        frames = np.stack([arr[j + 1] for j in FRAMES])
        with path.open("xb") as f:
            np.save(f, frames)
        print("charted", k, flush=True)


def choose():
    with np.load(ROOT / "templates.npz") as inp:
        xy = inp["points"]
        y, x = xy.transpose(2, 0, 1)
        ref = inp["templates"].astype("f")
        radii = inp["radii"]
    goals = np.array([[0, 6.4], [3.2, 3.2], [6.4, 0]])
    fits = {}
    for k in CANDIDATES:
        raw = np.load(ROOT / f"sample-{k}.npy")
        result = []
        for pic in raw:
            residual = (ref - pic[y, x][None]).reshape(len(radii), 2, 4096, 3, 3)
            contrast = residual[:, :, :, 1:] - residual[:, :, :, :1]
            axes = (2, 3, 4)
            idx = (contrast**2).mean(axis=axes).argmin(0)
            result.append(radii[idx])
        radii_fit = np.stack(result)
        fits[k] = {"radii": radii_fit.tolist(), "rmse": float(np.mean((radii_fit - goals) ** 2) ** 0.5)}
    choice = min(CANDIDATES, key=lambda k: (fits[k]["rmse"], abs(k - 16), k))
    summary = {
        "seed": SEED,
        "frames": [k + 1 for k in FRAMES],
        "K": choice,
        "candidates": fits,
        "target": goals.tolist(),
        "protocol": "One fixed artificial chart, two identical textures at the two normalized endpoints. Contrast fit over 4096 locations per plane, 0.4px bins. Minimize six-value RMSE. Prefer closest to 16 on ties.",
    }
    dump(ROOT / "choice.json", summary)
    print(summary)


def evaluate():
    from .blur_strength import measure
    from .more import specs
    from .stats import video_rows, video_summary
    from .tables import numeric, write_csv

    k = read(ROOT / "choice.json")["K"]
    source = video_rows(["more"] + (["chart-ATB"] if k != 16 else []))
    key = "ATB-chart-vda" if k != 16 else "ATB-vda"
    arms = {
        "ATB-16": source["ATB-vda"],
        "ATB-chart": source[key],
        "original": source["auto"],
        "query": source["mv"],
    }
    summary = video_summary(
        arms, comparisons=[("ATB-chart", "ATB-16"), ("query", "ATB-chart"), ("original", "ATB-chart")]
    )
    with ThreadPoolExecutor(4) as pool:
        items = [row for seq in pool.map(lambda v: measure(v, [key]), specs()) for row in seq]
    values = []
    radii = {}
    for j in FRAMES:
        for z in ("subject", "background"):
            rows = [r for r in items if r["zone"] == z and r["frame"] == j + 1]
            val = np.array([r["scores"][key]["contrast"] for r in rows])
            radii[z + "_" + str(j + 1)] = {
                "median": float(np.median(val)),
                "mae": float(np.mean(abs(val - rows[0]["expected"]))),
            }
            for row in rows:
                d = row["scores"][key]
                q = source[key][row["clip"]]["mean"]
                values.append(
                    [
                        row["clip"],
                        k,
                        j + 1,
                        z,
                        numeric(row["expected"]),
                        numeric(d["contrast"]),
                        numeric(d["rgb"]),
                        *[numeric(q[t]) for t in ("PSNR", "SSIM", "LPIPS", "FD", "RM")],
                    ]
                )
    write_csv(
        "ATB-calibration.csv",
        [
            "片段",
            "标定K",
            "帧号",
            "区域",
            "目标半径px",
            "对比度半径px",
            "RGB半径px",
            "片段PSNR",
            "片段SSIM",
            "片段LPIPS",
            "片段FD",
            "片段RM",
        ],
        values,
    )
    dump(
        DEST / "statistics/aperture-chart.json",
        {"chart": read(ROOT / "choice.json"), "scores": summary, "radius": radii},
    )
    print(k, radii, summary["metrics"]["ATB-chart"]["mean"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=["setup", "render", "choose", "evaluate"])
    args = p.parse_args()
    cv2.setNumThreads(1)
    {"setup": setup, "render": render, "choose": choose, "evaluate": evaluate}[args.job]()
