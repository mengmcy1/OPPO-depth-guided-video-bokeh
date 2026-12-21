"""Fixed follow-up: full synthetic videos with exposure-integrated references.

Sixteen development animals, one background each. No novel subject is drawn
from the closed test partition. Plane motion and pupil size are determined
before tracking or depth estimation. The virtual pole remains static so
the subject's shutter integration commutes with near-pole aperture sampling.
"""

import json
import math
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from route3_ff_alpha_data import RUN as MASKS
from route3_ff_atb import ROOT, put

from route3_ff_motion.cache import RUN
from route3_ff_motion.scene import KINDS, blocked, expose, manifest, shift
from src.ff_motion import byte, linear, srgb

MOVIE = RUN / "movies"
N = 11
W, H = 1280, 720
KEYS = [f"sequence-{i:02d}" for i in range(16)]
STRENGTHS = (4.0, 7.0, 10.0, 13.0)
MOVIE_SEED = 241217


def plan():
    fg, bg = manifest()
    rng = np.random.default_rng(MOVIE_SEED)
    candidates = []
    for row in fg["dev"]:
        a = np.load(MASKS / "guides/dev" / (row["asset_id"] + ".npy"))[..., 4]
        y, x = np.nonzero(a >= 128)
        if min(x.min(), y.min(), a.shape[0] - 1 - y.max(), a.shape[1] - 1 - x.max()) > 8:
            candidates.append(row)
    assert len(candidates) >= 16
    # Use development backgrounds outside the single-frame optical study.
    used = {v["bg"] for v in json.loads((RUN / "shutter/dev/index.json").read_text())}
    backgrounds = [x for x in bg["dev"] if x["asset_id"] not in used]
    rng.shuffle(candidates)
    rng.shuffle(backgrounds)
    records = []
    for i, name in enumerate(KEYS):
        kind = KINDS[i % 4]
        sign = (-1) ** (i // 4)
        velocity = (sign * (2.0, 28.0, 7.0, 22.0)[i % 4], (-1.0) ** (i % 3) * 1.5)
        vb = ((-1) ** (i // 4 + 1) * 22.0, 5.0) if kind == "pan" else (0.0, 0.0)
        records.append(
            {
                "code": name,
                "fg": candidates[i]["asset_id"],
                "bg": backgrounds[i]["asset_id"],
                "kind": kind,
                "velocity": velocity,
                "bg_velocity": vb,
                "fraction": 0.55,
                "k": STRENGTHS[(i % 4 + i // 4) % 4],
                "ro": 8.0 if kind == "occluder" else 0.0,
                "pole_x": float(W * 0.5 + sign * 53),
                "height": int(rng.integers(420, 580)),
                "seed": MOVIE_SEED + i,
            }
        )
    return records


def load_assets(row, *, root=ROOT, library=None):
    rng = np.random.default_rng(row["seed"])
    fg, bg = manifest() if library is None else library
    animal = next(x for x in fg["dev"] if x["asset_id"] == row["fg"])
    source = next(x for x in bg["dev"] if x["asset_id"] == row["bg"])
    alpha = cv2.imread(str(root / animal["alpha_original"]), 0).astype("f") / 255
    rgb = linear(cv2.imread(str(root / animal["foreground_original"]))[:, :, ::-1].astype("f") / 255)
    y, x = np.where(alpha > 0.02)
    sl = np.s_[max(0, y.min() - 4) : y.max() + 5, max(0, x.min() - 4) : x.max() + 5]
    moment = np.dstack((rgb * alpha[..., None], alpha))[sl]
    h, w = moment.shape[:2]
    size = min(row["height"] / h, 860 / w)
    sprite = cv2.resize(moment, (round(w * size), round(h * size)), interpolation=cv2.INTER_AREA)
    h, w = sprite.shape[:2]
    y, x = (H - h) // 2, (W - w) // 2
    fg = np.zeros((H, W, 4), "f")
    fg[y : y + h, x : x + w] = sprite
    # Extra canvas for the camera pan, no replicated border crossing the evaluation frame.
    image = cv2.imread(str(root / source["path"]))[:, :, ::-1]
    h, w = image.shape[:2]
    r = max((W + 384) / w, (H + 160) / h)
    big = cv2.resize(
        image, (math.ceil(w * r), math.ceil(h * r)), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_CUBIC
    )
    y, x = (big.shape[0] - H) // 2, (big.shape[1] - W) // 2
    canvas = linear(big[y - 80 : y + H + 80, x - 192 : x + W + 192].astype("f") / 255)
    pole = None
    if row["ro"]:
        yy, xx = np.indices((H, W), dtype="f")
        axis = (xx - row["pole_x"]) + 0.04 * (yy - H / 2)
        a = (14.5 - abs(axis)).clip(0, 1)
        colour = linear(rng.uniform(0.10, 0.95, (1, 1, 3)).astype("f"))
        tone = 0.64 + 0.26 * np.cos(axis / 10)
        pole = np.dstack((colour * (a * tone)[..., None], a))
    return fg, canvas, pole


def render_frame(row, t, assets):
    fg, canvas, pole = assets
    df = np.array(row["velocity"])
    db = np.array(row["bg_velocity"])
    dt = t - (N - 1) / 2
    subject = shift(fg, df, dt)
    bg = shift(canvas, db, dt)[80 : 80 + H, 192 : 192 + W].copy()
    k = row["k"]
    raw, truth, mean = expose(subject, bg, df * row["fraction"], db * row["fraction"], k)
    occ = np.zeros((H, W), "f")
    if pole is not None:
        occ = pole[..., 3]
        raw = pole[..., :3] + (1 - occ[..., None]) * raw
        # Full correlated integration only where pole rays can hit it.
        left = int(row["pole_x"]) - 96
        sub = np.s_[:, left : left + 192]
        aperture = blocked(
            mean[sub][..., :3], 1 - mean[sub][..., 3:], bg[sub], k, pole[sub], row["ro"], samples=384
        )
        center = np.s_[:, left + 32 : left + 160]
        truth[center] = aperture[:, 32:-32]
    occ_alpha = mean[..., 3] * (1 - occ)
    label = np.where(occ > 0.5, 2, subject[..., 3] >= 0.5).astype("uint8")
    return byte(srgb(raw)), byte(srgb(truth)), occ_alpha, label


def make(row):
    path = MOVIE / row["code"]
    if (path / "scene.json").exists():
        return
    folder = path / "frames"
    folder.mkdir(parents=True, exist_ok=True)
    assets = load_assets(row)
    for j in range(N):
        output = folder / f"{j:03d}.npz"
        if output.exists():
            continue
        rgb, ref, a, ids = render_frame(row, j, assets)
        assert np.isfinite(a).all() and rgb.shape == (H, W, 3)
        if j == 0:
            d = cv2.distanceTransform((a > 0.8).astype("uint8"), cv2.DIST_L2, 5)
            assert d.max() > 0
            row["click"] = list(map(int, np.unravel_index(d.argmax(), d.shape)[::-1]))
        tmp = output.with_suffix(".tmp.npz")
        np.savez(tmp, raw=rgb, ref=ref, subject=a.astype("float16"), ids=ids)
        tmp.replace(output)
    if "click" not in row:
        with np.load(folder / "000.npz") as initial:
            d = cv2.distanceTransform((initial["subject"] > 0.8).astype("uint8"), cv2.DIST_L2, 5)
        row["click"] = list(map(int, np.unravel_index(d.argmax(), d.shape)[::-1]))
    put(path / "scene.json", row)
    print(row["code"], row["kind"], row["k"], row["click"], flush=True)


def generate():
    MOVIE.mkdir(exist_ok=True)
    path = MOVIE / "plan.json"
    if not path.exists():
        put(path, plan())
    rows = json.loads(path.read_text())
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(make, rows))


if __name__ == "__main__":
    generate()
