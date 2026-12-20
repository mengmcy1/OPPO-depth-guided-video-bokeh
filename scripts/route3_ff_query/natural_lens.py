"""Reuse four ordinary-video predictions without rerunning any predictor.

Lens motion is shown on the same frame. The visual examples never enter a
model decision. JPEG sources are used only in the pinhole comparison.
"""

import argparse
import base64
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_optics.data import dump

from src.ff_disparity import RADIUS
from src.ff_gs_scene import LocalGS
from src.ff_optical_gs import display
from src.ff_rack import background_plane

from .davis import RUN, SOURCE
from .inputs import DEST
from .replay import aperture
from .stats import read

ROOT = DEST / "lens/real"
INDEX = 12
DEMOS = {"blackswan": "天鹅", "goat": "山羊", "dog": "跑犬", "libby": "隔栏奔跑"}
LEVELS = (0.5, 1.0, 1.5)
COUNT = 17


def store(path, picture):
    if path.is_file():
        np.testing.assert_array_equal(cv2.imread(str(path), cv2.IMREAD_UNCHANGED), picture)
    elif not cv2.imwrite(str(path), picture, [cv2.IMWRITE_PNG_COMPRESSION, 2]):
        raise OSError(path)


def save_snapshot(prediction, name, focus, disparity, masks):
    far, _ = background_plane(disparity, focus, masks)
    separation = float(focus[INDEX] - far)
    if not 0 < separation <= 1:
        raise ValueError((name, separation))
    scene = LocalGS.encode(prediction, filtered=True)
    root = ROOT / name
    root.mkdir(exist_ok=True, parents=True)
    path = root / "scene.npz"
    if not path.exists():
        scene.store(path)
    else:
        old = LocalGS.load(path)
        for key in ("front", "rear", "blocker"):
            x, y = getattr(scene, key), getattr(old, key)
            if x is None:
                assert y is None
            else:
                for k, v in vars(x).items():
                    torch.testing.assert_close(v, getattr(y, k))
    height, width = scene.front.disparity.shape

    def scaled(im):
        return cv2.resize(im, (width, height), interpolation=cv2.INTER_NEAREST_EXACT)

    store(root / "depth.png", scaled(disparity[INDEX]))
    store(root / "track.png", scaled(masks[INDEX].astype("uint8") * 255))
    meta = {
        "name": name,
        "frame": INDEX + 1,
        "dimensions": [width, height],
        "layers": 2 + int(scene.blocker is not None),
        "anchor": float(focus[INDEX]),
        "far": far,
        "focus_start": 1.0,
        "focus_end": 1.0 - separation,
        "unit_radius": float(RADIUS * 0.8),
        "separation_px": separation * float(RADIUS * 0.8),
        "samples": 32,
        "focal_steps": COUNT,
        "levels": list(LEVELS),
        "gaussians": (2 + int(scene.blocker is not None)) * height * width,
    }
    dest = root / "camera.json"
    if dest.exists():
        assert read(dest) == meta
    else:
        dump(dest, meta)


def bgr(tensor):
    return (display(tensor) * 255 + 0.5).byte().permute(1, 2, 0).cpu().numpy()[:, :, ::-1].copy()


@torch.inference_mode()
def replay():
    start = time.monotonic()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    unit = aperture(1.0, 32)
    info = {}
    for name in DEMOS:
        folder = ROOT / name
        data = read(folder / "camera.json")
        if (folder / "verified.json").is_file():
            info[name] = read(folder / "verified.json")
            continue
        scene = LocalGS.load(folder / "scene.npz")
        saved = RUN / "renders" / "autoQuery" / name
        if not scene.filtered or read(saved / "complete.json")["focus"][INDEX] != data["anchor"]:
            raise ValueError(name)
        original = cv2.imread(str(SOURCE / "eval" / name / "rgb" / f"{INDEX:05}.jpg"))
        expected = cv2.resize(original, tuple(data["dimensions"]), interpolation=cv2.INTER_LINEAR)
        pin = bgr(scene.render(unit[:1] * 0, 1.0, radius=0.0))
        np.testing.assert_array_equal(pin, expected)
        store(folder / "pin.png", pin)
        store(
            folder / "opacity.png",
            (scene.front.texture[3] * 255).round().clamp(0, 255).byte().cpu().numpy(),
        )
        store(folder / "backing.png", bgr(scene.rear.texture))
        f0 = data["focus_start"]
        f1 = data["focus_end"]
        panel = folder / "images"
        panel.mkdir(exist_ok=True)
        check = None
        with ThreadPoolExecutor(3) as pool:
            pending = []
            for a, level in enumerate(LEVELS):
                radius = level * data["unit_radius"]
                for i, focus in enumerate(np.linspace(f0, f1, COUNT)):
                    render = scene.render(unit * radius, focus, radius=radius)
                    if render.shape != (3, 576, 1024) or not torch.isfinite(render).all():
                        raise ValueError((name, a, i))
                    image = bgr(render)
                    if i == 0 and level == 1.0:
                        actual = cv2.imread(str(saved / f"{INDEX:05}.png"))
                        diff = cv2.absdiff(actual, image)
                        check = {"max": int(diff.max()), "mean": float(diff.mean())}
                        if diff.max() > 1 or diff.mean() > 1.0e-4:
                            raise ValueError((name, "unmatched reprojection", check))
                    pending.append(pool.submit(store, panel / f"{a}-{i:02}.png", image))
                    if len(pending) > 5:
                        pending.pop(0).result()
            for task in pending:
                task.result()
        assert check is not None
        info[name] = {
            **data,
            "pinhole_max": 0,
            "normal": check,
            "npz_bytes": (folder / "scene.npz").stat().st_size,
        }
        dump(folder / "verified.json", info[name])
        print(name, check, round(time.monotonic() - start, 2), flush=True)
    output = DEST / "statistics/real-lens.json"
    if output.is_file():
        assert read(output) == info
    else:
        dump(output, info)


def embed(path):
    x = cv2.imread(str(path))
    if x.shape != (576, 1024, 3):
        raise ValueError(path)
    ok, buf = cv2.imencode(".webp", x, [cv2.IMWRITE_WEBP_QUALITY, 90])
    if not ok:
        raise ValueError(path)
    return base64.b64encode(buf).decode("ascii")


def build():
    cv2.setNumThreads(1)
    pictures = []
    with ThreadPoolExecutor(4) as pool:
        for name, title in DEMOS.items():
            folder = ROOT / name
            info = read(folder / "verified.json")
            extras = {
                key: embed(folder / (key + ".png"))
                for key in ("depth", "track", "opacity", "backing", "pin")
            }
            frames = [
                folder / "images" / f"{a}-{i:02}.png" for a in range(len(LEVELS)) for i in range(COUNT)
            ]
            pictures.append(dict(**info, tag=title, extra=extras, views=list(pool.map(embed, frames))))
    template = Path(__file__).with_suffix(".html").read_text()
    assert template.count("__STILLS__") == 1
    fn = ROOT.parent / "natural.html"
    payload = json.dumps(pictures, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    with fn.open("x") as f:
        f.write(template.replace("__STILLS__", payload))
    print(len(pictures), len(frames), fn.stat().st_size)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("phase", choices=("render", "page"))
    args = cli.parse_args()
    if args.phase == "render":
        replay()
    else:
        build()
