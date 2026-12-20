"""Aperture-selection lab. Images are previews, errors use uncompressed light.

The two exported GS files are reloaded without running either GS predictor.
Only the independently learned two-dimensional control still needs inference.
Each residual Gram matrix makes linear RGB RMSE available for an arbitrary
subset of the 16 observations, without shipping any labels to the model.
"""

import argparse
import base64
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_optics.data import OUT, dump, split
from route3_ff_optics.train import Data

from src.ff_gs_scene import LocalGS

from .inputs import DEST
from .pupil_capture import FRAMES, HERE
from .pupil_eval import CASES, camera, labels, preview, render_views
from .replay import SCENES, rgb
from .static import Arms
from .stats import read

TARGETS = (91, 285)
ORDER = ("truth", "base", "push_joint", "coherent")
LENS = HERE / "interactive"


def gram_matrices(values, target, edge):
    residual = (values - target).detach().cpu().numpy().reshape(16, 3, -1)
    edge = edge.detach().cpu().numpy().ravel()
    stats = {}
    for name, subset in [("image", residual), ("edge", residual[:, :, edge])]:
        flat = subset.reshape(16, -1).astype("d")
        gram = flat @ flat.T / flat.shape[1]
        np.testing.assert_allclose(gram.mean(), np.square(flat.mean(axis=0)).mean(), atol=1.0e-14)
        if not np.isfinite(gram).all():
            raise ValueError("Invalid colour residuals")
        stats[name] = gram.round(14).ravel().tolist()
    return stats


@torch.inference_mode()
def capture():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    ctrl = Arms(["push_joint"])
    for number in TARGETS:
        name = next(k for k in split()[1] if k.startswith(f"training-{number:03}-"))
        root = LENS / str(number)
        if (root / "index.json").is_file():
            continue
        folder = DEST / "lens" / str(number)
        model = [LocalGS.load(folder / f"{key}.npz") for key in ("base", "query")]
        entry = Data(name)
        batch = entry.crop()
        src = batch[0][:, :5].contiguous()
        edge = batch[1][3] > 0
        _, other, op = next(ctrl.predict(name, src))
        if op["base_mode"] != "push":
            raise ValueError(op)
        disk, _ = labels(name, src.device)
        sensor = src[0, :3].permute(1, 2, 0).cpu().numpy()
        for item in model:
            np.testing.assert_array_equal(rgb(item.render(disk[:1] * 0, 0)), sensor)
        q = read(FRAMES / name / "ready.json")
        np.testing.assert_allclose(disk.cpu().numpy(), q["pupil"], atol=2e-6)
        output = {
            "name": name,
            "title": SCENES[number],
            "points": q["pupil"],
            "conditions": [],
            "edge_pixels": int(edge.sum()),
        }
        root.mkdir(parents=True, exist_ok=True)
        with np.load(HERE / "examples" / (name + ".npz")) as verified:
            for j, (tag, command) in enumerate(zip(CASES, camera(batch), strict=True)):
                reference = np.load(FRAMES / name / (tag + ".npy"))
                y = torch.from_numpy(reference).to(disk.device).permute(0, 3, 1, 2).float()
                projection = [
                    item.render(disk * command[1], float(command[0]), per_ray=True) for item in model
                ]
                b = render_views(other, "push", command, disk)[0]
                row = {
                    "tag": tag,
                    "camera": command.tolist(),
                    "stop": q["methods"][j]["stop"],
                    "focus_m": q["methods"][j]["focus_m"],
                    "grams": {},
                    "max_rgb_error": {},
                }
                for k, value in zip(ORDER, [y, projection[0], b, projection[1]], strict=True):
                    if not torch.isfinite(value).all():
                        raise ValueError(k)
                    diff = abs(preview(value, disk).astype(np.int16) - verified[k][j])
                    if diff.max() > 1 or diff.mean() > 1.0e-4:
                        raise ValueError((k, tag, diff.max(), diff.mean()))
                    row["max_rgb_error"][k] = int(diff.max())
                    if k != "truth":
                        row["grams"][k] = gram_matrices(value, y, edge)
                    views = torch.stack([torch.from_numpy(rgb(a)) for a in value]).numpy()
                    p = root / f"{tag}-{k}.npy"
                    if p.exists():
                        np.testing.assert_array_equal(np.load(p), views)
                    else:
                        with p.open("xb") as f:
                            np.save(f, views, allow_pickle=False)
                output["conditions"].append(row)
                print(number, tag, row["max_rgb_error"], flush=True)
        dump(root / "index.json", output)


def encode(image):
    ok, b = cv2.imencode(".webp", image[:, :, ::-1], [cv2.IMWRITE_WEBP_QUALITY, 101])
    if not ok:
        raise ValueError("WebP unavailable")
    np.testing.assert_array_equal(cv2.imdecode(b, cv2.IMREAD_COLOR)[:, :, ::-1], image)
    return base64.b64encode(b).decode("ascii")


def detail_box(root, index, width=160):
    """One window for all lenses and engines. Only used for visual review."""
    with np.load(HERE / "examples" / (index["name"] + ".npz")) as frames:
        images = frames["truth"][1]  # Far, f/1.4
        signal = np.abs(images[1].astype("f") - images[2]).mean(0)
    integral = cv2.integral(signal)
    response = (
        integral[width:, width:]
        + integral[:-width, :-width]
        - integral[width:, :-width]
        - integral[:-width, width:]
    )
    y, x = (int(i) for i in np.unravel_index(response.argmax(), response.shape))
    if not (root / "far-truth.npy").is_file() or signal.shape != (512, 512):
        raise ValueError(index["name"])
    return x, y, width


def publish(detail=False):
    cv2.setNumThreads(1)
    assets = []
    with ThreadPoolExecutor(6) as pool:
        for number in TARGETS:
            root = LENS / str(number)
            index = read(root / "index.json")
            inputs = np.load(OUT / "batch" / index["name"] / "x.npy", mmap_mode="r")
            win = np.s_[:, :]
            if detail:
                x0, y0, size = detail_box(root, index)
                win = np.s_[y0 : y0 + size, x0 : x0 + size]
                index["detail"] = [x0, y0, size]
                index["overview"] = encode(
                    cv2.resize(inputs[:, :, :3], (192, 192), interpolation=cv2.INTER_AREA)
                )
            index["pin"] = encode(inputs[win][:, :, :3])
            for row in index["conditions"]:
                row["pictures"] = []
                for key in ORDER:
                    x = np.load(root / (row["tag"] + "-" + key + ".npy"), mmap_mode="r")
                    row["pictures"].append(list(pool.map(encode, x[(slice(None), *win)])))
            assets.append(index)
            print(number, flush=True)
    template = Path(__file__).with_name("pupil_lab.html").read_text()
    assert template.count("__PUPIL_LAB__") == 1
    text = json.dumps(assets, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    path = DEST / "lens" / ("detail.html" if detail else "experiment.html")
    with path.open("x") as f:
        f.write(template.replace("__PUPIL_LAB__", text))
    print(path.name, path.stat().st_size, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=("capture", "publish", "detail"))
    args = p.parse_args()
    if args.job == "capture":
        capture()
    else:
        publish(detail=args.job == "detail")
