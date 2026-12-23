"""Export matched sub-aperture views, not image warps.

Scenes include every geometry category, with two multi-layer cases at
very different strengths. Store just seed 1217 for interactive inspection.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_optical_gs import display

from . import data as queries
from . import pupil_eval
from .angular_eval import fitted, load_runs
from .static_width import LOCATIONS, parser, ray_ground, setup, train
from .static_width_gallery import CATEGORIES
from .surface_summary import once

NUMBERS = ("041", "091", "121", "162", "203", "255", "295")
METHODS = ("camera", "visible", "ray", "both", "relative_rgb", "tent_native")


def save_image(path, image):
    if image.ndim == 3:
        image = image[:, :, ::-1]
    if path.exists():
        flag = 1 if image.ndim == 3 else 0
        np.testing.assert_array_equal(image, cv2.imread(str(path), flag))
        return
    if image.ndim == 3:
        ok, b = cv2.imencode(".webp", image, [cv2.IMWRITE_WEBP_QUALITY, 101])
    else:
        ok, b = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise OSError(path)
    with path.open("xb") as fp:
        fp.write(b.tobytes())


def pictures(pixels, channel=True):
    values = torch.cat([pixels, pixels.mean(0, keepdim=True)], 0)
    if channel:
        values = display(values).movedim(1, -1)
    return (values * 255.0).round().clamp(0, 255).byte().cpu().numpy()


def measure(rgb, alpha, truth, regions):
    error = (display(rgb) - display(truth)).square().mean(1)
    result = {}
    for tag in ("observed_rear", "foreground_ob"):
        mask = regions[tag]
        wrong = alpha if tag == "observed_rear" else 1.0 - alpha

        def extend(v):
            x = v.double().sum((1, 2))
            return torch.cat([x, x.sum()[None]])

        n, e, w = map(extend, (mask, error * mask, wrong * mask))
        result[tag] = [
            [int(c), round(float(-10 * np.log10(max(1.0e-15, q / c))), 3), round(float(z / c), 5)]
            if c
            else [0, None, None]
            for c, q, z in zip(n.tolist(), e.tolist(), w.tolist())
        ]
    return result


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    _, names = setup(args)
    queries.DEST = args.banks
    models = load_runs(args, 1217, METHODS)
    picked = {n.split("-")[1]: n for n in names}
    summary = {}
    disk = None
    for code in NUMBERS:
        k = picked[code]
        item = train.Data(k)
        batch = item.crop()
        sensor = batch[0][:, :5].contiguous()
        scenes = fitted(models, k, sensor)
        disk = pupil_eval.labels(k, "cuda")[0]
        targets = ray_ground(args, item, disk, k)
        folder = args.site / code
        folder.mkdir(parents=True, exist_ok=True)
        info = dict(category=CATEGORIES[item.meta["category"]], radius=item.meta["strength"])
        save_image(folder / "input.webp", sensor[0, :3].movedim(0, -1).cpu().numpy())
        for i, lens in enumerate(LOCATIONS):
            _, recover, labels, truth = targets[i]
            root = folder / lens
            root.mkdir(exist_ok=True)
            if (root / "values.json").exists():
                info[lens] = json.loads((root / "values.json").read_text())
                continue
            with ThreadPoolExecutor(4) as pool:
                futures = []

                def store(tag, suffix, fields):
                    for j, im in enumerate(fields):
                        futures.append(pool.submit(save_image, root / f"{tag}-{j:02}.{suffix}", im))

                store("truth", "webp", pictures(truth))
                _, ly = pupil_eval.labels(k, "cuda")
                fore, valid, _ = ly[i]
                store("truth", "png", pictures(torch.where(valid, fore.float(), 0.5), False))
                store("reveal", "png", pictures(labels["observed_rear"].float(), False))
                result = {}
                for m, (value, method) in scenes.items():
                    rays, opacity = pupil_eval.render_views(value, method, batch[3][2 * i], disk)
                    result[m] = measure(rays, opacity, truth, labels)
                    store(m, "webp", pictures(rays))
                    store(m, "png", pictures(opacity, False))
                n = cv2.boxFilter(recover.astype("f"), -1, (112, 112), normalize=False)
                y, x = np.unravel_index(int(n[56:-56, 56:-56].argmax()), n[56:-56, 56:-56].shape)
                result["center"] = [int(x) + 56, int(y) + 56]
                for f in futures:
                    f.result()
            info[lens] = result
            once(root / "values.json", json.dumps(result, allow_nan=False, separators=(",", ":")))
        summary[code] = info
        print(code, flush=True)
    msg = json.dumps(
        dict(scenes=summary, points=disk.tolist()), ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    once(args.site / "data.json", msg)
    if not args.images_only:
        once(
            args.site / "index.html", Path(__file__).with_suffix(".html").read_text().replace("__DATA__", msg)
        )


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--site", type=Path, required=True)
    cli.add_argument("--images-only", action="store_true")
    run(cli.parse_args())
