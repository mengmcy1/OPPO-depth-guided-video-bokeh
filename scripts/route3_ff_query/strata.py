"""Transfer from discrete training scenes to videos with estimated depth and SAM2.

Prepare from inputs only. The renderer encodes the observed scene and queries
the four other times before projecting it at the requested pupil. No frame
or camera parameter is chosen using any evaluation output.
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from route3_ff_motion.rack_atb import REAL
from route3_ff_motion.rack_probe import measure, resize, stats
from route3_ff_optics.data import dump
from route3_ff_optics.motion import read_rgb

from src.ff_disparity import RADIUS
from src.ff_optical_gs import display
from src.ff_ordered_query import render_stack
from src.ff_ordered_video import stratify
from src.ff_quadrature import pupil

from .inputs import DEST, save
from .metrics import CODES
from .more_inputs import codes
from .planes import estimate
from .project import preview, restore
from .transfer import Video, dest, label


def sensor(video):
    return np.stack([resize(read_rgb(video.folder, i)) for i in range(len(video.t))])


def spec(code, prior, binary):
    return DEST / "estimated" / prior / ("two" if binary else "adaptive") / code


def prepare(group, prior, binary):
    path = spec(group, prior, binary)
    if (path / "info.json").is_file():
        return
    t0 = time.monotonic()
    video = Video(group, prior)
    rgb = sensor(video)
    q = np.stack([resize(v) for v in video.profile])
    m = np.stack(
        [
            cv2.resize(v.astype("uint8"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 0
            for v in video.m
        ]
    )
    if not np.allclose(video.anchors, video.anchors[0]):
        raise ValueError(group)
    ids, d, subject = stratify(q, m, video.end, video.anchors[0], binary=binary)
    planes = np.broadcast_to(d, (len(rgb), len(d)))
    motion = estimate(rgb, ids, planes)
    path.mkdir(parents=True, exist_ok=True)
    with (path / "index.npz").open("xb") as fp:
        np.savez_compressed(fp, ids=ids, d=d, translation=motion)
    dump(
        path / "info.json",
        {
            "clip": group,
            "prior": prior,
            "binary": binary,
            "levels": d.tolist(),
            "subject": subject,
            "count": np.bincount(ids.ravel(), minlength=len(d)).tolist(),
            "sources": len(ids),
            "median_motion": np.median(motion, 0).tolist(),
            "seconds": time.monotonic() - t0,
        },
    )


def render(video, args, weights):
    key = spec(video.code, args.prior, args.binary)
    with np.load(key / "index.npz") as f:
        rgb = torch.from_numpy(sensor(video)).cuda().permute(0, 3, 1, 2).contiguous().float() / 255
        index = torch.as_tensor(f["ids"], device="cuda", dtype=torch.long)
        d = torch.as_tensor(f["d"], device="cuda").expand(len(rgb), -1)
        motion = f["translation"]
    disk = pupil(args.samples, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    k = d.new_tensor(RADIUS * 1024 / 1280)
    points = torch.as_tensor(video.focus, dtype=torch.float32, device="cuda")
    for j in range(len(rgb)):
        scenes = preview(weights, rgb, index, d, motion, j, args.arms)
        images = {}
        for name, pred, proj, linear, _ in scenes:
            if not linear:
                raise ValueError("Continuous-focus videos require a linear-light model")

            def expose(strength, samples, pred=pred, j=j, proj=proj):
                exposure = render_stack(
                    pred, d[j], points[j], strength, samples, method=proj, chunk=8, truncate=False
                )
                return display(exposure)

            result = expose(k, disk)
            if not torch.isfinite(result).all():
                raise ValueError((name, j))
            if j == 0:
                zero = expose(k * 0, disk[:1])
                if ((zero * 255).round() != (rgb[j] * 255).round()).any():
                    raise ValueError((video.code, name, "pinhole"))
            images[name] = (result * 255).round().byte().permute(1, 2, 0).cpu().numpy()
        yield images


@torch.inference_mode()
def evaluate(args):
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    weights = {k: restore(k) for k in {n.split(":")[0] for n in args.arms}}
    start = time.monotonic()
    targets = DEST / "pulls" / args.name
    for i, code in enumerate(args.codes):
        saved = targets / (code + ".json")
        if saved.exists():
            prior = json.loads(saved.read_text())
            if prior["args"] != vars(args):
                raise ValueError(code)
            continue
        video = Video(code, args.prior)
        stores = {a: [] for a in args.keep}
        rows = []
        previous = None
        for j, images in enumerate(render(video, args, weights)):
            for k, buffer in stores.items():
                buffer.append(images[k])
            if not video.real:
                truth, areas = video.truth(j)
                x, previous = measure(images, truth, areas, previous)
                rows.append(x)
        record = {
            "args": vars(args),
            "meta": video.info,
            "levels": json.loads((spec(code, args.prior, args.binary) / "info.json").read_text())["levels"],
        }
        if rows:
            record.update(
                scores=stats(rows, args.arms),
                totals={k: np.sum([r[k] for r in rows], 0).tolist() for k in rows[0]},
            )
        for k, data in stores.items():
            tag = (
                label(k)
                + ("-two" if args.binary else "")
                + ("" if args.prior == "vda" else "-" + args.prior)
            )
            save(dest(code) / (tag + ".npy"), np.stack(data))
        dump(saved, record)
        print(
            i + 1,
            code,
            round(time.monotonic() - start, 1),
            [round(x[0], 3) for x in record.get("scores", {}).get("full", {}).values()],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("arms", nargs="*")
    p.add_argument("--prior", choices=["vda", "dp", "mix"], default="vda")
    p.add_argument("--codes", nargs="+", default=list(CODES))
    p.add_argument("--keep", nargs="*", default=[])
    p.add_argument("--binary", action="store_true")
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if args.codes == ["real"]:
        args.codes = REAL
    if args.codes == ["more"]:
        args.codes = codes()
    if args.codes == ["all"]:
        args.codes = [*CODES, *REAL, *codes()]
    if args.name == "prepare":
        start = time.monotonic()
        with ThreadPoolExecutor(args.workers) as pool:
            for i, _ in enumerate(
                pool.map(lambda code: prepare(code, args.prior, args.binary), args.codes)
            ):
                if i == 0 or i % 5 == 4:
                    print(i + 1, round(time.monotonic() - start, 1), flush=True)
    elif args.arms:
        evaluate(args)
    else:
        p.error("Provide a model name after the run label")
