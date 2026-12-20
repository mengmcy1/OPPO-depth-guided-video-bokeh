"""Remove VDA from both the segmentation prompt and the observation pool on B.

The matched prior swap holds SAM fixed for attribution. This separate check
changes the automatic point selection as well; it measures a different system.
"""

import argparse
import time

import cv2
import numpy as np
import torch
from route3_ff_optics.context import calibrate
from route3_ff_optics.data import OUT, dump, split
from route3_ff_optics.evaluate import score
from route3_ff_optics.hidden import label, subset
from route3_ff_optics.masks import click, load_model
from route3_ff_optics.prepare import fields
from route3_ff_optics.train import Data

from src.ff_optical_gs import display
from src.ff_quadrature import pupil
from src.ff_query_observations import view
from src.ff_query_surfaces import render

from .data import load_base, load_trained
from .inputs import DEST, INDICES, SOURCES, frames
from .static import check, observation_diagnostics, overview


def build(name, sam, version):
    sub = "" if version == "dp" else version
    q = np.load(DEST / "depthpro" / sub / (name + ".npy"))[3]
    wide, _ = calibrate(np.load(DEST / "depthpro-wide" / sub / (name + ".npy")), q)
    location = np.array([click(q)], "f")
    rgb = frames(name, [30])[0]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        sam.set_image(rgb)
        masks, scores, _ = sam.predict(
            point_coords=location, point_labels=np.ones(1, "i"), multimask_output=True
        )
    mask = masks[np.argmax(scores)] > 0
    frames_in = frames(name, SOURCES)
    flow = np.load(DEST / "flow" / (name + ".npy"), mmap_mode="r")
    bank = [
        view(rgb, q.astype("f") / 255, mask, frames_in[i], wide[INDICES[i]].astype("f") / 255, flow[i])[
            :, :, 1:
        ]
        for i in [0, 1, 4, 5]
    ]
    signals = torch.as_tensor(fields(rgb, mask, q, []), device="cuda").permute(2, 0, 1)[None]
    obs = torch.as_tensor(np.stack(bank), device="cuda").permute(0, 3, 4, 1, 2).flatten(0, 1)[None]
    return signals, obs, mask, location


@torch.inference_mode()
def run(version, limit=None):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    sam = load_model()
    encoder = load_base()
    reader, _ = load_trained("coherent")
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    output = DEST / "static" / ("only-" + version)
    if (output / "scores.json").exists():
        raise FileExistsError(output)
    t0 = time.monotonic()
    rows = []
    for i, name in enumerate(split()[1][:limit]):
        partial = output / "rows" / f"{name}.json"
        if partial.exists():
            import json

            rows.append(json.loads(partial.read_text()))
            continue
        x, bank, mask, point = build(name, sam, version)
        base = encoder(x)
        estimates = {"base": base, "query": reader(base, x, bank).merged()}
        data = Data(name)
        _, y, target, lens, _ = data.crop()
        rear, zones = label(name)
        fg = y[0].cpu().numpy() > 0.5
        with np.load(OUT / "sam" / (name + ".npz")) as previous:
            old = previous["mask"]
        info = {
            "point": point[0].tolist(),
            "mask_iou": float((fg & mask).sum() / max(1, (fg | mask).sum())),
            "old_iou": float((fg & old).sum() / max(1, (fg | old).sum())),
        }
        row = {"name": name, "meta": info, "results": {}}
        for key, pred in estimates.items():
            rendered = display(render(pred, lens, disk, chunk=8))
            if not torch.isfinite(rendered).all():
                raise ValueError(name)
            result = score(rendered, target, y)
            result.update(
                observed=subset(rendered, target, zones),
                zero=check(pred, {}, lens, disk, x),
                backing=observation_diagnostics(pred, y, rear),
            )
            row["results"][key] = result
        dump(partial, row)
        rows.append(row)
        if i % 5 == 4:
            print(i + 1, round(time.monotonic() - t0, 2), flush=True)
    if len(rows) != len(split()[1]):
        return
    summary = overview(rows)
    print(summary)
    dump(output / "scores.json", {"rows": rows, "summary": summary})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--version", choices=["dp", "dpL", "dpS", "dpB"], default="dp")
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    run(args.version, args.limit)
