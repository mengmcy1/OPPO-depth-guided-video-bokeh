"""Recreate motion observations and portable scenes without touching the legacy output tree.

The four RAFT fields depend only on the RGB video. They can be shared across
prior, scene ablation and inference-only runs. References are never opened here.
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_disparity import RADIUS
from src.ff_exposure_query import ExposureQuery
from src.ff_near import NearLayer
from src.ff_query_flow import raw_flow, source_indices
from src.ff_query_inference import layers, predict, resize, restore
from src.ff_query_observations import sensor_channels, view
from src.ff_shutter import ShutterPlate
from src.ff_video_models import MODELS, load_raft

from .automatic import controls
from .inputs import save
from .more_inputs import codes

PORTABLE = MODELS / "ours/query/portable"
TIMES = (2, 12, 22)
COUNT = 25


def frame_ids(jobs):
    return sorted({k for j in jobs for k in [j, *source_indices(j, COUNT)]})


def images(directory, jobs):
    def load(j):
        path = directory / f"input/{j + 1:05}.png"
        frame = cv2.imread(str(path))
        if frame is None or frame.shape != (720, 1280, 3):
            raise ValueError(path)
        return j, resize(frame[:, :, ::-1])

    with ThreadPoolExecutor(3) as pool:
        return dict(pool.map(load, frame_ids(jobs)))


def fields(model, transform, rgb, j):
    ids = source_indices(j, COUNT)
    return raw_flow(model, transform, rgb[j], np.stack([rgb[k] for k in ids]), pairs=1).cpu().numpy()


def flow_path(out, key, j):
    return out / "flow" / key / f"{j + 1:02d}.npy"


def observations(rgb, q, masks, j, flow, pool, *, positions=False):
    """Each time contributes two projections. Their order matches compact stream_banks."""
    ids = source_indices(j, len(q))

    def one(item):
        k, pair = item
        return view(
            rgb[j], q[j], masks[j], rgb[k], q[k], pair, donor_mask=masks[k],
            return_positions=positions, backing_only=True,
        )

    parts = list(pool.map(one, zip(ids, flow, strict=True)))
    xy = None
    if positions:
        parts, coords = zip(*parts, strict=True)
        xy = np.concatenate(coords, axis=2)
    data = torch.as_tensor(np.stack(parts), device="cuda").permute(0, 3, 4, 1, 2)
    return data.flatten(0, 1)[None], xy


class Capture:
    def __init__(self, directory, prior):
        state, self.masks, z, self.guide, self.anchors, _, self.amount = controls(
            directory, prior, True, clustered=True, save_control=False
        )
        saved = json.loads((directory / f"cluster-{prior}.json").read_text())
        for field in ("prompt", "prior", "step", "focus", "blocker"):
            if state[field] != saved[field]:
                raise ValueError((directory, prior, field))
        self.blocker = state["blocker"]
        self.z = z
        self.q = z.astype("f") / 255


class Models:
    def __init__(self, portable=PORTABLE):
        self.plate = restore(ShutterPlate(), portable / "plate.pt")
        self.near = restore(NearLayer(), portable / "near.pt")
        self.query = restore(ExposureQuery(), portable / "motion.pt")

    def base(self, rgb, c, j):
        scene = predict(
            self.plate, rgb[:, :, ::-1].copy(), c.masks[j], c.guide[j],
            float(c.anchors[j]), 0.8 * RADIUS, blocker=self.near if c.blocker else None,
        )
        channels = np.concatenate(sensor_channels(rgb, c.masks[j], c.z[j]), axis=2)
        return layers(scene), torch.as_tensor(channels, device="cuda").permute(2, 0, 1)[None]


@torch.inference_mode()
def cache(data, out, selected, jobs=TIMES):
    model, transform = load_raft()
    t0 = time.monotonic()
    for i, code in enumerate(selected):
        missing = [j for j in jobs if not flow_path(out, code, j).exists()]
        if not missing:
            continue
        rgb = images(data / "more" / code, missing)
        for j in missing:
            save(flow_path(out, code, j), fields(model, transform, rgb, j))
        print(i + 1, code, round(time.monotonic() - t0, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--clips", nargs="+", choices=codes(), default=codes())
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    cache(args.data, args.out, args.clips)
