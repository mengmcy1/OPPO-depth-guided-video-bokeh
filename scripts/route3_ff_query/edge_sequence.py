"""Full 25-frame replay of the selected edge repair on the existing motion split."""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_edge_repair import SELECTED
from src.ff_quadrature import pupil
from src.ff_query_flow import bidirectional_pairs, source_indices
from src.ff_query_inference import RADIUS
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .cover_eval import read_heads
from .edge_control import paired
from .more_inputs import codes
from .motion_replay import COUNT, TIMES, Capture, Models, images
from .motion_sequence import unpack
from .motion_variants import PRIORS, frame_path, store_arrays
from .stats import read


def save(path, output, archive, probe, code, prior, j):
    """Keep just the 8-bit modular difference from the frozen 12-21 prediction."""
    original = unpack(frame_path(archive / "sequence", code, prior, j))[0]["motion_gs"]
    np.testing.assert_array_equal(output["on"], original, err_msg=str(path))
    change = output[SELECTED] - original
    if j in TIMES:
        with np.load(frame_path(probe, code, prior, j)) as f:
            np.testing.assert_array_equal(f[SELECTED], change, err_msg=str(path))
    store_arrays(path, {SELECTED: change})


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    nets = Models()
    head = read_heads(args.archive / "models", ["motion_gs"])["motion_gs"][0]
    disk = pupil(32, 1., device="cuda", dtype=torch.float32, scheme="split")
    raft = load_raft()
    start = time.monotonic()
    with ThreadPoolExecutor(4) as pool, ThreadPoolExecutor(2) as writer:
        for code in args.clips:
            status = args.out / code / "complete.json"
            meta = dict(clip=code, frames=COUNT, method=SELECTED, samples=32, priors=list(PRIORS))
            if status.exists():
                if read(status) != meta:
                    raise ValueError(status)
                continue
            path = args.data / "more" / code
            frames = images(path, range(COUNT))
            rgb = np.stack([frames[i] for i in range(COUNT)])
            del frames
            controls = {p: Capture(path, p) for p in PRIORS}
            pending = []
            for j, ids, flow in bidirectional_pairs(rgb, *raft):
                assert ids == source_indices(j, COUNT)
                for prior, c in controls.items():
                    c.radius = c.scale = RADIUS
                    dest = frame_path(args.out, code, prior, j)
                    if dest.exists():
                        with np.load(dest) as z:
                            if z[SELECTED].shape != rgb[j].shape:
                                raise ValueError(dest)
                        continue
                    result = paired(nets, head, disk, rgb, c, j, flow, pool, repairs=(SELECTED,))
                    if len(pending) >= 2:
                        pending.pop(0).result()
                    pending.append(writer.submit(save, dest, result, args.archive, args.probe, code, prior, j))
            for job in pending:
                job.result()
            dump(status, meta)
            print(code, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "probe", "data", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--clips", nargs="+", choices=codes(), default=codes())
    run(p.parse_args())
