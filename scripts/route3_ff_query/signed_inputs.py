"""Cache measured RGB features only on the selected training crops."""

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_query_flow import raw_flow, source_indices
from src.ff_signed_observations import measurements
from src.ff_video_models import load_raft

from .cover_eval import read_heads
from .motion_variants import PRIORS
from .order_replay import controls, inputs
from .order_scene import write
from .signed_scene import folder, parser
from .signed_targets import FRAMES, SIZE


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    start = time.monotonic()
    head = read_heads(args.archive / "models", ["motion_gs"])["motion_gs"][0]
    raft = load_raft()
    with ThreadPoolExecutor(2) as pool:
        tasks = []
        for i in range(args.start, args.stop):
            dst = args.root / "features" / f"{i:03}.npz"
            if dst.is_file():
                continue
            path = folder(args.root, i)
            if any(not (path / f"cluster-{p}.json").exists() for p in PRIORS):
                if args.available:
                    continue
                raise FileNotFoundError(f"Unfinished controls {path.name}")
            cams = {p: controls(path, p) for p in PRIORS}
            rgb = inputs(path)
            with np.load(args.root / "labels" / f"{i:03}.npz") as f:
                coords = f["xy"]
            st = {p: [] for p in PRIORS}
            for j, xy in zip(FRAMES, coords, strict=True):
                ids = source_indices(j, len(rgb))
                flow = raw_flow(*raft, rgb[j], rgb[ids], pairs=1).cpu().numpy()
                for p, c in cams.items():
                    m = measurements(head, rgb, c, j, flow)[0]
                    batch = torch.stack([m[:, y : y + SIZE, x : x + SIZE] for x, y in xy])
                    st[p].append(batch.cpu().numpy())
            data = {k: np.stack(v) for k, v in st.items()}
            if len(tasks) >= 2:
                tasks.pop(0).result()
            tasks.append(pool.submit(write, dst, data))
            print(i, round(time.monotonic() - start, 1), flush=True)
        for task in tasks:
            task.result()


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--archive", type=Path, required=True)
    cli.add_argument("--available", action="store_true")
    run(cli.parse_args())
