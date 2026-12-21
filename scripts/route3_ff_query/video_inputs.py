"""Observed video colour and layer-aware displacement transfer for continuous focus pulls."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

from src.ff_query_flow import batch_pairs, bidirectional_pairs, raw_flow, source_indices, stream_banks
from src.ff_query_observations import view

from .inputs import DEST, save


def states(code):
    from route3_ff_motion.rack_atb import source
    from route3_ff_optics.motion import read_rgb

    if code.startswith("take-"):
        root = DEST / "more" / code
        depth = np.load(root / "vda.npy", mmap_mode="r")
        track = np.load(root / "track.npy", mmap_mode="r")
    else:
        root = source(code)
        with np.load(root / "input/controls.npz") as z, np.load(root / "track.npz") as m:
            depth = z["q"]
            track = m["masks"]
    q = np.stack([cv2.resize(a, (1024, 576), interpolation=cv2.INTER_AREA) for a in depth])
    mask = np.stack(
        [
            cv2.resize(a.astype("uint8"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 0
            for a in track
        ]
    )
    rgb = np.stack(
        [cv2.resize(read_rgb(root, i), (1024, 576), interpolation=cv2.INTER_AREA) for i in range(len(q))]
    )
    return rgb, q, mask


def assemble(rgb, q, mask, j, ids, motion, folder):
    banks = []
    for k, f in zip(ids, motion, strict=True):
        obs = view(
            rgb[j], q[j].astype("f") / 255, mask[j], rgb[k], q[k].astype("f") / 255, f, donor_mask=mask[k]
        )
        banks.append(obs[:, :, 1:, :].copy())
    if folder.name.startswith("take-"):
        import zlib

        folder.mkdir(exist_ok=True, parents=True)
        path = folder / f"{j:03}.z"
        # Keep values losslessly; high redundancy is spatial and per channel.
        compact = np.stack(banks).transpose(0, 3, 4, 1, 2).copy()
        payload = zlib.compress(memoryview(compact), 1)
        with path.with_suffix(".tmp").open("xb") as fp:
            fp.write(payload)
        path.with_suffix(".tmp").replace(path)
    else:
        save(folder / f"{j:03}.npy", np.stack(banks))


@torch.inference_mode()
def run(codes):
    from route3_ff_optics.data import dump
    from route3_ff_optics.flow_cases import load_raft

    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    net, transform = load_raft()
    t0 = time.monotonic()
    for i, code in enumerate(codes):
        folder = DEST / "video-source" / code
        if (folder / "config.json").exists():
            continue
        rgb, q, m = states(code)
        ids = [source_indices(j, len(q)) for j in range(len(q))]
        with ThreadPoolExecutor(5) as pool:
            work = []
            for j, src in enumerate(ids):
                if (folder / f"{j:03}.npy").is_file() or (folder / f"{j:03}.z").is_file():
                    continue
                f = (
                    raw_flow(net, transform, rgb[j], rgb[src], pairs=1 if code.startswith("take-") else 2)
                    .cpu()
                    .numpy()
                )
                work.append(pool.submit(assemble, rgb, q, m, j, src, f, folder))
                if len(work) >= 6:
                    work.pop(0).result()
            for task in work:
                task.result()
        dump(
            folder / "config.json",
            {
                "name": code,
                "sources": ids,
                "shape": list(rgb.shape),
                "gpu_peak_gib": torch.cuda.max_memory_reserved() / 2**30,
            },
        )
        print(i + 1, code, len(ids), time.monotonic() - t0, flush=True)


if __name__ == "__main__":
    from route3_ff_motion.camera_report import CODES
    from route3_ff_motion.rack_atb import REAL

    p = argparse.ArgumentParser()
    p.add_argument("--codes", nargs="+", default=CODES + REAL)
    codes = p.parse_args().codes
    if codes == ["more"]:
        from .more_inputs import codes as all_extra

        codes = all_extra()
    run(codes)
