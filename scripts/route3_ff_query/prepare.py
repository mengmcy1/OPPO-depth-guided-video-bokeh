"""Assemble source views of all B scenes, retaining separate frame and hypothesis axes."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from route3_ff_optics.context import calibrate
from route3_ff_optics.data import OUT, split

from src.ff_query_observations import view

from .inputs import DEST, INDICES, SOURCES, frames, names, save


def prepare(name, dp=False):
    target = DEST / ("source-dp" if dp else "source") / (name + ".npy")
    if target.is_file():
        return
    x = np.load(OUT / "batch" / name / "x.npy", mmap_mode="r")
    rgb = x[:, :, :3].copy()
    mask = x[:, :, 4] > 128
    if dp:
        central = np.load(DEST / "depthpro" / (name + ".npy"), mmap_mode="r")[3]
        archive, _ = calibrate(np.load(DEST / "depthpro-wide" / (name + ".npy")), central)
    else:
        central = x[:, :, 3]
        archive = np.load(DEST / "depth" / (name + ".npy"), mmap_mode="r")
    q = central.astype("f") / 255
    flows = np.load(DEST / "flow" / (name + ".npy"), mmap_mode="r")
    assert len(flows) == len(SOURCES) and len(archive) == 13
    support = frames(name, SOURCES)
    bank = [
        view(rgb, q, mask, src, archive[t].astype("f") / 255, f)
        for t, src, f in zip(INDICES, support, flows, strict=True)
    ]
    buf = np.stack(bank, 0)
    if buf.shape != (len(SOURCES), 512, 512, 3, 10):
        raise ValueError((name, buf.shape))
    save(target, buf)


def main(jobs, wait, workers, dp=False):
    t0 = time.monotonic()
    with ThreadPoolExecutor(workers) as pool:
        work = []

        def submit(name):
            src = DEST / "flow" / (name + ".npy")
            while wait and not src.exists():
                if time.monotonic() - t0 > 1500:
                    raise TimeoutError(name)
                time.sleep(1.0)
            if not src.is_file():
                raise FileNotFoundError(src)
            return pool.submit(prepare, name, dp)

        for j, name in enumerate(jobs):
            work.append(submit(name))
            if len(work) >= workers:
                work.pop(0).result()
            if j % 10 == 0 or j + 1 == len(jobs):
                print(j + 1, name, round(time.monotonic() - t0, 2), flush=True)
        for task in work:
            task.result()
    print("finished", len(jobs), time.monotonic() - t0)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--wait", action="store_true")
    p.add_argument("--workers", default=5, type=int)
    p.add_argument("--limit", type=int)
    p.add_argument("--dp", action="store_true")
    args = p.parse_args()
    jobs = split()[1] if args.dp else names()
    main(jobs[: args.limit], args.wait, args.workers, args.dp)
