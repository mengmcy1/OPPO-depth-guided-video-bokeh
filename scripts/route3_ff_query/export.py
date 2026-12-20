"""Lossless export for the unmodified historical metric harness."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .planes import WORK, videos


def sequence(item):
    name, arm, available = item
    src = WORK / "renders" / name / (arm + ".npy")
    dest = WORK / "export" / name / arm
    if available and not src.is_file():
        return 0
    pred = np.load(src, mmap_mode="r")
    if pred.shape != (25, 576, 1024, 3) or pred.dtype != np.uint8:
        raise ValueError(src)
    dest.mkdir(parents=True, exist_ok=True)
    for j, rgb in enumerate(pred):
        path = dest / f"{j:05}.png"
        if not path.exists() and not cv2.imwrite(
            str(path), rgb[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]
        ):
            raise OSError(path)
        np.testing.assert_array_equal(cv2.imread(str(path))[:, :, ::-1], rgb)
    return 1


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm")
    p.add_argument("--available", action="store_true")
    a = p.parse_args()
    cv2.setNumThreads(1)
    t0 = time.monotonic()
    with ThreadPoolExecutor(4) as pool:
        n = sum(pool.map(sequence, [(name, a.arm, a.available) for name in videos()]))
    print(n, round(time.monotonic() - t0, 2))
