"""Diagnose ATB memory with the runnable W4 pipeline. Uninstrumented timings are measured separately."""

import functools
import subprocess

import cv2
import numpy as np
import route3_v2data_baseline_dev3_video as video
import torch
from route3_ff_alpha_cost import FILES, WORK, N
from route3_ff_atb import put
from route3_v2data_bokeh_dev15 import configure_gpu


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    configure_gpu(30)
    torch.manual_seed(0)
    pipe = video.get_pipeline()
    c = np.load(WORK / "controls.npz")
    rows = []

    def profile(fn, label):
        @functools.wraps(fn)
        def measured(x, *args, **kwargs):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            image = fn(x, *args, **kwargs)
            torch.cuda.synchronize()
            rows.append(
                {
                    "stage": label,
                    "shape": list(x.shape),
                    "allocated": torch.cuda.max_memory_allocated() / 2**30,
                    "reserved": torch.cuda.max_memory_reserved() / 2**30,
                }
            )
            return image

        return measured

    pipe.vae.encode = profile(pipe.vae.encode, "encode")
    pipe.vae.decode = profile(pipe.vae.decode, "decode")
    info = {}
    baseline = None
    for decode in (2, 4):
        rows.clear()
        torch.manual_seed(0)
        torch.cuda.empty_cache()
        log = WORK / f"w4d{decode}-device.csv"
        with log.open("x") as log_stream:
            sampler = subprocess.Popen(
                [
                    "nvidia-smi",
                    "-i",
                    "0",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                    "-lms",
                    "200",
                ],
                stdout=log_stream,
            )
            try:
                output, _ = video.run_clip(
                    pipe,
                    WORK / f"profile-d{decode}",
                    FILES,
                    c["q"],
                    c["focus"],
                    [16.0] * N,
                    4,
                    decode,
                    range(1, N + 1),
                )
            finally:
                sampler.terminate()
                sampler.wait(timeout=6)
        frames = np.stack([output[i] for i in range(1, N + 1)])
        if baseline is None:
            baseline = frames
        np.save(WORK / f"atb-d{decode}-rgb.npy", frames)
        put(WORK / f"w4d{decode}-stages.json", rows)
        info[str(decode)] = {
            "sampled_gib": max(map(int, log.read_text().split())) / 1024,
            "mae_vs_d2": float(abs(frames.astype("f") - baseline).mean()),
            "stages": {
                s: max((r for r in rows if r["stage"] == s), key=lambda r: r["allocated"])
                for s in ["encode", "decode"]
            },
        }
        print(info[str(decode)], flush=True)
    put(WORK / "atb-memory.json", info)


if __name__ == "__main__":
    main()
