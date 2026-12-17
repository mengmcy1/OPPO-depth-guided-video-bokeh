"""Isolated camera and encoder costs. This is not input-video throughput."""

import gc
import time

import numpy as np
import torch

from route3_ff_optics.context import full_frame
from route3_ff_optics.data import OUT, dump, split
from route3_ff_optics.evaluate import load_model
from route3_ff_optics.train import Data
from src.ff_optical_gs import display, render_one
from src.ff_quadrature import pupil


def timing(fn, samples):
    elapsed = []
    for v in samples[:4]:
        fn(v)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for x in samples:
        t = time.perf_counter()
        fn(x)
        torch.cuda.synchronize()
        elapsed.append(1000 * (time.perf_counter() - t))
    return {
        "mean_ms": float(np.mean(elapsed)),
        "median_ms": float(np.median(elapsed)),
        "p90_ms": float(np.percentile(elapsed, 90)),
        "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
    }


@torch.inference_mode()
def measure():
    results = []
    for prefix, arm, methods in [
        ("balanced", "adaptive", ["adaptive", "fixed", "pull", "push"]),
        ("aq-both", "attend", ["adaptive"]),
        ("palette", "select", ["adaptive"]),
        ("palette", "emit", ["adaptive", "collapse"]),
    ]:
        net = load_model(OUT / prefix, arm)
        context = net.observations
        names = split()[1]
        # Hold the same number of device inputs. Never cache full sets of
        # activations or model outputs in a peak memory measurement.
        samples = []
        for i in (3, 8, 11, 15, 18, 22, 25, 29):
            data = Data(names[i])
            x = full_frame(names[i], data.crop()[0], context)
            # Avoid giving the single-frame baseline inaccessible extra channels.
            if context == "short" and net.reader is None:
                x = x[:, :5].contiguous().clone()
            samples.append((x, torch.as_tensor(data.commands[[2]], device=x.device)))
        disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")

        def encode(args, net=net):
            return net(args[0])

        base = timing(encode, samples * 3)
        for method in methods:

            def predict(args, disk=disk, method=method, encode=encode):
                return display(render_one(encode(args), args[1], disk, method, chunk=16))

            times = timing(predict, samples * 3)
            row = {
                "arm": arm,
                "method": method,
                "observations": context,
                "params": sum(p.numel() for p in net.parameters()),
                "encoder": base,
                "with_render": times,
            }
            print(
                arm,
                method,
                round(base["median_ms"], 2),
                round(times["median_ms"], 2),
                round(times["peak_mib"], 2),
                flush=True,
            )
            results.append(row)
        del samples, x, net, encode, predict
        gc.collect()
        torch.cuda.empty_cache()
    dump(
        OUT / "cost.json",
        {
            "device": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "frames": 8,
            "loops": 3,
            "warmup": 4,
            "samples": 32,
            "chunk": 16,
            "side": 512,
            "results": results,
        },
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    measure()
