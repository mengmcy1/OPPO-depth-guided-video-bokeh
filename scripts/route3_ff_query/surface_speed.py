"""Paired replay of materialized Gaussian frames on one explicitly idle GPU.

Measures projection, appearance prefilter and linear-light integration.
Does not include scene reconstruction, image decoding, or video writing.
"""

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_gs_scene import LocalGS
from src.ff_quadrature import pupil
from src.ff_query_inference import colors
from src.ff_video_io import dump

from .edge_profile import exclusive, memory_probe


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def cases(args):
    for folder, j in (("local", 12), ("standalone", 12), ("libby-dpL", 26)):
        yield folder, args.root / f"public/{folder}/scene-{j:05}.npz"
    for f in sorted(args.real.glob("*/*/scene.npz")):
        key = f.parent.name + "-" + f.parent.parent.name
        yield "archive-" + key if key == "libby-dpL" else key, f


def bench(scene, disc, r, focus, cut):
    select = {}
    torch.cuda.reset_peak_memory_stats()
    start = now()
    y = scene.render(disc * r, focus, radius=r, cull=cut, stats=select)
    elapsed = (now() - start) * 1000.0
    return colors(y.permute(1, 2, 0)), dict(
        ms=elapsed, kept=select, peak_mib=torch.cuda.max_memory_allocated() / 2**20
    )


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    assert gpu.isdecimal() and os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    exclusive(gpu)
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    tests = [(r, f) for r in (0.0, 3.2, 6.4, 9.6) for f in (0.0, 0.5, 1.0, 1.75)]
    all_rows = []
    for name, src in cases(args):
        path = args.dest / (name + ".json")
        if path.is_file():
            previous = json.loads(path.read_text())
            assert previous["summary"]["device"] == gpu and len(previous["samples"]) == 2 * len(tests)
            all_rows.append(previous["summary"])
            continue
        scene = LocalGS.load(src)
        if scene.front.disparity.shape != (576, 1024):
            raise ValueError(name)
        for cut in (False, True):
            bench(scene, disk, 6.4, 0.5, cut)
        reports = []
        with memory_probe(gpu) as samples:
            for rep in range(2):
                for r, f in tests if rep == 0 else reversed(tests):
                    first, u = bench(scene, disk, r, f, rep == 1)
                    second, v = bench(scene, disk, r, f, rep == 0)
                    delta = cv2.absdiff(first, second)
                    dense, sparse = (v, u) if rep else (u, v)
                    reports.append(
                        dict(
                            focus=f,
                            radius=r,
                            repetition=rep,
                            mean=float(delta.mean()),
                            max=int(delta.max()),
                            changed=int(np.count_nonzero(delta)),
                            dense=dense,
                            sparse=sparse,
                        )
                    )
        exclusive(gpu)
        rows = [v for v in reports if v["radius"] > 0]
        t0, t1 = [float(np.mean([r[k]["ms"] for r in rows])) for k in ("dense", "sparse")]
        record = dict(
            name=name,
            device=gpu,
            dense_ms=t0,
            sparse_ms=t1,
            ratio=t0 / t1,
            max_delta=max(r["max"] for r in reports),
            bytes_different=sum(r["changed"] for r in reports),
            sample_peak=max(samples),
            fraction=float(
                np.mean([sum(r["sparse"]["kept"].values()) / sum(r["dense"]["kept"].values()) for r in rows])
            ),
            allocated_mib={k: max(r[k]["peak_mib"] for r in reports) for k in ("dense", "sparse")},
        )
        dump(args.dest / (name + ".json"), dict(summary=record, samples=reports))
        all_rows.append(record)
        print(
            name,
            round(t0, 1),
            round(t1, 1),
            round(t0 / t1, 2),
            record["max_delta"],
            record["bytes_different"],
            flush=True,
        )
        del scene
        torch.cuda.empty_cache()
    dump(
        args.dest / "summary.json",
        dict(
            device=gpu,
            hardware=torch.cuda.get_device_name(),
            samples_per_clip=len(tests) * 2,
            note="32 rays, warm, serial. Timed means exclude the closed aperture. Foreground profiles use 1024x576 and 8 rays per chunk.",
            rows=all_rows,
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "real", "dest"):
        cli.add_argument("--" + key, type=Path, required=True)
    run(cli.parse_args())
