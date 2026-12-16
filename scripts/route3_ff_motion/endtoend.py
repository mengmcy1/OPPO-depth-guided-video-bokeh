"""Serial, fresh-process wall time for the same 25 RGB inputs and 576p output.

Run separately for A, R3 and ATB. Each starts with decoded-input PNGs;
all neural stages are recomputed, including tracking and depth. Excludes
one-time installation and compilation. NVML samples include context cost.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HOME = ROOT / "outputs/route3-ff-motion-2026-12-17"
N = 25
POINT = (0.4, 0.66)


def driver(args):
    import threading

    dest = HOME / args.tag / args.version
    dest.mkdir(parents=True)
    index = os.environ["CUDA_VISIBLE_DEVICES"]
    if not index.isdigit():
        raise ValueError("Select a single allocated GPU index")

    def used():
        return int(
            subprocess.check_output(
                ["nvidia-smi", "-i", index, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True,
            ).strip()
        )

    idle = used()
    if subprocess.check_output(
        ["nvidia-smi", "-i", index, "--query-compute-apps=pid", "--format=csv,noheader"], text=True
    ).strip():
        raise RuntimeError("Timing requires an idle device")
    samples = []
    done = threading.Event()

    def monitor():
        while not done.is_set():
            samples.append([time.monotonic() - start, used()])
            done.wait(0.12)

    stages = {}
    exes = {"prior": args.da3_python, "atb": args.atb_python, "depth": args.vda_python}
    order = ["track", "depth"] + (["atb"] if args.version == "ATB" else ["prior", "gs"])
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(ROOT / "scripts"), env.get("PYTHONPATH", "")])
    thread = threading.Thread(target=monitor)
    start = time.monotonic()
    thread.start()
    try:
        for step in order:
            t = time.monotonic()
            with (dest / (step + ".log")).open("x") as out:
                subprocess.run(
                    [
                        str(exes.get(step, sys.executable)),
                        "-u",
                        "-m",
                        "route3_ff_motion.endtoend",
                        args.version,
                        "--tag",
                        args.tag,
                        "--stage",
                        step,
                    ],
                    cwd=ROOT,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    env=env,
                    check=True,
                )
            stages[step] = time.monotonic() - t
            print(step, round(stages[step], 2), flush=True)
        elapsed = time.monotonic() - start
    finally:
        done.set()
        thread.join()
    import cv2
    import numpy as np
    from route3_ff_atb import put

    cap = cv2.VideoCapture(str(dest / "result.mp4"))
    count = 0
    while True:
        ok, image = cap.read()
        if not ok:
            break
        if image.shape != (576, 1024, 3):
            raise ValueError(image.shape)
        count += 1
    cap.release()
    assert count == N
    for other in (HOME / args.tag).iterdir():
        if other == dest or not (other / "stats.json").exists():
            continue
        for f in ["input/controls.npz", "track.npz"]:
            with np.load(other / f) as ref, np.load(dest / f) as y:
                for k in ref.files:
                    np.testing.assert_array_equal(ref[k], y[k])
    measured = {
        k: json.loads((dest / ("prior-worker.json" if k == "prior" else k + ".json")).read_text())
        for k in order
    }
    stats = {
        "version": args.version,
        "n": count,
        "total": elapsed,
        "fps": count / elapsed,
        "steps": stages,
        "peak_used_mib": max(int(s[1]) for s in samples),
        "idle_mib": idle,
        "stages": measured,
    }
    put(dest / "samples.json", samples)
    put(dest / "stats.json", stats)
    print(stats, flush=True)


def worker(args):
    import cv2
    import numpy as np
    import torch
    from route3_ff_atb import OUT, put

    dest = HOME / args.tag / args.version
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    stage = args.stage
    info = {}
    torch.cuda.reset_peak_memory_stats()
    folder = dest / "input"

    def source():
        for i in range(N):
            bgr = cv2.imread(str(folder / f"{i + 1:05}.png"))
            assert bgr.shape == (720, 1280, 3)
            yield bgr, 24.0

    def encode(sequence):
        from route3_ff_visuals import writer

        with writer(dest / "result.mp4", 24) as output:
            for rgb in sequence:
                output.append_data(rgb)

    if stage == "track":
        from route3_ff_track import subject_track

        folder.mkdir()
        for i in range(N):
            k = f"{i + 1:05}.png"
            (folder / k).symlink_to((OUT / "swan/input" / k).resolve(strict=True))
        clip = {"roi": [0, 112, 512, 288], "count": N, "window": 11, "bridge": False, "fps": 24.0}
        put(dest / "clip.json", clip)
        m = subject_track(
            dest,
            clip,
            POINT,
            ROOT.parent / "ext-sam2-20261216/sam2.1_hiera_large.pt",
            dest / "sam",
            source(),
            (1280, 720),
        )
        np.savez(dest / "track.npz", masks=np.stack([m[i] for i in range(N)]))
    elif stage == "depth":
        from route3_v2data_bokeh_dev15_video import load_video_depth_model

        from route3_ff_motion.movie_inputs import estimate_depth

        net, rev = load_video_depth_model()
        estimate_depth(dest, net, rev, N)
    elif stage == "prior":
        from types import SimpleNamespace

        from route3_ff_video import letters, prior

        (dest / "inputs").mkdir()
        for i, (bgr, _) in enumerate(source()):
            x, _ = letters(bgr)
            np.save(dest / f"inputs/{i:06d}.npy", x)
        prior(
            SimpleNamespace(
                output=dest,
                da3=ROOT / "models/DA3NESTED-GIANT-LARGE-1.1",
                resolution=392,
                bridge=False,
                window=11,
                prior_seed=171226,
            )
        )
        info["reserved"] = max(c["peak_reserved_gib"] for c in json.loads((dest / "prior.json").read_text()))
    elif stage == "atb":
        import route3_v2data_baseline_dev3_video as video
        from route3_v2data_bokeh_dev15 import configure_gpu

        rev = subprocess.check_output(["git", "-C", str(video.REPO), "rev-parse", "HEAD"], text=True).strip()
        if rev != video.FROZEN["author_commit"]:
            raise RuntimeError("ATB adapter revision mismatch")
        configure_gpu(30)
        torch.manual_seed(0)
        pipeline = video.get_pipeline()
        with np.load(folder / "controls.npz") as c:
            inputs = [folder / f"{j:05}.png" for j in range(1, N + 1)]
            rgb, stats = video.run_clip(
                pipeline, dest / "adapter", inputs, c["q"], c["focus"], [16.0] * N, 4, 2, range(1, N + 1)
            )
        info["inference_s"] = stats["clip_render_s"]
        encode(rgb[i + 1] for i in range(N))
    elif stage == "gs":
        from route3_ff_controlled import RADIUS
        from route3_ff_motion_video import VERSIONS
        from route3_ff_video import DEFAULT, estimate

        from route3_ff_motion.render import Render
        from src.ff_subject import distance_at, pair

        with np.load(folder / "controls.npz") as c:
            q = c["q"].astype("f") / 255.0
            fd = c["focus"]
        masks = np.load(dest / "track.npz")["masks"]
        m = np.stack(
            [
                cv2.resize(v.astype("uint8"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 0
                for v in masks
            ]
        )
        dist = distance_at(m)
        arm = VERSIONS[args.version]
        params = {
            "alpha": ROOT / "outputs/route3-ff-alpha-2026-12-16/fit/alpha.pt",
            "weights": HOME / "shutter/weights/net.pt",
            "shutter": HOME / "shutter/plates/fit/net.pt",
        }
        method = Render(HOME / "kernel", params, (arm,), device_controls=True, prune=True)

        def sequence():
            geometry = estimate(dest, DEFAULT / "layers-v3/step-2400.pt", save=False)
            for (bgr, _), (i, small, f) in zip(source(), geometry, strict=True):
                disparity = cv2.resize(q[i], (1024, 576), interpolation=cv2.INTER_AREA)
                neighbors = pair(m, i, dist) if arm == "adaptive" else None
                yield method(
                    bgr, small, f, m[i], disparity, float(fd[i]), strength=RADIUS * 0.8, adjacent=neighbors
                )[arm]

        encode(sequence())
        info.update(fallbacks=method.fast.fallbacks)
    torch.cuda.synchronize()
    info["reserved"] = max(info.get("reserved", 0.0), torch.cuda.max_memory_reserved() / 2**30)
    put(dest / ("prior-worker.json" if stage == "prior" else stage + ".json"), info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", choices=["A", "R3", "ATB"])
    parser.add_argument("--tag", default="e2e")
    parser.add_argument("--stage", choices=["track", "depth", "prior", "gs", "atb"], help=argparse.SUPPRESS)
    parser.add_argument("--da3-python", type=Path, default=ROOT.parent / "envs/infinisplat-v2/bin/python")
    parser.add_argument("--vda-python", type=Path, default=ROOT.parent / "envs/conda-magicbokeh/bin/python")
    parser.add_argument("--atb-python", type=Path, default=ROOT.parent / "envs/conda-any2bokeh/bin/python")
    args = parser.parse_args()
    if args.stage:
        import torch

        with torch.inference_mode():
            worker(args)
    else:
        driver(args)
