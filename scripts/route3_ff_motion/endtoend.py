"""Serial, fresh-process wall time for the same 25 RGB inputs and 576p output.

Run separately for A, R3, local and ATB. Each starts with decoded-input PNGs;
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
LOCAL = {"local96": 96, "local64": 64, "local48": 48, "local32": 32, "disk32": 32, "split32": 32}
RACK = ("rack2", "rack3", "rackAuto", "rackATB")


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
    order = ["track", "depth"]
    if args.version in ("ATB", "rackATB"):
        order.append("atb")
    else:
        if args.version not in LOCAL and args.version not in RACK:
            order.append("prior")
        order.append("gs")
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
                        "--frames",
                        str(args.frames),
                        "--stage",
                        step,
                        *(["--defer-vda"] if args.defer_vda else []),
                        *(["--matched"] if args.matched else []),
                        *(["--edge-arm", args.edge_arm] if args.edge_arm else []),
                        *(["--active-windows"] if args.active_windows else []),
                        *(["--compact-splat"] if args.compact_splat else []),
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
    assert count == args.frames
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
        "edge_arm": args.edge_arm,
        "defer_vda": args.defer_vda,
        "matched": args.matched,
        "active_windows": args.active_windows,
        "compact_splat": args.compact_splat,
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


def compact_run(args):
    """Run on the output volume. Retain the MP4 and measurements only."""
    import shutil
    import tempfile

    import numpy as np

    base = HOME / args.tag
    out = base / args.version
    base.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=base) as scratch:
        driver(argparse.Namespace(**{**vars(args), "tag": scratch}))
        result = Path(scratch) / args.version
        if args.check_inputs:
            for part in ("input/controls.npz", "track.npz"):
                with np.load(args.check_inputs / part) as old, np.load(result / part) as new:
                    assert set(old.files) == set(new.files)
                    for key in old.files:
                        np.testing.assert_array_equal(old[key], new[key])
        out.mkdir()
        for file in ("stats.json", "samples.json", "result.mp4"):
            shutil.copyfile(result / file, out / file)


def worker(args):
    import cv2
    import numpy as np
    import torch
    from route3_ff_atb import OUT, put

    dest = HOME / args.tag / args.version
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    n_frames = args.frames
    stage = args.stage
    info = {}
    torch.cuda.reset_peak_memory_stats()
    folder = dest / "input"

    def source():
        for i in range(n_frames):
            bgr = cv2.imread(str(folder / f"{i + 1:05}.png"))
            assert bgr.shape == (720, 1280, 3)
            yield bgr, 24.0

    def encode(sequence):
        from route3_ff_visuals import writer

        with writer(dest / "result.mp4", 24) as output:
            for rgb in sequence:
                output.append_data(rgb)

    if args.version in RACK and stage in ("gs", "atb"):
        from src.ff_disparity import RADIUS
        from src.ff_rack import background_plane, pull_curve, reframe

        with np.load(folder / "controls.npz") as raw, np.load(dest / "track.npz") as tr:
            masks = tr["masks"]
            q, anchors = raw["q"], raw["focus"]
        endpoint, count = background_plane(q, anchors, masks)
        new_q, reference, new_bg = reframe(q, anchors, masks, endpoint, 8.0, RADIUS)
        first = n_frames // 5
        last = n_frames + 1 - first
        trajectory, _ = pull_curve(reference, new_bg, first, last)
        info["rack"] = dict(
            kind="profile",
            radius720=8.0,
            source=endpoint,
            support=count,
            first=first,
            last=last,
            focus=trajectory.tolist(),
            target=new_bg,
        )

    if stage == "track":
        from route3_ff_track import subject_track

        folder.mkdir()
        for i in range(n_frames):
            k = f"{i + 1:05}.png"
            (folder / k).symlink_to((OUT / "swan/input" / k).resolve(strict=True))
        clip = {"roi": [0, 112, 512, 288], "count": n_frames, "window": 11, "bridge": False, "fps": 24.0}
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
        np.savez(dest / "track.npz", masks=np.stack([m[i] for i in range(n_frames)]))
    elif stage == "depth":
        from route3_v2data_bokeh_dev15_video import load_video_depth_model

        from route3_ff_motion.movie_inputs import estimate_depth

        net, rev = load_video_depth_model()
        if args.defer_vda:
            from src.ff_video_memory import defer_high_resolution

            defer_high_resolution(net)
        estimate_depth(dest, net, rev, n_frames, active_windows=args.active_windows)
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
            inputs = [folder / f"{j:05}.png" for j in range(1, n_frames + 1)]
            rgb, stats = video.run_clip(
                pipeline,
                dest / "adapter",
                inputs,
                new_q if args.version == "rackATB" else c["q"],
                trajectory if args.version == "rackATB" else c["focus"],
                [16.0] * n_frames,
                4,
                2,
                range(1, n_frames + 1),
            )
        info["inference_s"] = stats["clip_render_s"]
        encode(rgb[i + 1] for i in range(n_frames))
    elif stage == "gs" and args.version in RACK:
        from route3_ff_motion.rack_video import NEAR_WEIGHTS, pixels, predict
        from route3_ff_motion.render import restore
        from src.ff_near import NearLayer
        from src.ff_rack_near import use_blocker
        from src.ff_shutter import ShutterPlate

        plate = restore(ShutterPlate(), HOME / "shutter/plates/fit/net.pt")
        use_near = args.version == "rack3"
        if args.version == "rackAuto":
            use_near, counts = use_blocker(new_q, masks, reference)
            info["automatic"] = dict(enabled=use_near, max_crossing=max(counts))
        blocker = restore(NearLayer(), NEAR_WEIGHTS) if use_near else None
        size = (1024, 576)

        def rack_sequence():
            for j, (bgr, _) in enumerate(source()):
                raw = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
                field = cv2.resize(new_q[j].astype("f") / 255.0, size, interpolation=cv2.INTER_AREA)
                support = cv2.resize(masks[j].astype("uint8"), size, interpolation=cv2.INTER_NEAREST_EXACT) > 0
                scene = predict(plate, raw, support, field, float(reference[j]), RADIUS * 0.8, blocker=blocker)
                yield pixels(scene, float(trajectory[j]), samples=32, scheme="split")

        encode(rack_sequence())
    elif stage == "gs":
        from route3_ff_controlled import RADIUS
        from route3_ff_motion_video import VERSIONS
        from route3_ff_video import DEFAULT, estimate

        from route3_ff_motion.render import Render
        from src.ff_subject import distance_at, pair

        with np.load(folder / "controls.npz") as c:
            native = c["q"]
            q = native.astype("f") / 255.0
            fd = c["focus"]
        masks = np.load(dest / "track.npz")["masks"]
        m = np.stack(
            [
                cv2.resize(v.astype("uint8"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 0
                for v in masks
            ]
        )
        dist = distance_at(m)
        arm = VERSIONS["R3" if args.version in LOCAL else args.version]
        params = {
            "alpha": ROOT / "outputs/route3-ff-alpha-2026-12-16/fit/alpha.pt",
            "weights": HOME / "shutter/weights/net.pt",
            "shutter": HOME / "shutter/plates/fit/net.pt",
        }
        if args.matched:
            params["weights"] = HOME.parent / "route3-ff-camera-2026-12-17/matched/net.pt"
        cache = (
            HOME.parent / "route3-ff-stability-2026-12-17/raster" if args.active_windows else HOME / "kernel"
        )
        method = Render(cache, params, (arm,), device_controls=True, prune=True, compact=args.compact_splat)
        if args.edge_arm:
            from types import SimpleNamespace

            from route3_ff_motion.input_aperture import calibrate, check
            from src.ff_disparity import background_gain
            from src.ff_input_aperture import adjusted, discontinuity, single

            calibration = SimpleNamespace(
                input_aperture_ratio="auto",
                geometry="local",
                f_number=1.4,
                aperture_weights=None,
                rack_focus=None,
            )
            check(calibration)
            _, state = calibrate(calibration, dest, {}, native, fd, masks, RADIUS, None)
            radius = background_gain(native, fd, masks, RADIUS, 8)["native_px"] * 0.8
            info.update(input_variance=state["used"], calibration_s=state["seconds"], core_s=0.0)
        del native

        def sequence():
            geometry = (
                ((i, None, None) for i in range(n_frames))
                if args.version in LOCAL
                else estimate(dest, DEFAULT / "layers-v3/step-2400.pt", save=False)
            )
            for (bgr, _), (i, small, f) in zip(source(), geometry, strict=True):
                tic = time.monotonic()
                disparity = cv2.resize(q[i], (1024, 576), interpolation=cv2.INTER_AREA)
                neighbors = pair(m, i, dist) if arm == "adaptive" else None
                if args.edge_arm:
                    gate = discontinuity((disparity - float(fd[i])) * (RADIUS * 0.8), m[i], radius)
                    disparity = adjusted(disparity, float(fd[i]), state["used"], gate)
                image = method(
                    bgr,
                    small,
                    f,
                    m[i],
                    disparity,
                    float(fd[i]),
                    strength=RADIUS * 0.8,
                    adjacent=neighbors,
                    samples=LOCAL.get(args.version, 96),
                    scheme={"disk32": "disk", "split32": "split"}.get(args.version, "legacy"),
                    guard_steps=args.edge_arm in ("steps", "both"),
                    filter_plate=args.edge_arm in ("plate", "both"),
                )[arm]
                if args.edge_arm:
                    raw = cv2.resize(bgr, (1024, 576), interpolation=cv2.INTER_AREA)[:, :, ::-1]
                    image = single(raw, image, state["used"], gate)
                    info["core_s"] += time.monotonic() - tic
                yield image

        encode(sequence())
        info.update(fallbacks=method.fast.fallbacks, dense_retries=method.fast.dense_retries)
    torch.cuda.synchronize()
    if sys.platform == "linux":
        import resource

        info["worker_peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    info["reserved"] = max(info.get("reserved", 0.0), torch.cuda.max_memory_reserved() / 2**30)
    put(dest / ("prior-worker.json" if stage == "prior" else stage + ".json"), info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", choices=["A", "R3", "ATB", *LOCAL, *RACK])
    parser.add_argument("--tag", default="e2e")
    parser.add_argument("--frames", type=int, choices=[25, 50], default=N)
    parser.add_argument("--compact", action="store_true", help="Export only video and timing measurements")
    parser.add_argument(
        "--check-inputs", type=Path, help="Compare compact-run controls and track with a previous run"
    )
    parser.add_argument("--stage", choices=["track", "depth", "prior", "gs", "atb"], help=argparse.SUPPRESS)
    parser.add_argument("--da3-python", type=Path, default=ROOT.parent / "envs/infinisplat-v2/bin/python")
    parser.add_argument("--vda-python", type=Path, default=ROOT.parent / "envs/conda-magicbokeh/bin/python")
    parser.add_argument("--atb-python", type=Path, default=ROOT.parent / "envs/conda-any2bokeh/bin/python")
    parser.add_argument("--defer-vda", action="store_true")
    parser.add_argument("--active-windows", action="store_true")
    parser.add_argument(
        "--edge-arm",
        choices=["single", "steps", "plate", "both"],
        help="Measure one matched single-pass input-aperture setting",
    )
    parser.add_argument("--compact-splat", action="store_true")
    parser.add_argument("--matched", action="store_true", help="Use retrained local R1")
    args = parser.parse_args()
    if args.matched and args.version not in LOCAL:
        parser.error("Matched R1 is for the local camera")
    if args.edge_arm and (args.version != "split32" or not args.matched):
        parser.error("--edge-arm matches the split32 --matched preset")
    if args.stage:
        import torch

        with torch.inference_mode():
            worker(args)
    elif args.compact:
        compact_run(args)
    elif args.check_inputs:
        parser.error("--check-inputs requires --compact")
    else:
        driver(args)
