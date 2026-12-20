"""25-frame synchronized profiles on the four fixed efficiency clips.

The 32 GiB ATB control uses W4 / overlap 2 / decoding 2, unlike the frozen
quality run at W8. The logged warm-up outputs can be scored separately.
This script neither changes the frozen harness nor its registered tables.
"""

import argparse
import csv
import json
import os
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
import torch
from measure_efficiency import (
    CoreMeter,
    ParticipatingParameters,
    assert_idle_gpu,
    gpu_processes,
)
from route3_ff_optics.data import ROOT, dump

from .inputs import DEST, save

CONFIG = ROOT / "configs/efficiency-track-a.json"
FOLDER = DEST / "profile"


def exclusive():
    others = set(gpu_processes()) - {os.getpid()}
    if others:
        raise RuntimeError("A second process appeared, stop measurement")


@contextmanager
def monitor():
    samples = []
    failures = []
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            try:
                value = subprocess.check_output(
                    ["nvidia-smi", "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    text=True,
                )
                samples.append(int(value.strip()))
            except (OSError, subprocess.SubprocessError, ValueError) as ex:
                failures.append(type(ex).__name__)
                return
            stop.wait(0.2)

    thread = threading.Thread(target=sample)
    thread.start()
    try:
        yield samples
    finally:
        stop.set()
        thread.join()
        if failures or not samples:
            raise RuntimeError(failures)


def atb_pipe():
    from route3_v2data_baseline_dev3_video import FROZEN, REPO, get_pipeline

    if (
        subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
        != FROZEN["author_commit"]
    ):
        raise RuntimeError("ATB revision changed")
    return get_pipeline()


def atb(pipe, scene, csvpath, meter):
    from utils.dataset import (
        BokehCocMPIDatasetWholeVid,
        collate_fn_val_coc_mpi_whole_video,
    )

    ds = BokehCocMPIDatasetWholeVid(str(csvpath), sample_size=(576, 1024), group_frames=4, overlap_frames=2)
    data = collate_fn_val_coc_mpi_whole_video([ds[0]])
    n = data["coc"].shape[0]
    cache = None
    images = []
    for j in range(0, n, 2):
        vals = {
            k: data[k][j : j + 2].to(
                "cuda", dtype=torch.float32 if k in ("pixel_values", "coc") else torch.float16
            )
            for k in ("pixel_values", "coc", "k", "mpi_mask", "weight")
        }
        out, cache = meter.call(
            "ATB",
            pipe,
            vals["coc"],
            vals["pixel_values"],
            input_k=vals["k"],
            mpi_mask=vals["mpi_mask"],
            weight=vals["weight"],
            latent_cache=cache,
            is_last_batch=j + 2 >= n,
            overlap_frame=2,
            height=576,
            width=1024,
            num_frames=4,
            decode_chunk_size=2,
            motion_bucket_id=127,
            fps=7,
            noise_aug_strength=0.0,
            num_inference_steps=1,
            generator=torch.Generator(device="cpu").manual_seed(0),
            batch_size=vals["weight"].shape[0],
            output_type="pt",
        )
        assert out[0].device.type == "cuda"
        images.extend(x.permute(1, 2, 0).detach().cpu().numpy() for x in out[0])
        del out, vals
    return images, 0.0


def ours(model, scene, csvpath, meter):
    from src.ff_ordered_query import render_stack, witnesses
    from src.ff_quadrature import pupil

    from .planes import estimate, inputs, ranks
    from .project import register

    net, cfg = model
    rgb, disp, f, command = inputs(scene)
    start = time.perf_counter()
    index, levels = ranks(disp)
    movement = estimate(rgb, index, levels)
    registered = [register(j, len(index), movement) for j in range(len(index))]
    adaptation = time.perf_counter() - start
    colors = torch.from_numpy(rgb).to("cuda").permute(0, 3, 1, 2).contiguous().float() / 255
    masks = torch.from_numpy(index).cuda().long()
    d = torch.from_numpy(levels).cuda()
    focus = torch.from_numpy(f).cuda()
    k = d.new_tensor(command)
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")

    def one(j, ids, reg):
        bank = witnesses(colors[ids], masks[ids], reg)
        y = net(colors[j], masks[j], d[j], bank, mode=cfg["mode"])
        return render_stack(y, d[j], focus[j], k, disk, method=cfg["project"], chunk=8, scale=1.25)

    images = []
    for j, (ids, reg) in enumerate(registered):
        reg = torch.as_tensor(reg, device="cuda", dtype=torch.float32)
        frame = meter.call("query_and_render", one, j, ids, reg)
        images.append(frame.permute(1, 2, 0).cpu().numpy())
    return images, adaptation


def summary(samples):
    groups = {}
    for key in sorted({r["K"] for r in samples}):
        rows = [v for v in samples if v["K"] == key]
        summary = {}
        for metric in ("seconds", "core", "adaptation"):
            x = np.array([s[metric] for s in rows])
            summary[metric] = [float(x.mean()), float(x.std())]
        groups[key] = summary
    mean = {
        k: float(np.mean([x[k][0] for x in groups.values()])) for k in ("seconds", "core", "adaptation")
    }
    mean["fps"] = 25 / mean["seconds"]
    mean["core_ms_per_frame"] = mean["core"] * 1000 / 25
    mean["n"] = len(samples)
    for k in ("allocated", "reserved", "device_sample"):
        mean[k] = max(x[k] for x in samples)
    return {"byK": groups, "mean": mean}


@torch.inference_mode()
def run(args):
    from route3_v2data_bokeh_dev15 import configure_gpu

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("First check nvidia-smi, then select GPU 0 explicitly")
    assert_idle_gpu()
    cfg = json.loads(CONFIG.read_text())
    target = FOLDER / args.method
    if (target / "results.json").exists():
        raise FileExistsError(target)
    target.mkdir(exist_ok=True, parents=True)
    configure_gpu(30)
    torch.set_num_threads(cfg["torch_threads"])
    cv2.setNumThreads(2)
    torch.manual_seed(0)
    meter = CoreMeter()
    if args.method == "atb4":
        model = atb_pipe()
        fn = atb
        roots = {k: getattr(model, k) for k in ("unet", "vae", "image_encoder")}
    else:
        from .project import restore

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        model = restore(args.method)
        fn = ours
        roots = {args.method: model[0]}
    tracker = ParticipatingParameters(roots)
    runtime = {
        "method": args.method,
        "pytorch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "tf32": torch.backends.cudnn.allow_tf32,
        "threads": torch.get_num_threads(),
        "cpu_quota": Path("/sys/fs/cgroup/cpu.max").read_text().strip(),
        "params_loaded": sum(p.numel() for mod in roots.values() for p in mod.parameters()),
        "resolution": cfg["resolution"],
        "frames": cfg["frames"],
        "input": "efficiency-track-a.json",
        "time": "sync + perf_counter, separate full 25 frames, CPU RGB8 conversion included in E2E",
        "core": "ATB W4 overlap2 decode2 or Query and rendering; CPU registration in E2E only",
        "memory": "GiB, PyTorch allocator, nvidia-smi samples approx 200ms",
    }
    records = []
    for scene, k in zip(cfg["scenes"], cfg["K"], strict=True):
        measurements = target / f"{scene}.json"
        if measurements.exists():
            records += json.loads(measurements.read_text())
            continue
        rows = []
        folder = ROOT / cfg["input"] / scene
        csvpath = target / f"{scene}.csv"
        if not csvpath.exists():
            with csvpath.open("x") as f:
                csv.writer(f).writerows(
                    [["aif_folder", "disp_folder", "k"], [folder / "rgb", folder / "disparity", k]]
                )
        for j in range(-cfg["warmup_clips_per_scene"], cfg["repeats_per_scene"]):
            exclusive()
            meter.reset()
            with monitor() as samples:
                meter.sync()
                torch.cuda.reset_peak_memory_stats()
                t = time.perf_counter()
                output, adaptation = fn(model, scene, csvpath, meter)
                video = np.stack([np.uint8(np.round(np.clip(im, 0, 1) * 255)) for im in output])
                meter.sync()
                duration = time.perf_counter() - t
            exclusive()
            if video.shape != (25, 576, 1024, 3) or not 0 < meter.seconds <= duration:
                raise RuntimeError("Output layout or timer invalid")
            if not all(im.max() > im.min() and np.isfinite(im).all() for im in output):
                raise FloatingPointError((scene, j))
            if j == -1:
                if args.method != "atb4":
                    original = DEST / "proxy" / "renders" / scene / (args.method + ".npy")
                    ref = np.load(original, mmap_mode="r")
                    difference = cv2.absdiff(video.reshape(-1, 1024, 3), ref.reshape(-1, 1024, 3))
                    # CUDA rasterizer reduction can move values across a rounding threshold.
                    if difference.max() > 1 or difference.mean() > 1e-4:
                        raise RuntimeError((scene, difference.max(), difference.mean()))
                saved = target / (scene + ".npy")
                if not saved.exists():
                    save(saved, video)
            else:
                rows.append(
                    {
                        "clip": scene,
                        "K": k,
                        "rep": j,
                        "seconds": duration,
                        "core": meter.seconds,
                        "adaptation": adaptation,
                        "allocated": torch.cuda.max_memory_allocated() / 2**30,
                        "reserved": torch.cuda.max_memory_reserved() / 2**30,
                        "device_sample": max(samples) / 1024,
                    }
                )
            print(args.method, scene, j, round(meter.seconds, 3), round(duration, 3), flush=True)
            del video, output
        records.extend(rows)
        dump(measurements, rows)
    if len(records) != len(cfg["scenes"]) * cfg["repeats_per_scene"]:
        raise ValueError("Wrong repeat count")
    runtime["params_active"] = tracker.summary()["active_parameters"]
    if runtime["params_active"] == 0:
        raise ValueError("Only fully new timings can report active parameters")
    result = {"runtime": runtime, **summary(records)}
    dump(target / "results.json", result)
    print(result["mean"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("method", choices=["atb4", "ordered", "planar"])
    run(p.parse_args())
