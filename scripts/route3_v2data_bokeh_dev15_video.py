"""Try the frozen Any-to-Bokeh video pipeline after the still methods publish."""
import argparse
import hashlib
import subprocess
import sys
from collections import defaultdict
from time import monotonic

import cv2
import numpy as np
import torch

from route3_v2data_bokeh_dev15 import (
    OUT, ROOT, SHAPE, arrays, central_square, coc_slope, configure_gpu, model_canvas, packets,
    p1_control, q8, read, write,
)
import route3_v2data_baseline_dev3_video as video
from route3_v2data_baseline_dev3_methods import unit_range

# Two groups cannot flush the latent cache on its first invocation.
WINDOW, DECODE, SMOKE_LENGTH = 4, 2, 8
METHOD = "any2bokeh-native"
SMOKE_SCENE = "development-001"


def source_groups(output, smoke):
    groups = defaultdict(list)
    for scene, frame, file, meta in packets(output):
        if not smoke or (scene.startswith(SMOKE_SCENE) and frame == 1):
            groups[scene].append((frame, file, meta))
    return groups


def load_video_depth_model():
    from xformers.ops.fmha import _set_use_fa3

    configure_gpu(20)
    _set_use_fa3(False)
    spec = read(ROOT / "configs/davis-eval-v2.json")["vda"]
    repo = (ROOT / spec["repository"]).resolve()
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if commit != spec["commit"]:
        raise ValueError("Unmatched frozen Video Depth Anything revision")
    sys.path.insert(0, str(repo))
    from video_depth_anything.video_depth import VideoDepthAnything

    net = VideoDepthAnything(encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024])
    net.load_state_dict(torch.load(ROOT / spec["checkpoint"], map_location="cpu", weights_only=True), strict=True)
    net.cuda().eval()
    return net, commit


def video_depth(output, smoke, *, sequences=None, stage=None):
    from route3_v2data_B_inputs import formal_unit, observed_rgb, to_srgb8

    net, commit = load_video_depth_model()
    length = SMOKE_LENGTH if smoke else 60
    if sequences is None:
        sequences = {scene: range(1, length + 1) for scene in source_groups(output, smoke)}
    stage = stage or ("smoke" if smoke else "full")
    failures, completed = [], 0
    for scene, frame_numbers in sequences.items():
        folder = output / "video" / stage / scene
        folder.mkdir(parents=True, exist_ok=True)
        try:
            if not (folder / "depth.npz").is_file():
                unit = formal_unit(scene)
                frames = np.stack([to_srgb8(observed_rgb(unit, i)) for i in frame_numbers])
                torch.cuda.reset_peak_memory_stats()
                start = monotonic()
                depth, _ = net.infer_video_depth(frames, 1, input_size=518, device="cuda", fp32=False)
                torch.cuda.synchronize()
                disparity = np.uint8(unit_range(depth) * 255)
                for i, frame in enumerate(frames, 1):
                    destination = folder / f"{i:05d}.png"
                    image = q8(model_canvas(frame.astype(np.float32) / 255))[..., ::-1]
                    if not destination.is_file() and not cv2.imwrite(str(destination), image):
                        raise OSError(destination)
                arrays(folder / "depth.npz", disparity=disparity)
                write(folder / "depth.json", dict(frame_count=len(frames), source_frames=list(frame_numbers),
                    author_commit=commit, seconds=monotonic() - start,
                    peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                    peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30))
            completed += 1
            print("ATB_VDA", scene, len(frame_numbers), flush=True)
        except (ValueError, KeyError, OSError, RuntimeError, FloatingPointError) as error:
            failures.append(dict(scene=scene, reason=str(error)))
            if smoke or "out of memory" in str(error).lower():
                break
    write(output / "video" / f"{stage}-depth.json",
          dict(completed=completed, failures=failures, peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
               peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30))
    if smoke and completed != 1:
        raise RuntimeError("The native video-depth smoke did not complete")


def evaluate(output, smoke):
    configure_gpu(30)
    cv2.setNumThreads(2)
    video.OUT = output
    rev = subprocess.check_output(["git", "-C", str(video.REPO), "rev-parse", "HEAD"], text=True).strip()
    if rev != video.FROZEN["author_commit"]:
        raise ValueError("Unmatched frozen Any-to-Bokeh revision")
    timing_started = monotonic()
    audited = dict(status="待跑", author_commit=rev,
        config_sha256=hashlib.sha256(video.REFERENCE.read_bytes()).hexdigest(),
        window=WINDOW, decode_chunk_size=DECODE, overlap_frames=WINDOW // 2,
        frame_count=SMOKE_LENGTH if smoke else 60, vram_cap_gib=30, completed=0, failures=[], peak_allocated_gib=0.,
        peak_reserved_gib=0.)
    destination = output / ("video/smoke-render.json" if smoke else f"inventory/{METHOD}.json")
    stage = "smoke" if smoke else "full"
    failed_memory = False
    try:
        pipe = video.get_pipeline()
        response = 1. if smoke else video.calibrate(pipe, WINDOW, DECODE, f"w{WINDOW}-d{DECODE}")
        for scene, frames in source_groups(output, smoke).items():
            images, rows = defaultdict(dict), defaultdict(list)
            folder = output / "video" / stage / scene
            if not (folder / "depth.npz").is_file():
                audited["failures"].append(dict(scene=scene, reason="native video depth missing"))
                continue
            with np.load(folder / "depth.npz") as d:
                relative = d["disparity"]
            disparity = q8(np.stack([model_canvas(d.astype(np.float32) / 255) for d in relative]))
            sequence = np.arange(1, len(relative) + 1)
            inputs = [folder / f"{i:05d}.png" for i in sequence]
            fits = {}
            selected = defaultdict(list)
            for frame, file, meta in frames:
                try:
                    with np.load(file.with_suffix(".npz")) as raw:
                        K = raw["K"]
                        _, fits[frame] = p1_control(disparity[frame-1].astype(np.float32) / 255,
                                                    raw["gt"], raw["background"], 1.)
                    for case in meta["cases"]:
                        for mode in ("P", "G"):
                            focus = case["focus_m"] if mode == "P" else case["gt_focus"]
                            selected[case["fstop"], case["focus_index"], mode].append((frame, K, focus, case))
                except (ValueError, KeyError, OSError, RuntimeError, FloatingPointError) as error:
                    audited["failures"].append(dict(scene=scene, frame=frame, reason=str(error)))
            for (stop, index, mode), cases in sorted(selected.items()):
                if smoke and (stop, index, mode) != (1.4, 0, "P"):
                    continue
                try:
                    keep = [frame for frame, _, _, _ in cases]
                    foci, scale = [], []
                    for frame, K, focus, _ in cases:
                        fit = fits[frame]
                        foci.append(fit["a"] / focus + fit["b"])
                        scale.append(coc_slope(K, stop, focus) * SHAPE[0] / 512 / abs(fit["a"]) / response)
                    clip = folder / f"controls-N{stop:g}-F{index}-{mode}"
                    pictures, resource = video.run_clip(pipe, clip, inputs, disparity,
                        np.interp(sequence, keep, foci), np.interp(sequence, keep, scale), WINDOW, DECODE, keep)
                    for k in ("peak_allocated_gib", "peak_reserved_gib"):
                        audited[k] = max(audited[k], resource[k])
                    for frame, _, focus, case in cases:
                        images[frame][f"{case['id']}/{mode}"] = central_square(pictures[frame].astype(np.float32) / 255)
                        rows[frame].append(dict(case=case["id"], mode=mode, focus_index=index,
                            protocol="P1" if mode == "P" else "G", fstop=stop, focus_m=focus, seconds=resource["render_s"]))
                    print("ATB_RENDERED", scene, stop, index, mode, len(keep), flush=True)
                except (ValueError, KeyError, OSError, RuntimeError, FloatingPointError) as error:
                    audited["failures"].append(dict(scene=scene, stop=stop, focus_index=index,
                                                     mode=mode, reason=str(error)))
                    if isinstance(error, torch.OutOfMemoryError) or "out of memory" in str(error).lower():
                        failed_memory = True
                        break
            for frame in rows:
                base = (output / "video/smoke-result" if smoke else
                        output / "predictions" / METHOD / scene / f"f{frame:03d}")
                arrays(base.with_suffix(".npz"), **images[frame])
                write(base.with_suffix(".json"), dict(rows=rows[frame]))
                audited["completed"] += len(rows[frame])
            if failed_memory:
                break
        audited["status"] = "本机显存不足" if failed_memory else ("已评" if audited["completed"] else "最小设置失败")
        audited["radius_per_native_strength"] = response if not smoke else None
    except (ValueError, KeyError, OSError, RuntimeError, ImportError, FloatingPointError) as error:
        audited["failures"].append(dict(reason=f"{type(error).__name__}: {error}"))
        audited["status"] = "本机显存不足" if "out of memory" in str(error).lower() else "最小设置失败"
    finally:
        audited["wall_seconds"] = monotonic() - timing_started
        audited["peak_allocated_gib"] = max(audited["peak_allocated_gib"], torch.cuda.max_memory_allocated() / 2**30)
        audited["peak_reserved_gib"] = max(audited["peak_reserved_gib"], torch.cuda.max_memory_reserved() / 2**30)
        write(destination, audited)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("depth", "render"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=type(OUT), default=OUT)
    args = parser.parse_args()
    (video_depth if args.action == "depth" else evaluate)(args.output, args.smoke)
