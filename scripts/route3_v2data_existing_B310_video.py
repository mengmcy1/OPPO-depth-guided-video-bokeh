"""Add the frozen eight-frame Any-to-Bokeh adapter on the B310 common cohort."""
import argparse
import hashlib
import subprocess
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
import torch

from route3_v2data_bokeh_dev15_video import DECODE, WINDOW, video_depth
from route3_v2data_bokeh_dev15 import (
    SHAPE, arrays, central_square, coc_slope, configure_gpu, model_canvas, p1_control, q8,
)
from route3_v2data_existing_B310 import ATB, DEV15, FRAME, OUT, packets, read, write
from route3_v2data_existing_B310_report import common_cases
import route3_v2data_baseline_dev3_video as video


SOURCE_FRAMES = tuple(range(27, 35))
LOCAL_FRAME = SOURCE_FRAMES.index(FRAME) + 1
DEPTH_STAGE = "b310-eight-frames"


def render_clip(pipe, output, scene, packet, meta, response):
    folder = output/"video"/DEPTH_STAGE/scene
    dest = output/"predictions"/ATB/scene/"f030"
    started = monotonic()
    with np.load(folder/"depth.npz") as depth, np.load(packet.with_suffix(".npz")) as inputs:
        if read(folder/"depth.json")["source_frames"] != list(SOURCE_FRAMES):
            raise ValueError("The stored eight-frame depth cache has the wrong source frames")
        disparity = q8(np.stack([model_canvas(d.astype(np.float32)/255) for d in depth["disparity"]]))
        K = inputs["K"]
        _, fit = p1_control(disparity[LOCAL_FRAME-1].astype(np.float32)/255, inputs["gt"], inputs["background"], 1.)
    sources = [folder/f"{i:05d}.png" for i in range(1, len(SOURCE_FRAMES)+1)]
    pictures, rows, failures = {}, [], []
    for case in meta["cases"]:
        cid, focus = case["id"], case["focus_m"]
        focal = fit["a"]/focus + fit["b"]
        scale = coc_slope(K, case["fstop"], focus)*SHAPE[0]/512/abs(fit["a"])/response
        try:
            image, resource = video.run_clip(pipe, folder/f"control-{cid}-P", sources, disparity,
                [focal]*len(sources), [scale]*len(sources), WINDOW, DECODE, [LOCAL_FRAME])
            picture = central_square(image[LOCAL_FRAME].astype(np.float32)/255)
            if picture.shape != (512, 512, 3) or not np.isfinite(picture).all():
                raise ValueError("Any-to-Bokeh returned a malformed target frame")
            pictures[f"{cid}/P"] = picture
            rows.append(dict(case=cid, mode="P", focus_m=focus, focus_index=case["focus_index"],
                             protocol="P1", fstop=case["fstop"], seconds=resource["clip_render_s"],
                             resource=resource))
        except (ValueError, KeyError, OSError, RuntimeError, FloatingPointError) as error:
            failures.append(dict(scene=scene, case=cid, reason=str(error)))
            if "out of memory" in str(error).lower():
                raise
    arrays(dest.with_suffix(".npz"), **pictures)
    manifest = dict(rows=rows, failures=failures, fit=fit, seconds=monotonic()-started)
    write(dest.with_suffix(".json"),manifest)
    return manifest


def render(output, scene_ids):
    configure_gpu(26)
    cv2.setNumThreads(2)
    archived = read(DEV15/"inventory"/f"{ATB}.json")
    revision = subprocess.check_output(["git", "-C", str(video.REPO), "rev-parse", "HEAD"], text=True).strip()
    config_sha = hashlib.sha256(video.REFERENCE.read_bytes()).hexdigest()
    if revision != archived["author_commit"] or config_sha != archived["config_sha256"]:
        raise ValueError("Any-to-Bokeh no longer matches the development-set revision or configuration")
    if (WINDOW, DECODE, WINDOW//2) != (archived["window"],archived["decode_chunk_size"],archived["overlap_frames"]):
        raise ValueError("Any-to-Bokeh window, decoding and overlap must match the development setting")
    response = archived["radius_per_native_strength"]
    started = monotonic()
    pipe = video.get_pipeline()
    failures, elapsed = [], []
    allocated = reserved = 0.
    completed = 0
    for scene, _, packet, meta in packets(output, scene_ids):
        dest = output/"predictions"/ATB/scene/"f030.json"
        try:
            result = read(dest) if dest.is_file() else render_clip(pipe, output, scene, packet, meta, response)
            elapsed.append(result["seconds"])
            for row in result["rows"]:
                resource = row["resource"]
                allocated = max(allocated, resource["peak_allocated_gib"])
                reserved = max(reserved, resource["peak_reserved_gib"])
            failures.extend(result["failures"])
            completed += len(result["rows"])
            print("B310_ATB", scene, len(result["rows"]), round(result["seconds"], 2), flush=True)
        except (ValueError, KeyError, OSError, RuntimeError, FloatingPointError) as error:
            failures.append(dict(scene=scene,reason=str(error)))
            print("B310_ATB_SKIP", scene, str(error), flush=True)
            if "out of memory" in str(error).lower():
                raise
    write(output/"inventory"/f"{ATB}.json", dict(
        status="已评", author_commit=revision, config_sha256=config_sha, selected_scenes=len(scene_ids),
        source_frames=list(SOURCE_FRAMES), target_frame=FRAME, fstop=1.4, mode="P1",
        window=WINDOW, overlap_frames=WINDOW//2, decode_chunk_size=DECODE,
        expected=sum(len(meta["cases"]) for _, _, _, meta in packets(output, scene_ids)),
        completed=completed, failures=failures, radius_per_native_strength=response,
        peak_allocated_gib=allocated, peak_reserved_gib=reserved,
        median_seconds_per_scene=float(np.median(elapsed)) if elapsed else None,
        wall_seconds=monotonic()-started))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("depth","render"))
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("--limit",type=int)
    args = parser.parse_args()
    scenes = list(common_cases(args.output))[:args.limit]
    if args.action == "depth":
        video_depth(args.output,False,sequences=dict.fromkeys(scenes,SOURCE_FRAMES),stage=DEPTH_STAGE)
    else:
        render(args.output,scenes)
