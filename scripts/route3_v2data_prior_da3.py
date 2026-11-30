"""Prepare scene-local DA3 observations in the existing InfiniSplat environment."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np
import torch

import route3_ovg_data as observations
from route3_ovg_subpixel import save_json, save_npz
from route3_v2data_B_inputs import cameras, formal_unit, observed_rgb, to_srgb8
from route3_v2data_loader import ROOT, TrainingData, read
from route3_v2data_prior_ablation import OUT, all_windows, cache_dir, view_ids


def load_views(tier, key):
    ids = view_ids(tier, key)
    if tier == "B":
        frames = [observations.TRAIN_FRAMES[i] for i in ids]
        unit = formal_unit(key)
        if unit is None:
            rows = [observations.b_input(key, frame) for frame in frames]
            return ids, [to_srgb8(x["rgb"]) for x in rows], np.stack([x["K"] for x in rows]), np.stack([x["pose"] for x in rows])
        K, poses = cameras(unit)
        return ids, [to_srgb8(observed_rgb(unit, f)) for f in frames], np.repeat(K[None], len(frames), axis=0), poses[np.asarray(frames)-1]

    path = Path(key)
    metadata = read(path)
    images, intrinsics, poses = [], [], []
    for i in ids:
        row = metadata["rows"][i]
        image = cv2.imread(str(path.parent / "input-resized" / f"f{i:03d}.png"))
        raw = cv2.imread(str(ROOT / row["image"]))
        if image is None or raw is None:
            raise FileNotFoundError(f"Missing observed image {path.parent.name} frame {i}")
        matrix = np.asarray(row["K"], dtype=np.float32).copy()
        matrix[:2] *= np.asarray([image.shape[1]/raw.shape[1], image.shape[0]/raw.shape[0]])[:, None]
        images.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        intrinsics.append(matrix)
        poses.append(row["c2w"])
    return ids, images, np.stack(intrinsics), np.asarray(poses,np.float32)


def run_mode(model, mode, ids, images, intrinsics, poses, size):
    condition = (dict(extrinsics=np.linalg.inv(poses), intrinsics=intrinsics.copy())
                 if mode == "provided" else {})
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    result = model.inference(images, process_res=min(size,max(images[0].shape[:2])), **condition)
    torch.cuda.synchronize()
    seconds = time.monotonic()-start
    peak = torch.cuda.max_memory_reserved()/2**30
    h, w = images[0].shape[:2]
    z = np.stack([cv2.resize(x, (w,h), interpolation=cv2.INTER_LINEAR) for x in result.depth]).astype(np.float32)
    if result.conf is None:
        raise ValueError("DA3 output lacks depth confidence")
    raw_conf = np.stack([cv2.resize(x, (w,h), interpolation=cv2.INTER_LINEAR) for x in result.conf]).astype(np.float32)
    valid = np.isfinite(z) & (z >= .05) & (z <= 200.) & np.isfinite(raw_conf) & (raw_conf > 1.)
    if len(z) != len(ids) or not valid.reshape(len(ids),-1).any(1).all():
        raise ValueError("DA3 depth and confidence do not cover the original source views")
    # The official depth head returns 1 + exp(logit). Map it monotonically to [0,1].
    conf = np.where(valid, 1. - 1./raw_conf.clip(min=1.), 0.)
    extrinsic = np.asarray(result.extrinsics)
    if extrinsic.shape not in ((len(ids),3,4),(len(ids),4,4)) or not np.isfinite(extrinsic).all():
        raise ValueError(f"DA3 OpenCV world-to-camera matrix shape is {extrinsic.shape}")
    predicted_K = np.asarray(result.intrinsics, dtype=np.float32)
    if predicted_K.shape != (len(ids),3,3) or not np.isfinite(predicted_K).all():
        raise ValueError("DA3 intrinsics do not align with the source views")
    w2c = np.repeat(np.eye(4,dtype=np.float32)[None],len(ids),axis=0)
    w2c[:,:3] = extrinsic[:,:3]
    recovered = np.linalg.inv(w2c)
    if mode == "provided" and not np.allclose(recovered, poses, atol=1e-4, rtol=1e-5):
        raise ValueError("DA3 conditioned poses do not round-trip in the original camera gauge")
    audit = dict(seconds=seconds, peak_reserved_gib=peak, frames=len(ids), valid_fraction=float(valid.mean()),
                 metric=bool(result.is_metric), native_shape=list(result.depth.shape[1:]))
    arrays = dict(indices=np.asarray(ids), depth=np.where(valid,z,0.).astype(np.float16),
                  confidence=conf.astype(np.float16), pose=recovered, predicted_K=predicted_K)
    return arrays, audit


def development():
    from route3_ovg_1c_evaluate import case_frames
    from route3_v2data_B_inputs import library_unit_paths
    for unit in library_unit_paths("dev"):
        yield "B",unit.name
    for name in sorted({row[0] for row in case_frames()}):
        yield "B",name


def windows(output, stage):
    if stage == "development":
        return list(development())
    if stage == "all":
        return read(output / "da3-plan.json")["planned"]
    grouped = defaultdict(list)
    for tier, key in all_windows(TrainingData()):
        grouped[tier].append(key)
    return [(tier,keys[i]) for tier,keys in grouped.items() for i in (0,len(keys)//2,len(keys)-1)]


def main():
    from depth_anything_3.api import DepthAnything3

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("qualification", "development", "all"))
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--max-side", type=int, default=504)
    parser.add_argument("--tier", choices=("B","C","G","R"))
    parser.add_argument("--tail", type=int)
    cfg = parser.parse_args()
    if (cfg.tier or cfg.tail) and cfg.stage != "all":
        parser.error("Partial window selection applies only to the planned training cache")
    if cfg.tail is not None and (not cfg.tier or cfg.tail < 1):
        parser.error("--tail requires a tier and a positive window count")
    subprocess.run(["nvidia-smi","--query-gpu=memory.used,memory.total,utilization.gpu","--format=csv"],check=True)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(22*2**30/torch.cuda.get_device_properties(0).total_memory)
    model = DepthAnything3.from_pretrained(str(cfg.weights)).eval().to("cuda")
    reports = defaultdict(list)
    failures = Counter()
    previous_tier = None
    planned = windows(cfg.output,cfg.stage)
    if cfg.tier:
        planned = [(tier,key) for tier,key in planned if tier==cfg.tier]
    if cfg.tail is not None:
        planned = planned[-cfg.tail:]
    for tier,key in planned:
        if tier != previous_tier:
            torch.cuda.empty_cache()
            previous_tier = tier
        directory = cache_dir(cfg.output,tier,key)
        try:
            modes = [m for m in ("provided","estimated") if not (directory/f"{m}.json").is_file()]
            if modes:
                started = time.monotonic()
                ids, images, K, poses = load_views(tier,key)
                prep_seconds = time.monotonic()-started
                for mode in modes:
                    start = time.monotonic()
                    arrays, audit = run_mode(model,mode,ids,images,K,poses,cfg.max_side)
                    audit["observation_io_seconds"] = prep_seconds
                    save_npz(directory/f"{mode}.npz",**arrays)
                    audit.update(model=cfg.weights.name, wall_seconds=time.monotonic()-start)
                    save_json(directory/f"{mode}.json",audit)
            pair = {m: read(directory/f"{m}.json") for m in ("provided","estimated")}
            reports[tier].append(pair)
            print("DA3_WINDOW",tier,directory.name,pair,flush=True)
        except (OSError,RuntimeError,ValueError) as error:
            if cfg.stage == "qualification":
                raise
            failures[tier] += 1
            save_json(directory/"failure.json",dict(reason=str(error)))
            torch.cuda.empty_cache()
            print("DA3_SKIP",tier,directory.name,type(error).__name__,str(error),flush=True)
    if cfg.stage == "qualification":
        estimate={tier:float(np.median([sum(row[m]["wall_seconds"] for m in row)+row["provided"]["observation_io_seconds"]
                                      for row in samples])) for tier,samples in reports.items()}
        save_json(cfg.output/"da3-qualification.json",dict(model=cfg.weights.name,
                  release_source="https://github.com/ByteDance-Seed/Depth-Anything-3",samples=reports,
                  combined_seconds_by_tier=estimate))
    elif not cfg.tier:
        save_json(cfg.output/f"da3-{cfg.stage}-completion.json",dict(model=cfg.weights.name,
                  windows={tier:len(rows) for tier,rows in reports.items()},failures=dict(failures)))


if __name__ == "__main__":
    main()
