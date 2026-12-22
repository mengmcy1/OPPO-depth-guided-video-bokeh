"""Rebuild only missing real-video predictions for the overall evaluation.

The input side uses the frozen RGB-derived controls. No annotation is read
until scoring. Publish clips only after all 25 frames are present. This is
a quality run, never a source of latency or memory comparisons.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from src.ff_quadrature import pupil
from src.ff_query_flow import bidirectional_pairs
from src.ff_step_inference import StepRenderer
from src.ff_step_layers import integrate
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .cover_eval import prepare_tracked, read_heads
from .davis import EXAMPLES
from .edge_profile import baseline
from .edge_real import camera
from .motion_replay import Models
from .motion_variants import PRIORS, frame_path, read_frames
from .stats import read
from .step_real import byte, original


def control(args, name, prior):
    src = args.real if name in EXAMPLES else args.visibility / "survey"
    return camera(SimpleNamespace(data=args.data, guard=args.guard, out=src), name, prior)


def directory(args, code, prior, arm):
    return args.out / "hold" / code / prior / arm


def put(path, im):
    if im.shape != (576, 1024, 3) or im.dtype != np.uint8:
        raise ValueError("Expected a 576p RGB8 image")
    ok, blob = cv2.imencode(".png", im[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise OSError(path)
    if path.exists():
        np.testing.assert_array_equal(cv2.imread(str(path))[:, :, ::-1], im)
        return
    with path.open("xb") as f:
        f.write(blob.tobytes())


def version_frames(args, code, p, j):
    """Return prior release, optional general correction and accepted offline candidate."""
    if code in EXAMPLES:
        before = read_frames(args.real / p / code / f"{j:05}.npz")["after"]
        with np.load(frame_path(args.visibility / "motion-sites", code, p, j)) as z:
            now = before + z["fixed"] if bool(z["active"]) else before
    elif code == "dog-agility":
        with np.load(args.poles / f"trace/{code}/{p}/{j:05}.npz") as z:
            before = z["raw"] + z["base"]
            now = before + z["delta"]
        with np.load(args.poles / f"series/{code}/{p}/{j:05}.npz") as z:
            return {"previous": before, "step": now, "latest": now + z["series"]}
    else:
        root = directory(args, code, p, "step")
        now = cv2.imread(str(root / f"{j:05}.png"))[:, :, ::-1]
        dpath = root / f"{j:05}.delta.png"
        before = now - cv2.imread(str(dpath))[:, :, ::-1] if dpath.exists() else now
    return {"previous": before, "step": now, "latest": now}


def comparison_frame(args, code, p, j):
    root = args.real / "atb" / p / code if code in EXAMPLES else directory(args, code, p, "ATB")
    return cv2.imread(str(root / f"{j:05}.png"))[:, :, ::-1]


def remaining(args):
    return sorted(set(read(args.guard)) - set(EXAMPLES))


def ready(folder):
    if (folder / "done.json").exists():
        meta = read(folder / "done.json")
        if meta["frames"] != 25 or not all((folder / f"{i:05}.png").exists() for i in range(25)):
            raise ValueError(f"Incomplete existing archive {folder}")
        return True
    return False


def publish(folder, tag, focus, p, code, tasks):
    for t in tasks:
        t.result()
    dump(folder / "done.json", dict(prior=p, clip=code, k=16, frames=25, track=tag, focus=focus.tolist()))
    print(folder.name, p, code, "ready", flush=True)


@torch.inference_mode()
def reference(args):
    render = baseline(args)
    clips = remaining(args)
    plan = [(p, code) for p in PRIORS for code in clips]
    with ThreadPoolExecutor(2) as pool:
        for p, code in plan[args.start : args.stop]:
            folder = directory(args, code, p, "ATB")
            if ready(folder):
                continue
            folder.mkdir(exist_ok=True, parents=True)
            signals = control(args, code, p)
            torch.manual_seed(0)
            frames = render(code, signals, "ATB")
            assert frames.shape == (25, 576, 1024, 3)
            tasks = [pool.submit(put, folder / f"{j:05}.png", im) for j, im in enumerate(frames)]
            publish(folder, signals[0], signals[-1], p, code, tasks)


@torch.no_grad()
def ours(args):
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    cover = read_heads(args.archive / "models", ["motion_gs"])["motion_gs"][0]
    nets, raft = Models(), load_raft()
    with ThreadPoolExecutor(4) as pool, ThreadPoolExecutor(2) as writer:
        for code in remaining(args)[args.start : args.stop]:
            if code == "dog-agility":
                continue
            signals = {}
            raw = None
            summary = read(args.visibility / f"survey/audit/{code}/summary.json")
            for p in PRIORS:
                folder = directory(args, code, p, "step")
                if ready(folder):
                    continue
                folder.mkdir(exist_ok=True, parents=True)
                source = control(args, code, p)
                obs, c, *_ = prepare_tracked(args.source, code, *source)
                if raw is not None:
                    np.testing.assert_array_equal(obs, raw)
                raw = obs
                tracker = StepRenderer(args.steps, disk, c.radius, c.radius, 1.5 * c.radius)
                signals[p] = source, c, tracker, folder
            if not signals:
                continue
            jobs = []
            for j, _, flows in bidirectional_pairs(raw, *raft):
                for p, (src, c, step, folder) in signals.items():
                    scene = original(raw, c, j, flows, nets, cover, pool)
                    step.observe(j, raw[j], c.guide[j], c.anchors[j], c.masks[j], scene, flows)
                    before = byte(integrate(scene, c.radius, 0.0, disk))
                    now = step.render(before, c.radius, 1.0)
                    np.testing.assert_array_equal(now[c.masks[j]], before[c.masks[j]])
                    if summary[p]["peak_frame"] == j + 1:
                        y, x = summary[p]["peak_position"]
                        with np.load(args.visibility / f"survey/audit/{code}/{p}.npz") as z:
                            for key, frame in (("base", before), ("candidate", now)):
                                err = abs(frame[y : y + 180, x : x + 260].astype("i2") - z[key])
                                if err.max() > 1 or err.mean() > 0.001:
                                    raise ValueError((code, p, j, key, float(err.mean())))
                    jobs.append(writer.submit(put, folder / f"{j:05}.png", now))
                    if not np.array_equal(before, now):
                        jobs.append(writer.submit(put, folder / f"{j:05}.delta.png", now - before))
                    elif (folder / f"{j:05}.delta.png").exists():
                        raise ValueError("Previously saved delta is inconsistent")
                    while len(jobs) > 4:
                        jobs.pop(0).result()
            for p, (src, c, step, folder) in signals.items():
                publish(folder, src[0], src[-1], p, code, jobs)


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "real", "guard", "steps", "data", "archive", "visibility", "poles", "out"):
        cli.add_argument("--" + k, type=Path, required=True)
    for k in ("repo", "tree", "checkpoint", "svd"):
        cli.add_argument("--" + k, type=Path)
    return cli


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("mode", choices=("ours", "atb"))
    cli.add_argument("--start", type=int, default=0)
    cli.add_argument("--stop", type=int)
    cfg = cli.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    cfg.out.mkdir(exist_ok=True, parents=True)
    assert len(remaining(cfg)) == 46
    (ours if cfg.mode == "ours" else reference)(cfg)
