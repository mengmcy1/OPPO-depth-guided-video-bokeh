"""Unchanged Any-to-Bokeh worker; takes only raw RGB, camera settings and disparity."""

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_optics.data import dump

from .inputs import DEST, save
from .metrics import CODES, DATA
from .more_inputs import MORE, codes


def conditions(group, key, mode):
    if group == "more":
        root = MORE / key
        calibrated = mode == "chart-vda"
        key_mode = "vda" if calibrated else mode
        k = int(json.loads((DEST / "aperture-chart/choice.json").read_text())["K"]) if calibrated else 16
        with np.load(root / f"camera-{key_mode}.npz") as z:
            q, f = z["q"], z["focus"]
        return root, root, q, f, k
    root = DATA / ("tilt" if key.startswith("tilt") else "movies") / key
    output = DEST / "fixed" / key
    x = json.loads((output / (mode + ".json")).read_text())
    variant = x["mode"]
    if variant == "dp":
        q = np.load(DEST / "depthpro" / (key + ".npy"))
    elif variant in ("dpS", "dpB", "dpL", "dp518", "da3"):
        q = np.load(DEST / "priors" / variant / (key + ".npy"))
    elif variant == "vda":
        with np.load(root / "input/controls.npz") as z:
            q = z["q"]
    else:
        raise ValueError(variant)
    return root, output, q, np.asarray(x["focus"]), int(x["k"])


def davis_automatic(video, pipe, rev, limit):
    """Use original DAVIS frames and the VDA-only control. Never open a benchmark focus or mask."""
    from .davis import EXAMPLES, RUN, SOURCE, N, shared_input

    started = time.monotonic()
    for j, name in enumerate(EXAMPLES[:limit], 1):
        key = RUN / "renders" / "autoATB" / name
        done = key / "complete.json"
        track, _, q, f = shared_input(name)
        entry = {
            "clip": name,
            "revision": rev,
            "k": 16,
            "focus": f.tolist(),
            "frames": N,
            "camera": "rgb-vda",
            "track": track,
            "seed": 0,
            "w": 4,
            "overlap": 2,
            "decode": 2,
        }
        if done.is_file():
            prior = json.loads(done.read_text())
            if any(prior[k] != v for k, v in entry.items()):
                raise ValueError((name, "Automatic camera differed"))
            continue
        key.mkdir(exist_ok=True, parents=True)
        files = [SOURCE / "eval" / name / "rgb" / f"{i:05}.jpg" for i in range(N)]
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory(dir=DEST) as work:
            frames, stats = video.run_clip(pipe, Path(work), files, q, f, [16.0] * N, 4, 2, range(1, N + 1))
        for i in range(N):
            frame = frames[i + 1]
            if frame.shape != (576, 1024, 3) or frame.dtype != np.uint8:
                raise ValueError((name, i))
            path = key / f"{i:05}.png"
            if path.is_file():
                np.testing.assert_array_equal(cv2.imread(str(path))[:, :, ::-1], frame)
            elif not cv2.imwrite(str(path), frame[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise OSError(path)
        dump(done, {**entry, **stats})
        print("DAVIS", j, name, track, round(time.monotonic() - started, 2), flush=True)


@torch.inference_mode()
def main(args):
    import route3_v2data_baseline_dev3_video as video
    from route3_v2data_bokeh_dev15 import configure_gpu

    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    rev = subprocess.check_output(["git", "-C", str(video.REPO), "rev-parse", "HEAD"], text=True).strip()
    if rev != video.FROZEN["author_commit"]:
        raise ValueError(rev)
    configure_gpu(30)
    torch.manual_seed(0)
    start = time.monotonic()
    pipe = video.get_pipeline()
    if args.camera is not None:
        folder = args.camera
        with np.load(folder / "camera.npz", allow_pickle=False) as source:
            q = source["q"]
            f = source["focus"]
        ids = range(1, len(f) + 1)
        inputs = [folder / "input" / f"{j:05}.png" for j in ids]
        if (
            q.shape != (len(f), 720, 1280)
            or q.dtype != np.uint8
            or f.shape != (len(f),)
            or not np.isfinite(f).all()
        ):
            raise ValueError("Invalid camera for video comparison")
        torch.manual_seed(0)
        frames, s = video.run_clip(pipe, folder, inputs, q, f, [16.0] * len(f), 4, 2, ids)
        values = np.stack([frames[j] for j in ids])
        if values.shape != (len(f), 576, 1024, 3) or values.dtype != np.uint8:
            raise ValueError("Invalid output dimensions")
        save(folder / "prediction.npy", values)
        dump(
            folder / "method.json",
            {"revision": rev, "k": 16, "seed": 0, "window": 4, "overlap": 2, "decode": 2, **s},
        )
        return
    for item in args.jobs:
        if item == "davis:examples":
            davis_automatic(video, pipe, rev, args.limit)
            continue
        group, mode = item.split(":")
        if group not in ("more", "fixed"):
            raise ValueError(item)
        targets = codes() if group == "more" else CODES
        for key in targets[: args.limit]:
            root, out, q, f, k = conditions(group, key, mode)
            if q.shape != (len(f), 720, 1280) or q.dtype != np.uint8:
                raise ValueError(q.shape)
            label = "ATB-" + mode
            path = out / (label + ".npy")
            if path.exists():
                meta = json.loads(path.with_suffix(".json").read_text())
                assert meta["revision"] == rev and meta["mode"] == item and meta["k"] == k
                continue
            ids = range(1, len(f) + 1)
            inputs = [root / f"input/{j:05}.png" for j in ids]
            if not all(p.is_file() for p in inputs):
                raise FileNotFoundError(root)
            torch.manual_seed(0)
            with tempfile.TemporaryDirectory(dir=DEST) as work:
                result, s = video.run_clip(pipe, Path(work), inputs, q, f, [float(k)] * len(f), 4, 2, ids)
            frames = np.stack([result[j] for j in ids])
            if frames.shape != (len(f), 576, 1024, 3) or frames.dtype != np.uint8:
                raise ValueError((frames.shape, frames.dtype))
            save(path, frames)
            dump(
                path.with_suffix(".json"),
                dict(mode=item, revision=rev, k=k, seed=0, w=4, overlap=2, decode=2, focus=f.tolist(), **s),
            )
            print(
                "DONE",
                key,
                item,
                len(f),
                round(s["clip_render_s"], 2),
                round(s["peak_reserved_gib"], 2),
                round(time.monotonic() - start, 2),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("jobs", nargs="*")
    p.add_argument("--camera", type=Path)
    p.add_argument("--limit", type=int)
    request = p.parse_args()
    if bool(request.jobs) == bool(request.camera):
        p.error("Provide either comparison jobs or the temporary RGB handoff")
    main(request)
