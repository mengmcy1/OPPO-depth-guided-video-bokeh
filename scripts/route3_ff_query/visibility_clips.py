"""Generate a synchronized, bandwidth-limited review with lossless detail frames."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_quadrature import pupil
from src.ff_query_flow import bidirectional_pairs
from src.ff_step_inference import StepRenderer
from src.ff_step_layers import integrate
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .cover_eval import read_heads
from .edge_review import save_webp
from .motion_replay import Models
from .motion_variants import PRIORS, frame_path, read_frames
from .stats import read
from .step_real import byte, inputs, original


def export(path, code, p, j, pos, raw, base, result):
    y, x = pos
    prefix = path / f"{p}-{j + 1:02}"
    patch = np.s_[y : y + 180, x : x + 260]
    for k, frame in enumerate((raw, base, result)):
        bgr = frame[:, :, ::-1]
        save_webp(path / f"{prefix.name}-patch-{k}.webp", bgr[patch])
        small = cv2.resize(bgr, (512, 288), interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".webp", small, [cv2.IMWRITE_WEBP_QUALITY, 94])
        if not ok or cv2.imdecode(encoded, 1).shape != (288, 512, 3):
            raise OSError(code)
        out = path / f"{prefix.name}-view-{k}.webp"
        if out.exists():
            assert out.read_bytes() == encoded.tobytes()
        else:
            with out.open("xb") as f:
                f.write(encoded)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    args.real = args.root / "survey"
    raft = load_raft()
    models = Models()
    cover = read_heads(args.archive / "models", ["motion_gs"])["motion_gs"][0]
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    with ThreadPoolExecutor(4) as pool, ThreadPoolExecutor(3) as saver:
        for code in args.clips:
            path = args.web / code
            info = path / "index.json"
            if info.exists():
                continue
            path.mkdir(exist_ok=True, parents=True)
            if code == "goat":
                schedule = [(j, [], []) for j in range(25)]
                meta = {p: dict(peak_frame=13, peak_position=[365, 38]) for p in PRIORS}
            else:
                meta = read(args.root / f"survey/audit/{code}/summary.json")
                views = {}
                for p in PRIORS:
                    rgb, c = inputs(args, code, p)
                    views[p] = c, StepRenderer(args.heads, disk, c.radius, c.radius, 1.5 * c.radius)
                schedule = bidirectional_pairs(rgb, *raft)
            jobs = []
            positions = {}
            for j, ids, flow in schedule:
                for p in PRIORS:
                    position = meta[p]["peak_position"]
                    if position is None:
                        position = meta["dpL" if p == "vda" else "vda"]["peak_position"]
                    if code == "goat":
                        src = read_frames(args.base / p / "goat" / f"{j:05}.npz")
                        raw, base = src["off"], src["after"]
                        with np.load(frame_path(args.root / "motion-sites", code, p, j)) as f:
                            out = base + f["fixed"] if f["active"] else base
                    else:
                        c, renderer = views[p]
                        scene = original(rgb, c, j, flow, models, cover, pool)
                        raw = rgb[j]
                        renderer.observe(j, raw, c.guide[j], c.anchors[j], c.masks[j], scene, flow)
                        base = byte(integrate(scene, c.radius, 0.0, disk))
                        out = renderer.render(base, c.radius, 1.0)
                        if j + 1 == meta[p]["peak_frame"]:
                            with np.load(args.root / f"survey/audit/{code}/{p}.npz") as f:
                                y, x = position
                                np.testing.assert_array_equal(out[y : y + 180, x : x + 260], f["candidate"])
                                np.testing.assert_array_equal(base[y : y + 180, x : x + 260], f["base"])
                    positions[p] = [position, meta[p]["peak_frame"]]
                    if len(jobs) >= 4:
                        jobs.pop(0).result()
                    jobs.append(saver.submit(export, path, code, p, j, position, raw, base, out))
            for job in jobs:
                job.result()
            assert len(list(path.glob("*.webp"))) == 300
            dump(info, positions)
            print("published", code, positions, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "guard", "base", "source", "archive", "heads", "root", "web"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--clips", nargs="+", required=True)
    args = p.parse_args()
    allowed = set(read(args.guard))
    if not set(args.clips) <= allowed:
        p.error("Expected existing DAVIS clip identifiers")
    run(args)
