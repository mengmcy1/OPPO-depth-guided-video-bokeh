"""Which stage first loses an interior rod? Read-only conditional audit.

Re-apply the unmodified near-layer predictor to weak detections plus their
predecessors. The synthetic poses select *measurements* only. Never use them
to alter model inputs. Check post-filter alpha against the original archive.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_motion_cover import line_support, supported
from src.ff_occluder_query import separate_motion
from src.ff_query_inference import RADIUS
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .cover_eval import prepare, read_heads
from .motion_replay import Capture, fields, flow_path, images
from .motion_variants import PRIORS, frame_path
from .stats import read


def location(plan, j, n):
    y, x = np.ogrid[:576, :1024]
    px = (x + 0.5) / 0.8 - 0.5 - plan["extra_x"] - plan["extra_velocity"][0] * (j - 12)
    py = (y + 0.5) / 0.8 - 0.5 - 360 - plan["extra_velocity"][1] * (j - 12)
    return abs(px + plan["extra_slope"] * py - 127.0 * n) < plan["extra_width"] * 0.29


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    head = read_heads(args.archive / "models", ["motion_gs"])["motion_gs"][0]
    raft = load_raft()
    all_frames = []
    plans = read(args.plan)
    weak = {
        p: {(s["code"], s["j"] - 1) for s in read(args.out / f"{p}-rods.json") if min(s["core"]) < 0.25}
        for p in PRIORS
    }
    todo = set.union(*weak.values())
    todo.update((k, j - 1) for k, j in list(todo) if j > 0)
    root = args.out / "filter-probe"
    folder = root / "clips"
    anchors = (2, 12, 22)
    todo.update((s["code"], j) for s in plans for j in anchors)
    for row in plans:
        code = row["code"]
        jobs = sorted(j for c, j in todo if c == code)
        if not jobs:
            continue
        path = folder / (code + ".json")
        if path.exists():
            all_frames.extend(read(path))
            continue
        video = args.data / "more" / code
        rgb = images(video, jobs)
        controls = {p: Capture(video, p) for p in PRIORS}
        for c in controls.values():
            c.scale = RADIUS
        rows = []
        for j in jobs:
            cached = flow_path(args.archive, code, j)
            flow = np.load(cached) if cached.is_file() else fields(*raft, rgb, j)
            for p, c in controls.items():
                sensor, alignment = prepare(rgb, c, j, flow)
                pred = head(sensor)
                values = pred.opacity[0, 0]
                line = line_support(values.cpu().numpy(), c.masks[j])
                distinct = separate_motion(line, *alignment)
                # Probe only the line-selection stage. In this call only,
                # a full mask sets the distance to the tracked subject to 0.
                # The actual model inputs, flow and motion validation still
                # see the unmodified RGB-derived subject. No frame is replaced.
                free = line_support(values.cpu().numpy(), np.ones_like(c.masks[j]))
                motion_free = separate_motion(free, *alignment)
                post = supported(pred, line)[0][0, 0]
                final = supported(pred, distinct)[0][0, 0]
                spatial = supported(pred, free)[0][0, 0]
                loose = supported(pred, motion_free)[0][0, 0]
                with np.load(frame_path(args.archive / "sequence", code, p, j)) as archive:
                    saved = archive["motion_gs_alpha"]
                check = (final * 255.0).round().byte().cpu().numpy()
                error = abs(saved.astype("i2") - check)
                if error.max() > 1 or error.mean() > 0.001:
                    raise ValueError(
                        (code, p, j, "post-filter mismatch", int(error.max()), float(error.mean()))
                    )
                arrays = [t.cpu().numpy() for t in (values, post, final, spatial, loose)]
                if row["kind"] != "front":
                    rows.append(
                        dict(
                            clip=code,
                            j=j + 1,
                            prior=p,
                            rod=None,
                            active=int((arrays[2] > 0.5).sum()),
                            relaxed_active=int((arrays[4] > 0.5).sum()),
                            max_error=int(error.max()),
                        )
                    )
                    continue
                for n in (0, 1):
                    zone = location(row, j, n)
                    a, b, f, free_core, free_final = [float(v[zone].mean()) for v in arrays]
                    score = float(saved[zone].mean() / 255.0)
                    group = "retained"
                    if score < 0.25:
                        group = "model" if a < 0.25 else "line" if b < 0.25 else "relative"
                    rows.append(
                        dict(
                            clip=code,
                            j=j + 1,
                            prior=p,
                            rod=n,
                            raw=a,
                            line=b,
                            relative=f,
                            no_distance=free_core,
                            no_distance_after_motion=free_final,
                            delivered=score,
                            category=group,
                            fallback=bool(not distinct.any() and c.blocker),
                            max_error=int(error.max()),
                        )
                    )
        dump(path, rows)
        print(code, len(jobs), "frames", flush=True)
        all_frames.extend(rows)
    stats = {}
    for p in PRIORS:
        negatives = [v for v in all_frames if v["prior"] == p and v["rod"] is None]
        assert len(negatives) == 108
        missing = [
            v for v in all_frames if v["prior"] == p and v["rod"] is not None and v["category"] != "retained"
        ]
        assert len({(r["clip"], r["j"] - 1) for r in missing}) == len(weak[p])
        stats[p] = dict(
            weak_frames=len(weak[p]),
            weak_rod_observations=len(missing),
            breakdown={g: sum(r["category"] == g for r in missing) for g in ("model", "line", "relative")},
            no_distance_line_restored=sum(
                r["category"] == "line" and r["no_distance"] >= 0.25 for r in missing
            ),
            no_distance_survives_motion=sum(r["no_distance_after_motion"] >= 0.25 for r in missing),
            anchors_no_front=len(negatives),
            false_active=sum(v["active"] > 0 for v in negatives),
            relaxed_false_active=sum(v["relaxed_active"] > 0 for v in negatives),
            false_pixels=sum(v["active"] for v in negatives),
            relaxed_false_pixels=sum(v["relaxed_active"] for v in negatives),
            fallback=sum(r["fallback"] for r in missing),
            max_error=max(r["max_error"] for r in missing),
            take18=[
                v
                for v in all_frames
                if v["prior"] == p and v["clip"] == "take-18" and v["j"] in (7, 17, 18, 19)
            ],
        )
    dump(root / "rod-audit.json", stats)
    print({k: v["breakdown"] for k, v in stats.items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "plan", "archive", "data"):
        cli.add_argument("--" + k, type=Path, required=True)
    run(cli.parse_args())
