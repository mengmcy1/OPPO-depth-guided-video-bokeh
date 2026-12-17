"""Extend the frozen 33-frame goat review to the original 90 frames.

Use the CLI twice (same temporary cache) and the frozen author adapter.
Only video, selected review strips and compact summaries need persist.
"""

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from route3_ff_atb import ROOT, put, render

N = 90
FOLDER = ROOT / "outputs/route3-ff-full-review-2026-12-17/whole"
LABEL = {"raw": "原片", "ATB": "ATB", "S32": "修正前", "single": "第二版 · 石边修正"}


def external(base):
    import route3_v2data_baseline_dev3_video as video
    import torch
    from route3_v2data_bokeh_dev15 import configure_gpu

    revision = subprocess.check_output(["git", "-C", str(video.REPO), "rev-parse", "HEAD"], text=True).strip()
    assert revision == video.FROZEN["author_commit"]
    assert json.loads((base / "fixed/clip.json").read_text())["count"] == N
    configure_gpu(30)
    torch.manual_seed(0)
    pipe = video.get_pipeline()
    render("fixed", pipe, video, revision, workspace=base)


def frames(base, j):
    from route3_ff_motion.full_review import picture

    folder = base / "fixed"
    direct = picture(ROOT / f"data/raw/DAVIS-2017/DAVIS/JPEGImages/Full-Resolution/goat/{j - 1:05}.jpg")
    raw = picture(folder / f"input/{j:05d}.png")
    np.testing.assert_array_equal(raw, cv2.resize(direct, (1280, 720), interpolation=cv2.INTER_AREA))
    ext = picture(folder / f"atb/{j:05d}.png")
    return dict(
        raw=raw,
        ATB=cv2.resize(ext, (1280, 720), interpolation=cv2.INTER_CUBIC),
        S32=picture(base / f"current/frames/{j:05d}.png"),
        single=picture(folder / f"frames/{j:05d}.png"),
    )


def evaluate(base):
    from route3_ff_motion.full_review import control
    from route3_ff_motion.stability import read
    from route3_ff_motion.stone_review import bright, gray, measure, outside
    from route3_ff_motion.stone_temporal import measure as pair_metrics
    from route3_ff_motion.stone_temporal import summary as temporal_summary
    from src.ff_disparity import RADIUS

    folder = base / "fixed"
    runs = [read(base / name / "run.json") for name in ("current", "fixed")]
    atb = read(folder / "atb/run.json")
    assert atb["K"] == 16 and atb["clip_frames"] == N
    for flag, r in enumerate(runs):
        assert r["guard_steps"] == bool(flag) and not r["filter_plate"]
        assert r["count"] == N and r["shape"] == [1280, 720]
        assert r["input_aperture"]["edge_blend"] == "single"
    state = runs[0]["input_aperture"]
    used, radius = state["used"], state["edge_radius_px"]
    assert all(state[k] == runs[1]["input_aperture"][k] for k in ("used", "edge_radius_px"))
    with np.load(folder / "track.npz") as z, np.load(folder / "input/controls.npz") as t:
        m, q, f = z["masks"], t["q"], t["focus"]
    assert len(m) == len(q) == len(f) == N and m.reshape(N, -1).any(1).all()
    records = []
    motion = []
    previous = None
    tracking = 0
    max_hit = 0
    for j in range(1, N + 1):
        group = frames(base, j)
        source = group.pop("raw")
        mask = m[j - 1]
        focus = float(f[j - 1])
        _, d = control(q[j - 1].astype("f") / 255.0, focus, mask, RADIUS, radius, used)
        coc = RADIUS * (d - focus)
        coc[mask] = coc[mask].clip(-0.5, 0.5)
        roi = outside(coc, mask)
        rock = cv2.erode(((abs(coc) <= 3) & ~mask).astype("uint8"), np.ones((13, 13), "uint8")) > 0
        scores = {k: measure(frame, roi) for k, frame in group.items()}
        high = {}
        for name, frame in group.items():
            b = bright(frame).astype("f")
            high[name] = np.stack((np.maximum(b - 10, 0), abs(b), gray(frame)), axis=2)
        current = gray(source), rock, roi, high
        if previous is not None:
            motion.append(pair_metrics(previous, current))
        previous = current
        delta = abs(group["S32"][mask].astype("i") - group["single"][mask]).max(-1)
        tracking += int((delta > 0).sum())
        max_hit = max(max_hit, int(delta.max()))
        records.append(scores)
        if j in (1, 12, 13, 33, 34, 42, 50, 60, 70, 80, 90):
            proof = np.hstack(
                [
                    cv2.resize(a, (384, 216), interpolation=cv2.INTER_AREA)
                    for a in (source, group["ATB"], group["S32"], group["single"])
                ]
            )
            assert cv2.imwrite(str(FOLDER / f"proof-{j:02}.png"), proof[:, :, ::-1])

    def agg(rows, pairs):
        return dict(
            frames=len(rows),
            counts={
                k: {t: sum(a[k]["all"]["count"][str(t)] for a in rows) for t in (10, 20, 30, 40)} for k in group
            },
            time=temporal_summary([z for item in pairs for z in item.values()]),
        )

    report = dict(
        n=N,
        point=runs[1]["point"],
        ratio=state["ratio"],
        radius=radius,
        changed_tracked=tracking,
        max_tracked=max_hit,
        first=agg(records[:33], motion[:32]),
        later=agg(records[33:], motion[33:]),
        all=agg(records, motion),
    )
    print(report, flush=True)
    put(FOLDER / "analysis.json", dict(summary=report, scores=records, pairs=motion, atb=atb, runs=runs))


def movies(base):
    from route3_ff_motion.full_movies import encode_set, webm

    encode_set("goat", FOLDER / "goat", N, lambda j: frames(base, j), LABEL)
    page = Path(__file__).with_name("full_review.html").read_text()
    assert page.count("<body>") == 1
    with (FOLDER / "index.html").open("x") as fp:
        fp.write(page.replace("<body>", "<body data-full-goat>"))
    webm("goat", folder=FOLDER / "goat", count=N)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("operation", choices=["author", "metrics", "movies"])
    args = p.parse_args()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    if args.operation == "author":
        external(args.base)
    else:
        FOLDER.mkdir(exist_ok=True)
        (evaluate if args.operation == "metrics" else movies)(args.base)
