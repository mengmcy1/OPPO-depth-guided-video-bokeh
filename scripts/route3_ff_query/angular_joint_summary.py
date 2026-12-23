"""Matched 2x2 diagnostic of trainable layer separation versus region-weighted angular RGB.

These are sparse development probes, not the 25-frame or DAVIS results.
"""

import argparse
from pathlib import Path

import numpy as np

from .static_width_summary import publish
from .stats import compare_sse, db, read

AXES = ("original", "weighted", "joint", "full")
SEEDS = (122326, 17)
PRIORS = ("vda", "dpL")
RATIO = (
    ("weighted", "original"),
    ("full", "joint"),
    ("joint", "original"),
    ("full", "weighted"),
    ("full", "original"),
    ("full", "deployed"),
)


def recipe(ref, root, m, s):
    old = s == 122326 and m == "original"
    return (ref, "rgb") if old else (root, f"rgb_{m}{s}")


def fits(root, ref, seed):
    data = {}
    common = None
    for m in AXES:
        base, t = recipe(ref, root, m, seed)
        folder = base / "motion" / t
        plan = np.load(folder / "plan.npy")
        if common is None:
            common = plan
        else:
            np.testing.assert_array_equal(plan, common)
        assert plan.shape == (1320, 10) and len(set(plan[:, 0])) == 264
        info = read(folder / "config.json")
        done = read(folder / "complete.json")
        assert info["seed"] == seed and info["params"] == 79191 and info["steps"] == 2640
        assert bool(info.get("update_plate")) == (m in ("joint", "full"))
        assert bool(info.get("targeted_color")) == (m in ("weighted", "full"))
        assert info["coverage"] == 0 and info["rgb"] == 0.25 and info["training_scenes"] == 264
        assert (folder / "plate.pt").exists() == (m in ("joint", "full"))
        data[m] = dict(config=info, run=done)
    return data


def summarize(data):
    scores = {k: db(*v.sum(0)) for k, v in data.items()}
    diffs = {a + "-" + b: compare_sse(data[a], data[b]) for a, b in RATIO}
    interaction = (scores["full"] - scores["weighted"]) - (scores["joint"] - scores["original"])
    return dict(values=scores, paired=diffs, interaction=interaction)


def optical(root, ref, seed, keys):
    studies = {}
    for m in AXES + ("deployed",):
        folder, tag = recipe(ref, root, m, seed) if m != "deployed" else (ref, "video")
        study = ("video" if m == "deployed" else "motion_rgb") if folder == ref else "hold" + str(seed)
        data = [read(folder / f"evaluation/{study}/1217/metrics/{k}.json") for k in keys]
        if any(q["scene"] != k or q["pinhole"][tag] != 0 for q, k in zip(data, keys, strict=True)):
            raise ValueError("Mismatched holdout")
        studies[m] = dict()
        for lens, z in (
            ("far", "weighted"),
            ("near", "edge"),
            ("near", "full"),
            ("far", "full"),
            ("middle", "full"),
        ):
            studies[m][lens + "_" + z] = np.array([r["scores"][lens][tag][z] for r in data])
    return {k: summarize({m: r[k] for m, r in studies.items()}) for k in studies["original"]}


def screen(root, ref, seed):
    src = root / f"video-probe/seed{seed}"
    flow = read(src / "scores.json")
    old = read(ref / "video-probe/all/scores.json")
    markers = [read(src / f"take-{n:02}/ready.json") for n in range(48)]
    assert max(r["zero_max"] for r in markers) == 0
    out = {}
    for p in PRIORS:
        assert len(flow[p]) == len(old[p]) == 48
        out[p] = {}
        for zone in ("full", "weighted", "ob", "unobserved"):
            baseline = np.array([v["base"][zone] for v in old[p]])
            np.testing.assert_array_equal(baseline, np.array([v["base"][zone] for v in flow[p]]))
            data = {"deployed": baseline}
            for m in AXES:
                orig, k = recipe(ref, root, m, seed)
                items = (old if orig == ref else flow)[p]
                data[m] = np.stack([x[k][zone] for x in items])
            result = summarize(data)
            if zone == "weighted":
                result["clip_db"] = {k: [db(*t) for t in v] for k, v in data.items()}
            out[p][zone] = result
    out["pin_checks"] = sum(z["checks"] for z in markers)
    out["max_vs_archive"] = max(v["maximum_vs_archive"] for v in markers)
    return out


def visual_check(root, banks, archive, frames, target):
    """Four post-hoc display windows. Never score on these subsets."""
    from types import SimpleNamespace

    import cv2

    from .edge_sequence_score import load_frames
    from .motion_variants import frame_path

    args = SimpleNamespace(archive=archive, frames=frames)
    choices = (("take-02", "dpL", 12), ("take-18", "vda", 12), ("take-42", "dpL", 22), ("take-46", "vda", 12))
    stack = []
    for name, p, j in choices:
        gt = np.load(banks / f"more/{name}/target.npy", mmap_mode="r")[j]
        base = load_frames(args, name, j, p)["after"]
        with np.load(frame_path(root / "video-probe/seed17", name, p, j)) as v:
            query = base + v["rgb_original17"]
            both = base + v["rgb_full17"]
        diff = cv2.absdiff(query, both)
        mass = cv2.boxFilter(diff.mean(2), -1, (224, 172), anchor=(0, 0), normalize=False)[:405, :801]
        y, x = np.unravel_index(mass.argmax(), mass.shape)
        detail = [
            im[y : y + 172, x : x + 224]
            for im in (gt, base, query, both, np.minimum(255, 6 * diff.astype("i")).astype("u1"))
        ]
        stack.append(np.hstack((cv2.resize(gt, (306, 172), interpolation=cv2.INTER_AREA), *detail)))
    ok, data = cv2.imencode(".png", np.vstack(stack)[:, :, ::-1])
    if not ok:
        raise ValueError("Visual export failed")
    target.parent.mkdir(exist_ok=True, parents=True)
    if target.exists():
        if target.read_bytes() != data.tobytes():
            raise FileExistsError(target)
    else:
        with target.open("xb") as out:
            out.write(data.tobytes())


def main(args):
    keys = read(args.split)["validation"]
    if len(keys) != 30:
        raise ValueError("Not B internal")
    studies = {}
    for s in SEEDS:
        studies[str(s)] = dict(
            runs=fits(args.root, args.control, s),
            optical=optical(args.root, args.control, s, keys),
            motion=screen(args.root, args.control, s),
        )
    table = []
    for n, labels in zip(
        ("deployed", *AXES),
        [("原版", "无"), ("Query", "否"), ("Query", "是"), ("分层与 Query", "否"), ("分层与 Query", "是")],
        strict=True,
    ):
        table.append(
            [
                *labels,
                *[[studies[str(s)]["motion"][p]["weighted"]["values"][n] for s in SEEDS] for p in PRIORS],
            ]
        )
    return dict(
        id="route3-joint-plate-2026-12-24",
        headline=table,
        protocol=dict(
            comparison="2x2. original=off-axis RGB, weighted=extra RGB weight on exposed rear and front edge. joint/full repeat each with ShutterPlate unfrozen at 0.45x learning rate. deployed=older unmodified 20 Dec weights.",
            optics="30 B internal validation scenes, 512 square. Render with video plate and ExposureQuery, no moving occluder.",
            screen="Before depth-step correction. 48 A clips at frames 3,13,23. 1280x720 input controls, 1024x576 RGB. Same labels, focals, flow, motion occluder and edge repair.",
            activation="An all-background crop may be outside the trainable plate support. plate_batches reports all and active crops separately.",
            analysis="Matched exposure, paired bootstrap over scenes (10000 draws, seed 1220). Descriptive log-scale interaction, not additive attribution.",
            shared="Previously evaluated RGB branch reused for seed 122326. It is not a second independent run.",
            seed=SEEDS,
            independent=False,
        ),
        by_seed=studies,
        conclusion=[
            "分层和 Query 共同更新并加权，在内部静态远焦可恢复区优于只更新 Query 的逐光线颜色对照。",
            "合成拉焦三帧上，两种先验和两个种子的四个差值均小于 0.012 dB（绝对值），配对区间都跨零。",
            "此次诊断不替换整段回放的 mixed 候选，也不改默认权重。",
        ],
        paths=[
            "outputs/route3-joint-plate-2026-12-24/",
            "outputs/route3-video-review-2026-12-21/web/dec24/index.html",
            "outputs/route3-video-review-2026-12-21/web/dec24/joint.png",
            "scripts/route3_ff_query/angular_video_fit.py",
            "scripts/route3_ff_query/angular_video_scan.py",
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "control", "split"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--record", type=Path)
    for k in ("sheet", "banks", "archive", "frames"):
        p.add_argument("--" + k, type=Path)
    opts = p.parse_args()
    if opts.sheet:
        if not (opts.banks and opts.archive and opts.frames):
            p.error("Supply input, archive and frames to export a sheet")
        visual_check(opts.root, opts.banks, opts.archive, opts.frames, opts.sheet)
    publish(main(opts), opts.record)
