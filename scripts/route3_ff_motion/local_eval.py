"""Streaming camera-path comparison. No persistent full-resolution frame caches.

The renderer and perceptual scorer run under their separate project environments.
One 11-frame clip is sent over stdin. Only reference data and archived baselines
are read from disk. The renderer never uses evaluation labels.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_atb import ROOT, origin, put

from route3_ff_motion.metrics import RUN, N, models, quality
from src.ff_alpha import distance

HOME = RUN.parent / "route3-ff-camera-2026-12-17"
SCHEMES = {
    "L": "legacy",
    "G": "golden",
    "D": "disk",
    **{k: "split" for k in "SBPX"},
    **{k: "legacy" for k in "FOIT"},
}
OCCLUDER = {
    "F": "focal",
    "O": "optical",
    "I": "initial",
    "T": "feature",
    "B": "behind",
    "P": "filled",
    "X": "optical",
}
COUNTS = (16, 32, 48, 64, 96)
CHOICES = ["fixed", "old", "identity", "ATB"] + [s + str(n) for s in SCHEMES for n in COUNTS]


def score_payload(batch, code, source, arms, nets):
    ps = quality(batch, nets, arms)
    areas = {}
    for i, frame in enumerate(batch):
        with np.load(source / "frames" / f"{i:03}.npz") as f:
            a = f["subject"].astype("f")
        d = distance(a > 0.5)
        error = ((frame[1:].astype("f") - frame[0]) / 255.0) ** 2
        for k, selected in {
            "boundary": abs(d) <= 4,
            "exterior": (d >= -12) & (a < 0.02),
            "interior": (d < 12) & (a > 0.98),
            "mixed": (a >= 0.02) & (a <= 0.98),
            "far": d < -24,
            "core": d > 12,
        }.items():
            w = cv2.resize(selected.astype("f"), (1024, 576), interpolation=cv2.INTER_AREA)
            weight = np.hstack(
                (w.sum(dtype="float64"), (error * w[None, ..., None]).sum((1, 2, 3), dtype="float64"))
            )
            areas[k] = areas.get(k, 0) + weight
    mode = "flat" if code.startswith("sequence") else "tilt-vda"
    prior = json.loads((RUN / f"metrics/{mode}-576/{code}.json").read_text())
    assert abs(prior["edge"]["boundary"][0] - areas["boundary"][0]) < 1.0e-4
    for name, alt in [("ATB", "ATB"), ("old", "R3")]:
        if name in ps:
            assert abs(prior["mean"][alt]["PSNR"] - ps[name]["PSNR"]) < 1e-4
    return {"code": code, "mean": ps, "edge": {k: v.tolist() for k, v in areas.items()}}


@torch.inference_mode()
def receive(out, arms):
    nets = models()
    pipe = sys.stdin.buffer
    while line := pipe.readline():
        code = json.loads(line)
        root = RUN / ("movies" if code.startswith("sequence") else "tilt") / code
        batch = np.empty((N, len(arms) + 1, 576, 1024, 3), np.uint8)
        n = pipe.readinto(memoryview(batch).cast("B"))
        if n != batch.nbytes:
            raise RuntimeError(f"Incomplete clip {code}")
        record = score_payload(batch, code, root, arms, nets)
        put(out / (code + ".json"), record)
        print("scored", code, " ".join(f"{k}={v['PSNR']:.4f}" for k, v in record["mean"].items()), flush=True)


def generate(clip, gs, front, arms):
    from route3_ff_motion.camera import camera_inputs, geometry

    require = any(key in ("fixed", "identity") for key in arms)
    for r in clip.rows:
        if require:
            images, da, _, k = camera_inputs(clip.root / "inputs", r)
        for j in range(r["start"], r["end"]):
            x, m, q, zf, adj = clip.frame(j)
            views = {}
            for key in arms:
                if key == "ATB":
                    im = cv2.imread(str(clip.source / f"atb/{j + 1:05d}.png"))[:, :, ::-1]
                    views[key] = (
                        im if clip.synthetic else cv2.resize(im, (1280, 720), interpolation=cv2.INTER_CUBIC)
                    )
                    continue
                if key == "old":
                    views[key] = clip.reference(j)
                    continue
                if key in ("fixed", "identity"):
                    index = j - r["start"]
                    small = images[index]
                    f = geometry(front, images, da, index, k, key == "identity")
                    scheme, samples = "legacy", 96
                else:
                    scheme, samples = SCHEMES[key[0]], int(key[1:])
                    small = f = None
                views[key] = gs(
                    x,
                    small,
                    f,
                    m,
                    q,
                    zf,
                    strength=clip.strength,
                    adjacent=adj,
                    samples=samples,
                    scheme=scheme,
                    occluder=OCCLUDER.get(key[0], "off"),
                )["adaptive"]
            yield j, x[:, :, ::-1], views


def evaluate_real(clip, gen, folder):
    from evaluate_davis_vepi import author_module
    from route3_ff_edge_review import EDGE

    from route3_ff_motion.camera import image_delta
    from route3_ff_motion.new import NEW, POINTS
    from route3_ff_motion.review import make_list
    from route3_ff_motion.scores import average, full_measure
    from route3_ff_motion.validation import check_annotation

    code = clip.code
    author = author_module(json.loads((ROOT / "configs/davis-eval-v2.json").read_text()))
    checks = [
        (n, lo, hi, code in POINTS or code == "horse") for k, n, _, _, lo, hi in make_list(True) if k == code
    ]
    prev = None
    log = []
    for i, raw, frames in gen:
        j = i + 1
        if code != "horse":
            gt, support = check_annotation(code, j)
            flow = None
            if i:
                root = NEW if code in POINTS else origin(code).parent
                with np.load(root / f"flow-{code}/{i:02}.npz") as f:
                    flow = f["p"], f["valid"]
            stats, prev = full_measure(raw, distance(gt), frames, prev, flow)
            ref = author.edge_map(cv2.resize(raw[:, :, ::-1], (1024, 576), interpolation=cv2.INTER_AREA))
            for key, img in frames.items():
                small = cv2.resize(img[:, :, ::-1], (1024, 576), interpolation=cv2.INTER_AREA)
                stats[key]["vepi"] = float(author.correlation(ref, author.edge_map(small), support))
        else:
            stats = {}
        if "old" in frames:
            for k, v in stats.items():
                a = image_delta(frames["old"], frames[k])
                v["delta"] = a[0]
                v["large_pct"] = 100 * a[3] / a[4]
        log.append(stats)
        for center, lo, hi, extra in checks:
            if not lo <= j <= hi:
                continue
            if extra:
                meta = json.loads((RUN / "review-paired" / "metadata.json").read_text())["clips"]
                x, y, w, h = next(c["crop"] for c in meta if c["key"] == code + str(center))
            else:
                with np.load(EDGE / code / f"{j:02d}.npz") as old:
                    y, x, h, w = map(int, old["box"])
            sl = np.s_[y : y + h, x : x + w]
            target = folder / f"{code}-{j:03d}.npz"
            if not target.exists():
                np.savez_compressed(
                    target, box=[y, x, h, w], raw=raw[sl], **{k: v[sl] for k, v in frames.items()}
                )
    means = average(log) if code != "horse" else {}
    if not (folder / (code + "-detail.json")).exists():
        put(folder / (code + "-detail.json"), log)
    put(folder / (code + ".json"), {"n": len(log), "metrics": means})
    return means


@torch.inference_mode()
def render(args):
    from route3_ff_motion.camera import CATEGORIES, NETS, Clip, nets
    from route3_ff_motion.render import Render

    out = HOME / args.tag
    out.mkdir(exist_ok=True, parents=True)
    dest = out / "methods.json"
    if dest.exists():
        assert json.loads(dest.read_text()) == args.arms
    else:
        put(dest, args.arms)
    if any(k in args.arms for k in ("fixed", "identity")):
        front = nets()
    else:
        front = None
    weights = {**NETS, "weights": HOME / "matched/net.pt"} if args.matched else NETS
    descriptor = out / "head.json"
    settings = {"matched": args.matched}
    if descriptor.exists():
        assert json.loads(descriptor.read_text()) == settings
    elif not any(out.glob("*-detail.json")) and not any(out.glob("sequence-*.json")):
        put(descriptor, settings)
    elif args.matched:
        raise ValueError("Choose a different result folder for the retrained head")
    gs = Render(RUN / "kernel", weights, ("adaptive",), device_controls=True, prune=True)
    metric = None
    codes = [c for c in CATEGORIES[args.scope][args.start : args.stop] if not (out / (c + ".json")).exists()]
    start = time.monotonic()
    if codes and args.scope in ("flat", "tilt"):
        metric = subprocess.Popen(
            [
                str(args.scoring_python),
                "-u",
                "-m",
                "route3_ff_motion.local_eval",
                "receive",
                args.tag,
                *args.arms,
            ],
            stdin=subprocess.PIPE,
        )
    try:
        for code in codes:
            clip = Clip(code)
            gen = generate(clip, gs, front, args.arms)
            if clip.synthetic:
                batch = np.empty((N, len(args.arms) + 1, 576, 1024, 3), np.uint8)
                for i, _, views in gen:
                    with np.load(clip.root / f"frames/{i:03}.npz") as f:
                        batch[i, 0] = cv2.resize(f["ref"], (1024, 576), interpolation=cv2.INTER_AREA)
                    for idx, k in enumerate(args.arms):
                        batch[i, idx + 1] = views[k]
                metric.stdin.write((json.dumps(code) + "\n").encode())
                metric.stdin.write(memoryview(batch).cast("B"))
                metric.stdin.flush()
                print("sent", code, round(time.monotonic() - start, 1), flush=True)
            else:
                if args.film:
                    from route3_ff_motion.camera_review import with_film

                    if args.arms != ["S32"] or not args.matched:
                        raise ValueError("The labelled comparison video expects matched S32 only")
                    gen = with_film(clip, gen, out)
                summary = evaluate_real(clip, gen, out)
                print(
                    code,
                    round(time.monotonic() - start, 1),
                    [round(v["temporal"], 4) for v in summary.values()],
                    flush=True,
                )
    finally:
        if metric:
            metric.stdin.close()
            if metric.wait() != 0:
                raise RuntimeError("Metric evaluation failed")
    assert all((out / (k + ".json")).exists() for k in codes)
    print(
        "done", round(time.monotonic() - start, 2), gs.fast.fallbacks, torch.cuda.max_memory_reserved() / 2**30
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("scope", choices=["flat", "tilt", "old", "new", "receive"])
    p.add_argument("tag")
    p.add_argument("arms", nargs="+", choices=CHOICES)
    p.add_argument("--matched", action="store_true", help="Use the local-camera R1 weights throughout")
    p.add_argument("--film", action="store_true", help="Write the real-data four-up comparison for matched S32")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int)
    p.add_argument("--scoring-python", type=Path, default=ROOT.parent / "envs/conda-magicbokeh/bin/python")
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if args.scope == "receive":
        receive(HOME / args.tag, args.arms)
    else:
        render(args)
