"""Match the metrics of the earlier project report at a common 1024 x 576.

Use the archived conda-magicbokeh dependencies. The new eleven-frame
development sequences are research comparisons, not the earlier benchmark.
"""

import argparse
import json
import os
import time

import cv2
import numpy as np
import torch
from route3_ff_atb import ROOT, put

from route3_ff_motion.movie_inputs import MOVIE, N
from src.ff_alpha import distance

RUN = MOVIE.parent
METHODS = ("ATB", "A", "R1", "R2J", "R3")
MODES = ("flat", "tilt-vda", "tilt-known")
REAR_METHODS = ("R3_replay", "soft", "discrete")


def outputs(root, mode, i, reference=None, *, rear=False, native576=False):
    with np.load((reference or root) / f"frames/{i:03d}.npz") as data:
        ref = data["ref"]
        alpha = data["subject"].astype("f")

    def resized(x):
        assert x.shape == (720, 1280, 3) and x.dtype == np.uint8
        return cv2.resize(x, (1024, 576), interpolation=cv2.INTER_AREA)

    if rear:
        folder = "vda" if mode == "flat" else "joint-vda"
        with np.load(root / folder / f"occlusion/{i:03d}.npz") as f:
            images = [resized(f[k]) for k in ("copy", "soft", "discrete")]
        return np.stack([resized(ref), *images]), alpha
    pred = "atb-known" if mode == "tilt-known" else "atb"
    atb = cv2.imread(str(root / pred / f"{i + 1:05d}.png"))[:, :, ::-1]
    assert atb.shape == (576, 1024, 3)
    if native576:
        with np.load(root / "joint-vda-576" / f"{i:03d}.npz") as x:
            arms = [x[k] for k in ("base", "low", "joint", "adaptive")]
        return np.stack([resized(ref), atb, *arms]), alpha
    if mode == "flat":
        source = root / "vda"
        with np.load(source / f"{i:03d}.npz") as x:
            a, low = x["base"], x["low"]
        with np.load(source / f"joint/{i:03d}.npz") as x:
            joint = x["joint"]
        with np.load(source / f"evidence/{i:03d}.npz") as x:
            adaptive = x["adaptive"]
    else:
        source = root / ("joint-" + mode.split("-")[1])
        with np.load(source / f"{i:03d}.npz") as x:
            a, low, joint, adaptive = [x[t] for t in ("base", "low", "joint", "adaptive")]

    return np.stack([resized(ref), atb, resized(a), resized(low), resized(joint), resized(adaptive)]), alpha


def sample(root, mode, reference=None, *, rear=False, native576=False):
    meta = json.loads(((reference or root) / "scene.json").read_text())
    video = []
    scores = {}
    masks = np.load(root / "track.npz")["masks"]
    overlap = []
    for i in range(N):
        frame, alpha = outputs(root, mode, i, reference, rear=rear, native576=native576)
        video.append(frame)
        mask = alpha > 0.5
        overlap.append(float(np.count_nonzero(mask & masks[i]) / max(1, np.count_nonzero(mask | masks[i]))))
        edge = abs(distance(mask)) <= 4
        support = {"boundary": edge}
        if mode != "flat":
            rad = abs((np.arange(720)[:, None] - meta["center"]) * meta["slope"])
            support["sharp"] = edge & (rad <= 1)
            support["tilted"] = edge & (rad >= 2)
        error = ((frame[1:].astype("f") - frame[:1]) / 255.0) ** 2
        for key, v in support.items():
            # Area fractions retain subpixel membership at the common score resolution.
            w = cv2.resize(v.astype("f"), (1024, 576), interpolation=cv2.INTER_AREA)
            rec = np.hstack(
                (w.sum(dtype="float64"), (error * w[None, ..., None]).sum((1, 2, 3), dtype="float64"))
            )
            scores[key] = scores.get(key, 0) + rec
    return np.stack(video), scores, float(np.mean(overlap))


def models():
    os.environ.setdefault("TORCH_HOME", str(ROOT / "models/metrics"))
    import lpips
    from evaluate_author_public_metrics import public_image_functions
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

    fn = public_image_functions(ROOT.parent / "any-to-bokeh")
    fn["tqdm"] = lambda x, **kwargs: x
    weights = Raft_Large_Weights.C_T_SKHT_V2
    net = raft_large(weights=weights).cuda().eval()
    return fn, lpips.LPIPS(net="squeeze", version="0.1").cuda().eval(), net, weights.transforms()


def quality(batch, nets, methods=METHODS):
    fn, feature, flow, preprocess = nets
    x = torch.from_numpy(batch).to("cuda").transpose(0, 1).permute(0, 1, 4, 2, 3).contiguous().float() / 255.0
    ref = x[0]
    records = {}
    flag = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cudnn.allow_tf32 = False
        for name, pred in zip(methods, x[1:], strict=True):
            clips = [(ref.transpose(0, 1)[None], pred.transpose(0, 1)[None])]
            ps = float(fn["psnr"](clips))
            sim = float(fn["ssim"](clips))
            assert abs(ps - float(-10 * torch.log10((pred - ref).square().mean()))) < 0.001
            rm = float((pred.diff(dim=0) - ref.diff(dim=0)).abs().mean())
            records[name] = {"PSNR": ps, "SSIM": sim, "RM": rm}
    finally:
        torch.backends.cudnn.allow_tf32 = flag
    lp = []
    fd = []
    for i in range(N):
        inp = x[:, i] * 2 - 1
        lp.append(feature(inp[1:], inp[:1].expand_as(inp[1:])).flatten().cpu().numpy())
        if i:
            a, b = preprocess(x[:, i - 1], x[:, i])
            result = flow(a, b)[-1]
            fd.append((result[1:] - result[:1]).abs().mean((1, 2, 3)).cpu().numpy())
    for i, k in enumerate(methods):
        records[k]["LPIPS"] = float(np.mean([v[i] for v in lp]))
        records[k]["FD"] = float(np.mean([v[i] for v in fd]))
    return records


def summarize(d, methods=METHODS):
    main = methods[-1]
    s = {k: {m: float(np.mean([v["mean"][k][m] for v in d])) for m in d[0]["mean"][k]} for k in methods}
    zones = {}
    for k in d[0]["edge"]:
        sums = np.sum([v["edge"][k] for v in d], axis=0)
        zones[k] = {
            "pixels": sums[0],
            "pooled": dict(zip(methods, (10 * np.log10(3 * sums[0] / sums[1:])).tolist(), strict=True)),
        }
    paired = {}
    for base in ("A", "R2J", "ATB") if methods == METHODS else methods[:-1]:
        paired[base] = {}
        for indicator in s[main]:
            delta = np.array([v["mean"][main][indicator] - v["mean"][base][indicator] for v in d])
            favor = delta * (1 if indicator in ("PSNR", "SSIM") else -1)
            paired[base][indicator] = {
                "median": float(np.median(delta)),
                "wins": int(sum(favor > 1.0e-7)),
                "losses": int(sum(favor < -1.0e-7)),
            }
    return {
        "n": len(d),
        "means": s,
        "regions": zones,
        main + "_relative_to": paired,
        "ious": [v["iou"] for v in d],
    }


@torch.inference_mode()
def run(modes, rear=False, native576=False):
    methods = REAR_METHODS if rear else METHODS
    if (rear or native576) and "tilt-known" in modes:
        raise ValueError("Test on predicted controls")
    start = time.monotonic()
    nets = models()
    for mode in modes:
        suffix = "-rear" if rear else "-576" if native576 else ""
        out = RUN / "metrics" / (mode + suffix)
        out.mkdir(exist_ok=True, parents=True)
        roots = sorted(MOVIE.glob("sequence-??")) if mode == "flat" else sorted((RUN / "tilt").glob("tilt-??"))
        assert len(roots) == (16 if mode == "flat" else 11)
        values = []
        for root in roots:
            target = out / (root.name + ".json")
            if target.exists():
                values.append(json.loads(target.read_text()))
                continue
            batch, areas, iou = sample(root, mode, rear=rear, native576=native576)
            metrics = quality(batch, nets, methods)
            entry = {
                "code": root.name,
                "iou": iou,
                "mean": metrics,
                "edge": {k: v.tolist() for k, v in areas.items()},
            }
            put(target, entry)
            values.append(entry)
            print(
                mode,
                root.name,
                round(time.monotonic() - start, 2),
                [round(v["PSNR"], 2) for v in metrics.values()],
                flush=True,
            )
        report = summarize(values, methods)
        if not (out / "summary.json").exists():
            put(out / "summary.json", report)
        print(mode, report["means"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("modes", nargs="+", choices=MODES)
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--rear", action="store_true")
    group.add_argument("--native576", action="store_true")
    args = p.parse_args()
    run(args.modes, args.rear, args.native576)
