"""Matched PNG8 scores. Methods never see any of the reference regions defined here."""

import argparse
import json
import time

import cv2
import numpy as np
import torch
from route3_ff_optics.data import OUT, dump
from route3_ff_optics.flow_cases import load_raft

from src.ff_alpha import distance

from .inputs import DEST

CODES = tuple([f"sequence-{i:02}" for i in range(16)] + [f"tilt-{i:02}" for i in range(11)])
ARCH = OUT.parent / "any2bokeh-mpib-public-proxy-200-20260928/clips"
DATA = OUT.parent / "route3-ff-motion-2026-12-17"
EARLIER = OUT.parent / "route3-ff-full-review-2026-12-17"


def load(file):
    return json.loads(file.read_text())


def resize(x):
    return cv2.resize(x, (1024, 576), interpolation=cv2.INTER_AREA)


def read(file):
    im = cv2.imread(str(file))
    if im is None:
        raise FileNotFoundError(file)
    return im[:, :, ::-1]


def load_fixed(name):
    root = DATA / ("tilt" if name.startswith("tilt") else "movies") / name
    reference = []
    source = []
    track = []
    for j in range(11):
        with np.load(root / f"frames/{j:03}.npz") as z:
            reference.append(resize(z["ref"]))
            source.append(resize(z["raw"]))
            track.append(distance(z["subject"].astype("f") > 0.5))
    x = np.stack(source)
    t = np.stack(reference)
    d = np.stack(track)
    edge = np.stack([resize((abs(v) <= 4).astype("f")) for v in d])
    masks = np.stack(
        [
            np.stack(
                [
                    resize((v > 8).astype("f")),
                    resize((abs(v) <= 8).astype("f")),
                    resize((v < -8).astype("f")),
                ],
                0,
            )
            for v in d
        ],
        1,
    )
    # Pairs of genuinely static source and reference pixels. Exclude both
    # silhouettes including their motion between the two exposures.
    static = (
        (x[:-1] == x[1:]).all(-1)
        & (t[:-1] == t[1:]).all(-1)
        & (masks[2, :-1] > 0.999)
        & (masks[2, 1:] > 0.999)
    )
    return t, edge, masks, static


def load_proxy(name):
    root = ARCH / name
    t = np.stack([read(root / f"gt_mpib_public_srgb/{i:05}.png") for i in range(25)])
    mask = []
    for path in sorted((root / "disparity").glob("*.png")):
        q = cv2.imread(str(path), 0)
        mask.append(cv2.morphologyEx(q, cv2.MORPH_GRADIENT, np.ones((5, 5), "uint8")) > 0)
    return t, np.stack(mask).astype("f"), None, None


def result(group, name, arm):
    if group == "fixed" and arm == "ATB":
        root = DATA / ("tilt" if name.startswith("tilt") else "movies") / name
        return np.stack([read(root / f"atb/{j + 1:05}.png") for j in range(11)])
    if group == "proxy" and arm == "ATB":
        return np.stack([read(ARCH / name / f"pred_any2bokeh/{j:05}.png") for j in range(25)])
    if group == "proxy":
        path = DEST / "proxy" / "renders" / name / (arm + ".npy")
    else:
        path = DEST / group / name / (arm + ".npy")
    return np.load(path, mmap_mode="c")


def regions(edge, mask, static):
    boundary = torch.tensor(edge, device="cuda")
    weights = {"full": torch.ones_like(boundary), "boundary": boundary}
    temporal = {}
    if mask is not None:
        w = torch.as_tensor(mask, device="cuda")
        weights.update({"core": w[0], "contour": w[1], "background": w[2]})
        if len(w) == 4:
            weights.update(noncut_boundary=w[3], contact_boundary=boundary - w[3])
        core = torch.minimum(w[0, :-1], w[0, 1:])
        bg = torch.minimum(w[2, :-1], w[2, 1:])
        temporal.update(core=core, crossing=(1.0 - core - bg).clip(0, 1), background=bg)
        temporal["static"] = torch.tensor(static, device="cuda", dtype=torch.float32)
    else:
        outer = torch.maximum(boundary[:-1], boundary[1:])
        temporal.update(crossing=outer, away=1 - outer)
    return weights, temporal


def metrics_setup(fd=False):
    import lpips
    from torchmetrics.functional.image import structural_similarity_index_measure

    flow = load_raft() if fd else None
    return (
        lpips.LPIPS(net="squeeze", version="0.1").eval().cuda(),
        structural_similarity_index_measure,
        flow,
    )


def tensor(images):
    if images.dtype != np.uint8:
        raise ValueError("Expected byte predictions")
    return torch.from_numpy(images).to("cuda").permute(0, 3, 1, 2).contiguous().float() / 255


def flow_error(ref, pred, raft):
    model, transform = raft
    values = []
    for j in range(len(pred) - 1):
        x, y = transform(torch.stack([ref[j], pred[j]]), torch.stack([ref[j + 1], pred[j + 1]]))
        field = model(x, y)[-1]
        values.append((field[1] - field[0]).abs().mean(0))
    return torch.stack(values)


@torch.inference_mode()
def add_flow(args):
    """Resume only missing FD columns with the original two-image mini-batches."""
    if args.group != "more" or args.fd or args.codes:
        raise ValueError("Use full motion set with --flow-only, without subsets or --fd")
    names = {"rgb-vda-rack": "semantic", "cluster-vda-rack": "clustered", "auto-mix": "more"}
    if not args.arms or set(args.arms) - names.keys():
        raise ValueError(args.arms)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    flow = load_raft()
    start = time.monotonic()
    for arm in args.arms:
        dest = DEST / args.name / arm
        dest.mkdir(parents=True, exist_ok=True)
        scores = []
        for i in range(48):
            code = f"take-{i:02}"
            path = dest / (code + ".json")
            if not path.is_file():
                source = DEST / "more" / code
                t = tensor(np.load(source / "target.npy", mmap_mode="c"))
                p = tensor(result("more", code, arm))
                known = load(DEST / "metrics" / names[arm] / (code + ".json"))["values"][arm]
                if "FD" in known["mean"] or p.shape != (25, 3, 576, 1024):
                    raise ValueError((code, arm))
                np.testing.assert_allclose(
                    (p - t).square().mean((1, 2, 3)).cpu().numpy(),
                    known["frame_mse"],
                    rtol=1.0e-6,
                    atol=1.0e-9,
                )
                if i == 0 and arm == args.arms[0]:
                    ref = load(DEST / "metrics/more" / (code + ".json"))["values"]["mv"]["pair_fd"]
                    equivalent = flow_error(t, tensor(result("more", code, "mv")), flow).mean((1, 2))
                    np.testing.assert_allclose(equivalent.cpu().numpy(), ref, atol=1.0e-6, rtol=1.0e-6)
                fd = flow_error(t, p, flow)
                dump(
                    path,
                    {"code": code, "arm": arm, "FD": float(fd.mean()), "pair_fd": fd.mean((1, 2)).tolist()},
                )
            scores.append(load(path)["FD"])
            if i in (0, 1) or i % 5 == 4:
                print(arm, i + 1, round(time.monotonic() - start, 2), flush=True)
        result_path = dest / "mean.json"
        stats = {
            "arm": arm,
            "n": len(scores),
            "mean": float(np.mean(scores)),
            "median": float(np.median(scores)),
        }
        if result_path.exists():
            assert load(result_path) == stats
        else:
            dump(result_path, stats)
        print("done", arm, stats, round(time.monotonic() - start, 2), flush=True)


@torch.inference_mode()
def metric(ref, pred, validity, models, *, use_flow):
    feature, ssim, raft = models
    masks, temporal = validity
    if pred.shape != ref.shape:
        raise ValueError((pred.shape, ref.shape))
    resid = pred - ref
    error = resid.square().mean(1)
    rm = resid.diff(dim=0).abs().mean(1)
    timepix = pred.diff(dim=0).abs().mean(1)
    old = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    try:
        ssims = sum(
            ssim(a, b, data_range=1.0) * len(a) for a, b in zip(pred.split(4), ref.split(4), strict=True)
        ) / len(ref)
    finally:
        torch.backends.cudnn.allow_tf32 = old
    lp = torch.cat(
        [feature(a * 2 - 1, b * 2 - 1).flatten() for a, b in zip(pred.split(4), ref.split(4), strict=True)]
    ).mean()
    measure = {
        "PSNR": float(-10 * resid.square().mean().log10()),
        "SSIM": float(ssims),
        "RM": float(rm.mean()),
        "LPIPS": float(lp),
    }
    if use_flow:
        fd = flow_error(ref, pred, raft)
        measure["FD"] = float(fd.mean())
    sums = {}
    for key, m in masks.items():
        sums[key] = [float(m.sum(dtype=torch.float64)), float((error * m).sum(dtype=torch.float64))]
    regions = {}
    for key, m in temporal.items():
        row = {
            "count": float(m.sum(dtype=torch.float64)),
            "rm": float((m * rm).sum(dtype=torch.float64)),
            "change": float((m * timepix).sum(dtype=torch.float64)),
        }
        if use_flow:
            row["fd"] = float((m * fd).sum(dtype=torch.float64))
        regions[key] = row
    return {
        "mean": measure,
        "sse": sums,
        "temporal": regions,
        "frame_mse": error.mean((1, 2)).tolist(),
        "pair_rm": rm.mean((1, 2)).tolist(),
        "pair_fd": fd.mean((1, 2)).tolist() if use_flow else None,
    }


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    nets = metrics_setup(bool(args.fd))
    start = time.monotonic()
    if args.group == "fixed":
        names = CODES
    elif args.group == "proxy":
        names = tuple(f"repro_{i:03}" for i in range(200))
    elif args.group == "more":
        names = sorted(p.name for p in (DEST / "more").glob("take-*"))
    else:
        raise ValueError(args.group)
    dest = DEST / "metrics" / args.name
    dest.mkdir(exist_ok=True, parents=True)
    if args.codes:
        names = args.codes
    for i, name in enumerate(names):
        path = dest / (name + ".json")
        if path.is_file():
            old = load(path)
            if old["arms"] != args.arms or old["fd"] != args.fd:
                raise ValueError("Conflicting score configuration")
            continue
        if args.group == "proxy":
            ref, edge, zones, static = load_proxy(name)
        elif args.group == "fixed":
            ref, edge, zones, static = load_fixed(name)
        else:
            from .more_score import load_extra

            ref, edge, zones, static = load_extra(name)
        ref = tensor(ref)
        validity = regions(edge, zones, static)
        row = {"code": name, "frames": len(ref), "arms": args.arms, "fd": args.fd, "values": {}}
        for a in args.arms:
            images = result(args.group, name, a)
            score = metric(ref, tensor(images), validity, nets, use_flow=a in args.fd)
            if args.group == "fixed" and a in ("vda", "ATB"):
                old = load(EARLIER / "measured" / (name + ".json"))["values"][
                    "single" if a == "vda" else "ATB"
                ]
                delta = {k: abs(v - old[k]) for k, v in score["mean"].items()}
                if delta["PSNR"] > 0.001 or delta["SSIM"] > 0.0001 or delta["RM"] > 1.0e-5:
                    raise ValueError((name, a, delta))
                score["vs_archive"] = delta
            row["values"][a] = score
        dump(path, row)
        if i in (0, 1) or i % 5 == 4:
            print(
                i + 1,
                name,
                " ".join(f"{a} {r['mean']['PSNR']:.3f}" for a, r in row["values"].items()),
                round(time.monotonic() - start, 2),
                flush=True,
            )
    print("finished", round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("group", choices=["fixed", "proxy", "more"])
    p.add_argument("arms", nargs="+")
    p.add_argument("--fd", nargs="*", default=[])
    p.add_argument("--codes", nargs="+")
    p.add_argument("--flow-only", action="store_true")
    request = p.parse_args()
    if request.flow_only:
        add_flow(request)
    else:
        run(request)
