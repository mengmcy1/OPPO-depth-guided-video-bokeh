"""Scores of current_video.py. References, masks and annotations are read here only.

pulls uses the full-sequence metrics of motion_sequence_scores and the exposure weights of
motion_sequence_exposure. order uses the zones of order_measure. real uses the regions of
davis_score and the public VEPI. Any-to-Bokeh is scored again with the same code.
"""

import argparse
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from src.ff_video_io import dump

from .current_video import SETS, clip_names
from .stats import read
from .unified_static import db

HIGHER = {"PSNR", "SSIM", "VEPI_public_mp4", "VEPI_png", "core_texture", "boundary_texture", "exterior_texture"}


def pictures(args, name, lens):
    out = {a: np.load(args.out / args.set / a / f"{name}-{lens}.npy", mmap_mode="r") for a in args.arms}
    if args.set == "pulls":
        out["ATB"] = np.load(args.data / "more" / name / "ATB-cluster-dpL.npy", mmap_mode="r")
    elif args.set == "order":
        out["ATB"] = np.load(args.out / "order/ATB" / f"{name}-{lens}.npy", mmap_mode="r")
    else:
        from .overall_real import comparison_frame

        out["ATB"] = np.stack([comparison_frame(SimpleNamespace(real=args.real, out=args.overall), name, "dpL", j) for j in range(25)])
    return out


def pulls(args, name, shared):
    import torch
    from route3_ff_motion.scene import manifest

    from src.ff_video_models import load_raft

    from .metrics import metric, metrics_setup, regions, tensor
    from .more import Reference, sample_points
    from .more_score import load_extra
    from .motion_sequence_exposure import exposure
    from .occlusion_motion import render_mask

    if not shared:
        flow = load_raft()  # before torch looks elsewhere for its weights
        os.environ["TORCH_HOME"] = str(args.assets / "models/metrics")
        shared |= dict(models=(*metrics_setup(False)[:2], flow), library=manifest(args.assets / "data/processed/route3-v2data-2026-11-20/A/manifest.json"), plan=read(args.plan), points=sample_points(256))
    with torch.inference_mode():
        ref, edge, zones, static = load_extra(name, more=args.data / "more", plan=shared["plan"], library=shared["library"], assets=args.assets)
        target, valid, seen = tensor(np.asarray(ref)), regions(edge, zones, static), pictures(args, name, "pull")
        out = {}
        for a, v in seen.items():
            m = metric(target, tensor(np.asarray(v)), valid, shared["models"], use_flow=True)
            out[a] = dict(mean=m["mean"], sse=m["sse"])
        row = next(r for r in shared["plan"] if r["code"] == name)
        scene, past, total = Reference(row, root=args.assets, library=shared["library"]), None, {a: np.zeros(4) for a in seen}
        for j in range(25):
            weight, now = render_mask(scene, j, shared["points"])[1], {a: v[j] for a, v in seen.items()}
            for a, v in exposure(now, ref[j], weight, past).items():
                total[a] += v
            past = weight, ref[j], now
        for a, v in total.items():
            out[a]["sse"]["visible"], out[a]["visible_rm"] = v[:2].tolist(), v[2:].tolist()
    return dict(clip=name, kind=row["kind"], scores=out)


def order(args, name, shared):
    from .order_measure import truth, zones

    kind = next(r["kind"] for r in read(args.order / "plan.json") if r["code"] == name)
    out = {}
    for lens in ("pull", "hold"):
        seen, total, change, past = pictures(args, name, lens), {}, {}, None
        for j in range(25):
            pin, gt, weight = truth(args.order / "dev" / name / f"truth/{j + 1:02}.npz")
            areas, ref = zones(pin, weight[lens]), gt[lens].astype("f")
            gap = {a: v[j].astype("f") - ref for a, v in seen.items()}
            for a, g in gap.items():
                e = np.square(g / 255).mean(2)
                for z, w in areas.items():
                    total.setdefault(a, {}).setdefault(z, np.zeros(2))
                    total[a][z] += [w.sum(dtype="d"), (e * w).sum(dtype="d")]
                if past:
                    change[a] = change.get(a, 0) + float(np.abs(g - past[a]).mean()) / 255 / 24
            past = gap
        out[lens] = {a: dict(sse={z: v.tolist() for z, v in t.items()}, mean=dict(PSNR=float(db(t["full"])), RM=change[a])) for a, t in total.items()}
    return dict(clip=name, kind=kind, scores=out)


def real(args, name, shared):
    from evaluate_davis_vepi import author_module, scores

    from .davis_score import region_metrics
    from .overall_real import control

    if not shared:
        cfg = read(Path(__file__).resolve().parents[2] / "configs/davis-eval-v2.json")
        cfg["vepi"]["author_repository"], cfg["derived"] = str(args.vepi_repo.resolve()), str(args.source.resolve())
        shared |= dict(cfg=cfg, author=author_module(cfg))
    seen, track = pictures(args, name, "hold"), control(args, name, "dpL")[1]
    region = region_metrics(args.source / "eval" / name, track, lambda j: {a: cv2.cvtColor(np.asarray(v[j]), cv2.COLOR_RGB2GRAY) for a, v in seen.items()})
    out = {}
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        for a, v in seen.items():
            root = Path(tmp) / a
            root.mkdir()
            for j, im in enumerate(v):
                cv2.imwrite(str(root / f"{j:05}.png"), im[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])
            result = scores(shared["cfg"], name, root, root.with_suffix(".mp4"), shared["author"])
            out[a] = dict(mean={k: result[k] for k in ("VEPI_public_mp4", "VEPI_png")} | {f"{z}_{m}": region["areas"][z][a][m] for z in region["areas"] for m in ("texture", "change")})
    return dict(clip=name, iou=float(np.mean(region["iou"])), scores=out)


def paired(a, b, higher, seed=3):
    d = np.array(a) - np.array(b)
    i = np.random.default_rng(seed).integers(0, len(d), (4000, len(d)))
    return dict(diff=float(d.mean()), ci95=np.quantile(d[i].mean(1), [0.025, 0.975]).tolist(), median=float(np.median(d)), wins=int(((d > 0) if higher else (d < 0)).sum()), n=len(d))


def pooled_pair(a, b, seed=3):
    a, b = np.array(a, float), np.array(b, float)
    ok = a[:, 0] > 0
    a, b = a[ok], b[ok]
    i = np.random.default_rng(seed).integers(0, len(a), (4000, len(a)))
    return dict(diff=float(db(a.sum(0)) - db(b.sum(0))), ci95=np.quantile(db(a[i].sum(1)) - db(b[i].sum(1)), [0.025, 0.975]).tolist(), wins=int((db(a) > db(b)).sum()), n=len(a))


def summarise(rows, pairs):
    """Clip means and pooled squared errors of every arm, and paired differences."""
    arms = list(rows[0])
    out = dict(clips=len(rows), arms={}, pairs={})
    for a in arms:
        out["arms"][a] = {k: float(np.mean([r[a]["mean"][k] for r in rows])) for k in rows[0][a]["mean"]}
        if "sse" in rows[0][a]:
            out["arms"][a] |= {"pooled_" + z: float(db(np.sum([r[a]["sse"][z] for r in rows], 0))) for z in rows[0][a]["sse"] if sum(r[a]["sse"][z][0] for r in rows) > 0}
    for a, b in pairs:
        if a in arms and b in arms:
            row = {k: paired([r[a]["mean"][k] for r in rows], [r[b]["mean"][k] for r in rows], k in HIGHER) for k in rows[0][a]["mean"]}
            if "sse" in rows[0][a]:
                row |= {"pooled_" + z: pooled_pair([r[a]["sse"][z] for r in rows], [r[b]["sse"][z] for r in rows]) for z in rows[0][a]["sse"] if sum(r[a]["sse"][z][0] for r in rows) > 0}
            out["pairs"][f"{a}-{b}"] = row
    return out


def report(args):
    rows = [read(args.out / "scores" / args.set / f"{n}.json") for n in clip_names(args)]
    assert len(rows) == SETS[args.set]
    pairs, result = [("net70", "ATB"), ("cover", "ATB"), ("cover", "net70"), ("net70", "flat"), ("near", "ATB"), ("near", "net70")], {}
    if args.set == "order":
        groups = {f"{k}-{g}": [r["scores"][k] for r in rows if g in ("all", r["kind"])] for k in ("pull", "hold") for g in ("all", *sorted({r["kind"] for r in rows}))}
    elif args.set == "pulls":
        groups = {g: [r["scores"] for r in rows if g in ("all", r["kind"])] for g in ("all", *sorted({r["kind"] for r in rows}))}
    else:
        groups = {"all": [r["scores"] for r in rows]}
    for g, v in groups.items():
        result[g] = summarise(v, pairs)
        print("==", g, len(v))
        for a, m in result[g]["arms"].items():
            print("  %-6s" % a, " ".join(f"{k}={x:.4g}" for k, x in m.items()))
    dump(args.out / f"{args.set}-summary.json", result)


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    c.add_argument("action", choices=("score", "report"))
    c.add_argument("--set", choices=list(SETS), required=True)
    c.add_argument("--arms", nargs="+", required=True)
    for k in ("data", "order", "guard", "source", "real", "visibility", "assets", "plan", "overall", "vepi-repo", "out"):
        c.add_argument("--" + k, type=Path)
    c.add_argument("--start", type=int, default=0)
    c.add_argument("--step", type=int, default=1)
    a = c.parse_args()
    cv2.setNumThreads(1)
    if a.action == "report":
        report(a)
    else:
        cache = {}
        for clip in clip_names(a)[a.start :: a.step]:
            path = a.out / "scores" / a.set / f"{clip}.json"
            if not path.exists():
                dump(path, {"pulls": pulls, "order": order, "real": real}[a.set](a, clip, cache))
                print(clip, flush=True)
