"""H2: retrieve after each change in geometry, annotate only after qualification."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from time import monotonic

import numpy as np
import route3_v2data_hidden_h1g_candidates as hc
import torch
from route3_v2data_h2_inputs import (
    OUT,
    PREV,
    hg,
    jobs,
    save_json,
    save_npz,
    source,
    tag,
)
from route3_v2data_h2_optics import (
    compare,
    depth_truth,
    h,
    inputs,
    layer_path,
    optical_data,
    score_path,
)

JOINT = OUT / "joint"


def combinations():
    for job in jobs()[:3]:
        for arm in hg.ARMS:
            for variant in ["A", "L0-GT", "L0-SAM"] + (["GT"] if arm == "E0" else []):
                yield job, arm, variant


def view(unit, arm, f, variant):
    base = hg.array(source(unit.name, f, arm))
    if variant == "GT":
        assert arm == "E0"
        depth, _, ok = depth_truth(unit, f)
        return dict(base, depth=depth if f == 30 else np.where(ok, depth, 0.0))
    if variant.startswith("L0"):
        return dict(base, **hg.array(layer_path(unit.name, f, arm, variant)))
    return base


def retrieve(unit, arm, variant):
    target = view(unit, arm, 30, variant)
    sources = [view(unit, arm, f, variant) for f in h.SOURCE_FRAMES]
    clouds, counts = [], []
    for j, (f, src) in enumerate(zip(h.SOURCE_FRAMES, sources, strict=True)):
        points, row = h.candidates(src, target, f)
        depth = points["depth"]
        ids = points["pixel"]
        assert np.all(depth > 1.03 * target["depth"].ravel()[ids])
        agree = hc.agreement(points, src, (s for i, s in enumerate(sources) if i != j))
        d2 = np.ones(len(ids), bool)
        if "rear" in target:
            rear = target["rear"].ravel()[ids]
            d2 = ~target["fg"].ravel()[ids] | ((rear > 0) & (np.abs(depth - rear) <= 0.05 * rear))
        clouds.append(dict(points, agree=agree, d2=d2))
        counts.append(dict(row, rejected_order=row["inside"] - row["behind"], agree=int(agree.sum())))
    return target, clouds, counts


def prepare(args):
    job, arm, variant = args
    _, name, frame, unit, *_ = job
    folder = JOINT / name / arm / variant
    if (folder / "counts.json").exists():
        return folder
    target, pool, counts = retrieve(unit, arm, variant)
    # GT is attached for audit after projection, z-buffering and agreement.
    truth = hc.gt_frame(unit, frame)
    labeled = [
        dict(p, **hc.proxy(p, hc.gt_frame(unit, f), truth)) for p, f in zip(pool, h.SOURCE_FRAMES, strict=True)
    ]
    for c, subject, _, masks in optical_data(job, target["K"]):
        focus = h.p2_focus(target["depth"], subject)
        near, maxr, _ = hc.focal_filter(target, {"stop": c["fstop"], "focus": focus})
        path = folder / c["id"]
        rows = {}
        for key in ["H2"] + (["H2-D2"] if "rear" in target else []):
            selected = [
                hc.subset(p, p["agree"] & near[p["pixel"]] & (p["d2"] if key == "H2-D2" else True))
                for p in labeled
            ]
            merged = h.fuse(selected)
            members = hc.membership(selected, merged)
            merged["purity"] = hc.layer_ratio(merged, selected, members).astype("f")
            rows[key] = {
                "eligible": sum(len(p["pixel"]) for p in selected),
                "fused": len(merged["depth"]),
                "regions": {k: hc.proxy_stats(selected, members, m) for k, m in masks.items()},
            }
            assert np.all(merged["depth"] > 1.03 * target["depth"].ravel()[merged["pixel"]])
            if variant == "A":
                orig = hg.array(PREV / "formal" / name / arm / c["id"] / "A3-points.npz")
                for check in ("pixel", "depth", "colors_linear", "source_mask"):
                    np.testing.assert_array_equal(merged[check], orig[check])
            save_npz(path / (key + ".npz"), **merged)
        save_json(path / "retrieval.json", {"arms": rows, "focus": focus, "radius_px": maxr})
    save_json(folder / "counts.json", counts)
    return str(folder)


def prepare_all():
    t = monotonic()
    with ProcessPoolExecutor(4) as executor:
        for path in executor.map(prepare, combinations()):
            print("Retrieved", path, round(monotonic() - t, 2), flush=True)


def render_layer(layer, V, T, F, k, focus, rays, tau, d, purity):
    H, alpha, pure = hg.bg_samples(layer, V, T, k, focus, rays, purity=True)
    tg = hg.weight_transmission(T, alpha, rays, k, tau)
    base = V + T[..., None] * F
    delta = H - alpha[..., None] * F
    g = tg * d
    w = h.cpu((g * alpha).mean(0))
    pur = h.cpu((g * pure).mean(0)) if purity else None
    im = h.to_display(base + g[..., None] * delta)
    no_d = h.to_display(base + tg[..., None] * delta) if purity else None
    return im, w, pur, no_d


def weight_stats(w, pur, masks):
    rows = {}
    for key, mask in masks.items():
        denom = float(w[mask].sum())
        rows[key] = {
            "coverage": float((w[mask] > 0.001).mean()),
            "weight": float(w[mask].mean()),
            "pure_weight": float(pur[mask].mean()) if pur is not None else None,
            "purity": float(pur[mask].sum() / denom) if pur is not None and denom else None,
        }
    return rows


@torch.inference_mode()
def evaluate():
    h.setup(8)
    t = monotonic()
    for job, arm, variant in combinations():
        _, name, frame, unit, *_ = job
        folder = JOINT / name / arm / variant
        base = view(unit, arm, 30, variant)
        k, rgb, x = inputs(base)
        vis = h.cloud(rgb, k.new_tensor(base["depth"]), k, base["tear"])
        previous = h.read(score_path(name, frame, arm, variant) / "report.json")
        tau = next(iter(previous["zeros"].values()))["tau"]
        center = k.new_zeros((1, 2))
        v0, t0 = h.foreground_samples(vis, k, 1.0, center)
        f0 = h.f2_for(unit, None, frame, x, 1.0, center, version="v2")
        for c, subject, truth, masks in optical_data(job, base["K"]):
            key = c["id"]
            path = folder / key
            if (path / "report.json").exists():
                continue
            focus = h.p2_focus(base["depth"], subject)
            assert focus == h.read(path / "retrieval.json")["focus"]
            rays = hg.offsets(k, c["fstop"])
            V, T = h.foreground_samples(vis, k, focus, rays)
            F = h.f2_for(unit, None, frame, x, focus, rays, version="v2")
            baseline = h.to_display(V + T[..., None] * F)
            scores = {"H2-F2": hg.half_report(baseline, truth, masks)}
            old = next(r["scores"] for r in previous["scores"] if r["key"] == key and r["mode"] == "P")
            diff = compare(scores["H2-F2"], old, key)
            radius = k[0, 0] * 0.025 / c["fstop"] * (k.new_tensor(base["depth"]).reciprocal() - 1 / focus).abs()
            y = radius.clamp(0, 1)
            d = y.square() * (3 - 2 * y)
            parent = hg.array(path / "H2.npz")
            layers = {
                "H2": hg.source_pure_layer(parent, k),
                "shuffle": h.background_layer(h.shuffled_points(parent), k),
                "frozen-A3": h.background_layer(
                    hg.array(PREV / "formal" / name / arm / key / "A3-points.npz"), k
                ),
            }
            if (path / "H2-D2.npz").exists():
                layers["H2-D2"] = hg.source_pure_layer(hg.array(path / "H2-D2.npz"), k)
            if arm == "E0" and c["fstop"] == 1.4:
                s2, info = h.s2_layer(name, c, k)
                if "reason" not in info:
                    layers["S2"] = s2
            photos = {"H2-F2": baseline}
            stats = {}
            for label, layer in layers.items():
                h0, a0 = hg.bg_samples(layer, v0, t0, k, 1.0, center)
                zero, w0, _ = hg.gated_raw(v0, t0, f0, h0[..., :3], a0, center, k, tau)
                assert torch.equal(zero, v0 + t0[..., None] * f0) and not torch.count_nonzero(w0)
                img, w, pur, no_d = render_layer(
                    layer, V, T, F, k, focus, rays, tau, d, label in ("H2", "H2-D2")
                )
                scores[label] = hg.half_report(img, truth, masks)
                stats[label] = weight_stats(w, pur, masks)
                photos[label] = img
                photos[label + "/weight"] = w
                if pur is not None:
                    photos[label + "/purity"] = np.divide(pur, w, out=np.zeros_like(pur), where=w > 0)
                if label == "H2":
                    scores["no-d"] = hg.half_report(no_d, truth, masks)
                    photos["no-d"] = no_d
            save_npz(path / "images.npz", **photos)
            save_json(
                path / "report.json",
                {
                    "name": name,
                    "arm": arm,
                    "variant": variant,
                    "stop": c["fstop"],
                    "plane": c["focus_index"],
                    "key": key,
                    "focus": focus,
                    "tau": tau,
                    "max_archive_db": diff,
                    "zero_max_delta": 0.0,
                    "scores": scores,
                    "stats": stats,
                },
            )
            del V, T, F, layers
        print("H2 joint", tag(name), arm, variant, round(monotonic() - t, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "render"))
    if parser.parse_args().stage == "prepare":
        prepare_all()
    else:
        evaluate()
