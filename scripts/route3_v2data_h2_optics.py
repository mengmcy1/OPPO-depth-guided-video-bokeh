"""Fixed sensor, frozen tears and F2 v2. No optimization at evaluation time."""

import argparse
from time import monotonic

import numpy as np
import route3_v2data_hidden_h1 as h
import route3_v2data_hidden_h1g as hg
import torch
from route3_v2data_h2_inputs import HARD, OUT, PREV, jobs, save_json, source, tag
from route3_v2data_prior_metrics import focus_support, reference
from scipy.ndimage import distance_transform_edt


def depth_truth(unit, frame):
    with np.load(unit / "labels" / f"f{frame:03d}-pinhole.npz") as f:
        depth = f["depth_axial_m"].astype(np.float32)
        ok = f["center_visible"] & np.isfinite(depth) & (depth > 0)
        return np.where(ok, depth, 1e4), f["object_id"], ok


def boundary(ids, z=None):
    result = np.zeros(ids.shape, bool)
    for dim in [0, 1]:
        a = (slice(None, -1), slice(None)) if dim == 0 else (slice(None), slice(None, -1))
        b = (slice(1, None), slice(None)) if dim == 0 else (slice(None), slice(1, None))
        diff = ids[a] != ids[b]
        if z is not None:
            diff |= np.maximum(z[a], z[b]) > np.minimum(z[a], z[b]) * 1.03
        result[a] |= diff
        result[b] |= diff
    return result


def optical_data(job, K):
    _, name, frame, unit, _, cases = job
    path = h.PAIR / "optical-support" / name / f"f{frame:03d}.npz"
    assert path.exists(), path
    ref = reference(unit, name, frame, K)
    rows, skips = focus_support(path, unit, name, cases, K, ref)
    assert len(rows) == (2 if tag(name) == "010" else 4), (name, skips)
    for c, subject, truth, support, area, _ in rows:
        masks = {"full_image": np.ones_like(support), "boundary_2px": ref["edge2"], area: support}
        yield c, subject, truth, masks


def inputs(base):
    k = torch.as_tensor(base["K"], device="cuda")
    rgb = k.new_tensor(base["rgb"])
    x = {"K": k[None], "rgb": rgb.permute(2, 0, 1).contiguous()[None]}
    return k, rgb, x


def zero(unit, frame, K, x, vis):
    ray = K.new_zeros((1, 2))
    V, T = h.foreground_samples(vis, K, 1.0, ray)
    F = h.f2_for(unit, None, frame, x, 1.0, ray, version="v2")
    tau = float(np.quantile(h.cpu(T[T <= 0.01]), 0.99))
    truth = h.display(h.cpu(x["rgb"][0].permute(1, 2, 0)))
    scores = {
        key: h.region_sse(h.to_display(v), truth, np.ones(T.shape[1:], bool))["psnr"]
        for key, v in (("visible", V), ("full", V + T[..., None] * F))
    }
    return dict(tau=tau, **scores)


def layer_path(name, frame, arm, variant):
    return OUT / "layers" / name / f"f{frame:03d}" / arm / (variant + ".npz")


def score_path(name, frame, arm, variant):
    return OUT / "scores" / name / f"f{frame:03d}" / arm / variant


def compare(scores, old, key):
    diff = [abs(v["psnr"] - old[k]["psnr"]) for k, v in scores.items() if v["psnr"] is not None]
    assert max(diff) <= 0.001 and all(v["pixels"] == old[k]["pixels"] for k, v in scores.items()), (key, diff)
    return max(diff)


def render(job, arm, variants):
    _, name, frame, unit, _, _ = job
    base = hg.array(source(name, frame, arm))
    k, rgb, x = inputs(base)
    cases = list(optical_data(job, base["K"]))
    z, obj, ok = depth_truth(unit, frame)
    gt_edge = boundary(obj, z)
    dist = distance_transform_edt(~gt_edge) if gt_edge.any() else np.full(z.shape, np.inf)
    hard = frame == 30 and tag(name) in HARD
    for variant in variants:
        if arm == "E1" and (variant.startswith("GT") or variant in ("L0-GTlvl", "L0-BGlvl")):
            continue
        if variant in ("L0-ID", "L0-BGlvl") and not hard:
            continue
        stage = score_path(name, frame, arm, variant)
        report = stage / "report.json"
        if report.exists():
            continue
        stage.mkdir(parents=True, exist_ok=True)
        if variant.startswith("L0"):
            with np.load(layer_path(name, frame, arm, variant)) as d:
                depth = d["depth"]
        elif variant == "GT":
            depth = z
            with np.load(unit / "labels" / f"f{frame:03d}-pinhole.npz") as a:
                np.testing.assert_allclose(base["pose"], a["camera_c2w"], atol=1e-5)
                np.testing.assert_allclose(base["K"], a["K"], atol=1e-5)
        else:
            depth = base["depth"]
        scores, checks, zeros = [], [], {}
        vis = None
        for c, subject, truth, masks in cases:
            if variant.endswith(("-b2", "-b5")) and c["fstop"] != 1.4:
                continue
            key, stop = c["id"], c["fstop"]
            radius = None
            if variant.startswith("GTband"):
                radius = (
                    2.0
                    if variant == "GTband2"
                    else float((abs(1 / z[ok] - 1 / c["focus_m"]) * base["K"][0, 0] * 0.025 / stop).max())
                )
                depth = np.where((dist <= radius) & ok, z, base["depth"])
            if vis is None or variant == "GTbandR":
                vis = h.cloud(rgb, k.new_tensor(depth), k, base["tear"])
                zeros[key] = zero(unit, frame, k, x, vis)
            ray = hg.offsets(k, stop)
            modes = {"P": h.p2_focus(depth, subject)}
            if arm == "E0":
                modes["fixed"] = c["focus_m"]
            elif hard:
                modes["A-focus"] = h.p2_focus(base["depth"], subject)
            images = {}
            for mode, focus in modes.items():
                if focus not in images:
                    V, T = h.foreground_samples(vis, k, focus, ray)
                    F = h.f2_for(unit, None, frame, x, focus, ray, version="v2")
                    images[focus] = h.to_display(V + T[..., None] * F)
                    del V, T, F
                image = images[focus]
                values = hg.half_report(image, truth, masks)
                if hard and variant == "GT":
                    old = h.read(PREV / "cross" / name / key / "report.json")["scores"]["4-GT-pred"][mode]["H0"]
                    checks.append(compare(values, old, key))
                if hard and variant == "A" and mode == "P":
                    tr, m, old = hg.archived_image(name, arm, key)
                    assert np.array_equal(tr, truth) and all(np.array_equal(m[t], v) for t, v in masks.items())
                    checks.append(compare(values, hg.half_report(old, tr, m), key))
                scores.append(
                    {
                        "key": key,
                        "stop": stop,
                        "plane": c["focus_index"],
                        "mode": mode,
                        "focus": focus,
                        "scores": values,
                        "band": radius,
                    }
                )
                if frame == 30 and (mode == "P" or hard) and stop == 1.4:
                    np.save(stage / (key + "-" + mode + ".npy"), image)
        save_json(
            report,
            {
                "name": name,
                "frame": frame,
                "arm": arm,
                "variant": variant,
                "scores": scores,
                "zeros": zeros,
                "max_archive_db": max(checks, default=None),
            },
        )
        del vis


@torch.inference_mode()
def run(variants, start, end):
    h.setup(20)
    t = monotonic()
    for i, job in enumerate(jobs()[start:end], start):
        for arm in hg.ARMS:
            render(job, arm, variants)
        print("H2", i, job[1], job[2], round(monotonic() - t, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("variants", nargs="+")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int)
    a = p.parse_args()
    run(a.variants, a.start, a.end)
