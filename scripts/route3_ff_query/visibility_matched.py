"""Same predicted geometry and both focus directions on the depth-step cards.

Use the original model and pairing. Do not assume that a superficially similar
external card test has identical projections or averaging conventions.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from src.aperture_renderer import srgb_to_linear
from src.ff_aperture_axes import ApertureAxes, reproject
from src.ff_aperture_visibility import reduce_hits, saturate, tents
from src.ff_depth_step import StepHead
from src.ff_optical_gs import Layers, pull_views
from src.ff_quadrature import pupil
from src.ff_query_inference import colors, restore
from src.ff_sparse_pupil import assemble, compose, directions
from src.ff_step_layers import integrate, propose
from src.ff_video_io import dump

from .stats import db, paired, read
from .step_cards import GROUPS, ORDER, generate
from .visibility_axes import variants

ARMS = (
    "original",
    "layers",
    "fixed",
    "screen",
    "tent",
    "cover",
    "cap",
    "flat",
    "deep",
    "collapse",
    "defocused",
)
UNIT = 20.0


def accumulate(bank, plate, points, r, focus):
    fields = torch.stack([bank.near, bank.far])
    rgba = bank.features(plate, (fields - focus) * r, len(points))
    d = bank.cloud.disparity
    values = {name: [] for name in ("screen", "tent", "cover", "cap")}
    for unit in points.split(8):
        pts = unit * r
        hole = pull_views(bank.raw, bank.depth, pts, pts.new_full((len(pts),), focus)).permute(0, 2, 3, 1)
        flat = tents(bank.cloud, pts, focus, sigma=0.35)
        values["screen"].append(reduce_hits(flat, d, rgba, hole))
        t = tents(bank.cloud, pts, focus)
        values["tent"].append(reduce_hits(t, d, rgba, hole, within="linear"))
        values["cover"].append(reduce_hits(t, d, rgba, hole, within="linear", coverage=True))
        values["cap"].append(saturate(t, rgba, hole))
    return {k: torch.cat(v).mean(0) for k, v in values.items()}


def predictions(rgb, height, radius, disk, step, axes):
    x = torch.as_tensor(rgb, device="cuda").permute(2, 0, 1)[None].float() / 255
    d = torch.as_tensor(height, device="cuda")[None, None]
    prop = propose(x, d, torch.zeros_like(d, dtype=torch.bool), UNIT, step)
    params = x.new_zeros(1, 12, *x.shape[-2:])
    params[:, 5::6] = -1.0
    original = Layers(
        torch.zeros_like(x),
        srgb_to_linear(x),
        torch.zeros_like(d),
        torch.cat([torch.ones_like(d), 1.0 + d / UNIT], 1),
        params,
        d.new_zeros((1, 2, *d.shape[-2:])),
    )
    if prop is not None:
        front = 1.0 + prop.near[0, 0] / UNIT
        back = 1.0 + prop.far[0, 0] / UNIT
        raw, plate = prop.rgb[0], prop.plate[0]
        alpha = prop.mattes["net"][0, 0]
        bank = assemble(
            front,
            back,
            alpha,
            raw,
            plate,
            1.0 + d[0, 0] / UNIT,
            UNIT,
            directions(disk),
            extent=prop.envelope[0, 0] > 0,
            spawn=prop.distance[0, 0] <= prop.jump[0, 0] + 3,
        )
        clouds, act = variants(bank, axes, plate)
    outputs = {}
    for key, r, f in (("near", UNIT, 1.0), ("far", UNIT, 1.0 - radius / UNIT), ("pin", 0.0, 1.0)):
        pts = disk if r else disk[:1]
        base = integrate(original, r, 1.0 - f, pts).permute(1, 2, 0)
        out = {"original": colors(base)}
        if prop is None:
            outputs[key] = {k: out["original"] for k in ARMS}
            continue
        data = accumulate(bank, plate, pts, r, f)
        data["layers"] = integrate(prop.surfaces("net"), r, 1.0 - f, pts).permute(1, 2, 0)
        # This evaluation-only switch keeps the original (nonlearned)
        # transverse footprint when nominal |CoC| is below one pixel.
        keep = ((torch.stack([bank.near, bank.far]) - f) * r).abs() > 1.0
        default = torch.zeros_like(act)
        default[:, 4] = -1.0
        clouds["defocused"] = reproject(bank, torch.where(keep[:, None], act, default))
        for name, b in clouds.items():
            data[name] = compose(b, {"x": plate}, pts, r, f, compare=False)["x"]
        for name, v in data.items():
            out[name] = colors(torch.lerp(base, v, prop.support[0, 0, ..., None]))
        assert set(out) == set(ARMS)
        outputs[key] = out
    return outputs


def metric(images, truth, mask):
    return {
        k: [int(mask.sum()), float(np.square((a[mask].astype("d") - truth[mask]) / 255.0).sum() / 3)]
        for k, a in images.items()
    }


def group(rows):
    result = {}
    for kind in ("true", "all", "false", "clean", "shift", "rail", "soft"):
        keep = [
            r for r in rows if kind == "all" or kind == r["kind"] or (kind == "true" and r["kind"] != "false")
        ]
        scores = {}
        for key in ("near", "far", "near_core", "far_core"):
            values = {k: np.array([r[key][k] for r in keep]) for k in ARMS}

            def pooled(a):
                return db(*a.sum(0))

            summary = {k: pooled(v) for k, v in values.items()}
            if key in ("near", "far"):
                details = {}
                for a, b in (
                    ("fixed", "layers"),
                    ("fixed", "tent"),
                    ("fixed", "cap"),
                    ("deep", "flat"),
                    ("deep", "collapse"),
                    ("deep", "fixed"),
                    ("defocused", "fixed"),
                ):
                    diff = values[b][:, 1] - values[a][:, 1]
                    order = np.argsort(-diff)
                    retained = order[2:]
                    pairs = np.array(
                        [
                            [db(*left), db(*right)]
                            for left, right in zip(values[a], values[b], strict=True)
                            if left[1] > 0 and right[1] > 0
                        ]
                    )
                    details[a + "-" + b] = dict(
                        paired=paired(*pairs.T, bootstrap=True),
                        drop_two_best=pooled(values[a][retained]) - pooled(values[b][retained]),
                        top=[keep[i]["index"] for i in order[:2]],
                        sse_saved=float(diff.sum()),
                        best_two=float(diff[order[:2]].sum()),
                    )
                scores[key + "_pairs"] = details
            scores[key] = summary
        scores["n"] = len(keep)
        result[kind] = scores
    return result


@torch.no_grad()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    start = time.monotonic()
    rng = np.random.default_rng(70462)
    images = np.load(args.data / "backgrounds.npy", "r")
    chosen = rng.permutation(np.arange(1440, 1600)).reshape(-1, 2)
    model = restore(StepHead(), args.model)
    axes = {k: restore(ApertureAxes(), args.axes / (k + ".pt")) for k in ("flat", "deep")}
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    archive = read(args.reference / "rows.json")
    rows = []
    counts = dict.fromkeys(GROUPS, 0)
    pin = {a: 0 for a in ARMS}
    args.out.mkdir(parents=True, exist_ok=True)
    for n, (pair, kind) in enumerate(zip(chosen, ORDER, strict=True)):
        i = counts[kind]
        counts[kind] += 1
        rgb, z, gt, valid, band, alpha, shift, radius, far = generate(
            kind, i, images[pair], rng, return_far=True
        )
        if gt is None:
            continue
        assert archive[n]["ids"] == pair.tolist() and archive[n]["kind"] == kind
        result = predictions(rgb, z, radius, disk, model, axes)
        row = dict(index=n, kind=kind, shift=shift, radius=radius)
        for label, y, core in [("near", gt, alpha > 0.995), ("far", far, alpha < 0.005)]:
            pred = result[label]
            row[label] = metric(pred, y, band)
            row[label + "_core"] = metric(pred, y, core & valid & ~band)
            if n in (3, 11, 27, 47, 58, 66):
                panel = np.hstack(
                    [rgb, y, *[pred[k] for k in ("original", "layers", "fixed", "tent", "cap", "deep")]]
                )
                cv2.imwrite(str(args.out / f"{label}-{n}.png"), panel[:, :, ::-1])
        for k in ("original", "layers"):
            reference = archive[n]["scores"]["net" if k == "layers" else k]["edge"]
            np.testing.assert_allclose(row["near"][k], reference, atol=1.0e-8, rtol=1.0e-8)
        for k, im in result["pin"].items():
            pin[k] = max(pin[k], int(abs(im.astype("i2") - rgb).max()))
        rows.append(row)
        if n % 16 == 0:
            print(n, round(time.monotonic() - start, 2), flush=True)
    assert len(rows) == 72
    dump(args.out / "rows.json", rows)
    results = group(rows)
    print(results["true"]["near"], results["true"]["far"], pin)
    dump(args.out / "summary.json", dict(scores=results, pin_max_byte=pin, seconds=time.monotonic() - start))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "out", "axes", "model", "reference"):
        cli.add_argument("--" + key, type=Path, required=True)
    run(cli.parse_args())
