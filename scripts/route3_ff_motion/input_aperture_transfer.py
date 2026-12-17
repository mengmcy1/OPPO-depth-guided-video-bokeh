"""Offline matched-geometry test of pupil shape. Use no scene input to fit nodes."""

import argparse
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
from route3_ff_atb import put

from route3_ff_motion.input_aperture_equal import DEST, OUT, SETS, aperture, optics, row
from route3_ff_motion.input_aperture_eval import adjust, read_input
from route3_ff_motion.input_aperture_pupil import N, independent_error, profile
from route3_ff_motion.movies import load_assets
from route3_ff_motion.post_factors import simulator
from route3_ff_motion.rack_probe import SIZE, measure, pole_masks, resize, stats, zones
from route3_ff_motion.stability import read
from src import ff_quadrature
from src.ff_disparity import RADIUS
from src.ff_subject import distance_at, pair

FOLDER = DEST / "transfer"


@contextmanager
def node_set(values):
    """Change the preset in a scoped single-process diagnostic for all lens paths."""
    old = ff_quadrature.nodes
    if values.shape != (N, 2) or np.max(np.linalg.norm(values, axis=1)) > 1.00001:
        raise ValueError("Invalid disk pattern")
    np.testing.assert_array_equal(values[N // 2 :], -values[: N // 2])
    calls = []

    def fixed(n, scheme="disk"):
        assert n == N and scheme == "disk"
        calls.append(n)
        return values

    with patch.object(ff_quadrature, "nodes", fixed):
        yield
    assert old is ff_quadrature.nodes and len(calls) == 2


def pattern(used):
    source = float(np.sqrt(used))
    if source == 0.0:
        return ff_quadrature.nodes(N), 1.0, 1.0
    return profile(source)


def evaluate(key, base, model):
    target = base / f"sequence-{key[-2:]}"
    q, focus, masks, scale = optics(key)
    est = read(OUT / (key + ".json"))["estimates"]["aug"]["used"]
    checked = read(OUT / (key + "-metrics.json"))
    level = 0.8 * RADIUS * scale["gain"]
    u = aperture(key)
    bar = load_assets(row(key))[-1]
    cx = round(row(key)["pole_x"] * 0.8)
    m = np.stack(
        [cv2.resize(a.astype("uint8"), SIZE, interpolation=cv2.INTER_NEAREST_EXACT) > 0 for a in masks]
    )
    dist = distance_at(m)
    rows = []
    previous = None
    design = {k: pattern(f) for k, f in (("est", est), ("known", u * u))}
    for j in range(len(q)):
        bgr = read_input(base / key, j)
        args = bgr, None, None, m[j], resize(q[j].astype("f") / 255.0), float(focus[j])
        options = dict(strength=level, adjacent=pair(m, j, dist), samples=N, scheme="split")

        def lens(r, args=args, options=options):
            return model(*args, **options, stop=1.4 / r)["adaptive"]

        expected = resize(cv2.imread(str(target / f"{j + 1:05}.png"))[:, :, ::-1])
        subject = np.load(target / f"{j + 1:05}.npy")
        region = zones(subject * (1 - bar[..., 3]))
        region.update(
            {
                k: d
                for k, d in pole_masks(bar, subject).items()
                if k in ("near_edge", "over_subject", "over_far")
            }
        )
        raw = resize(bgr)[:, :, ::-1]
        full = lens(1.0)
        views = {"full": full}
        for name, (positions, r, s) in design.items():
            if r == 1.0:
                views.update({name + "_" + k: full for k in ["variance", "scalar", "shape", "mix"]})
                continue
            views[name + "_variance"] = lens(r)
            views[name + "_scalar"] = lens(s)
            with node_set(positions):
                views[name + "_shape"] = lens(r)
            views[name + "_mix"] = adjust(raw, full, (est if name == "est" else u * u))
        errors, previous = measure(views, expected, region, previous)
        rows.append(errors)
        if j == 5:
            sample = FOLDER / f"{key}-frame.npz"
            if not sample.exists():
                with sample.open("xb") as f:
                    np.savez_compressed(
                        f,
                        **{
                            k: np.hstack([d[138:438, cx - 115 : cx + 115], d[90:390, 65:295]])
                            for k, d in views.items()
                            if k.endswith(("_shape", "_scalar"))
                        },
                    )
    metrics = stats(rows, list(views))
    for region in ["full", "near_edge"]:
        for a, b in [("full", "S32"), ("est_variance", "aug"), ("known_variance", "given"), ("est_mix", "mix")]:
            np.testing.assert_allclose(metrics[region][a], checked["metrics"][region][b], rtol=0, atol=1.0e-5)
    result = {}
    for name, (xy, r, s) in design.items():
        a = float(np.sqrt(est)) if name == "est" else u
        normal = ff_quadrature.nodes(N)
        result[name] = dict(
            source=a,
            r=r,
            adjusted=s,
            error=[
                independent_error(normal, a, r),
                independent_error(normal, a, s),
                independent_error(xy, a, r),
            ],
        )
    print(key, [round(v[0], 3) for v in metrics["full"].values()], flush=True)
    put(
        FOLDER / (key + ".json"),
        dict(
            keys=list(views),
            design=result,
            metrics=metrics,
            totals={k: np.sum([d[k] for d in rows], axis=0).tolist() for k in rows[0]},
        ),
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    FOLDER.mkdir(exist_ok=True)
    engine = simulator(("adaptive",))
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    for key in SETS:
        if not (FOLDER / (key + ".json")).exists():
            evaluate(key, args.folder, engine)


if __name__ == "__main__":
    main()
