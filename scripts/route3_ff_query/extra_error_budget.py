"""Account for every point of the paired MP4 edge-correlation difference.

Partition the squared distance of the two *union-normalized* gradients.
This identity, valid when both have nonzero variance, is additive. Region
correlations alone would not add up. The partition is descriptive only.
A perturbed global mean or variance may affect pixels elsewhere.
"""

import argparse
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.ff_disparity import RADIUS
from src.ff_video_io import dump

from .extra_defocus import earlier, extension
from .motion_variants import PRIORS
from .stats import read
from .subject_objects import edge, mask

VARIANTS = ("base", "atb")
M = "VEPI_public_mp4"
DIMS = (2, 2, 3)


def normalized(arr):
    x = arr - np.mean(arr)
    s = np.linalg.norm(x)
    if s <= 0 or not np.isfinite(s):
        raise ValueError("Degenerate gradient magnitude on the full annotation")
    return x / s


def account(reference, outputs, region, selected, in_track, radius):
    """Return 2x2x3 bins in row-major order, using the full-mask moments."""
    indices = np.ravel_multi_index(
        (
            (~selected)[region].astype(int),
            (~in_track)[region].astype(int),
            np.searchsorted([1.0, 3.0], radius[region]),
        ),
        DIMS,
    )

    def sums(values):
        return np.bincount(indices, weights=values, minlength=int(np.prod(DIMS)))

    x = reference[region]
    nx = normalized(x)
    d = {"count": sums(None), "ref": sums(x)}
    for name, pred in outputs.items():
        y = pred[region]
        d[name] = sums(0.5 * np.square(nx - normalized(y)))
        d[name + "_grad"] = sums(y)
    return d


def scoring_pairs(args, collection, code, p):
    if collection == "extra":
        a, b = (read(args.root / f"scores/{kind}/{p}/{code}.json") for kind in ("render", "atb"))
        return {name: src["arms"][name] for name, src in zip(VARIANTS, (a, b))}
    action = read(args.earlier / "veto-subject/choice.json")[code]
    if action["previous"] != action["use_expanded"]:
        include = read(args.earlier / "links/first.json")[code]["co_motion"]
        stage = "linked" if include else "tracking"
        return {
            "base": read(args.earlier / f"{stage}-scores/real/{code}.json")[p]["both"],
            "atb": read(args.earlier / f"atb-control-scores/real/{code}.json")[p]["matched"],
        }
    return {
        "base": read(args.baseline / f"real-metrics/{p}/{code}/step.json")["scores"]["latest"],
        "atb": read(args.baseline / f"real-metrics/{p}/{code}/ATB.json")["scores"]["ATB"],
    }


def compressed(read_frame, tmp):
    from contextlib import ExitStack

    import imageio.v2 as imageio
    import imageio_ffmpeg

    config = read(Path(__file__).resolve().parents[2] / "configs/davis-eval-v2.json")["vepi"]["codec"]
    assert config["imageio_ffmpeg"] == imageio_ffmpeg.__version__
    kw = {k: config[k] for k in ("fps", "codec", "quality", "pixelformat", "macro_block_size")}
    paths = {k: tmp / (k + ".mp4") for k in VARIANTS}
    with ExitStack() as stack:
        writers = [
            stack.enter_context(
                imageio.get_writer(str(file), format="FFMPEG", ffmpeg_params=["-threads", "2"], **kw)
            )
            for file in paths.values()
        ]
        for j in range(25):
            for f, im in zip(writers, read_frame(j), strict=True):
                f.append_data(np.ascontiguousarray(im))
    captures = {k: cv2.VideoCapture(str(path)) for k, path in paths.items()}
    try:
        for j in range(25):
            images = {}
            for k, cap in captures.items():
                ok, im = cap.read()
                if not ok:
                    raise ValueError(f"Cannot decode {k} frame {j}")
                images[k] = im[:, :, ::-1]
            yield images
        assert all(not cap.read()[0] for cap in captures.values())
    finally:
        for cap in captures.values():
            cap.release()


def run(job):
    args, group, k, p = job
    cv2.setNumThreads(1)
    out = args.root / f"account/{group}/{p}/{k}.json"
    if out.is_file():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    if group == "extra":
        tr, q, a, reader = extension(args, k, p)
        raw, source, inst = args.extra, args.root / "source", "vda"
    else:
        tr, q, a, reader = earlier(args, k, p)
        raw, source, inst = args.davis, args.source, "first"
    labels = read(args.root / f"instances/{inst}/{k}.json")["scores"]["linked"]
    score = scoring_pairs(args, group, k, p)
    observed = {}
    if group == "extra":
        for name, side in zip(VARIANTS, ("render", "atb")):
            z = read(args.root / f"scores/{side}/{p}/{k}.json")
            observed[name] = z["vepi"][z["mapping"][name]]
    rows = []
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        for j, images in enumerate(compressed(reader, Path(tmp))):
            root = source / "eval" / k
            rgb = cv2.imread(str(root / f"rgb/{j:05}.jpg"))
            ref = edge(cv2.resize(rgb, (1024, 576), interpolation=cv2.INTER_LINEAR)[:, :, ::-1])
            reg = mask(cv2.imread(str(root / f"mask/{j:05}.png"), 0) > 127)
            with Image.open(raw / f"Annotations/Full-Resolution/{k}/{j:05}.png") as im:
                sel = mask(np.asarray(im) == labels["best_id"])
            q0 = cv2.resize(q[j].astype(float) / 255.0, (1024, 576), interpolation=cv2.INTER_LINEAR)
            radius = abs(q0 - a[j]) * (0.8 * RADIUS)
            bins = account(ref, {m: edge(v) for m, v in images.items()}, reg, sel, mask(tr[j]), radius)
            if bins["count"].sum() != reg.sum():
                raise ValueError("Partition is not exhaustive")
            for name, seq in observed.items():
                np.testing.assert_allclose(1.0 - bins[name].sum(), seq[j], atol=1.0e-10, rtol=0.0)
            rows.append({n: v.tolist() for n, v in bins.items()})
    means = {field: np.mean([row[field] for row in rows], axis=0) for field in rows[0]}
    error = {name: float(1.0 - means[name].sum() - score[name][M]) for name in VARIANTS}
    np.testing.assert_allclose(list(error.values()), 0, atol=1.0e-10, rtol=0.0)
    dump(
        out,
        dict(
            clip=k,
            prior=p,
            group=group,
            matched_iou=labels["instance_iou"],
            axes=[["target", "other"], ["track", "outside"], ["within", "middle", "far"]],
            means={n: v.tolist() for n, v in means.items()},
            error=error,
            rows=rows,
        ),
    )
    print(group, p, k, max(abs(e) for e in error.values()), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for opt in (
        "root",
        "source",
        "davis",
        "extra",
        "real",
        "visibility",
        "poles",
        "earlier",
        "data",
        "guard",
        "baseline",
    ):
        cli.add_argument("--" + opt, type=Path, required=True)
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--only", type=str, nargs="+")
    args = cli.parse_args()
    todo = [("extra", x["code"]) for x in read(args.root / "controls/plan.json")]
    todo.extend(("original", k) for k in sorted(read(args.guard)))
    jobs = [(args, group, k, p) for group, k in todo for p in PRIORS if not args.only or k in args.only]
    if not jobs:
        raise ValueError("No examples selected")
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(run, jobs))
