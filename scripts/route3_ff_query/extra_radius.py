"""Estimate apparent blur on the same textured interior patches of real video.

A descriptive blur-equivalent radius in screen pixels. No unblurred scene,
known optics, hidden colors, alignment or literal physical radius are assumed.
No fitting result feeds the model. Only the input, track, annotation and
disparity define the sample. Check the estimator on independent aperture draws.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from route3_ff_motion.scene import disk_kernel

from src.ff_disparity import RADIUS
from src.ff_motion import byte, linear, srgb
from src.ff_video_io import dump

from .extra_defocus import earlier, extension
from .motion_variants import PRIORS
from .stats import read
from .subject_review import mark, support

TIMES = (2, 12, 22)
RADII = np.array([0] + [0.5 * k for k in range(2, 21)] + list(range(11, 23)), dtype=float)
REGIONS = ("tracked", "untracked", "exterior")
LUMA = linear(np.arange(256, dtype="f") / 255.0)
N = 24


def luminance(rgb):
    return cv2.transform(LUMA[rgb], np.array([[0.2126, 0.7152, 0.0722]], "f"))


def tiles(x):
    h, w = x.shape
    h0, w0 = (h % N) // 2, (w % N) // 2
    small = x[h0 : h0 + h // N * N, w0 : w0 + w // N * N]
    return small.reshape(h // N, N, w // N, N).transpose(0, 2, 1, 3).reshape(-1, N * N)


def matrix(x):
    t = tiles(x)
    return t - t.mean(1, keepdims=True)


def bank(rgb):
    ref = luminance(rgb)
    return np.stack([matrix(cv2.filter2D(ref, -1, disk_kernel(float(r)))) for r in RADII])


def equivalent(templates, y):
    target = matrix(luminance(y))
    x = templates[0]
    err = np.square(templates - target[None]).mean(-1)
    best = err.argmin(0)
    ediff = np.square(target - x).mean(-1)
    total = np.square(x).mean(-1)
    # Alternative with normalized local amplitude. It is insensitive to
    # gain, but becomes unstable on very smooth or nearly blank patches.
    dot = (templates * target[None]).mean(-1)
    denom = np.sqrt(np.square(templates).mean(-1) * np.square(target).mean(-1)[None])
    alt = (dot / np.maximum(denom, 1.0e-14)).argmax(0)
    return dict(
        radius=RADII[best],
        correlation=RADII[alt],
        residual=np.sqrt(err.min(0) / np.maximum(total, 1.0e-14)),
        improvement=(ediff - err.min(0)) / np.maximum(total, 1.0e-14),
    )


def zones(rgb, signed, track, labels):
    if track.dtype != bool or labels.dtype != bool:
        raise TypeError("Use Boolean screens")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    feature = tiles(gray).astype("f").std(1) >= 6.0
    spread = np.ones((17, 17), "uint8")
    high = tiles(cv2.dilate(signed, spread)).max(1)
    low = tiles(cv2.erode(signed, spread)).min(1)
    stable = feature & (high - low <= 2.0)
    bounds = np.ones_like(track, dtype=bool)
    bounds[[0, -1], :] = bounds[:, [0, -1]] = False
    stable &= tiles(bounds).all(1)
    value = np.median(tiles(signed), 1)

    def inside(x):
        return tiles(cv2.erode(x.astype("uint8"), spread)).all(1)

    return dict(
        tracked=stable & inside(track & labels),
        untracked=stable & inside(~track & labels),
        exterior=stable & inside(~track & ~labels),
    ), value


def sample_psf(r, n=4096):
    # Golden-angle lens points with bilinear footprints. Independent of
    # the stored subpixel-integrated templates in route3_ff_motion.scene.
    h = int(np.ceil(r)) + 1
    grid = np.zeros((2 * h + 1, 2 * h + 1), "d")
    j = np.arange(n, dtype=float) + 0.5
    u = r * np.sqrt(j / n)
    phi = np.pi * (3.0 - np.sqrt(5.0)) * j
    x, y = h + u * np.cos(phi), h + u * np.sin(phi)
    i, k = y.astype(int), x.astype(int)
    dy, dx = y - i, x - k
    for v, b in ((0, 1 - dy), (1, dy)):
        for w, a in ((0, 1 - dx), (1, dx)):
            np.add.at(grid, (i + v, k + w), b * a / n)
    return grid.astype("f")


def validate(root):
    from .aperture_chart import pattern

    raw = pattern()[40:400, 40:616]
    templates = bank(raw)
    stats = []
    for r in [0.0, 1.0, 1.5, 2.5, 4.0, 6.0, 9.0, 14.0, 19.0]:
        out = byte(srgb(cv2.filter2D(LUMA[raw], -1, sample_psf(r))))
        summary = {}
        for key, im in (("disk", out), ("gain", byte(srgb(LUMA[out] * 0.93)))):
            fit = equivalent(templates, im)
            summary[key] = {k: np.quantile(x, [0.1, 0.5, 0.9]).tolist() for k, x in fit.items()}
        stats.append(dict(truth=r, **summary))
    dest = root / "radius/check.json"
    if dest.exists():
        assert read(dest) == stats
    else:
        dump(dest, stats)
    for j in stats:
        print("ref", j["truth"], "fit", j["disk"]["radius"], "gain", j["gain"]["radius"], flush=True)


def publish(path, im):
    for suffix, quality in (("-full", 101), ("", 89)):
        file = path.with_name(path.name + suffix + ".webp")
        if file.exists():
            continue
        pixels = im if suffix else cv2.resize(im, (512, 288), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".webp", pixels[:, :, ::-1], [cv2.IMWRITE_WEBP_QUALITY, quality])
        if not ok:
            raise ValueError(file)
        if suffix:
            np.testing.assert_array_equal(cv2.imdecode(buf, 1)[:, :, ::-1], im)
        with file.open("xb") as f:
            f.write(buf.tobytes())


def study(job):
    args, g, k = job
    cv2.setNumThreads(1)
    dst = args.root / f"radius/{g}/{k}.json"
    media = args.site / "frame" / k
    media.mkdir(parents=True, exist_ok=True)
    inputs = {p: extension(args, k, p) if g == "extra" else earlier(args, k, p) for p in PRIORS}
    if dst.exists() and len(list(media.glob("*.webp"))) == 14:
        return
    seq = (args.root / "source" if g == "extra" else args.source) / "eval" / k
    rows = {p: [] for p in PRIORS}
    for j in TIMES:
        raw = cv2.resize(
            cv2.imread(str(seq / f"rgb/{j:05}.jpg")), (1024, 576), interpolation=cv2.INTER_LINEAR
        )[:, :, ::-1]
        labels = support(cv2.imread(str(seq / f"mask/{j:05}.png"), 0) > 127)
        templates = bank(raw)
        x, y = [support(inputs[p][0][j]) for p in PRIORS]
        np.testing.assert_array_equal(x, y)
        if j == 12:
            publish(media / "raw", raw)
            publish(media / "track", mark(raw, x))
            publish(media / "labels", mark(raw, labels))
        for p, (tr, q, a, frames) in inputs.items():
            signed = (
                cv2.resize(q[j].astype("f") / 255.0, (1024, 576), interpolation=cv2.INTER_LINEAR) - a[j]
            ) * (RADIUS * 0.8)
            groups, value = zones(raw, signed, x, labels)
            bins = {}
            for tag, im in zip(("base", "atb"), frames(j), strict=True):
                if j == 12:
                    publish(media / (p + "-" + tag), im)
                bins[tag] = equivalent(templates, im)
            for name, sel in groups.items():
                if not sel.any():
                    continue
                subset = {
                    t: {metric: arr[sel].tolist() for metric, arr in arm.items()} for t, arm in bins.items()
                }
                rows[p].append(dict(frame=j, zone=name, prior=value[sel].tolist(), **subset))
    doc = dict(clip=k, group=g, rows=rows)
    if not dst.exists():
        dump(dst, doc)
    else:
        assert read(dst) == doc
    print(g, k, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in (
        "root",
        "site",
        "source",
        "data",
        "guard",
        "earlier",
        "baseline",
        "visibility",
        "real",
        "poles",
    ):
        cli.add_argument("--" + k, required=True, type=Path)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--only", nargs="+")
    args = cli.parse_args()
    cv2.setNumThreads(1)
    validate(args.root)
    cases = [("extra", r["code"]) for r in read(args.root / "controls/plan.json")]
    cases.extend(("original", k) for k in sorted(read(args.guard)))
    jobs = [(args, g, k) for g, k in cases if not args.only or k in args.only]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(study, jobs))
