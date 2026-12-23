"""Compare the input-side defocus controls of VDA and DP2 L without annotations.

Use an identical predicted subject and exactly the same sensor pixels in
both priors and every condition. Radii are expressed in output pixels; they
are not estimates of a physical lens in meters or of measured image blur.
"""

import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from src.ff_disparity import RADIUS as STRENGTH
from src.ff_query_inference import RADIUS
from src.ff_rack import background_plane, reframe
from src.ff_video_io import dump

from .continuity_inputs import parser
from .motion_variants import PRIORS
from .overall_real import control
from .stats import read

UNIT = 0.8 * STRENGTH
MODES = ("fixed", "frame", "clip")


def controls(q, mask, anchor):
    farther, _ = background_plane(q, anchor, mask)
    delta = anchor - farther
    denominator = float(np.median(delta))
    if denominator < 1 / 255:
        raise ValueError("Not enough depth spread for one clip-wide gain")
    frame, near, far = reframe(q, anchor, mask, farther, 8.0, STRENGTH)
    # A common scale but a frame-specific subject center. Match the existing
    # [0,1] clamp and uint8 quantizer. No separate far endpoint refit.
    span = 8.0 / STRENGTH
    per_clip = np.empty_like(q)
    for i, v in enumerate(q):
        z = near[i] + (v.astype("f") / 255.0 - anchor[i]) * span / denominator
        per_clip[i] = np.rint(z.clip(0, 1) * 255.0).astype("uint8")
    return {"fixed": (q, anchor), "frame": (frame, near), "clip": (per_clip, near)}, dict(
        delta=denominator,
        reference_px=UNIT * denominator,
        scale=RADIUS / (UNIT * denominator),
        invalid_anchors=int((delta < 1.0 / 255).sum()),
        far=farther,
        normalized_far=float(far),
    )


def measure(job):
    args, code = job
    path = args.out / (code + ".json")
    if path.is_file():
        return
    cv2.setNumThreads(1)
    scenarios = {}
    factors = {}
    mask = None
    for p in PRIORS:
        tag, m, q, f = control(args, code, p)
        if mask is not None:
            np.testing.assert_array_equal(mask, m)
        else:
            mask = m
        scenarios[p], factors[p] = controls(q, m, f)
    w = np.ones((41, 41), "uint8")
    idx = np.arange(256) / 255.0
    summary = {}
    for key in MODES:
        support = 0
        errors = 0.0
        sq = 0.0
        mismatches = 0
        shared = 0
        shared_errors = 0.0
        clip = np.zeros(2, np.int64)
        radii = []
        for j in range(len(mask)):
            valid = ~cv2.dilate(mask[j].astype("uint8"), w).astype(bool)
            signals = []
            for p in PRIORS:
                z, a = scenarios[p][key]
                signals.append((z[j], UNIT * (a[j] - idx)))
            (u, x), (v, y) = signals
            count = np.bincount(u[valid].astype(np.int32) * 256 + v[valid], minlength=65536).reshape(256, 256)
            support += int(count.sum())
            equal = (x[:, None] > 0) & (y[None] > 0)
            diff = np.abs(x[:, None] - y[None])
            errors += float((diff * count).sum())
            sq += float((diff**2 * count).sum())
            mismatches += int((count * ((x[:, None] > 0) != (y[None] > 0))).sum())
            shared += int((count * equal).sum())
            shared_errors += float((diff * count * equal).sum())
            med = []
            for k, z in enumerate((x, y)):
                c = count.sum(axis=1 - k)
                clip[k] += int(c[0] + c[-1])
                if c.sum():
                    rank = np.argsort(abs(z))
                    med.append(float(abs(z[rank[np.searchsorted(c[rank].cumsum(), (c.sum() + 1) // 2)]])))
            if med:
                radii.append(med)
        if not support:
            raise ValueError("No common exterior")
        r = np.array(radii)
        summary[key] = dict(
            n=support,
            shared=shared,
            mae=errors / support,
            rmse=(sq / support) ** 0.5,
            farther_mae=shared_errors / max(1, shared),
            opposite=mismatches / support,
            median_radius=np.median(r, axis=0).tolist(),
            median_radius_difference=float(np.median(abs(r[:, 0] - r[:, 1]))),
            oscillation=np.mean(abs(np.diff(r, axis=0)), axis=0).tolist(),
            extreme=(clip / support).tolist(),
        )
    dump(path, dict(clip=code, reference=factors, conditions=summary))


def collect(args):
    items = [read(args.out / (code + ".json")) for code in args.clips]
    assert len({r["clip"] for r in items}) == 50
    t = {}
    for mode in MODES:
        s = [r["conditions"][mode] for r in items]
        metrics = {k: np.median([a[k] for a in s], axis=0).tolist() for k in s[0] if k not in ("n", "shared")}
        old = np.array([r["conditions"]["fixed"]["mae"] for r in items])
        x = np.array([a["mae"] for a in s])
        delta = x - old
        t[mode] = dict(
            clip_median=metrics,
            mean_mae=float(x.mean()),
            pixel_mae=sum(a["mae"] * a["n"] for a in s) / sum(a["n"] for a in s),
            paired_mean=float(delta.mean()),
            better=int((delta < 0).sum()),
            worse=int((delta > 0).sum()),
        )
    stats = {
        "suite": "DAVIS 50x25",
        "reference_radius": RADIUS,
        "screen_strength": UNIT,
        "protocols": t,
        "by_clip": items,
    }
    out = args.out / "summary.json"
    if out.exists():
        assert read(out) == stats
    else:
        dump(out, stats)
    print(json.dumps(t, allow_nan=False), flush=True)


if __name__ == "__main__":
    cli = parser()
    args = cli.parse_args()
    if args.series != "real":
        cli.error("Matched real controls required")
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(measure, [(args, k) for k in args.clips]))
    collect(args)
