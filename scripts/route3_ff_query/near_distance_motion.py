"""Check normal and tangential parallax on detected surfaces using adjacent RGB.

This analysis is independent of bokeh scores and scene labels. It does not
change the accepted motion components or any original render.
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from src.ff_step_history import previous_map
from src.ff_video_io import dump

from .continuity_inputs import parser
from .motion_variants import PRIORS, frame_path
from .near_distance import inputs


def line_model(y, x):
    xy = np.column_stack([x, y]).astype("f")
    d = xy - xy.mean(0, keepdims=True)
    v, u = np.linalg.eigh(d.T @ d / max(1, len(x)))
    n = u[:, 0]
    return n, float(np.sqrt(v[1] / max(v[0], 0.25)))


def probe(vel, valid, alpha, subject, guide, anchor):
    n, cc, stats, _ = cv2.connectedComponentsWithStats((alpha >= 0.5).astype("uint8"))
    independent = valid & cv2.erode(
        (subject & (alpha < 0.05)).astype("uint8"), np.ones((5, 5), "uint8")
    ).astype(bool)
    stats_out = []
    for i in range(1, n):
        if stats[i, -1] < 128:
            continue
        m = (cc == i) & (alpha >= 0.9)
        y, x = np.where(m)
        if len(x) < 128:
            continue
        normal, ratio = line_model(y, x)
        axis = np.stack([normal, normal[::-1] * [1, -1]], 1)
        reliable = m & valid
        close = (cv2.dilate(m.astype("uint8"), np.ones((97, 97), "uint8")) > 0) & independent
        counts = [int(t.sum()) for t in (m, reliable, close, independent)]
        res = []
        if counts[1] >= max(12, 0.25 * counts[0]) and counts[3] >= 12:
            post = np.median(vel[reliable], 0)
            for key, where in [("local", close), ("global", independent)]:
                if where.sum() < 12:
                    continue
                actor = np.median(vel[where], 0)
                err = abs((post - actor) @ axis)
                res.append((key, [*err.tolist(), float(np.linalg.norm(err))]))
        delta = np.quantile(guide[m], [0.1, 0.5, 0.9]) - anchor
        stats_out.append(dict(counts=counts, ratio=ratio, lead=delta.tolist(), **dict(res)))
    return stats_out


def run(item):
    args, k = item
    group = "dynamic" if args.dynamic else "extra" if args.extension else args.series
    root = args.out / ("native/distance" if args.dynamic else "distance/" + group)
    dest = args.out / "movement" / group / (k + ".json")
    if dest.exists():
        return
    cv2.setNumThreads(1)
    frame_ids = {j: [p for p in PRIORS if frame_path(root, k, p, j).exists()] for j in range(25)}
    rows = {p: [] for p in PRIORS}
    if any(frame_ids.values()):
        raw, cameras = inputs(args, k)
        gray = [cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in raw]
        y, x = np.indices(gray[0].shape, dtype="f")
        xy = np.stack([x, y], axis=-1)
        for j, priors in frame_ids.items():
            if not priors:
                continue
            uv, ok = previous_map(gray[j], gray[j - 1 if j else 1])
            for p in priors:
                c = cameras[p]
                with np.load(frame_path(root, k, p, j)) as q:
                    alpha = q["opacity"].astype("f") / 255.0
                observed = probe(uv - xy, ok, alpha, c.masks[j], c.guide[j], c.anchors[j])
                rows[p].append(dict(j=j + 1, components=observed))
    dump(dest, dict(clip=k, group=group, rows=rows))
    print(k, sum(map(len, rows.values())), flush=True)


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--dev", type=Path, required=True)
    cli.add_argument("--extension", type=Path)
    cli.add_argument("--dynamic", action="store_true")
    cli.add_argument("--workers", type=int, default=3)
    args = cli.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(run, [(args, k) for k in dict.fromkeys(args.clips)]))
