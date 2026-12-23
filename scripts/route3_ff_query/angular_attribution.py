"""Factor changes into front and rear using exactly the same pupil locations.

Recombine projected premultiplied foreground and backing from two models.
The hybrid images do not represent independently valid pinhole scenes.
They are used only to decompose the endpoints' squared-error difference.
"""

import time

import cv2
import numpy as np
import torch

from src.ff_optical_gs import display
from src.ff_quadrature import pupil
from src.ff_query_surfaces import sheet, splat
from src.ff_video_io import dump

from . import data as queries
from . import pupil_eval
from .angular_eval import fitted, load_runs
from .static_width import LOCATIONS, SEEDS, parser, ray_ground, setup, train
from .stats import read


def fields(layers, command, disk, method):
    tex = [torch.cat([layers.fg, layers.alpha], 1)[0], layers.bg[0]]
    outputs = []
    for i, c in enumerate(tex):
        d = layers.d[0, i]
        p = layers.gs[0, 6 * i : 6 * (i + 1)]
        rep = sheet(d, p, method)
        targets = command[0].expand(len(disk))
        outputs.append(
            torch.cat(
                [
                    splat(d, c, p, rep, method, pos, f)
                    for pos, f in zip((disk * command[1]).split(8), targets.split(8), strict=True)
                ]
            )
        )
    front, back = outputs
    return front[:, :3], (1.0 - front[:, 3:4]), back


def assign(corners):
    """Symmetric foreground/rear allocation, in SSE not dB."""
    e00, e01, e10, e11 = corners
    fore = 0.5 * ((e00 - e10) + (e01 - e11))
    rear = 0.5 * ((e00 - e01) + (e10 - e11))
    np.testing.assert_allclose(fore + rear, e00 - e11, atol=1.0e-9, rtol=1.0e-9)
    return fore, rear


def energy(pred, target, mask):
    axis = -3
    mse = (display(pred) - target).square().mean(axis)
    return float((mse * mask).sum(dtype=torch.float64))


def combinations(a, b, masks, target, *, integrate):
    table = {k: [] for k in masks}
    for (front, trans, _), (_, _, back) in ((a, a), (a, b), (b, a), (b, b)):
        pred = front + trans * back
        if integrate:
            pred = pred.mean(0)
        for k, domain in masks.items():
            table[k].append(energy(pred, target, domain))
    for k, values in table.items():
        fore, rear = assign(values)
        table[k] = [float(masks[k].sum(dtype=torch.float64)), *values, float(fore), float(rear)]
    return table


def per_ray(a, b, truth, zones):
    target = display(truth)
    masks = {z: zones[z] for z in ("observed_rear", "foreground_ob", "blocked")}
    output = combinations(a, b, masks, target, integrate=False)
    mask = masks["observed_rear"]
    diag = []
    for f, trans, bg in (a, b):
        with_true_background = energy(f + trans * truth, target, mask)
        with_true_transmission = energy(bg, target, mask)
        diag.append(
            dict(
                use_gt_backing=with_true_background,
                use_rear_alone=with_true_transmission,
                visible_mass=float((trans[:, 0] * mask).sum(dtype=torch.float64)),
            )
        )
    return dict(paired=output, observed=diag)


def score(args, k, item, gt, pair, program, command, disk, disk16, archive):
    out = {}
    for i, t in enumerate(LOCATIONS):
        masks, _, rr, views = gt[i]
        areas = {
            key: torch.as_tensor(masks[key], device="cuda", dtype=torch.float32)
            for key in ("full", "weighted", "ob", "blocked", "unobserved")
        }
        areas["edge"] = item[1][3]
        a, b = [fields(s, command[i], disk, m) for s, m in pair]
        table = combinations(a, b, areas, item[2][2 * i], integrate=True)
        for j, method in zip((1, 4), program, strict=True):
            for key, v in table.items():
                ref = archive[method]["scores"][t][method][key]
                np.testing.assert_allclose(v[0], ref[0], rtol=0, atol=1.0e-6)
                np.testing.assert_allclose(v[j], ref[1], rtol=0.00005, atol=1.0e-5)
        a, b = [fields(s, command[i], disk16, m) for s, m in pair]
        probes = per_ray(a, b, views, rr)
        for j, method in zip((1, 4), program, strict=True):
            ref = archive[method]["rays"][t][method]["observed_rear"]
            np.testing.assert_allclose(
                probes["paired"]["observed_rear"][j], ref[1], rtol=0.00005, atol=1.0e-5
            )
        out[t] = dict(image=table, rays=probes)
    return out


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    _, names = setup(args)
    pairs = [part.split("/") for part in args.pairs]
    methods = sorted(set(k for t in pairs for k in t))
    nets = {s: load_runs(args, s, methods) for s in SEEDS}
    queries.DEST = args.banks
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    t0 = time.monotonic()
    for k in names[args.start : args.stop]:
        data = train.Data(k)
        item = data.crop()
        disk16 = pupil_eval.labels(k, "cuda")[0]
        gt = ray_ground(args, data, disk16, k)
        for seed in SEEDS:
            scenes = fitted(nets[seed], k, item[0][:, :5].contiguous())
            archive = {}
            for arm in methods:
                folder = "control" if arm in ("visible", "camera") else args.study
                archive[arm] = read(args.out / f"evaluation/{folder}/{seed}/metrics/{k}.json")
            for a, b in pairs:
                dest = args.out / f"factor/{a}-{b}/{seed}/{k}.json"
                if dest.exists():
                    continue
                report = score(
                    args, k, item, gt, [scenes[a], scenes[b]], (a, b), item[3][[0, 2]], disk, disk16, archive
                )
                dump(dest, report)
        print(k, round(time.monotonic() - t0, 1), flush=True)


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--study", default="treatment")
    cli.add_argument("--pairs", nargs="+", default=["camera/visible"])
    run(cli.parse_args())
