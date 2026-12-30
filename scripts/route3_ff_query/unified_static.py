"""Main table and ablations on the 30 held-out B scenes, from released weights to paired intervals.

Every arm shares the masks, focus, aperture and pupil samples of contour_audit.
Baselines are read from their archived scores on the same scenes and regions.
The arms without the query also ignore the retrieved backgrounds in the edge repair,
so nothing from another frame reaches them.
"""

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_adaptive_aperture import render_arm
from src.ff_backing_range import bounded_backing
from src.ff_depth_edges import settle_backing
from src.ff_optical_gs import display
from src.ff_quadrature import pupil
from src.ff_query_inference import RADIUS
from src.ff_relief import apply
from src.ff_video_io import dump

from .contour_audit import SHOTS, score
from .contour_data import Kit, options, rays
from .relief_data import load
from .static_width import parser

ARCHIVED = {"full": "full", "edge": "edge", "weighted": "recoverable"}


class Keep:
    """The query, remembering the single-frame layers it was given."""

    def __init__(self, query):
        self.query, self.first = query, None

    def __call__(self, first, *args):
        self.first = first
        return self.query(first, *args)


def arms(kit, name):
    keep = Keep(kit.query)
    s = load(name, kit.masks, kit.plate, keep)
    out = {}
    for tag, base, bank in (("", s.base, s.bank), ("_noquery", keep.first, None)):
        height = kit.relief(base, s.rgb, s.signed, s.dist, RADIUS, s.scale)[0]
        for arm, amount in (("net70", 0.7), ("net100", 1.0), ("flat", 0.0)):
            layer = bounded_backing(apply(base, height, amount), s.dist, bank)
            out[arm + tag] = settle_backing(layer, float(s.command[0, 1]), window=3, rounds=1)
    return s, out


def drawn(record, scenes):
    """The same layers through the filtered renderer of the video path, as Gaussians and as a 2D forward splat."""
    target, recover = record["target"].cuda().float() / 255, record["recover"].cuda()
    edge = torch.zeros(512 * 512, device="cuda")
    edge[record["edge"].long().cuda()] = 1
    out = {}
    for arm in ("net70", "net100"):
        for tag, mode in (("gs", "B_gs32_prefilt"), ("push", "D1_push32_prefilt")):
            for i, (shot, k) in enumerate(SHOTS.items()):
                focus, radius = (float(v) for v in record["command"][k])
                error = (display(render_arm(scenes[arm], 1 - focus, radius, mode)[0])[0] - target[k]).square().mean(0)
                for z, w in (("full", torch.ones_like(error)), ("edge", edge.view(512, 512)), ("recoverable", recover[i])):
                    out.setdefault(f"{arm}_filtered_{tag}", {})[f"{shot}_{z}"] = [float(w.sum()), float((error * w).sum())]
    return out


def archived(folder):
    """Squared errors of a baseline: scene, arm, zone."""
    out = {}
    for path in sorted(Path(folder).glob("*.json")):
        shots = json.loads(path.read_text())["scores"]
        for shot in SHOTS:
            for arm, zones in shots.get(shot, {}).items():
                for z, v in zones.items():
                    if z in ARCHIVED:
                        out.setdefault(path.stem, {}).setdefault(arm, {})[f"{shot}_{ARCHIVED[z]}"] = v[:2]
    return out


def best(table, prefix="atb"):
    """The strength that suits each scene, shot and region best, chosen with the truth: a bound in the baseline's favour."""
    for row in table.values():
        found = [a for n, a in row.items() if n.startswith(prefix) and n != "atb_best"]
        zones = set.intersection(*[set(a) for a in found])
        row["atb_best"] = {z: min((a[z] for a in found), key=lambda v: v[1] / max(v[0], 1e-12)) for z in zones}


def db(v):
    return -10 * np.log10(np.maximum(v[..., 1], 1e-12) / np.maximum(v[..., 0], 1e-12))


def compare(table, a, b, seed=3, draws=4000):
    """Pooled difference with a paired bootstrap over scenes."""
    out = {}
    for zone in sorted(set(next(iter(table.values()))[a]) & set(next(iter(table.values()))[b])):
        x, y = (np.array([row[k][zone] for row in table.values()], float) for k in (a, b))
        ok = x[:, 0] > 0
        x, y = x[ok], y[ok]
        i = np.random.default_rng(seed).integers(0, len(x), (draws, len(x)))
        spread = db(x[i].sum(1)) - db(y[i].sum(1))
        each = db(x) - db(y)
        out[zone] = dict(diff=float(db(x.sum(0)) - db(y.sum(0))), ci95=np.quantile(spread, [0.025, 0.975]).tolist(),
                         median=float(np.median(each)), wins=int((each > 0).sum()), n=len(x))
    return out


def pooled(table):
    names = list(next(iter(table.values())))
    return {a: {z: float(db(np.array([r[a][z] for r in table.values()], float).sum(0))) for z in next(iter(table.values()))[a]} for a in names}


@torch.inference_mode()
def main(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    kit = Kit(args)
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    others = [archived(p) for p in args.baselines]
    table = {}
    for path in args.merge:
        table |= json.loads(path.read_text())["squared_error"]
    if args.merge and set(table) != set(kit.names[1]):
        raise ValueError("The parts do not cover the 30 scenes")
    for name in [] if args.merge else kit.names[1][args.start : args.stop]:
        s, scenes = arms(kit, name)
        record = dict(command=s.command, target=torch.as_tensor(np.array(s.item.target)).permute(2, 0, 1).reshape(4, 3, 512, 512),
                      recover=rays(name, kit.data)[3].float().mean(1), edge=torch.as_tensor(s.item.edge.astype("int32")))
        table[name] = score(record, scenes, disk)[0] | drawn(record, scenes)
        for other in others:
            table[name] |= other[name]
        print(name, {a: round(float(db(np.array(v["far_recoverable"]))), 2) for a, v in table[name].items() if "far_recoverable" in v}, flush=True)
    if args.stop - args.start < 30 and not args.merge:
        dump(args.report, dict(squared_error=table))
        return
    if others:
        best(table)
    pairs = {f"{a}-{b}": compare(table, a, b) for a, b in args.pairs if all(k in next(iter(table.values())) for k in (a, b))}
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    setting = {k: str(getattr(args, k)) for k in ("query", "relief", "masks", "portable")}
    dump(args.report, dict(commit=commit, setting=setting, scenes=len(table), pooled=pooled(table), pairs=pairs, squared_error=table))


if __name__ == "__main__":
    c = parser()
    options(c)
    c.add_argument("--baselines", type=Path, nargs="*", default=[], help="Archived metrics folders on the same 30 scenes")
    c.add_argument("--pairs", type=lambda v: tuple(v.split(":")), nargs="*", default=[], help="arm:arm")
    c.add_argument("--merge", type=Path, nargs="*", default=[], help="Reports of parts run with --start and --stop, instead of rendering")
    c.add_argument("--report", type=Path, required=True)
    main(c.parse_args())
