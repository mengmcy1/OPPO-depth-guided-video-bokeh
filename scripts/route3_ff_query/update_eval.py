"""Score update networks on static scenes that never entered training, next to the optimisation they replace.

Neighbours, their motion and the self-check on every fourth neighbour are the same for
all methods: with --camera solved from flow and colours only, with true from the scene.
A scene with fewer than four close neighbours, or whose solutions disagree, stays as it is.
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from src.ff_parallax import fit, left_out, verdict
from src.ff_quadrature import pupil
from src.ff_query_inference import RADIUS
from src.ff_update import Views, listed, load_update, readable
from src.ff_video_io import dump

from .contour_audit import score
from .contour_data import layers
from .parallax_fit import choose
from .update_views import MARGIN, warped

ZONES = ("near_full", "near_edge", "far_full", "far_edge", "far_recoverable")


def neighbours(r, v, camera):
    motion = v[camera]
    used = choose([(j, *motion[j]) for j in motion], float(r["command"][0, 1]))
    if len(used) < 4 or (camera == "solved" and not v["doubt"] <= 0.2):
        return None
    pictures, seen = warped(v["pictures"][[v["frames"].index(j) for j, _, _ in used]], [h for _, h, _ in used], (0, 0, 512, 0))
    return Views(pictures, seen, torch.as_tensor(np.stack([p for _, _, p in used]), dtype=torch.float32, device="cuda")[:, :, None, None], MARGIN)


def main(args):
    torch.set_num_threads(2)
    nets = {n: load_update(p) for n, p in (v.split("=") for v in args.nets)}
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    paths = sorted(args.cache.glob("*.pt"))
    if args.names:
        wanted = set(json.loads(args.names.read_text()))
        paths = [p for p in paths if p.stem in wanted]
    table, held, seconds, used = {}, {}, {}, {}
    for path in paths[args.start :: args.step]:
        r, v = (torch.load(root / path.name, map_location="cpu", weights_only=False) for root in (args.cache, args.views))
        scene, distance = layers(r), r["dist"].cuda().float()
        if args.flat:
            scene = replace(scene, d=torch.cat((torch.maximum(torch.ones_like(scene.alpha), scene.d[:, 1:] + 0.02), scene.d[:, 1:]), 1))
        views = neighbours(r, v, args.camera)
        arms, held[r["name"]] = {"now": scene}, {}
        if views is not None:
            seen, read = listed(views), readable(views)
            before = left_out(scene, seen, distance, True)
            for name, net in nets.items():
                torch.cuda.synchronize()
                t = time.monotonic()
                with torch.inference_mode():
                    arms[name] = net(scene, r["rgb"].cuda().float() / 255, r["signed"].cuda().float(), distance, r["scale"].cuda(), read, RADIUS)[-1]
                torch.cuda.synchronize()
                seconds.setdefault(name, []).append(time.monotonic() - t)
                held[r["name"]][name] = verdict(before, left_out(arms[name], seen, distance, True))
                if args.polish:
                    t = time.monotonic()
                    start = replace(arms[name], **{k: getattr(arms[name], k).clone() for k in ("fg", "bg", "alpha", "d", "gs")})
                    arms[name + "+"] = fit(start, seen, distance, ("front", "back"), whole=True, steps=args.polish)[0]
                    seconds.setdefault(name + "+", []).append(time.monotonic() - t)
                    held[r["name"]][name + "+"] = verdict(before, left_out(arms[name + "+"], seen, distance, True))
            if args.fit:
                t = time.monotonic()
                arms["fit"], *held[r["name"]]["fit"] = fit(scene, seen, distance, ("front", "back"), whole=True)
                seconds.setdefault("fit", []).append(time.monotonic() - t)
            used[r["name"]] = len(read.pictures)
        with torch.inference_mode():
            table[r["name"]], frames = score(r, arms, disk)
        if args.frames:
            args.frames.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.frames / f"{r['name']}.npz", rgb=r["rgb"][0].permute(1, 2, 0).numpy(), **frames, **{f"depth-{k}": s.d[0].half().cpu().numpy() for k, s in arms.items()}, **{f"{k}-truth": r["target"][i].permute(1, 2, 0).numpy() for k, i in (("near", 0), ("far", 2))})
    dump(args.out, dict(scenes=table, held_out=held, seconds={k: float(np.median(v)) for k, v in seconds.items()}, neighbours=used, camera=args.camera, flat=args.flat))


def compare(table, a, b, zones=ZONES, seed=3):
    """Pooled change of arm a against arm b with a paired bootstrap over scenes, and the scene mean."""
    db = lambda v: -10 * np.log10(v[..., 1] / v[..., 0])
    rng, out = np.random.default_rng(seed), {}
    for z in zones:
        x = np.array([[t.get(k, t["now"])[z] for k in (a, b)] for t in table.values()])
        x = x[x[:, 0, 0] > 0]
        pooled = lambda i: float(np.diff(db(x[i].sum(0))[::-1])[0])
        each = db(x[:, 0]) - db(x[:, 1])
        out[z] = dict(change=pooled(np.arange(len(x))), ci95=np.quantile([pooled(rng.integers(0, len(x), len(x))) for _ in range(2000)], [0.025, 0.975]).tolist(), scene_mean=float(each.mean()), better=int((each > 0.05).sum()), worse=int((each < -0.05).sum()), worst=float(each.min()))
    return out


def report(args):
    parts = [json.loads(p.read_text()) for p in args.report]
    raw = {k: v for p in parts for k, v in p["scenes"].items()}
    held = {k: v for p in parts for k, v in p["held_out"].items()}
    gated = {k: {a: v if a == "now" or held[k][a][1] <= (1 - args.gate) * held[k][a][0] else arms["now"] for a, v in arms.items()} for k, arms in raw.items()}
    arms = sorted({a for v in raw.values() for a in v} - {"now"})
    result = dict(scenes=len(raw), corrected=len([1 for v in raw.values() if len(v) > 1]), seconds={a: float(np.median([p["seconds"][a] for p in parts if a in p["seconds"]])) for a in arms}, all={}, gated={}, pairs={})
    print("scenes", result["scenes"], "with neighbours", result["corrected"], "seconds", {k: round(v, 3) for k, v in result["seconds"].items()})
    line = lambda z: " | ".join("%s %+.2f [%+.2f,%+.2f] mean %+.2f %d/%d worst %+.1f" % (k[:5] + k[-5:], v["change"], *v["ci95"], v["scene_mean"], v["better"], v["worse"], v["worst"]) for k, v in z.items())
    for kind, table in (("all", raw), ("gated", gated)):
        for a in arms:
            result[kind][a] = compare(table, a, "now")
            print(f"{kind:5s} {a:12s}", line(result[kind][a]))
    for pair in args.pairs or []:
        a, b = pair.split(":")
        result["pairs"][pair] = compare(raw, a, b)
        print("pair ", pair, line(result["pairs"][pair]))
    if args.out:
        dump(args.out, result)


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "views", "out", "frames", "names"):
        c.add_argument("--" + k, type=Path)
    c.add_argument("--nets", nargs="*", default=[], help="name=weights")
    c.add_argument("--camera", choices=("solved", "true"), default="solved")
    c.add_argument("--flat", action="store_true", help="Start from the flat subject of the default command")
    c.add_argument("--polish", type=int, default=0, help="Also let the optimisation take this many steps from the network's result")
    c.add_argument("--fit", action="store_true", help="Also run the optimisation")
    c.add_argument("--start", type=int, default=0)
    c.add_argument("--step", type=int, default=1)
    c.add_argument("--report", type=Path, nargs="+")
    c.add_argument("--gate", type=float, default=0.05)
    c.add_argument("--pairs", nargs="+", help="a:b compares two methods without the self-check")
    options = c.parse_args()
    report(options) if options.report else main(options)
