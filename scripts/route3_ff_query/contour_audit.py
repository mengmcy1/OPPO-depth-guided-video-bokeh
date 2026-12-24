"""Which part of the two-surface prediction costs what, on scenes with truth.

Every arm replaces one part of the current prediction by the truth. That is an
upper bound for a perfect predictor of this part alone, not a result. Reads the
cache of contour_data, so no network runs here unless --nets gives one to score.
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from src.aperture_renderer import srgb_to_linear
from src.ff_optical_gs import display
from src.ff_quadrature import pupil
from src.ff_relief_shape import render
from src.ff_shutter import feasible
from src.ff_video_io import dump

from .contour_data import layers

SHOTS = {"near": 0, "far": 2}


def blend(distance, low=2.0, high=6.0):
    t = ((distance - low) / (high - low)).clamp(0, 1)
    return t * t * (3 - 2 * t)


def front(scene, value, weight=1.0):
    d = torch.lerp(scene.d[:, :1], value, torch.as_tensor(weight, device=value.device, dtype=value.dtype))
    return replace(scene, d=torch.cat((torch.maximum(d, torch.minimum(scene.d[:, 1:] + 0.02, scene.d[:, :1])), scene.d[:, 1:]), 1))


def recolour(scene, backing=None, alpha=None):
    raw = scene.fg + (1 - scene.alpha) * scene.bg
    a = scene.alpha if alpha is None else alpha
    bg, fg = feasible(raw, scene.bg if backing is None else backing, a)
    return replace(scene, bg=bg, fg=fg, alpha=a)


def interventions(r, scene):
    """The truth, one part at a time, and the parts together."""
    c = lambda k: r[k].cuda()
    ok, known = c("back_ok"), c("front_ok")
    f = torch.where(known, c("front").float(), scene.d[:, :1])
    colour = torch.where(ok, srgb_to_linear(c("back_rgb").float() / 255), scene.bg)
    depth = torch.where(ok, c("back").float(), scene.d[:, 1:])
    cover = torch.where(c("alpha") >= 0, c("alpha").float().clamp(0, 1), scene.alpha)
    deep = lambda s: replace(s, d=torch.cat((s.d[:, :1], torch.minimum(depth, s.d[:, :1] - 0.02)), 1))
    core = blend(c("dist").float())
    arms = {
        "now": scene, "front": front(scene, f), "front_core": front(scene, f, core), "front_rim": front(scene, f, 1 - core),
        "back_colour": recolour(scene, colour), "back_depth": deep(scene), "back": deep(recolour(scene, colour)), "cover": recolour(scene, alpha=cover),
    }
    # Pairs and triples: the parts were fitted to each other's errors.
    arms["front_and_back"] = deep(recolour(arms["front"], colour))
    arms["cover_and_colour"] = recolour(scene, colour, cover)
    arms["cover_and_depth"] = deep(recolour(scene, alpha=cover))
    arms["cover_and_back"] = deep(recolour(scene, colour, cover))
    arms["cover_and_front"] = recolour(arms["front"], alpha=cover)
    arms["all_but_depth"] = recolour(arms["front"], colour, cover)
    arms["all_but_colour"] = deep(recolour(arms["front"], alpha=cover))
    arms["all"] = deep(recolour(arms["front"], colour, cover))
    inside = (known & (c("dist") > 2))[0, 0]
    if inside.sum() >= 200:
        g = c("signed").float()
        x, y = g[0, 0][inside], (f - 1)[0, 0][inside]
        if x.std() > 1e-3:
            k = ((x - x.mean()) * (y - y.mean())).mean() / x.var(unbiased=False)
            if k > 0:
                arms["front_scaled_prior"] = front(scene, 1 + (y.mean() + k * (g - x.mean())).clamp(-1.5, 1.5), core)
    return arms


@torch.inference_mode()
def score(r, arms, disk):
    """Squared display error, summed with the weights of each region."""
    out, rows = {}, {}
    command, target, recover = r["command"].cuda(), r["target"].cuda().float() / 255, r["recover"].cuda().float()
    edge = torch.zeros(512 * 512, device="cuda")
    edge[r["edge"].long().cuda()] = 1
    for i, (shot, k) in enumerate(SHOTS.items()):
        zones = {"full": torch.ones(512, 512, device="cuda"), "edge": edge.view(512, 512), "recoverable": recover[i]}
        for name, scene in arms.items():
            image = display(render(scene, command[k][None], disk, fill=True)[0])
            error = (image - target[k]).square().mean(0)
            rows.setdefault(name, {}).update({f"{shot}_{z}": [float(w.sum()), float((error * w).sum())] for z, w in zones.items()})
            out[f"{shot}-{name}"] = (image.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
    return rows, out


@torch.inference_mode()
def same_ray(r, scene, reference):
    """Far focus at the 16 labelled aperture points, against the reference of the same rays.

    Swap only the backing colour that each recoverable ray meets. The front and what
    it lets through stay as predicted.
    """
    f, b = render(scene, r["command"].cuda()[2][None], r["disk"].cuda(), fill=True, parts=True)
    f, b, y = f[0], b[0], reference.cuda()
    with np.load(r["recover_path"]) as z:
        hidden = torch.as_tensor(z["hidden"] & z["recoverable"] & z["known"] & ~z["dynamic_occlusion"], device="cuda")[:, None]
    image = lambda back: display((f[:, :3] + (1 - f[:, 3:]) * back).mean(0))
    w, ref = hidden.float().mean((0, 1)), display(y.mean(0))
    return {n: [float(w.sum()), float(((image(v) - ref).square().mean(0) * w).sum())] for n, v in (("now", b), ("ray_colour", torch.where(hidden, y, b)))}


@torch.inference_mode()
def backing_share(r, scene, reference, disk, *, limit=0.06):
    """Share of the recoverable error where the backing already has the right colour.

    Searching a neighbourhood for the best match only shows that the colour is near,
    not that a ray meets it. The share falls quickly without the search, so report
    every radius and draw no conclusion from the widest one.
    """
    with np.load(r["recover_path"]) as z:
        hidden = torch.as_tensor(z["hidden"] & z["recoverable"] & z["known"] & ~z["dynamic_occlusion"], device="cuda").float()[:, None]
    count = hidden.sum(0)
    truth = display((reference.cuda() * hidden).sum(0) / count.clamp_min(1e-6))
    image = display(render(scene, r["command"].cuda()[2][None], disk, fill=True)[0])
    error = (image - r["target"][2].cuda().float() / 255).square().mean(0) * count[0]
    best, out = torch.full_like(error, 9.0), {}
    for radius in range(3):
        for y in range(-radius, radius + 1):
            for x in range(-radius, radius + 1):
                best = torch.minimum(best, (torch.roll(display(scene.bg)[0], (y, x), (-2, -1)) - truth).abs().mean(0))
        out[f"{2 * radius + 1}x{2 * radius + 1}"] = float(error[best <= limit].sum() / error.sum().clamp_min(1e-9))
    return out


def summary(table, base="now", other=None, seed=3):
    """Pooled dB, change against a base with a paired bootstrap over scenes, and wins."""
    db = lambda v: -10 * np.log10(np.maximum(v[..., 1], 1e-12) / np.maximum(v[..., 0], 1e-12))
    names, rng, out = sorted(table), np.random.default_rng(seed), {}
    for zone in table[names[0]]["now"]:
        for arm in sorted({a for n in names for a in table[n]}):
            keep = [n for n in names if table[n]["now"][zone][0] > 0]
            get = lambda a: np.array([table[n].get(a, table[n]["now"])[zone] for n in keep])
            a, b = get(arm), get(base)
            i = rng.integers(0, len(keep), (4000, len(keep)))
            row = dict(db=float(db(a.sum(0))), change=float(db(a.sum(0)) - db(b.sum(0))), ci95=np.quantile(db(a[i].sum(1)) - db(b[i].sum(1)), [0.025, 0.975]).tolist(),
                       better=int((db(a) - db(b) > 0.01).sum()), worse=int((db(a) - db(b) < -0.01).sum()), n=len(keep))
            if other is not None and zone in other[keep[0]]:
                s = np.array([other[n][zone] for n in keep])
                row |= dict(lead=float(db(a.sum(0)) - db(s.sum(0))), lead_ci95=np.quantile(db(a[i].sum(1)) - db(s[i].sum(1)), [0.025, 0.975]).tolist(), wins=int((db(a) > db(s)).sum()))
            out.setdefault(zone, {})[arm] = row
    return out


def sharp(folder):
    zone = {"full": "full", "edge": "edge", "weighted": "recoverable"}
    out = {}
    for path in sorted(Path(folder).glob("*.json")):
        s = json.loads(path.read_text())["scores"]
        out[path.stem] = {f"{t}_{zone[z]}": v for t in SHOTS for z, v in s[t]["sharp"].items() if z in zone}
    return out


def show(result, zones=("near_full", "far_full", "far_recoverable")):
    for zone in zones:
        print(zone)
        for arm, r in result[zone].items():
            lead = " | vs SHARP %+.2f [%+.2f,%+.2f] wins %d" % (r["lead"], *r["lead_ci95"], r["wins"]) if "lead" in r else ""
            print("   %-20s %.2f change %+.3f [%+.3f,%+.3f] better %d worse %d of %d%s" % (arm, r["db"], r["change"], *r["ci95"], r["better"], r["worse"], r["n"], lead))


def main(args):
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    names = json.loads(args.names.read_text()) if args.names else [p.stem for p in sorted(args.cache.glob("*.pt"))]
    rival = sharp(args.sharp) if args.sharp else None
    if args.held_out:
        names = sorted(rival)
    table, ray, share = {}, {}, {}
    nets = {}
    if args.nets:
        from src.ff_contour import ContourNet, load_contour

        nets = {n: load_contour(p) for n, p in (v.split("=", 1) for v in args.nets)}
    for name in names:
        r = torch.load(args.cache / f"{name}.pt", map_location="cpu", weights_only=False)
        scene = layers(r)
        arms = interventions(r, scene) if not args.only_nets else {"now": scene}
        for n, net in nets.items():
            arms[n] = net.refine(scene, r)
        table[name], frames = score(r, arms, disk)
        if args.cycles and (args.cycles / name / "far.npy").exists():
            r["recover_path"] = args.data / "units/training" / name / "labels/f030-focus1-K16.npz"
            y = torch.as_tensor(np.load(args.cycles / name / "far.npy")).movedim(-1, 1).float()
            ray[name] = {n: dict(far_ray=v) for n, v in same_ray(r, scene, y).items()} | {n: dict(far_ray=same_ray(r, arms[n], y)["now"]) for n in nets}
            share[name] = backing_share(r, scene, y, disk)
        if args.frames:
            args.frames.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.frames / f"{name}.npz", **frames)
    result = summary(table, other=rival)
    if ray:
        result |= summary(ray)
    show(result, [z for z in ("near_full", "near_edge", "far_full", "far_edge", "far_recoverable", "far_ray") if z in result])
    if share:
        median = {k: float(np.median([v[k] for v in share.values()])) for k in ("1x1", "3x3", "5x5")}
        print("backing colour already right, median share of the recoverable error", {k: round(v, 3) for k, v in median.items()})
        result["backing_share_median"] = median
    dump(args.out, dict(summary=result, scenes=table, rays=ray, backing_share=share))


if __name__ == "__main__":
    c = argparse.ArgumentParser(description=__doc__)
    c.add_argument("--cache", type=Path, required=True)
    c.add_argument("--data", type=Path)
    c.add_argument("--cycles", type=Path, help="Reference colours of the same 16 rays")
    c.add_argument("--sharp", type=Path, help="Metrics of the corrected SHARP baseline")
    c.add_argument("--held-out", action="store_true", help="Only the scenes scored for SHARP")
    c.add_argument("--names", type=Path)
    c.add_argument("--nets", nargs="+", default=[], help="name=weights of trained contour networks")
    c.add_argument("--only-nets", action="store_true")
    c.add_argument("--frames", type=Path)
    c.add_argument("--out", type=Path, required=True)
    main(c.parse_args())
