"""Transfer to the original 27 continuous focus pulls, without fine-tuning on them."""

import argparse
import json
import time
from dataclasses import replace

import cv2
import numpy as np
import torch
from route3_ff_motion.camera_report import CODES
from route3_ff_motion.rack_atb import CONTROL_RADIUS, PAN, REAL, path_specs
from route3_ff_motion.rack_probe import (
    SIZE,
    colors,
    ground_truth,
    measure,
    resize,
    stats,
    zones,
)
from route3_ff_motion.rack_quality import DEST, pan_reference

from route3_ff_optics.data import OUT, dump
from route3_ff_optics.evaluate import load_model
from route3_ff_optics.prepare import fields
from src.ff_optical_gs import render_one
from src.ff_quadrature import pupil

RADIUS = CONTROL_RADIUS * SIZE[0] / 1280


def read_rgb(folder, j):
    path = folder / f"input/{j + 1:05d}.png"
    raw = cv2.imread(str(path))
    if raw is None or raw.shape != (720, 1280, 3):
        raise ValueError(path)
    return cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)


@torch.inference_mode()
def references():
    """Lossless reference and high-resolution subject silhouette for scoring only."""
    from route3_ff_motion.movies import load_assets

    t0 = time.monotonic()
    for code in CODES:
        folder = OUT / "rack-labels" / code
        if (folder / "log.json").exists():
            continue
        src, _, _, _, _, t, meta = path_specs(code, "profile")
        arch = json.loads((DEST / (code + "-areas.json")).read_text())
        if meta != arch["camera"] or len(t) != 11:
            raise ValueError(code)
        row = json.loads((src / "scene.json").read_text())
        row["k"] = CONTROL_RADIUS
        assets = load_assets(row)
        fn = pan_reference if code in PAN else ground_truth
        folder.mkdir(parents=True)
        for j, amount in enumerate(t):
            original, truth, a = fn(row, assets, j, float(amount))
            np.testing.assert_array_equal(original, read_rgb(src, j))
            assert truth.shape == (SIZE[1], SIZE[0], 3) and truth.dtype == np.uint8
            with (folder / f"{j:02}.npz").open("xb") as f:
                np.savez(f, rgb=truth, silhouette=np.packbits((a > 0.5), axis=1))
        elapsed = time.monotonic() - t0
        print(code, round(elapsed, 1), flush=True)
        dump(
            folder / "log.json",
            {"seconds_cumulative": elapsed, "t": t.tolist(), "k": CONTROL_RADIUS, "reference": fn.__name__},
        )


def four_sources(j, n):
    if n < 5 or not 0 <= j < n:
        raise ValueError("Four distinct source frames and one target required")
    near = [j - 3 if j >= 3 else j + 3, j + 4 if j + 4 < n else j - 4]
    if any(v < 0 or v >= n for v in near) or len(set(near)) < 2:
        near = sorted((i for i in range(n) if i != j), key=lambda i: abs(i - j))[:2]
    rest = [i for i in range(n) if i != j and i not in near]
    return [*near, rest[0], rest[-1]]


class Clip:
    def __init__(self, code):
        if code not in CODES + REAL:
            raise ValueError(code)
        src, q, anchor, m, _, t, meta = path_specs(code)
        self.code = code
        self.src = src
        self.q = q
        self.m = m
        self.t = t
        self.anchor = anchor
        self.far = meta["target"]
        self.mask = None

    def rgb(self, j):
        return resize(read_rgb(self.src, j))

    def disp(self, j):
        return resize(self.q[j])

    def sensors(self, j, *, temporal=False, multiscale=False):
        m = cv2.resize(self.m[j].astype("uint8"), SIZE, interpolation=cv2.INTER_NEAREST_EXACT) > 0
        self.mask = m
        window = [max(0, j - 3), min(len(self.q) - 1, j + 4)] if temporal else []
        if multiscale:
            # Keep two distinct local witnesses plus both ends of the
            # remaining span. Never supply the target as its own source.
            window = four_sources(j, len(self.q))
        bank = [(self.rgb(u), self.disp(u)) for u in window]
        array = fields(self.rgb(j), m, self.disp(j), bank)
        return torch.as_tensor(array, device="cuda").permute(2, 0, 1)[None]

    def truth(self, j):
        with np.load(OUT / "rack-labels" / self.code / f"{j:02}.npz") as z:
            return z["rgb"], zones(np.unpackbits(z["silhouette"], axis=1))


def inference(pred, t, disk, method, radius=RADIUS):
    commands = pred.d.new_tensor([[1 - t, radius]])
    val = render_one(pred, commands, disk, method=method, chunk=8)
    if not torch.isfinite(val).all():
        raise FloatingPointError("motion")
    return colors(val[0].permute(1, 2, 0))


def old_fields(clip, j, x, shutter, blocker=None):
    """Reproduce the two-surface rack model in normalized disparity units."""
    from route3_ff_motion.rack_video import predict

    from src.ff_disparity import RADIUS as FOCAL
    from src.ff_rack import reframe

    if not hasattr(clip, "profile"):
        clip.profile = reframe(clip.q, clip.anchor, clip.m, clip.far, CONTROL_RADIUS, FOCAL)
    q, f, _far = clip.profile
    if blocker is not None and not hasattr(clip, "use_top"):
        from src.ff_rack_near import use_blocker

        clip.use_top = use_blocker(q, clip.m, f)[0]
    active = blocker if blocker is not None and clip.use_top else None
    qj = resize(q[j].astype("f") / 255.0)
    bgr = x[0, :3].permute(1, 2, 0).cpu().numpy()[:, :, ::-1].copy()
    state = predict(shutter, bgr, clip.mask, qj, float(f[j]), FOCAL * SIZE[0] / 1280, blocker=active)
    d = torch.stack([torch.ones_like(state.gap), 1 - state.gap / RADIUS])[None]
    a = state.foreground.permute(2, 0, 1)[None]
    b = state.backing.permute(2, 0, 1)[None]
    top = None
    if state.blocker is not None:
        top = (state.blocker.rgba.permute(2, 0, 1), 1 + state.blocker.lead / RADIUS)
    return {"d": d, "fg": a[:, :3], "alpha": a[:, 3:], "bg": b, "blocker": top}


def filtered(layers, amount, disk, radius=RADIUS):
    from src.ff_pupil import prefilter

    def smooth(v, idx):
        r = radius * (layers.d[0, idx] + amount - 1)
        return prefilter(v[0].permute(1, 2, 0), r, len(disk), 1.35).permute(2, 0, 1)[None]

    rgba = smooth(torch.cat([layers.fg, layers.alpha], 1), 0)
    top = layers.blocker
    if top is not None:
        color, depth = top
        filt = prefilter(color.permute(1, 2, 0), radius * (depth + amount - 1), len(disk), 1.35)
        top = (filt.permute(2, 0, 1), depth)
    return replace(layers, fg=rgba[:, :3], alpha=rgba[:, 3:], bg=smooth(layers.bg, 1), blocker=top)


def local_update(pred, prior, mode):
    """Apply learned geometry only in proportion to missing back-surface colour.

    No scene-specific radius or edge band. Reuse the tracked plane, the nearer
    blocker, and the measured depth profile under an exposed background.
    """
    from src.ff_shutter import feasible

    obs = replace(pred, **prior)
    weight = obs.alpha
    if obs.blocker is not None:
        weight = weight * (1 - obs.blocker[0][None, 3:4])
    d = obs.d
    if mode != "local_width":
        back = torch.lerp(d[:, 1:], pred.d[:, 1:].clamp_max(1.0), weight)
        d = torch.cat([d[:, :1], back], 1)
    neutral = torch.zeros_like(pred.gs)
    neutral[:, 5::6] = -1
    if mode != "local_depth":
        neutral[:, 6:] = torch.lerp(neutral[:, 6:], pred.gs[:, 6:], weight)
    fg, bg = obs.fg, obs.bg
    if mode == "local_rgb":
        bg, fg = feasible(fg + (1 - obs.alpha) * bg, torch.lerp(bg, pred.bg, weight), obs.alpha)
    return replace(obs, d=d, gs=neutral, fg=fg, bg=bg)


def mix(pred, prior, mode, amount, disk):
    """Depth and exposure substitutions. Only aperture quadrature uses the focus."""
    if mode.endswith("_filter"):
        add_filter = True
        mode = mode.removesuffix("_filter")
    else:
        add_filter = False
    if mode in ("local", "local_rgb", "local_width", "local_depth"):
        pred = local_update(pred, prior, mode)
    elif mode == "planes":
        # No per-pixel geometry. Both actors stay on their commanded planes.
        pred = replace(pred, **prior)
        pred = replace(
            pred, d=torch.cat([torch.ones_like(pred.d[:, :1]), torch.zeros_like(pred.d[:, 1:])], 1)
        )
    elif mode in ("tracked", "portrait", "locked"):
        # Preserve the trusted shutter decomposition, including any nearer pole.
        d = pred.d if mode == "tracked" else torch.cat([prior["d"][:, :1], pred.d[:, 1:]], 1)
        gs = pred.gs
        if mode == "locked":
            gs = gs.clone()
            gs[:, :5] = 0.0
            gs[:, 5] = -1.0
        pred = replace(pred, **prior)
        pred = replace(pred, d=d, gs=gs)
    elif mode == "depth":
        pred = replace(pred, d=prior["d"])
    elif mode == "split":
        pred = replace(pred, **{k: prior[k] for k in ("alpha", "fg", "bg")})
    elif mode == "both":
        pred = replace(pred, **prior)
    elif mode not in ("", "current"):
        raise ValueError(mode)
    return filtered(pred, amount, disk) if add_filter else pred


def parse(arms):
    nets = {}
    choices = {}
    for name in arms:
        run, arm, *opt = name.split(":")
        ident = (run, arm)
        if ident not in nets:
            nets[ident] = load_model(OUT / run, arm)
        cfg = json.loads((OUT / run / arm / "config.json").read_text())
        choices[name] = (ident, opt[0] if opt else cfg["method"], opt[1] if len(opt) > 1 else "")
    return nets, choices


def load_occluder():
    from route3_ff_motion.rack_video import NEAR_WEIGHTS
    from route3_ff_motion.render import restore

    from src.ff_near import NearLayer

    return restore(NearLayer(), NEAR_WEIGHTS)


@torch.inference_mode()
def evaluate(folder, arms, samples, codes, *, occluder=False):
    nets, choices = parse(arms)
    temporal = any(m.reader is not None for m in nets.values())
    multiscale = any(m.observations in ("long", "both") for m in nets.values())
    shutter = load_model(OUT, "init").shutter if any(mode for _, _, mode in choices.values()) else None
    disk = pupil(samples, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    blocker = load_occluder() if occluder else None
    t0 = time.monotonic()
    folder.mkdir(parents=True)
    for code in codes:
        clip = Clip(code)
        arch = json.loads((DEST / (code + "-areas.json")).read_text())
        phase = {}
        logs = []
        old = None
        for j, amount in enumerate(clip.t):
            x = clip.sensors(j, temporal=temporal, multiscale=multiscale)
            layers = {}
            for key, net in nets.items():
                bank = x
                if net.observations == "local":
                    from route3_ff_optics.context import local_bank

                    bank = local_bank(x)
                elif net.observations == "long":
                    bank = torch.cat([x[:, :5], x[:, 25:]], dim=1)
                elif net.observations == "short":
                    bank = x[:, :25]
                layers[key] = net(bank)
            prior = old_fields(clip, j, x, shutter, blocker) if shutter is not None else {}
            frames = {
                a: inference(mix(layers[k], prior, opt, amount, disk), amount, disk, m)
                for a, (k, m, opt) in choices.items()
            }
            truth, fields = clip.truth(j)
            values, old = measure(frames, truth, fields, old)
            group = "start" if amount == 0 else "end" if amount == 1 else "move"
            phase.setdefault(group, []).append(values)
            logs.append(values)
        totals = {area: np.sum([v[area] for v in logs], axis=0).tolist() for area in logs[0]}
        for k, v in totals.items():
            np.testing.assert_allclose(v[0], arch["totals"][k][0], rtol=1.0e-7)
        report = {
            "keys": arms,
            "totals": totals,
            "zones": stats(logs, arms),
            "phases": {k: stats(v, arms) for k, v in phase.items()},
        }
        dump(folder / (code + ".json"), report)
        print(
            code,
            round(time.monotonic() - t0, 2),
            [round(report["zones"]["full"][a][0], 3) for a in arms],
            flush=True,
        )
    dump(
        folder / "config.json",
        {"arms": arms, "radius": RADIUS, "samples": samples, "codes": codes, "occluder": occluder},
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser()
    p.add_argument("dest")
    p.add_argument("arms", nargs="*")
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--occluder", action="store_true")
    p.add_argument("--codes", nargs="+", choices=CODES, default=CODES)
    args = p.parse_args()
    if args.dest == "references":
        references()
    else:
        evaluate(OUT / args.dest, args.arms, args.samples, args.codes, occluder=args.occluder)
