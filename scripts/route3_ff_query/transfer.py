"""Open-loop and tracked, normalized-gap focus pulls from one reusable scene per frame."""

import argparse
import json
import time
from dataclasses import replace

import cv2
import numpy as np
import torch
from route3_ff_motion.camera_report import CODES
from route3_ff_motion.rack_atb import REAL, source
from route3_ff_motion.rack_probe import SIZE, colors, measure, resize, stats, zones
from route3_ff_motion.rack_video import predict
from route3_ff_optics.data import OUT, dump
from route3_ff_optics.evaluate import load_model
from route3_ff_optics.motion import RADIUS, filtered, load_occluder, read_rgb
from route3_ff_optics.prepare import fields

from src.ff_disparity import RADIUS as MAXIMUM
from src.ff_optical_gs import Layers, display
from src.ff_quadrature import pupil
from src.ff_query_surfaces import render
from src.ff_rack import background_plane, pull_curve, reframe, transport
from src.ff_rack_near import use_blocker
from src.ff_shutter import feasible
from src.ff_video_priors import focus_curve, fuse

from .data import load_base, load_trained
from .inputs import DEST, save
from .more_inputs import MORE, codes


def read(path):
    return json.loads(path.read_text())


class Video:
    def __init__(self, code, sensor):
        self.code = code
        self.more = code.startswith("take-")
        self.real = code in REAL
        self.prior = sensor
        if self.more:
            root = MORE / code
            m = np.load(root / "track.npy", mmap_mode="r")
            q = np.load(root / "vda.npy", mmap_mode="r")
            dp_file = root / "dp.npy"
        else:
            root = source(code)
            with np.load(root / "input/controls.npz") as ctrl, np.load(root / "track.npz") as track:
                m, q = track["masks"], ctrl["q"]
            dp_file = DEST / "depthpro" / (code + ".npy")
        if sensor != "vda":
            q = fuse(q, np.load(dp_file, mmap_mode="r"), sensor)
        self.folder = root
        self.q = q
        self.m = m
        f = focus_curve(q, m)
        self.anchor = f
        self.far, count = background_plane(q, f, m)
        self.profile, self.anchors, self.end = reframe(q, f, m, self.far, 8.0, MAXIMUM)
        length = len(q)
        first = length // 5 if self.real or self.more else 2
        self.focus, self.t = pull_curve(self.anchors, self.end, first, length + 1 - first)
        self.enabled, areas = use_blocker(self.profile, self.m, self.anchors)
        self.info = {
            "code": code,
            "n": len(q),
            "profile": sensor,
            "n_bg": count,
            "far": self.far,
            "near": float(self.anchors[0]),
            "end": self.end,
            "first": first,
            "last": length + 1 - first,
            "gate": self.enabled,
            "support": areas,
        }
        if self.more:
            with np.load(root / f"camera-{sensor}.npz") as z:
                np.testing.assert_array_equal(z["q"], self.profile)
                np.testing.assert_array_equal(z["focus"], self.focus)
            self.targets = None

    def frame(self, j):
        rgb = resize(read_rgb(self.folder, j))
        mask = cv2.resize(self.m[j].astype("uint8"), SIZE, interpolation=cv2.INTER_NEAREST_EXACT) > 0
        controls = resize(self.profile[j].astype("f") / 255.0)
        arr = fields(rgb, mask, resize(self.q[j]), [])
        return rgb, mask, controls, torch.as_tensor(arr, device="cuda").permute(2, 0, 1)[None]

    def truth(self, j):
        if self.more:
            if self.targets is None:
                self.targets = np.load(self.folder / "target.npy", mmap_mode="r")
                self.masks = np.load(self.folder / "masks.npy", mmap_mode="r")
            return self.targets[j], zones(np.unpackbits(self.masks[j], axis=1))
        with np.load(OUT / "rack-labels" / self.code / f"{j:02}.npz") as z:
            return z["rgb"], zones(np.unpackbits(z["silhouette"], axis=1))

    def bank(self, j):
        path = DEST / "video-source" / self.code / f"{j:03}.npy"
        if self.more:
            import zlib

            z = np.frombuffer(zlib.decompress(path.with_suffix(".z").read_bytes()), np.uint8)
            return torch.as_tensor(z.reshape(1, 8, 10, 576, 1024).copy(), device="cuda")
        data = np.load(path, mmap_mode="c")
        return torch.as_tensor(data, device="cuda").permute(0, 3, 4, 1, 2).flatten(0, 1)[None]


def layers(scene, radius=RADIUS):
    a = scene.foreground.permute(2, 0, 1)[None]
    d = torch.stack([torch.ones_like(scene.gap), 1 - scene.gap / radius])[None]
    gs = d.new_zeros(1, 12, *d.shape[-2:])
    gs[:, 5::6] = -1.0
    top = None
    if scene.blocker is not None:
        top = (scene.blocker.rgba.permute(2, 0, 1), 1 + scene.blocker.lead / radius)
    return Layers(
        a[:, :3], scene.backing.permute(2, 0, 1)[None], a[:, 3:4], d, gs, torch.zeros_like(d), top
    )


def transfer(base, observed, mode):
    if mode == "static":
        return observed.merged()
    if mode == "base":
        return base
    if mode == "planes":
        d = torch.cat([torch.ones_like(base.d[:, :1]), torch.zeros_like(base.d[:, 1:])], 1)
        return replace(base, d=d)
    if mode not in ("color", "color-gs", "hidden", "query", "geometry", "hybrid"):
        raise ValueError(mode)
    w = observed.opacity
    if base.blocker is not None:
        w = w * (1.0 - base.blocker[0][None, 3:4])
    # Occlusion support is measured before any request for a particular focal
    # position, so its colours/geometry can be reused at a different point.
    visibility = base.alpha.square()
    rgb = (base.fg + (1 - base.alpha) * base.bg).clamp(0, 1)
    if mode == "geometry":
        bg, fg = base.bg, base.fg
    else:
        target = observed.rgb if mode != "hybrid" else observed.background()
        amount = w * visibility if mode != "hybrid" else visibility
        bg, fg = feasible(rgb, torch.lerp(base.bg, target, amount), base.alpha)
    shape = base.gs
    d = base.d
    if mode != "color":
        mix = w * visibility
        rear = torch.lerp(shape[:, 6:], observed.base.gs[:, 6:], mix)
        shape = torch.cat([shape[:, :6], rear], 1)
        if mode != "color-gs":
            back = torch.lerp(d[:, 1:], observed.base.d[:, 1:].clamp_max(1.0), mix)
            d = torch.cat([d[:, :1], back], 1)
    return replace(base, fg=fg, bg=bg, gs=shape, d=d)


def decode(out, amount, disk, method, filtered_output, radius=RADIUS):
    active = filtered(out, amount, disk, radius=radius) if filtered_output else out
    cmd = out.d.new_tensor([[1.0 - amount, radius]])
    im = render(active, cmd, disk, base_mode=method, chunk=8)
    if not torch.isfinite(im).all():
        raise FloatingPointError("invalid radiance")
    return colors(im[0].permute(1, 2, 0))


def label(arm):
    return arm.replace(":", "-")


def dest(code):
    if code.startswith("take-"):
        return MORE / code
    return DEST / ("real-rack" if code in REAL else "rack") / code


class Pipeline:
    def __init__(self, args):
        self.disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
        self.baseline = load_model(OUT, "init").shutter
        self.top = load_occluder()
        self.still = load_base()
        self.reader, self.cfg = load_trained(args.query)
        self.mobile = {}
        for tag in args.arms:
            if tag.startswith("mv"):
                from src.ff_exposure_query import ExposureQuery

                preset = tag.split(":")[0].split("-")[0][2:] or "motion"
                if preset in self.mobile:
                    continue
                model = ExposureQuery().to("cuda", memory_format=torch.channels_last)
                model.load_state_dict(
                    torch.load(DEST / "moving" / preset / "ema.pt", map_location="cpu", weights_only=True)
                )
                self.mobile[preset] = model.eval()

    def frame(self, clip, j, arms):
        rgb, mask, d, x = clip.frame(j)
        step = float(clip.t[j])
        ref = predict(
            self.baseline,
            rgb[:, :, ::-1].copy(),
            mask,
            d,
            float(clip.anchors[j]),
            0.8 * MAXIMUM,
            blocker=self.top if clip.enabled else None,
        )
        tracked = layers(ref)
        novel = None
        static = None
        if any(a.split(":")[0] not in ("auto", "pull", "base", "planes", "still") for a in arms):
            bank = clip.bank(j)
            if any(
                a.split(":")[0] in ("static", "color", "color-gs", "hidden", "hybrid", "query", "geometry")
                for a in arms
            ):
                static = self.still(x)
                novel = self.reader(static, x, bank)
        active = {}
        output = {}
        for a in arms:
            key, control = (a.split(":") + [""])[:2]
            if key in ("auto", "pull"):
                op = "forward" if key == "auto" else "pull"
                y = transport(ref, float(clip.focus[j]), methods=(op,))[op]
                frame = colors(y)
            else:
                mode = control or "adaptive"
                if key == "still":
                    pred = self.still(x) if static is None else static
                elif key.startswith("mv"):
                    if key not in active:
                        preset, action = (key.split("-", 1) + [""])[:2]
                        net = self.mobile[preset[2:] or "motion"]
                        if action == "shuffled":
                            samples = bank.clone()
                            samples[:, :, :3] = bank[:, :, :3].roll(bank.size(-1) // 2, -1)
                        else:
                            samples = bank
                        chosen = (
                            action
                            if action
                            in (
                                "fixed_coverage",
                                "no_shape",
                                "no_depth",
                                "colors",
                                "shape_only",
                                "uniform",
                                "protected",
                            )
                            else "full"
                        )
                        active[key] = net(tracked, x, samples, mode=chosen)[0]
                    pred = active[key]
                else:
                    pred = transfer(tracked, novel, key)
                if j == 0:
                    closed = render(pred, pred.d.new_zeros(1, 2), self.disk[:1], base_mode=mode)
                    zero = ((display(closed[0]) * 255).round() - x[0, :3]).abs().max()
                    if zero > 0:
                        raise ValueError(("pinhole", clip.code, a, float(zero)))
                frame = decode(pred, step, self.disk, mode, key not in ("static", "still"))
            output[a] = frame
        return output


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    pipe = Pipeline(args)
    start = time.monotonic()
    folder = DEST / "pulls" / args.folder
    folder.mkdir(exist_ok=True, parents=True)
    for code in args.codes:
        file = folder / (code + ".json")
        if file.exists():
            assert read(file)["args"] == vars(args)
            continue
        c = Video(code, args.prior)
        stores = {a: [] for a in args.arms}
        rows = []
        phase = {"start": [], "moving": [], "end": []}
        previous = None
        for j, t in enumerate(c.t):
            predictions = pipe.frame(c, j, args.arms)
            if not c.real:
                ref, masks = c.truth(j)
                values, previous = measure(predictions, ref, masks, previous)
                rows.append(values)
                phase["start" if t == 0 else "end" if t == 1 else "moving"].append(values)
            for a in args.keep:
                stores[a].append(predictions[a])
        quality = {"args": vars(args), "meta": c.info}
        if not c.real:
            quality.update(
                scores=stats(rows, args.arms),
                phases={k: stats(v, args.arms) for k, v in phase.items()},
                totals={k: np.sum([z[k] for z in rows], 0).tolist() for k in rows[0]},
            )
            if not c.more and "auto" in args.arms and args.prior == "vda":
                archived = read(OUT.parent / "route3-ff-rack-2026-12-17/quality" / (code + "-areas.json"))
                for region in ("full", "edge"):
                    np.testing.assert_allclose(
                        quality["scores"][region]["auto"],
                        archived["zones"][region]["auto"],
                        rtol=0,
                        atol=1.0e-4,
                    )
        for a in args.keep:
            entry = label(a) + ("-" + args.prior if args.prior != "vda" else "")
            path = dest(code) / (entry + ".npy")
            if path.exists():
                np.testing.assert_array_equal(np.load(path, mmap_mode="r"), np.stack(stores[a]))
            else:
                save(path, np.stack(stores[a]))
        dump(file, quality)
        print(
            code,
            round(time.monotonic() - start, 2),
            [round(p[0], 3) for p in quality.get("scores", {}).get("full", {}).values()],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("arms", nargs="+")
    p.add_argument("--keep", nargs="*", default=[])
    p.add_argument("--prior", default="vda", choices=["vda", "dp", "mix", "detail"])
    p.add_argument("--query", default="coherent")
    p.add_argument("--codes", nargs="+", default=CODES)
    args = p.parse_args()
    if args.codes == ["real"]:
        args.codes = REAL
    if args.codes == ["more"]:
        args.codes = codes()
    run(args)
