"""Forward finite-aperture inference, with an optional task-specific 3DGS boundary head."""

import cv2
import numpy as np
import torch
from route3_ff_controlled import RADIUS
from route3_ff_pupil import render_frame
from route3_ff_track import extend_background

from src import ff_lens_controls as controls
from src.aperture_renderer import linear_to_srgb
from src.ff_alpha import CoverageNet, distance, predict
from src.ff_defocus import DefocusHead, guarded, projected
from src.ff_detail import lift
from src.ff_disparity import disparity_surfaces, local_layers
from src.ff_matte import estimate_silhouette
from src.ff_plate_optics import compose_plate, joint_lens
from src.ff_shutter import ShutterPlate, motion_blend
from src.ff_small_splat import SmallSplat


def restore(net, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    net.load_state_dict(state, strict=True)
    return net.eval().to("cuda", memory_format=torch.channels_last)


def dense_controls(source, small, fields, mask, q, fd, roi, strength, device_controls=False):
    h, w = mask.shape
    if fields is None:
        if small is not None or max(source.shape[:2]) < max(h, w):
            raise ValueError("Expected original RGB source for the local camera")
        from route3_ovg_data import srgb_to_linear

        raw = cv2.resize(source, (w, h), interpolation=cv2.INTER_AREA)
        table = srgb_to_linear(np.arange(256, dtype=np.float32) / 255.0)
        rgb = table[raw[:, :, ::-1]]
        f = local_layers(rgb)
    else:
        rgb, f = lift(source, small, fields, roi, (w, h))
    lens = float(f["K"][0, 0]) * 0.025 / 1.4
    f, focus = disparity_surfaces(f, q, float(fd), strength, lens, mask)
    if device_controls:

        def device(v):
            return torch.as_tensor(v, device="cuda", dtype=torch.float32)

        d = device(distance(mask))
        f["distance"] = d
        rgb = device(rgb)
        z = device(f["z"])
        f["z2"], f["rear"] = controls.fused_extension(
            rgb, z, device(f["z2"]), device(f["rear"]), d, focus, int(np.ceil(strength * fd))
        )
        matte = controls.silhouette(rgb, z, d, focus, lens) if mask.any() and not mask.all() else None
        return rgb, f, focus, matte, lens
    ext, _ = extend_background(f, mask, rgb, focus, radius_px=int(np.ceil(strength * fd)))
    f["z2"] = np.where(mask, ext["z2"], f["z2"])
    f["rear"] = np.where(mask[..., None], ext["rear"], f["rear"])
    matte = estimate_silhouette(rgb, mask, f["z"], focus, focus, lens, 0.5)
    return rgb, f, focus, matte, lens


class Render:
    def __init__(
        self,
        cache,
        weights,
        variants=("low",),
        use_fast=True,
        *,
        device_controls=False,
        prune=False,
        compact=False,
    ):
        self.device_controls = device_controls
        self.prune = prune
        self.variants = set(variants)
        self.hybrid = bool(self.variants & {"joint", "adaptive", "offset", "protected"})
        if not self.variants.issubset(
            {
                "base",
                "plain",
                "projected",
                "weights",
                "rgb",
                "gated",
                "low",
                "shutter",
                "joint",
                "adaptive",
                "offset",
                "protected",
            }
        ):
            raise ValueError(variants)
        self.fast = SmallSplat(cache, compact=compact) if use_fast else None
        self.heads = {}
        self.observer = None
        if "reveal" in weights:
            from src.ff_reveal import RevealHead

            if self.variants != {"adaptive"}:
                raise ValueError("Background transfer requires R3 alone")
            self.observer = restore(RevealHead(), weights["reveal"])
        if "shutter" in self.variants or self.hybrid:
            self.plate = restore(ShutterPlate(), weights["shutter"])
        if self.hybrid or self.variants & {"weights", "rgb", "gated", "low"}:
            self.alpha = restore(CoverageNet(), weights["alpha"])
            if self.hybrid or self.variants & {"weights", "gated", "low"}:
                self.heads["weights"] = restore(DefocusHead("weights"), weights["weights"])
            if "rgb" in self.variants:
                self.heads["rgb"] = restore(DefocusHead("rgb"), weights["rgb"])

    @torch.inference_mode()
    def __call__(
        self,
        source,
        small,
        fields,
        mask,
        q,
        fd,
        *,
        roi=(0, 112, 512, 288),
        strength=RADIUS,
        stop=1.4,
        keep_input=False,
        keep_float=False,
        adjacent=None,
        observation=None,
        samples=96,
        scheme="legacy",
        occluder="off",
        inspect_rays=None,
        response=None,
        step_refiner=None,
        guard_steps=False,
        filter_plate=False,
    ):
        if guard_steps:
            if step_refiner is not None or "adaptive" not in self.variants or fields is not None:
                raise ValueError("Step protection requires the local adaptive renderer and its own refiner")
            from src.ff_edge_step import StepFilter

            step_refiner = StepFilter()
        if filter_plate and not self.variants & {"adaptive", "offset"}:
            raise ValueError("A filtered plate requires the joint lens path")
        if response is not None:
            if "adaptive" not in self.variants or fields is not None or inspect_rays is not None:
                raise ValueError("Expected one fixed-focus local response observer")
            if response.angular and np.isfinite(stop):
                from src.ff_aperture_response import ApertureStats

                inspect_rays = ApertureStats()
        rgb, f, focus, sil, lens = dense_controls(
            source, small, fields, mask, q, fd, roi, strength, self.device_controls
        )
        if occluder not in ("off", "focal", "optical", "feature", "initial", "behind", "filled"):
            raise ValueError(occluder)
        if occluder in ("behind", "filled") and not np.isinf(stop):
            from src.ff_occluder import extend_focus

            if not self.device_controls:
                raise ValueError("Enable device controls for the focus-extension diagnostic")
            f["z2"], f["rear"] = extend_focus(
                rgb,
                torch.as_tensor(f["z"], device=rgb.device),
                f["z2"],
                f["rear"],
                f["distance"],
                focus,
                lens * (1.4 / stop),
            )
        if occluder == "initial":
            # Ablation only. Restore the seed ratio from motion/data.py on exterior points.
            if fields is not None or not self.device_controls:
                raise ValueError("Use local layers with device controls for the seed ablation")
            f["z2"] = torch.where(f["distance"] < 0, 1.25 * f["z2"], f["z2"])
        if occluder == "focal":
            from src.ff_occluder import focal_backing

            dist = f["distance"] if self.device_controls else distance(mask)
            f["z2"] = focal_backing(f["z2"], focus, dist)
        export = {} if self.heads or "plain" in self.variants else None
        opts = {"front_raster": self.fast, "refine_depth": self.fast.subdivide} if self.fast is not None else {}
        if self.device_controls:
            opts["backing_fn"] = controls.backed
        if step_refiner is not None:
            from functools import partial

            if not self.device_controls:
                raise ValueError("Use device controls to refine step assignments")
            opts["backing_fn"] = partial(controls.backed, refine=step_refiner)
        if samples < 2:
            raise ValueError("Choose at least two aperture samples")
        samples = 1 if np.isinf(stop) else samples
        rendered, _ = render_frame(
            rgb,
            f,
            focus,
            mask,
            sil,
            stop=stop,
            samples=samples,
            scheme=scheme,
            exported=export,
            inspect_rays=inspect_rays,
            **opts,
        )

        def tensor(x):
            return torch.as_tensor(x, device="cuda", dtype=torch.float32)

        def display(x):
            return linear_to_srgb(x).clamp(0, 1).permute(2, 0, 1)[None]

        def encode(x):
            return (x[0].permute(1, 2, 0) * 255 + 0.5).clamp(0, 255).byte().cpu().numpy()

        base = display(rendered)
        raw = display(tensor(rgb))
        dist = (f["distance"] if self.device_controls else tensor(distance(mask))).clamp(-120, 120)[None, None]
        outputs = {"base": base}
        if "plain" in self.variants:
            outputs["plain"] = display(export["before_silhouette"])
        if self.hybrid or self.variants & {"projected", "gated", "low"}:
            outputs["projected"] = projected(raw, base, dist)
        x = None
        if self.heads:
            s = 1.4 / stop
            if self.device_controls:
                coverage = controls.predict_coverage(self.alpha, (raw * 255).round() / 255, dist)[0, 0]
                maps = torch.stack(
                    [
                        tensor(strength * (q - fd) * s),
                        tensor(lens * (1 / f["z"] - 1 / focus) * s),
                        lens * (1 / f["z2"] - 1 / focus) * s,
                        coverage,
                    ],
                    0,
                )
            else:
                src = encode(raw)
                coverage = predict(self.alpha, src, mask)
                maps = np.stack(
                    [
                        strength * (q - fd) * s,
                        lens * (1 / f["z"] - 1 / focus) * s,
                        lens * (1 / f["z2"] - 1 / focus) * s,
                        coverage,
                    ],
                    0,
                )
            x = torch.cat(
                (
                    raw,
                    base,
                    display(export["before_silhouette"]),
                    display(export["rear_image"]),
                    dist,
                    tensor(maps)[None],
                ),
                1,
            )
            if occluder == "feature":
                # Change only the rear CoC channel seen by R1. The training anchor is
                # 32 * (1 + .5) = 48, the rear is at 1.25 times visible depth.
                x[:, 15:16] = torch.where(dist < 0, 0.8 * x[:, 14:15] - 9.6 * s, x[:, 15:16])
            for k, head in self.heads.items():
                outputs[k] = head(x)
            for k in ("gated", "low"):
                if k in self.variants or (k == "low" and self.hybrid):
                    outputs[k] = guarded(x, outputs["weights"], control=outputs["projected"], variant=k)
        if "shutter" in self.variants:
            if np.isinf(stop):
                outputs["shutter"] = base
            else:
                signed = tensor(strength * (q - fd) * 1.4 / stop)[None, None]
                camera = (tensor(f["K"]), focus, 0.025 / stop)
                outputs["shutter"] = compose_plate(
                    self.plate,
                    raw,
                    dist,
                    signed,
                    base,
                    camera=camera,
                    samples=samples,
                    scheme=scheme,
                    prune=self.prune,
                )
        if self.hybrid:
            fallback = outputs["low"]
            first = second = fallback
            pair = None
            if "adaptive" in self.variants and adjacent is not None:
                before, after, step = adjacent
                pair = (tensor(before)[None, None], tensor(after)[None, None], step)
            if not np.isinf(stop):
                signed = tensor(strength * (q - fd) * 1.4 / stop)[None, None]
                camera = (tensor(f["K"]), focus, 0.025 / stop)
                if self.variants & {"offset", "adaptive"}:
                    plate = self.plate
                    if self.observer is not None:
                        from src.ff_reveal import motion_support

                        if (
                            observation is None
                            or observation.shape != (*mask.shape, 4)
                            or observation.dtype != np.uint8
                        ):
                            raise ValueError("Expected 8-bit RGB and observation confidence")
                        obs = tensor(observation).permute(2, 0, 1)[None] / 255.0
                        wide = (obs[:, :3], obs[:, 3:])

                        def measured_plate(x, d):
                            return motion_support(self.observer, x, d, self.plate(x, d), wide, pair)

                        plate = measured_plate
                    first, second = joint_lens(
                        plate,
                        raw,
                        dist,
                        signed,
                        fallback,
                        camera=camera,
                        samples=samples,
                        scheme=scheme,
                        prune=self.prune,
                        filter_plate=filter_plate,
                    )
                else:
                    first = compose_plate(
                        self.plate,
                        raw,
                        dist,
                        signed,
                        fallback,
                        camera=camera,
                        samples=samples,
                        scheme=scheme,
                        prune=self.prune,
                    )
            outputs.update(joint=first, offset=second)
            if "adaptive" in self.variants:
                outputs["adaptive"] = motion_blend(first, second, raw, dist, pair)
            if "protected" in self.variants:
                from src.ff_occluder import keep_optical

                candidate = outputs.get("adaptive", first)
                outputs["protected"] = (
                    candidate if np.isinf(stop) else keep_optical(candidate, base, signed, dist)
                )
            if occluder in ("optical", "filled") and not np.isinf(stop):
                from src.ff_occluder import keep_optical

                for name in self.variants & {"joint", "adaptive"}:
                    outputs[name] = keep_optical(outputs[name], base, signed, dist)
        if response is not None and np.isfinite(stop):
            from src.ff_aperture_response import features

            outputs["adaptive"] = response(features(outputs, x, inspect_rays))
        if guard_steps and step_refiner.data is not None:
            # One sensor frame, one resolved map. The learned plate and
            # motion branch remain unchanged inside the tracked subject.
            frame = outputs["adaptive"][0].movedim(0, -1)
            rear = x[0, 9:12].movedim(0, -1)
            outputs["adaptive"] = step_refiner.composite(frame, rear).movedim(-1, 0)[None]
        result = {}
        for key in self.variants:
            y = outputs[key]
            if not torch.isfinite(y).all():
                raise ValueError("Nonfinite output: " + key)
            result[key] = y if keep_float else encode(y)
        if keep_input:
            return result, x
        return result
