"""Portable layered Gaussian scene in a local camera frame.

Each layer stores actual camera-space means, covariance matrices,
densities and premultiplied features. The width is the virtual focal length
in pixels. The inverse-depth gauge is 2 + d. This file is NOT a world-space
3D reconstruction or a generic single-PLY viewer format.
"""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from .ff_optical_gs import Layers, bounded_sheet, gaussian_sheet, project, pull_views


@dataclass
class Sheet:
    mean: torch.Tensor
    covariance: torch.Tensor
    density: torch.Tensor
    texture: torch.Tensor
    disparity: torch.Tensor

    def __post_init__(self):
        h, w = self.disparity.shape
        if self.texture.ndim != 3 or self.texture.shape[-2:] != (h, w):
            raise ValueError("Texture layout does not match the image")
        if (
            self.mean.shape != (h * w, 3)
            or self.covariance.shape != (h * w, 3, 3)
            or self.density.shape != (h * w,)
        ):
            raise ValueError("Incomplete Gaussian tensors")

    def rays(self, aperture, focus):
        outside = pull_views(self.texture, self.disparity, aperture, focus)
        encoded = (self.mean, None, None, self.density, self.covariance)
        return project(encoded, self.texture, aperture, focus, outside)


@dataclass
class LocalGS:
    front: Sheet
    rear: Sheet
    blocker: Sheet | None = None
    filtered: bool = False

    def __post_init__(self):
        if self.front.texture.shape[0] != 4 or self.rear.texture.shape[0] != 3:
            raise ValueError("Expected foreground RGBA and backing RGB")
        if self.front.disparity.shape != self.rear.disparity.shape:
            raise ValueError("Both layers must share the same sensor")

        if self.blocker is not None and self.blocker.texture.shape != self.front.texture.shape:
            raise ValueError("Nearer occluders need premultiplied RGBA on the same grid")

    @classmethod
    def encode(cls, scene: Layers, *, filtered=False):
        if scene.hidden is not None or scene.d.shape[:2] != (1, 2):
            raise ValueError("Encode one merged two-layer scene")
        features = (torch.cat([scene.fg, scene.alpha], 1)[0], scene.bg[0])
        surfaces = []
        for j, tex in enumerate(features):
            d = scene.d[0, j]
            params = scene.gs[0, j * 6 : j * 6 + 6]
            means, _, _, density, cov = bounded_sheet(d, params)
            surfaces.append(Sheet(means, cov, density, tex, d))
        if scene.blocker_axes is not None and scene.blocker is None:
            raise ValueError("A nearest-layer covariance requires a corresponding surface")
        if scene.blocker is not None:
            rgba, d = scene.blocker
            if scene.blocker_axes is None:
                xyz, _identity, scales, alpha = gaussian_sheet(d, torch.zeros_like(scene.gs[0, :6]))
                cov = torch.diag_embed(scales.square())
            else:
                if scene.blocker_axes.shape != (6, *d.shape):
                    raise ValueError("Unexpected occluder parameter shape")
                xyz, _, _, alpha, cov = bounded_sheet(d, scene.blocker_axes)
            surfaces.append(Sheet(xyz, cov, alpha, rgba, d))
        return cls(*surfaces, filtered=filtered)

    def store(self, path):
        payload = {"format": np.array([2], np.int32), "filtered": np.array(self.filtered)}
        for label, part in (("front", self.front), ("rear", self.rear), ("blocker", self.blocker)):
            if part is None:
                continue
            for k, x in vars(part).items():
                a = x.detach().cpu().numpy()
                if k == "covariance":
                    a = a[:, [0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]]
                payload[label + "_" + k] = a
        with Path(path).open("xb") as output:
            np.savez_compressed(output, **payload)

    @classmethod
    def load(cls, path, device="cuda"):
        parts = []
        with np.load(path, allow_pickle=False) as data:
            if data["format"].tolist() not in ([1], [2]):
                raise ValueError("Unexpected format")
            filtered = bool(data["filtered"].item()) if data["format"].tolist() == [2] else False
            labels = ["front", "rear"] + (["blocker"] if "blocker_mean" in data else [])
            for label in labels:
                params = {}
                for key in Sheet.__dataclass_fields__:
                    a = data[label + "_" + key]
                    if a.dtype != np.float32 or not np.isfinite(a).all():
                        raise ValueError("Floating-point tensors are required")
                    if key == "covariance":
                        a = a[:, [0, 1, 2, 1, 3, 4, 2, 4, 5]].reshape(-1, 3, 3)
                    params[key] = torch.as_tensor(np.ascontiguousarray(a), device=device)
                parts.append(Sheet(**params))
        return cls(*parts, filtered=filtered)

    def render(self, points, focus, *, chunk=8, radius=None, per_ray=False):
        """Render explicit pupil positions, optionally before their linear-light average.

        Keep the full count for any texture prefilter, including when using
        a subset of the returned sub-aperture views for a split lens.
        """
        if points.ndim != 2 or len(points) < 1 or points.shape[1] != 2 or chunk < 1:
            raise ValueError("Supply at least one sub-aperture coordinate")
        if self.filtered:
            from .ff_pupil import prefilter

            if radius is None or not np.isfinite(radius) or radius < 0:
                raise ValueError("Motion snapshots need the nominal pupil radius")

            def adjust(part):
                amount = 1.0 - float(focus)
                width = float(radius) * (part.disparity + amount - 1)
                tex = prefilter(part.texture.permute(1, 2, 0), width, len(points), 1.35)
                return replace(part, texture=tex.permute(2, 0, 1))

            scene = LocalGS(
                adjust(self.front), adjust(self.rear), adjust(self.blocker) if self.blocker else None
            )
        else:
            scene = self
        values = []
        for p in points.split(chunk):
            f = p.new_full((len(p),), float(focus))
            front = scene.front.rays(p, f)
            back = scene.rear.rays(p, f)
            signal = front[:, :3] + (1 - front[:, 3:4]) * back
            if scene.blocker is not None:
                top = scene.blocker.rays(p, f)
                signal = top[:, :3] + (1 - top[:, 3:]) * signal
            values.append(signal)
        stack = torch.cat(values)
        return stack if per_ray else stack.mean(0)
