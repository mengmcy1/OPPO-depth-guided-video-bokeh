"""Portable layered Gaussian scene in a local camera frame.

Each layer stores actual camera-space means, covariance matrices,
densities and premultiplied features. The width is the virtual focal length
in pixels. The inverse-depth gauge is 2 + d. This file is NOT a world-space
3D reconstruction or a generic single-PLY viewer format.
"""

import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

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

    def compact(self, extent, focus):
        """Skip fully transparent neighborhoods after the texture prefilter.

        A transparent primitive still changes the normalization of another
        primitive. Keep the entire region that could intersect any active
        footprint. Pairwise center shifts depend only on relative disparity.
        Materialized grids use focal length W and inverse depth 2+d.
        """
        if self.texture.shape[0] != 4:
            return None
        h, w = self.disparity.shape
        active = (self.texture != 0).any(0)
        if int(active.sum()) > 0.80 * h * w:
            return None
        lo, hi = torch.aminmax(self.disparity)
        # Fall back to dense for rays that can reach projection clamp limits.
        shift = max(abs(float(lo) - focus), abs(float(hi) - focus)) * extent
        if shift > 0.12 * min(h, w):
            return None
        x, y, z = self.mean.unbind(1)
        inv = z.reciprocal()
        c = self.covariance

        # At the principal view, du = W/Z (dX - X/Z dZ). The lens adds
        # at most extent/Z^2 times the axial standard deviation on either axis.
        def lateral(a, k):
            r = a * inv
            v = c[:, k, k] + r * (r * c[:, 2, 2] - 2 * c[:, k, 2])
            return v.clamp_min(0).sqrt() * w * inv

        rx = torch.maximum(lateral(x, 0), lateral(y, 1))
        rz = c[:, 2, 2].clamp_min(0).sqrt() * inv.square()
        # Allow for subpixel offsets, the antialias variance, coverage cutoff
        # and pull fallback. Unknown camera conventions keep their full set.
        i = torch.arange(len(z), device=z.device)
        dx = (x * inv * w + (w - 1) * 0.5 - i.remainder(w)).abs()
        dy = (y * inv * w + (h - 1) * 0.5 - i.div(w, rounding_mode="floor")).abs()
        uncertain = (
            (torch.maximum(dx, dy) > 0.51)
            | (inv <= 0)
            | ((inv - 2 - self.disparity.flatten()).abs() > 0.0001)
        )
        if uncertain.any() or not torch.isfinite(rx + rz).all():
            return None
        support = math.ceil(4.0 * float((rx + extent * rz).max() + 0.10)) + 2
        margin = math.ceil(extent * float(hi - lo)) + 2 * support + 2
        if margin * 2 + 1 >= min(h, w):
            return None
        y = F.max_pool2d(active[None, None].float(), (1, 2 * margin + 1), 1, (0, margin))
        marked = F.max_pool2d(y, (2 * margin + 1, 1), 1, (margin, 0))
        ids = torch.nonzero(marked.flatten(), as_tuple=True)[0]
        if len(ids) > 0.85 * h * w:
            return None
        params = (self.mean[ids], None, None, self.density[ids], self.covariance[ids])
        colors = self.texture.flatten(1).T[ids].contiguous()
        return params, colors

    def rays(self, aperture, focus, *, compact=None, far=None):
        if compact is not None and not len(compact[1]):
            return self.texture.new_zeros(len(aperture), *self.texture.shape)
        outside = pull_views(*(far or (self.texture, self.disparity)), aperture, focus)
        if compact is not None:
            encoded, attributes = compact
            return project(encoded, self.texture, aperture, focus, outside, attributes=attributes)
        encoded = (self.mean, None, None, self.density, self.covariance)
        return project(encoded, self.texture, aperture, focus, outside)


@dataclass
class LocalGS:
    front: Sheet
    rear: Sheet
    blocker: Sheet | None = None
    filtered: bool = False
    middle: Sheet | None = None
    far_gaps: bool = False  # look up gaps in the rear at the continued far side

    def __post_init__(self):
        if self.front.texture.shape[0] != 4 or self.rear.texture.shape[0] != 3:
            raise ValueError("Expected foreground RGBA and backing RGB")
        if self.front.disparity.shape != self.rear.disparity.shape:
            raise ValueError("Both layers must share the same sensor")

        if self.blocker is not None and self.blocker.texture.shape != self.front.texture.shape:
            raise ValueError("Nearer occluders need premultiplied RGBA on the same grid")
        if self.middle is not None and (
            self.blocker is None or self.middle.texture.shape != self.front.texture.shape
        ):
            raise ValueError("An ordered snapshot needs four aligned surfaces")

    @classmethod
    def ordered(cls, state, *, filtered=True, original=None, gate=None):
        """Materialize all four camera-space clouds before a focus is chosen.

        For local insertion, retain the frozen kernel on untouched points.
        In particular, fallback near surfaces may have a different covariance
        convention from the learned surfaces. Never replace them globally.
        """
        if (
            state.colors.ndim != 5
            or state.colors.shape[:3] != (4, 1, 3)
            or state.alpha.shape[:3] != (4, 1, 1)
        ):
            raise ValueError("Expected four ordered layers for one frame")
        if (original is None) != (gate is None):
            raise ValueError("A reference and its insertion gate must be given together")
        if original is not None and gate.shape != state.alpha.shape[1:]:
            raise ValueError("Invalid insertion mask")
        fixed = None if original is None else cls.encode(original)
        existing = (fixed.blocker, fixed.front, None, fixed.rear) if fixed else (None,) * 4
        parts = []
        for i, prev in enumerate(existing):
            alpha = state.alpha[i, 0]
            color = state.colors[i, 0]
            tex = torch.cat([color * alpha, alpha], 0) if i < 3 else color
            z = state.disparity[i, 0, 0]
            xyz, _, _, density, cov = bounded_sheet(z, state.gauss[i, 0])
            if prev is not None:
                on = gate[0, 0] > 0
                flat = on.reshape(-1)
                xyz = torch.where(flat[:, None], xyz, prev.mean)
                density = torch.where(flat, density, prev.density)
                cov = torch.where(flat[:, None, None], cov, prev.covariance)
                tex = torch.where(on[None], tex, prev.texture)
                z = torch.where(on, z, prev.disparity)
            parts.append(Sheet(xyz, cov, density, tex, z))
        near, subject, middle, back = parts
        return cls(subject, back, near, filtered, middle)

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
        return cls(*surfaces, filtered=filtered, far_gaps=scene.far is not None)

    def store(self, path):
        version = 3 if self.middle is not None else 2
        payload = {"format": np.array([version], np.int32), "filtered": np.array(self.filtered)}
        if self.far_gaps:
            payload["far_gaps"] = np.array(True)
        for label, part in (
            ("front", self.front),
            ("rear", self.rear),
            ("blocker", self.blocker),
            ("middle", self.middle),
        ):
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
            version = data["format"].tolist()
            if version not in ([1], [2], [3]):
                raise ValueError("Unexpected format")
            filtered = bool(data["filtered"].item()) if version != [1] else False
            labels = ["front", "rear"] + (["blocker"] if "blocker_mean" in data else [])
            if version == [3]:
                if "blocker" not in labels or "middle_mean" not in data:
                    raise ValueError("Missing ordered surface")
                labels.append("middle")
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
            gaps = "far_gaps" in data and bool(data["far_gaps"].item())
        return cls(*parts[:3], filtered=filtered, middle=parts[3] if len(parts) == 4 else None, far_gaps=gaps)

    def render(self, points, focus, *, chunk=8, radius=None, per_ray=False, cull=False, stats=None):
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
                adjust(self.front),
                adjust(self.rear),
                adjust(self.blocker) if self.blocker else None,
                middle=adjust(self.middle) if self.middle else None,
            )
        else:
            scene = self
        far = None
        if self.far_gaps:
            from .ff_gap_fill import far_side

            far = far_side(self.rear.texture, self.rear.disparity)
        pairs = [
            (k, getattr(scene, k))
            for k in ("front", "rear", "middle", "blocker")
            if getattr(scene, k) is not None
        ]
        extent = float(points.norm(dim=1).max()) if cull else 0.0
        selected = {k: part.compact(extent, float(focus)) if cull else None for k, part in pairs}
        if stats is not None:
            stats.update(
                {k: len(selected[k][1]) if selected[k] is not None else len(part.mean) for k, part in pairs}
            )
        values = []
        for p in points.split(chunk):
            f = p.new_full((len(p),), float(focus))
            front = scene.front.rays(p, f, compact=selected["front"])
            back = scene.rear.rays(p, f, compact=selected["rear"], far=far)
            if scene.middle is not None:
                middle = scene.middle.rays(p, f, compact=selected["middle"])
                back = middle[:, :3] + (1 - middle[:, 3:]) * back
            signal = front[:, :3] + (1 - front[:, 3:4]) * back
            if scene.blocker is not None:
                top = scene.blocker.rays(p, f, compact=selected["blocker"])
                signal = top[:, :3] + (1 - top[:, 3:]) * signal
            values.append(signal)
        stack = torch.cat(values)
        return stack if per_ray else stack.mean(0)
