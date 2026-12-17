"""Optional inference path for unrotated, camera-facing foreground Gaussians."""

import ctypes
import hashlib
import math
import subprocess
import tempfile
from pathlib import Path

import torch

from .ovg_optics import raster


class SmallSplat:
    def __init__(self, cache, *, compact=False):
        self.device = torch.cuda.current_device()
        arch = "".join(map(str, torch.cuda.get_device_capability(self.device)))
        source = Path(__file__).with_suffix(".cu")
        tag = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
        dest = Path(cache) / f"small-{arch}-{tag}.so"
        dest.parent.mkdir(exist_ok=True, parents=True)
        if not dest.exists():
            with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                built = Path(tmp) / dest.name
                subprocess.run(
                    [
                        "nvcc",
                        "-O3",
                        "--shared",
                        "-Xcompiler=-fPIC",
                        "-arch=sm_" + arch,
                        str(source),
                        "-o",
                        str(built),
                    ],
                    check=True,
                )
                built.replace(dest)
        self.ext = ctypes.CDLL(str(dest.resolve()))
        ptr = ctypes.c_void_p
        self.ext.run_small.argtypes = [ptr] * 5 + [ctypes.c_float, ptr] + [ctypes.c_int] * 5 + [ptr] * 8
        self.ext.run_small.restype = ctypes.c_int
        self.ext.refine_small.argtypes = [ptr, ptr, ptr, ctypes.c_int, ctypes.c_int, ptr, ptr]
        self.ext.refine_small.restype = ctypes.c_int
        self.compact = compact
        self.dense_retries = 0
        self.fallbacks = 0
        self.calls = 0

    def __call__(self, scene, K, focus, offsets, height, width, *, return_alpha):
        self.calls += 1
        if torch.is_grad_enabled():
            raise RuntimeError("Forward-only experimental rasterizer")
        if torch.cuda.current_device() != self.device:
            raise ValueError("CUDA device changed")
        n, channels = scene.colors.shape
        if channels not in (3, 8) or not return_alpha or n == 0 or min(width, height) <= 0:
            raise ValueError("Expected supported nonempty foreground")
        if not math.isfinite(focus) or focus <= 0 or len(offsets) < 1:
            raise ValueError("Invalid camera")
        arrays = [scene.means, scene.scales, scene.opacities, scene.colors, K, offsets, scene.quats]
        shapes = [(n, 3), (n, 3), (n,), (n, channels), (3, 3), (len(offsets), 2), (n, 4)]
        for v, shape in zip(arrays, shapes, strict=True):
            if (
                v.shape != shape
                or v.dtype != torch.float32
                or not v.is_contiguous()
                or not v.is_cuda
                or v.device.index != self.device
            ):
                raise ValueError(f"Expected contiguous CUDA FP32 {shape}, received {v.shape}, {v.device}")
        if width * height * 256 >= 2**31 or n * channels >= 2**31:
            raise ValueError("Requested size exceeds index range")
        if offsets.data_ptr() % 8:
            raise ValueError("Lens offsets require float2 alignment")
        if not torch.all(scene.quats == K.new_tensor([1.0, 0, 0, 0])):
            self.fallbacks += 1
            return raster(scene, K, focus, offsets, height, width, return_alpha=True)
        return self._project(scene, K, focus, offsets, height, width, compact=self.compact)

    def _project(self, scene, K, focus, offsets, height, width, *, compact):
        n, channels = scene.colors.shape
        pixels = height * width
        arrays = (scene.means, scene.scales, scene.opacities, scene.colors, K)
        shape = (len(offsets), height, width)
        out = K.new_empty((*shape, channels))
        alpha = K.new_empty(shape)
        # One view at a time. A full 256-hit pixel can occupy all seven
        # extra pages even in the smallest image. The pool is shared.
        counts = K.new_empty(pixels + 2, dtype=torch.int32)
        pages = spill = None
        if compact:
            slots = 32 * (pixels + pixels // 8 + 7)
            pages = K.new_empty((pixels, 7), dtype=torch.int32)
            spill = K.new_empty((4 * pixels + 256, 4), dtype=torch.int32)
        else:
            slots = 256 * pixels
        hits = K.new_empty((slots, 2), dtype=torch.int32)
        invalid = K.new_zeros(2, dtype=torch.int32)
        stream = torch.cuda.current_stream().cuda_stream
        for i in range(len(offsets)):
            counts.zero_()
            status = self.ext.run_small(
                *(x.data_ptr() for x in arrays[:5]),
                float(focus),
                offsets[i:].data_ptr(),
                width,
                height,
                n,
                channels,
                1,
                counts.data_ptr(),
                hits.data_ptr(),
                invalid.data_ptr(),
                out[i:].data_ptr(),
                alpha[i:].data_ptr(),
                stream,
                pages.data_ptr() if compact else None,
                spill.data_ptr() if compact else None,
            )
            if status:
                raise RuntimeError(f"SmallSplat CUDA launch returned {status}")
        unsupported, exhausted = invalid.tolist()
        if unsupported or exhausted:
            del counts, hits, out, alpha, pages, spill
            if not unsupported and compact:
                # Repeat the whole call with the original dense budget. Do
                # not consume any incomplete output from the compact attempt.
                self.dense_retries += 1
                return self._project(scene, K, focus, offsets, height, width, compact=False)
            self.fallbacks += 1
            return raster(scene, K, focus, offsets, height, width, return_alpha=True)
        return out, alpha

    def subdivide(self, depth, tears):
        """Produce the same 5x5 camera-depth grid as build_frame, without a round trip via CPU."""
        if torch.is_grad_enabled():
            raise RuntimeError("Forward-only experimental subdivision")
        if (
            depth.device.index != self.device
            or depth.dtype != torch.float32
            or torch.cuda.current_device() != self.device
        ):
            raise ValueError("Expected FP32 image on the configured CUDA device")
        h, w = depth.shape
        if min(h, w) < 1 or (25 * h * w + 255) >= 2**31 or tears.shape != (4, h, w):
            raise ValueError("Invalid depth or tear shape")
        source = depth.contiguous()
        inverse = source.reciprocal()
        cuts = (torch.as_tensor(tears, device=depth.device) != 0).contiguous()
        out = depth.new_empty((5 * h, 5 * w))
        status = self.ext.refine_small(
            source.data_ptr(),
            inverse.data_ptr(),
            cuts.data_ptr(),
            h,
            w,
            out.data_ptr(),
            torch.cuda.current_stream().cuda_stream,
        )
        if status:
            raise RuntimeError(f"CUDA subdivision launch returned {status}")
        return out
