"""What does forward Gaussian projection add under identical local controls?

Isolated central frame in every development scene. Use P focus from the
archive and a guide from depth, or the reference focus mask with GT. At
f/1.4 the 96 nonzero pupil positions all have unit compositing gate.
Two pull alternatives are given the same colours, order hint, layer
extension and sample locations. No learned correction is active.
"""

import argparse
import time

import cv2
import numpy as np
import torch
from route3_ff_atb import put
from route3_ff_pupil import render_frame
from route3_v2data_h2_inputs import jobs, sam_rgb, source, tag
from route3_v2data_h2_optics import depth_truth, optical_data
from torch.nn import functional as F

from route3_ff_motion.camera import HOME, RUN, read
from route3_ff_motion.cycles import arch, control
from route3_ff_motion.render import dense_controls
from src import ff_lens_controls as ctrl
from src.aperture_renderer import linear_to_srgb
from src.c1_bokehme import region_sse
from src.ff_matte import apply_silhouette
from src.ff_occluder import extend_focus
from src.ff_pupil import prefilter
from src.ff_quadrature import pupil
from src.ff_small_splat import SmallSplat


def alternatives(rgb, fields, focus, matte, lens, fast):
    device = rgb.device
    z = torch.as_tensor(fields["z"], device=device)
    front = lens * (z.reciprocal() - 1.0 / focus)
    rear = lens * (fields["z2"].reciprocal() - 1.0 / focus)
    height, width = z.shape
    c = prefilter(rgb, front, 96, 1.35)
    b = prefilter(fields["rear"], rear, 96, 1.35)
    d = fields["distance"]
    # A hard front matte and a locally extended displacement are useful
    # competitors even for a single-pixel obstruction. Outside that band
    # the layered version is identical to single-image gathering.
    seed = (front > 0.5) & (d < 0)
    any_near = bool(seed.any())
    if any_near:
        distance, index = ctrl.nearest(seed.cpu().numpy(), device)
        near = front.flatten()[index.long()]
        packet = torch.cat((c * seed[..., None], seed[..., None]), -1)
        active = distance <= near + 1.0
    y, x = torch.meshgrid(
        torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij"
    )
    pos = torch.stack((x, y), -1) + 0.5
    scale = c.new_tensor([2.0 / width, 2.0 / height])
    total = {k: torch.zeros_like(c) for k in ("pull", "two_pull")}
    # The same sign convention as fill_rays in the Gaussian renderer.
    for part in (pupil(96, 0.025 / 1.4, device=device, dtype=c.dtype) / (0.025 / 1.4)).split(16):

        def fetch(src, r, part=part):
            grid = (pos + part[:, None, None] * r[..., None]) * scale - 1.0
            z = F.grid_sample(
                src.movedim(2, 0)[None].expand(len(part), -1, -1, -1),
                grid,
                align_corners=False,
                padding_mode="border",
            )
            return z.permute(0, 2, 3, 1)

        a = fetch(c, front)
        back = fetch(b, rear)
        both = a
        if any_near:
            pm = fetch(packet, near)
            both = torch.where(active[..., None], pm[..., :3] + (1.0 - pm[..., 3:]) * back, a)
        for k, t in (("pull", a), ("two_pull", both)):
            value = apply_silhouette(t, back, 1.0, matte).clamp(0.0, 1.0)
            total[k] += value.sum(0) / 96
    output, _ = render_frame(
        rgb,
        fields,
        focus,
        (d > 0).cpu().numpy(),
        matte,
        stop=1.4,
        samples=96,
        backing="none",
        front_raster=fast,
        refine_depth=fast.subdivide,
    )
    total["gaussian"] = output
    return {k: (linear_to_srgb(t) * 255 + 0.5).clamp(0, 255).byte().cpu().numpy() for k, t in total.items()}


@torch.inference_mode()
def run(mode):
    folder = HOME / "projection" / mode
    folder.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    fast = SmallSplat(RUN / "kernel")
    start = time.monotonic()
    for job in jobs():
        _, name, frame, unit, _, _ = job
        if frame != 30:
            continue
        dest = folder / (tag(name) + ".json")
        if dest.exists():
            continue
        assert name.startswith("development-")
        baseline = read(arch(name, frame, mode) / "report.json")
        expected = read(
            HOME / ("cycles-ext" if mode == "GT" else "cycles-mask") / mode / (tag(name) + "-30.json")
        )
        with np.load(source(name, frame, "E0" if mode == "GT" else mode)) as a:
            k = a["K"]
            raw = sam_rgb(a["rgb"])
            depth = a["depth"]
        if mode == "GT":
            depth = depth_truth(unit, frame)[0]
        rows = []
        for case, subject, truth, regions in optical_data(job, k):
            if case["fstop"] != 1.4:
                continue
            key = case["id"]
            p = next(t["focus"] for t in baseline["scores"] if t["mode"] == "P" and t["key"] == key)
            q, fd, strength = control(depth, p, k)
            guide = subject if mode == "GT" else abs(q - fd) * strength <= 1.0
            rgb, f, zf, matte, lens = dense_controls(
                raw[:, :, ::-1].copy(), None, None, guide, q, fd, None, strength, True
            )
            z = torch.as_tensor(f["z"], device=rgb.device)
            f["z2"], f["rear"] = extend_focus(rgb, z, f["z2"], f["rear"], f["distance"], zf, lens)
            rgb, f, _ = ctrl.backed(rgb, f, guide, zf, lens, resolve=True)
            views = alternatives(rgb, f, zf, matte, lens, fast)
            scores = {
                m: {
                    region: region_sse(image.astype("f") / 255.0, truth, mask)
                    for region, mask in regions.items()
                }
                for m, image in views.items()
            }
            compare = next(t["scores"]["fill_base"] for t in expected["cases"] if t["key"] == key)
            for region, q0 in compare.items():
                np.testing.assert_allclose(scores["gaussian"][region]["sse"], q0["sse"], rtol=1e-6, atol=1e-5)
            if case["focus_index"] and tag(name) in ("002", "004", "005"):
                row = np.hstack((raw, np.rint(truth * 255).astype("uint8"), *views.values()))
                if not cv2.imwrite(str(folder / (tag(name) + ".png")), row[:, :, ::-1]):
                    raise OSError
            rows.append({"plane": case["focus_index"], "key": key, "scores": scores})
        put(dest, rows)
        print(tag(name), round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["GT", "E0", "E1"])
    run(p.parse_args().mode)
