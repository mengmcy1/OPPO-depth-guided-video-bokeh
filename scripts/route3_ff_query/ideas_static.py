"""Two borrowed ideas on the 30 development scenes, each against the obvious alternative.

levels      multilevel Monte Carlo: many pupil samples at half size, corrected by few at full size.
            Error against 256 samples of the same scene at twice the lens, and time per picture.
provenance  which part of each blurred pixel is light that no frame has shown. Does it point to
            the error better than the amount of hidden light alone?
"""

import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from src.ff_adaptive_aperture import render_arm
from src.ff_optical_gs import display
from src.ff_quadrature import pupil
from src.ff_query_inference import filtered
from src.ff_query_surfaces import render as draw
from src.ff_relief_shape import render
from src.ff_video_io import dump

from .contour_data import Kit, options
from .relief_data import load
from .static_width import parser
from .unified_static import Keep, arms


def small(scene):
    pool = lambda v: F.avg_pool2d(v, 2)
    return replace(scene, **{k: pool(getattr(scene, k)) for k in ("fg", "bg", "alpha", "d", "gs", "use")})


def levels(scene, half, amount, radius, disks):
    few, many = disks
    shot = lambda s, r, disk: draw(filtered(s, amount, disk, radius=r), s.d.new_tensor([[1.0 - amount, r]]), disk, base_mode="adaptive", chunk=16)
    up = lambda v: F.interpolate(v, scale_factor=2, mode="bilinear", align_corners=False)
    return (shot(scene, radius, few) + up(shot(half, radius / 2, many) - shot(half, radius / 2, few))).clamp_min(0)


def timed(f, n=4):
    f()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        out = f()
    torch.cuda.synchronize()
    return out, 1000 * (time.perf_counter() - t) / n


class Watch(Keep):
    """Also keeps how much of the hidden colour came from another frame."""

    def __call__(self, first, x, bank):
        out = super().__call__(first, x, bank)
        self.found = (out[1].softmax(1)[:, :-1].sum(1, keepdim=True) * (out[1][:, :-1].amax(1, keepdim=True) > -1e3)).clamp(0, 1)
        return out


@torch.inference_mode()
def main(args):
    torch.set_num_threads(2)
    kit, out = Kit(args), {}
    watch = Watch(kit.query)
    disk, disks = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split"), [pupil(n, 1.0, device="cuda", dtype=torch.float32, scheme="split") for n in (32, 128)]
    for name in kit.names[1][args.start : args.stop : args.step]:
        s, made = arms(kit, name)
        scene, row = made["net70"], dict(levels={}, provenance={})
        half = small(scene)
        for shot, k in (("near", 0), ("far", 2)):
            amount, radius = 1 - float(s.command[k, 0]), 2 * float(s.command[k, 1])
            truth = display(render_arm(scene, amount, radius, "F_gs256_ref")[0])
            tests = {a: (lambda a=a: render_arm(scene, amount, radius, a)[0]) for a in ("B_gs32_prefilt", "D1_push32_prefilt", "A_gs128_prefilt", "E2_vis_adapt32_128")}
            tests["levels"] = lambda: levels(scene, half, amount, radius, disks)
            for a, f in tests.items():
                im, ms = timed(f)
                row["levels"].setdefault(a, {})[shot] = [float((display(im) - truth).square().mean()), ms]
        load(name, kit.masks, kit.plate, watch)
        behind = (scene.alpha > 0.05).float()
        command = s.command[2][None]
        light = lambda m: render(replace(scene, fg=torch.zeros_like(scene.fg), bg=m.expand(-1, 3, -1, -1)), command, disk, fill=False)[0, :1]
        hidden, unseen = light(behind)[0], light(behind * (1 - watch.found))[0]
        target = torch.as_tensor(np.array(s.item.target)).permute(2, 0, 1).reshape(4, 3, 512, 512)[2].cuda().float() / 255
        error = (display(render(scene, command, disk, fill=True)[0]) - target).square().mean(0)
        zone = hidden > 0.02
        if zone.sum() > 500:
            e, order = error[zone], {}
            for n, v in (("hidden", hidden), ("unseen", unseen), ("oracle", error)):
                rank = v[zone].argsort()
                e_sorted, half_n = e[rank], len(e) // 2
                keep = [float(e_sorted[: max(1, int(len(e) * q))].mean()) for q in np.linspace(0.05, 1, 20)]
                order[n] = dict(curve=keep, sure=float(e_sorted[:half_n].mean()), unsure=float(e_sorted[half_n:].mean()))
            row["provenance"] = order | dict(pixels=int(zone.sum()))
        out[name] = row
        print(name[9:12], {a: [round(-10 * np.log10(np.mean([v[t][0] for t in v])), 1), round(np.mean([v[t][1] for t in v]), 1)] for a, v in row["levels"].items()}, {n: round(-10 * np.log10(v["sure"]) + 10 * np.log10(v["unsure"]), 2) for n, v in row["provenance"].items() if n != "pixels"}, flush=True)
    dump(args.report, out)


if __name__ == "__main__":
    c = parser()
    options(c)
    c.add_argument("--step", type=int, default=1)
    c.add_argument("--report", type=Path, required=True)
    main(c.parse_args())
