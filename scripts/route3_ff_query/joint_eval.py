"""Compare independent optical training runs and fixed scene counterfactuals."""

import argparse
import time

import cv2
import torch
from route3_ff_optics.data import dump, split
from route3_ff_optics.evaluate import score
from route3_ff_optics.hidden import label, subset
from route3_ff_optics.train import Data

from src.ff_optical_gs import display
from src.ff_quadrature import pupil
from src.ff_query_surfaces import render

from .data import DEST, ablate, load_bank
from .joint import restore_joint
from .static import check, observation_diagnostics, overview, participation


@torch.inference_mode()
def run(args):
    start = time.monotonic()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    nets = {key: restore_joint(key) for key in sorted({s.split(":")[0] for s in args.arms})}
    disk = pupil(args.samples, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    dest = DEST / "static" / args.name
    dest.mkdir(parents=True)
    rows = []
    for i, name in enumerate(split()[1]):
        gt, masks = label(name)
        obj = Data(name)
        batch = obj.crop()
        x, y, t, settings, _ = batch
        sensors = x[:, :5].contiguous()
        row = {"name": name, "meta": obj.meta, "results": {}}
        banks = {}
        cache = {}
        for arm in args.arms:
            key, command = (arm.split(":") + [""])[:2]
            net, cfg = nets[key]
            subset_name = cfg["input"]
            if subset_name not in banks:
                banks[subset_name] = load_bank(name, (0, 0, 512, 0), sensors, subset_name)
            inputs = banks[subset_name]
            variant = command if command in ("shuffle", "null", "self", "rolled") else ""
            if (key, variant) not in cache:
                bank = ablate(inputs, variant, sensors)
                base, out = net(sensors, bank)
                cache[key, variant] = (base, out)
            base, out = cache[key, variant]
            if command in ("color", "update", "uniform", "protected"):
                out = net.query(base, sensors, inputs, stop=command)
            method = cfg["project"]
            if command in (
                "fixed",
                "adaptive",
                "tangent",
                "push",
                "pull",
                "isotropic",
                "slanted",
                "reversed",
                "push_gated",
            ):
                method = command
            options = {"base_mode": method, "obs_mode": "merged"}
            im = display(render(out, settings, disk, chunk=8, **options))
            if not torch.isfinite(im).all():
                raise ValueError((name, arm))
            details = score(im, t, y)
            details.update(
                observed=subset(im, t, masks),
                zero=check(out, options, settings, disk, sensors),
                backing=observation_diagnostics(out, y, gt),
            )
            if args.rays:
                details["rays"] = participation(out, options, name, batch)
            if args.angles:
                from .angular import angular_score

                details["directions"] = angular_score(out, method, name, batch, obj.meta["lens"])
            row["results"][arm] = details
        rows.append(row)
        if i % 5 == 4:
            print(i + 1, name, time.monotonic() - start, flush=True)
    summary = overview(rows)
    for k, v in summary.items():
        print(k, " ".join(f"{z:.4f}" for z in v.values()))
    dump(
        dest / "scores.json",
        {"rows": rows, "summary": summary, "args": vars(args), "seconds": time.monotonic() - start},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("arms", nargs="+")
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--rays", action="store_true")
    p.add_argument("--angles", action="store_true")
    run(p.parse_args())
