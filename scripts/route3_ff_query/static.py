"""Matched-camera B comparison of temporal, geometric and rendering interventions."""

import argparse
import time

import cv2
import numpy as np
import torch
from route3_ff_optics.data import dump, split
from route3_ff_optics.evaluate import score
from route3_ff_optics.hidden import label, subset
from route3_ff_optics.train import Data
from route3_ff_optics.visibility import rays

from src.ff_optical_gs import Layers, display
from src.ff_quadrature import pupil
from src.ff_query_surfaces import render

from .data import DEST, ablate, load_bank, load_base, load_trained


class Arms:
    def __init__(self, arms):
        self.backbones = {}
        self.models = {}
        self.confidence = {}
        self.conditions = {}
        for spec in arms:
            k, v = (spec.split(":", 1) + [""])[:2]
            if v in ("trust_two", "trust_color") and v not in self.confidence:
                from .trust import trained

                self.confidence[v] = trained(v.removeprefix("trust_"), "cuda")
            if k in ("base", "base17", "push", "plain17", "fixed"):
                op = (
                    "adaptive"
                    if k.startswith("base")
                    else ("push" if k.startswith(("push", "plain")) else "fixed")
                )
                seed = 17 if k.endswith("17") else 1217
                cfg = {"base": op, "seed": seed, "input": None, "project": op, "hidden": None}
            else:
                if k not in self.models:
                    self.models[k] = load_trained(k)
                _, cfg = self.models[k]
            key = (cfg["seed"], cfg["base"])
            if key not in self.backbones:
                self.backbones[key] = load_base(*key)
            self.conditions[spec] = k, v, key, cfg

    def predict(self, name, sensor):
        bgs = {k: m(sensor) for k, m in self.backbones.items()}
        banks = {}
        cached = {}
        for spec, (k, v, key, cfg) in self.conditions.items():
            mode = cfg["project"]
            hidden = cfg["hidden"]
            bg = bgs[key]
            if cfg["input"] is None:
                yield spec, bg, {"base_mode": v or mode}
                continue
            source = cfg["input"]
            if v in ("set_union", "set_legacy", "set_long", "set_plane"):
                source, v = v.removeprefix("set_"), ""
            head = self.confidence.get(v)
            if head is not None:
                source = "plane"
            if source not in banks:
                if source == "plane":
                    banks[source] = load_bank(
                        name, (0, 0, 512, 0), sensor, "long", folder="identity-plane/bank"
                    )
                else:
                    banks[source] = load_bank(name, (0, 0, 512, 0), sensor, source)
            if v.startswith("base_"):
                mode = v[5:]
                v = ""
            elif v in ("push", "merged", "fixed", "tied", "tangent", "push_param", "pull", "adaptive"):
                hidden, v = v, ""
            if (k, v, source) not in cached:
                opt = v if v in ("color", "update", "uniform", "protected") else None
                bank = banks[source] if opt or head is not None else ablate(banks[source], v, sensor)
                net = self.models[k][0]
                result = net(bg, sensor, bank, stop=opt, confidence=head)
                if not v:
                    cached[k, v, source] = result
            else:
                result = cached[k, v, source]
            yield spec, result, {"base_mode": mode, "obs_mode": hidden}


def check(scene, options, settings, disk, x):
    ref = x[0, :3]
    centre = render(scene, settings.new_zeros((1, 2)), disk[:1], **options)
    closed = (display(centre)[0] * 255).round()
    byte = (closed - ref).abs()
    if byte.max() > 0:
        raise ValueError(("Closed pupil mismatch", byte.max().item(), byte.mean().item()))
    return int(byte.max())


def observation_diagnostics(scene, y, gt):
    a, z, b, edge = y
    mask = (a > 0.98) & (b > 0) & (b < 0.97 * z) & (edge > 0)
    obs = display(scene.bg if isinstance(scene, Layers) else scene.background())
    dc = (obs - display(gt)).square().sum(1)
    value = {"n": int(3 * mask.sum()), "sse": float(dc[0][mask].sum(dtype=torch.float64))}
    if not isinstance(scene, Layers):
        value["obs_sum"] = float(scene.opacity[0, 0][mask].double().sum())
        value["peak"] = float(scene.weights.amax(1)[0, 0][mask].double().sum())
        value["active"] = int((scene.opacity[0, 0][mask] > 0.05).sum())
    return value


def participation(scene, options, name, batch):
    from route3_ff_optics.data import DATA

    x, y, _t, lens, _gauge = batch
    disk, fg, valid = rays(name)
    _, maps = render(scene, lens[[0, 2]], disk, **options, rays=True)
    w = maps[:, :, 1]
    pred = maps[:, :, 0]
    bound = y[3] > 0
    collect = []
    for pos in [0, 1]:
        with np.load(DATA / "units/training" / name / f"labels/f030-focus{pos}-K16.npz") as z:
            recover = torch.as_tensor(z["hidden"] & z["recoverable"], device=x.device)
            hidden = torch.as_tensor(z["hidden"], device=x.device)
        good = valid[pos] > 0
        isfg = fg[pos] > 0.5
        # A hidden hit is not necessarily the designated rear surface.
        regions = {
            "known": good,
            "background_recoverable": good & recover & ~isfg,
            "background_unseen": good & hidden & ~recover & ~isfg,
            "fg_edge": good & bound & isfg,
            "visible": good & ~hidden & ~isfg,
        }
        row = {}
        for region, mask in regions.items():
            weight = w[pos][mask]
            row[region] = {
                "n": int(mask.sum()),
                "sum": float(weight.double().sum()),
                "active": int((weight > 0.01).sum()),
                "fg_mae_sum": float((fg[pos] - pred[pos]).abs()[mask].double().sum()),
            }
        collect.append(row)
    return collect


def stat(row, field, idx):
    zone = row[field]
    n = zone["n"]
    n = sum(n[j] for j in idx) if isinstance(n, list) else n * len(idx)
    return n, sum(zone["sse"][j] for j in idx)


def aggregate(rows, key, zone, idx):
    n, sse = np.sum([stat(row["results"][key], zone, idx) for row in rows], 0)
    return float(10 * np.log10(n / sse)) if sse > 0 and n > 0 else None


def overview(rows):
    table = {}
    for key in rows[0]["results"]:
        table[key] = {
            label: aggregate(rows, key, field, ids)
            for label, field, ids in [
                ("all", "all", range(4)),
                ("edge", "edge", range(4)),
                ("near", "observed", [0]),
                ("far", "observed", [1]),
                ("n_edge", "edge", [0, 1]),
                ("f_edge", "edge", [2, 3]),
            ]
        }
        hidden = [r["results"][key]["backing"] for r in rows]
        table[key]["backing"] = float(
            10 * np.log10(sum(q["n"] for q in hidden) / sum(q["sse"] for q in hidden))
        )
    return table


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    disk = pupil(args.samples, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    dest = DEST / "static" / args.folder
    dest.mkdir(parents=True)
    kit = Arms(args.arms)
    start = time.monotonic()
    rows = []
    for i, name in enumerate(split()[1][: args.limit]):
        data = Data(name)
        batch = data.crop()
        x, y, t, settings, _gauge = batch
        sensor = x[:, :5].contiguous()
        gt, masks = label(name)
        row = {"name": name, "meta": data.meta, "results": {}}
        for key, scene, options in kit.predict(name, sensor):
            linear = render(scene, settings, disk, chunk=args.chunk, **options)
            rgb = display(linear)
            if not torch.isfinite(rgb).all():
                raise ValueError((name, key))
            result = score(rgb, t, y)
            result["observed"] = subset(rgb, t, masks)
            result["zero"] = check(scene, options, settings, disk, sensor)
            result["backing"] = observation_diagnostics(scene, y, gt)
            if args.rays:
                result["rays"] = participation(scene, options, name, batch)
            if args.angles:
                from .angular import angular_score

                if options.get("obs_mode") != "merged":
                    raise ValueError("Compare merged two-layer candidates only")
                result["directions"] = angular_score(
                    scene, options["base_mode"], name, batch, data.meta["lens"]
                )
            row["results"][key] = result
            if args.save:
                save = dest / "views" / name
                save.mkdir(parents=True, exist_ok=True)
                np.save(save / (key.replace(":", "_") + ".npy"), (rgb * 255).round().byte().cpu().numpy())
        rows.append(row)
        dump(dest / "scores" / (name + ".json"), row)
        if i % 5 == 0:
            print(i + 1, name, round(time.monotonic() - start, 2), flush=True)
    summary = overview(rows)
    for key, v in summary.items():
        print(key, " ".join(f"{x:.4f}" for x in v.values()), flush=True)
    dump(
        dest / "scores.json",
        {
            "args": vars(args),
            "seconds": time.monotonic() - start,
            "peak_gib": torch.cuda.max_memory_reserved() / 2**30,
            "summary": summary,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("arms", nargs="+")
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--chunk", type=int, default=8)
    p.add_argument("--rays", action="store_true")
    p.add_argument("--angles", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--save", action="store_true")
    run(p.parse_args())
