"""Score full frames, including all failures, on the original B internal holdout.

Lens settings (two focus distances and f-stops) are provided to the renderer.
The scene encoder never sees the settings or geometry labels. Compare actual
forward splatting and backward lookup with identical predicted layers.
"""

import argparse
import json
import time

import cv2
import numpy as np
import torch

from route3_ff_optics.context import full_frame
from route3_ff_optics.data import OUT, dump, split
from route3_ff_optics.train import MODES, Data, init_model
from src.ff_optical_gs import OpticalGS, display, render_one
from src.ff_quadrature import pupil


def load_model(directory, arm):
    if arm == "init":
        return init_model("none", 1217).eval()
    meta = json.loads((directory / arm / "config.json").read_text())
    model = OpticalGS(meta["query"]).cuda().to(memory_format=torch.channels_last)
    model.observations = meta.get("observations", "short")
    model.load_state_dict(torch.load(directory / arm / "ema.pt", map_location="cpu", weights_only=True))
    return model.eval()


def old_layers(net, x, span):
    """Original shutter network, same scene, estimated anchor, reframe to requested interval."""
    from src.ff_disparity import RADIUS
    from src.ff_rack import reframe, split_image

    w = x.shape[-1]
    strength = float(RADIUS * w / 1280)
    q = x[0, 3].cpu().numpy()
    mask = x[0, 4].cpu().numpy() > 128
    if not mask.any():
        return None
    near = float(q[mask].mean() / 255)
    candidates = q[(~mask) & (q < near * 255)]
    if not len(candidates) or near - np.median(candidates) / 255 < 1 / 255 or span > strength:
        return None
    far = float(np.median(candidates) / 255)
    new, anchors, target = reframe(q[None], np.array([near]), mask[None], far, span, strength)
    # Obtain the same signed distances as the original path.
    from src.ff_alpha import distance

    dist = torch.as_tensor(distance(mask), device=x.device)[None, None]
    disp = torch.as_tensor(new, device=x.device).float() / 255
    signed = strength * (disp[:, None] - float(anchors[0]))
    former = split_image(
        net.shutter, x[:, :3].float() / 255, dist, signed, float(anchors[0]), strength, extend=False
    )
    return former, target


def old_render(scene, settings, samples, mode):
    from src.ff_rack import transport

    rep, dest = scene
    out = []
    for target, span in settings:
        shift = rep.anchor if target else dest
        result = transport(
            rep,
            shift,
            samples=samples,
            stop=1.4 * float(settings[0][1]) / span,
            scheme="split",
            methods=(mode,),
        )
        out.append(result[mode].permute(2, 0, 1))
    return torch.stack(out)


def score(im, target, y):
    a, z, _, edge = y.unbind(0)
    valid = z > 0
    zones = [torch.ones_like(valid), (edge > 0) & valid, (a > 0.99) & valid, (a < 0.01) & valid]
    counts = torch.stack([m.sum() for m in zones])
    err = (im - target).square().sum(1)
    v = torch.stack(zones).double().flatten(1)
    sums = (err.double().flatten(1) @ v.T).cpu().numpy()
    counts = counts.cpu().numpy() * 3
    return {
        name: {"n": int(counts[j]), "sse": sums[:, j].tolist()}
        for j, name in enumerate(["all", "edge", "fg", "bg"])
    }


def audit(pred, im, method, disk):
    x, y, _target, sets, base = im
    a, z, _, edge = y.unbind(0)
    valid = z > 0
    p = pred.alpha[0, 0]
    d = (p * pred.d[0, 0] + (1 - p) * pred.d[0, 1]) * sets[0, 1] + base
    out = {}
    raw = x[0, :3].float() / 255
    central = render_one(pred, sets.new_zeros(1, 2), disk[:1], method)
    zero = (display(central)[0] - raw).square().mean()
    out["closed_db"] = float(-10 * zero.clamp_min(1e-14).log10())
    out["zero_byte_max"] = int(((display(central)[0] * 255).round() - x[0, :3].float()).abs().max())
    out["layer_reconstruction_max"] = float((display(pred.pinhole())[0] - raw).abs().max())
    out["density_depth_mae"] = float((d - z)[valid].abs().mean())
    out["alpha_mae"] = float((p - a)[valid].abs().mean())
    out["query_mean"] = pred.use.mean((0, 2, 3)).tolist()
    out["query_edge"] = pred.use[0, :, edge > 0].mean(1).tolist()
    out["attribute_mean_abs"] = pred.gs[0].reshape(2, 6, -1).abs().mean((0, 2)).tolist()
    return out


def parse_variant(label):
    # arm[:operator[:evidence[:input]]]
    return (label.split(":") + [""] * 3)[:4]


def counterfactual(x, source):
    if not source:
        return x
    sensors = x.clone()
    if source == "shift":
        sensors[:, 5:] = x[:, 5:].roll(x.shape[-1] // 2, -1)
    elif source == "repeat":
        sensors[:, 5:] = x[:, :5].repeat(1, x.shape[1] // 5 - 1, 1, 1)
        sensors[:, 9::5] = 255
    elif source in ("short", "offset"):
        sensors[:, 5:] = x[:, 5:].roll(8, -1)
    else:
        raise ValueError(source)
    return sensors


@torch.no_grad()
def evaluate(arms, root, dest, samples, *, panels=False, which=None, chunk=16):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    start = time.monotonic()
    disk = pupil(samples, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    names = split()[1] if which is None else which
    models = {}
    for label in arms:
        a, *_ = parse_variant(label)
        if a not in models:
            models[a] = load_model(root, "init" if a == "old" else a)
    dest.mkdir(parents=True)
    results = []
    for i, name in enumerate(names):
        data = Data(name)
        im = data.crop()
        x, y, t, sets, _base = im
        results.append({"meta": data.meta, "results": {}})
        fields = results[-1]["results"]
        cache = {}
        save_frames = panels and i in (0, 3, 6, 7, 8, 9, 10, 11, 12, 18, 23, 27)
        if save_frames:
            panel = dest / "frames" / name
            panel.mkdir(parents=True)
            np.save(panel / "target.npy", (t * 255).byte().cpu().numpy())
        for label in arms:
            arm, operator, ev, source = parse_variant(label)
            method = operator or MODES.get(arm, ("gs", "none"))[0]
            key = (arm, ev, source)
            model = models[arm]
            if key not in cache:
                sensors = counterfactual(
                    full_frame(name, x, getattr(model, "observations", "short")), source
                )
                if arm == "old":
                    cache[key] = old_layers(model, sensors, data.meta["strength"])
                else:
                    cache[key] = model(sensors, evidence=ev or None)
            pred = cache[key]
            if pred is None:
                fields[label] = None
                continue
            if arm == "old":
                outputs = old_render(
                    pred, sets.tolist(), samples, "pull" if method == "pull" else "forward"
                )
                diagnostics = {}
            else:
                outputs = render_one(pred, sets, disk, method=method, chunk=chunk)
                diagnostics = audit(pred, im, method, disk)
            rgb = display(outputs)
            if not torch.isfinite(rgb).all():
                raise FloatingPointError((name, label))
            fields[label] = dict(**score(rgb, t, y), **diagnostics)
            if save_frames:
                np.save(
                    panel / (label.replace(":", "_") + ".npy"), (rgb * 255).round().byte().cpu().numpy()
                )
        print(i + 1, name, round(time.monotonic() - start, 2), flush=True)
        dump(dest / "scores" / (name + ".json"), results[-1])
    dump(
        dest / "scores.json",
        {
            "samples": samples,
            "rows": results,
            "sec": time.monotonic() - start,
            "peak": torch.cuda.max_memory_reserved() / 2**30,
        },
    )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory")
    p.add_argument("dest")
    p.add_argument("arms", nargs="+")
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--chunk", type=int, default=16)
    p.add_argument("--frames", action="store_true")
    p.add_argument("--endpoints", action="store_true")
    args = p.parse_args()
    which = None
    if args.endpoints:
        which = [s["scene"] for s in json.loads((OUT / "batch/endpoints.json").read_text())]
        if len(which) != 60:
            raise ValueError("Both endpoints required for all 30 clips")
    evaluate(
        args.arms,
        OUT / args.directory,
        OUT / args.dest,
        args.samples,
        panels=args.frames,
        chunk=args.chunk,
        which=which,
    )
