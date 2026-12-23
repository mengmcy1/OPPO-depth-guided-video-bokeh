"""Aperture rendering with conditional ordered surfaces in the original camera.

Only the RGB-derived support and previously predicted frame controls take
part in reconstruction. The archive supplies an exact delta reference at
the last step. Thin posts and discontinuity overlays use the same frozen
decisions as the reference. No target image is opened.
"""

import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from src.ff_context_gs import (
    changed_area,
    evidence_gate,
    insert,
    qualify,
    unclaimed,
    validate_depth,
)
from src.ff_disparity import RADIUS as CONTROL
from src.ff_order_context import guidance
from src.ff_quadrature import pupil
from src.ff_query_flow import bidirectional_pairs
from src.ff_query_inference import restore
from src.ff_signed_layers import OrderedGaussians, optical
from src.ff_signed_observations import measurements
from src.ff_step_inference import StepRenderer
from src.ff_surface_separation import separate
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .continuity_inputs import frames, parser
from .continuity_render import (
    compose,
    frozen_step,
    overlays,
    posts,
    reference,
    uses_steps,
)
from .cover_eval import read_heads
from .motion_replay import Models
from .motion_variants import PRIORS, frame_path
from .order_replay import controls, inputs, save, surfaces
from .signed_render import byte, fields
from .stats import read
from .step_real import original


def source(args, code):
    if not args.dynamic:
        return frames(args, code)
    parent = args.dev / "dev" / code
    return inputs(parent), {p: controls(parent, p) for p in PRIORS}


def maps(args, code):
    root = (
        (args.context / "roles" / args.order)
        if args.dynamic
        else (args.context / "transfer" / args.order / args.series)
    )
    values = {}
    for p in PRIORS:
        with np.load(root / code / (p + ".npz")) as file:
            value = torch.as_tensor(file["y"].astype("f"), device="cuda")
        if value.shape != (25, 4, 144, 256):
            raise ValueError(code)
        values[p] = value
    return values


def replayed(args, code, p, j):
    if not args.dynamic:
        return {"native": reference(args, code, p, j)}
    with np.load(frame_path(args.dev / "replay", code, p, j)) as f:
        return {k: f[k] for k in ("hold", "pull")}


def unchanged_field(before):
    n, gap = surfaces(before)
    fg = (before.alpha[0, 0].clamp(0, 1) * 255).round().byte().cpu().numpy()
    return np.stack((n, fg, np.zeros_like(fg), gap, np.zeros_like(fg)))


def predict(model, head, rgb, c, j, flow, context):
    cue = evidence_gate(context, rgb.shape[1:3])
    if cue is None:
        return None, None
    sensor = measurements(head, rgb, c, j, flow)
    hint = guidance(context, rgb.shape[1:3], depth=False)
    ordered = model(sensor, order_hint=hint)
    weight = qualify(cue, ordered)
    if weight is None:
        return None, None
    return ordered, weight


def calibrated_rgb(state, disk, radius, amount, scale):
    value, _ = optical(state, disk * radius, 1.0 - amount, prefilter_scale=scale)
    return byte(value)


def same_scene_images(state, disk, camera, rgb, j, patch, post, keys):
    # A color-only change must also be visible outside the insertion ROI.
    frames = {}
    for key in keys:
        amount = 0.0 if key == "hold" else float(camera.amount[j])
        ctrl = SimpleNamespace(radius=camera.radius, amount={j: amount})
        frames[key] = compose(state, ctrl, disk, patch, post, rgb, j)
    return frames


def reuse_without_additions(args, code, destination):
    """An order-only change is exactly inert if no surface was admitted."""
    if args.scope != "ordered":
        return False
    src = (args.out / "native" / "vacant" if args.dynamic else args.out / "vacant" / args.series) / code
    marker = src / destination.name
    if not marker.is_file():
        return False
    prev = read(marker)
    if (prev["order"], prev["run"], prev["scope"], "clear" in prev["arms"]) != (
        args.order,
        args.run,
        "vacant",
        args.clear_color,
    ):
        return False
    paths = list(src.glob("*.npz"))
    for f in paths:
        with np.load(f) as z:
            if "selection" in z:
                return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    for f in paths:
        dst = destination.parent / f.name
        if dst.exists():
            if dst.read_bytes() != f.read_bytes():
                raise FileExistsError(dst)
        else:
            with f.open("rb") as r, dst.open("xb") as w:
                shutil.copyfileobj(r, w)
    prev.update(scope="ordered", reused="vacant", checks=0)
    dump(destination, prev)
    return True


def augmented(state, gate, proposal, backing, camera, disk, scale, patch, post, rgb, j, *, ordered):
    merged = insert(state, proposal, gate, camera.scale / camera.radius, ordered=ordered)
    if ordered:
        d = merged.disparity
        if ((d[1:] > d[:-1] + 1.0e-5) & (gate > 0)).any():
            raise ValueError("Reversed order on new support")
    pin, _ = optical(merged, disk[:1] * 0, 0.0)
    delta = cv2.absdiff(byte(pin), rgb[j])
    if delta.max() > 1 or delta.mean() > 0.001:
        raise ValueError(("central aperture", j, int(delta.max()), float(delta.mean())))
    region = changed_area(gate, camera.radius)[0, 0].cpu().numpy()
    rendered = {}
    result = {}
    for lens in backing:
        amount = 0.0 if lens == "hold" else float(camera.amount[j])
        if amount not in rendered:
            im = calibrated_rgb(merged, disk, camera.radius, amount, scale)
            rendered[amount] = overlays(im, camera.radius, amount, disk, patch, post)
        result[lens] = np.where(region[..., None], rendered[amount], backing[lens])
    return result, fields(merged), int(delta.max())


@torch.inference_mode()
def run(args):
    start = time.monotonic()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    if args.dynamic and args.series != "synth":
        raise ValueError("Dynamic is a synthetic suite")
    model = restore(OrderedGaussians(), args.out / "weights" / args.run / "ema.pt")
    nets, raft = Models(), load_raft()
    head = read_heads(args.archive / "models", ["motion_gs"])["motion_gs"][0]
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    # Match the original prefilter's nominal radius for the optimized K32 pupil.
    scale = 1.35 / float((disk.square().sum(1).mean() * 2).sqrt())
    root = args.out / "native" / args.render if args.dynamic else args.out / args.render / args.series
    arms = ["insert", "clear"] if args.clear_color else ["insert"]
    with ThreadPoolExecutor(4) as pool, ThreadPoolExecutor(2) as io:
        for code in args.clips:
            marker = root / code / ("done.json" if args.dynamic else "ready.json")
            if marker.exists():
                prev = read(marker)
                assert (prev["order"], prev["run"], prev["scope"]) == (args.order, args.run, args.scope)
                assert prev["arms"] == arms
                continue
            if reuse_without_additions(args, code, marker):
                continue
            obs = maps(args, code)
            flags = {p: [evidence_gate(x[None], (144, 256)) is not None for x in v] for p, v in obs.items()}
            if args.clear_color and not args.dynamic:
                for p in PRIORS:
                    with np.load(args.line_cache / "select" / args.series / code / (p + ".npz")) as z:
                        flags[p] = np.logical_or(flags[p], z["base"].any((1, 2))).tolist()
            count = {p: {arm: 0 for arm in arms} for p in PRIORS}
            pixel_count = {p: 0 for p in PRIORS}
            worst = 0
            checks = 0
            work = []
            if args.dynamic or any(any(v) for v in flags.values()):
                rgb, cameras = source(args, code)
                step = {
                    p: StepRenderer(args.steps, disk, 0.8 * CONTROL, c.radius, 1.5 * c.radius)
                    for p, c in cameras.items()
                    if args.dynamic or (any(flags[p]) and uses_steps(args, code, p))
                }
                for j, _, flow in bidirectional_pairs(rgb, *raft):
                    for p, c in cameras.items():
                        if not (flags[p][j] or args.dynamic or p in step):
                            continue
                        before = original(rgb, c, j, flow, nets, head, pool)
                        patch = step.get(p)
                        if patch is not None:
                            frozen_step(patch, j, rgb, c, before, flow)
                        if not (flags[p][j] or args.dynamic):
                            continue
                        obj, gate = predict(model, head, rgb, c, j, flow, obs[p][j : j + 1])
                        if gate is not None and args.scope in ("depth", "vacant", "ordered"):
                            gate = validate_depth(gate, c.guide[j])
                        if gate is not None and args.scope in ("vacant", "ordered"):
                            gate = unclaimed(gate, before)
                        recolor = args.clear_color and before.blocker_axes is not None
                        if gate is None and not args.dynamic and not recolor:
                            continue
                        baseline = replayed(args, code, p, j)
                        results = dict(baseline)
                        item = {}
                        post = posts(args, code, p, c, rgb, j)
                        if gate is not None:
                            pixel_count[p] += int((gate > 0.5).sum())
                            checks += 1
                            results, item["field"], error = augmented(
                                before,
                                gate,
                                obj,
                                baseline,
                                c,
                                disk,
                                scale,
                                patch,
                                post,
                                rgb,
                                j,
                                ordered=args.scope == "ordered",
                            )
                            worst = max(worst, error)
                            item["selection"] = (gate[0, 0] * 255).round().byte().cpu().numpy()
                            count[p]["insert"] += int(
                                any(not np.array_equal(results[k], baseline[k]) for k in results)
                            )
                        if args.clear_color:
                            final = results
                            if recolor:
                                changed = separate(before, clear_back=True)
                                final = same_scene_images(changed, disk, c, rgb, j, patch, post, baseline)
                                checks += 1
                                if gate is not None:
                                    final, _, error = augmented(
                                        changed,
                                        gate,
                                        obj,
                                        final,
                                        c,
                                        disk,
                                        scale,
                                        patch,
                                        post,
                                        rgb,
                                        j,
                                        ordered=args.scope == "ordered",
                                    )
                                    worst = max(worst, error)
                                    checks += 1
                            count[p]["clear"] += int(
                                any(not np.array_equal(final[k], baseline[k]) for k in final)
                            )
                            if args.dynamic:
                                item.update(
                                    clear_hold=final["hold"], clear_pull=final["pull"] - final["hold"]
                                )
                            else:
                                item["clear"] = final["native"] - baseline["native"]
                        if args.dynamic:
                            if "field" not in item:
                                item["field"] = unchanged_field(before)
                            item.update(
                                adaptive_hold=results["hold"], adaptive_pull=results["pull"] - results["hold"]
                            )
                        else:
                            item["insert"] = results["native"] - baseline["native"]
                        if len(work) >= 4:
                            work.pop(0).result()
                        work.append(io.submit(save, frame_path(root, code, p, j), item))
            for future in work:
                future.result()
            dump(
                marker,
                dict(
                    clip=code,
                    run=args.run,
                    order=args.order,
                    scope=args.scope,
                    frames=25,
                    n=25,
                    changes=count,
                    active_area=pixel_count,
                    arms=arms,
                    priors=list(PRIORS),
                    pupil=32,
                    pin_max=worst,
                    checks=checks,
                ),
            )
            print(code, count, pixel_count, checks, worst, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    cli = parser()
    for name in ("context", "dev", "poles"):
        cli.add_argument("--" + name, required=True, type=Path)
    cli.add_argument("--order", default="temporal")
    cli.add_argument("--run", default="joint")
    cli.add_argument("--dynamic", action="store_true")
    cli.add_argument("--render", default="insert")
    cli.add_argument("--scope", choices=["all", "depth", "vacant", "ordered"], default="all")
    cli.add_argument("--clear-color", action="store_true")
    cli.add_argument("--line-cache", type=Path)
    args = cli.parse_args()
    if args.clear_color and not args.dynamic and args.line_cache is None:
        cli.error("The paired color arm also requires the original trigger archive")
    run(args)
