"""Optical replay with only near-surface eligibility varied.

A local background correction, if one existed, is reconstructed from the
original candidate and applied with the same confidence to every arm. Input
track, focal control and learned states are recomputed without labels. Only
after rendering is the unchanged version checked against the saved RGB8.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from src.aperture_renderer import srgb_to_linear
from src.ff_aperture_motion import patch
from src.ff_disparity import RADIUS as CONTROL
from src.ff_quadrature import pupil
from src.ff_query_flow import bidirectional_pairs
from src.ff_query_inference import colors
from src.ff_repeated_posts import Line, overlay, propose_posts, scene_for_posts
from src.ff_step_inference import StepRenderer, refine_support
from src.ff_step_layers import integrate, propose
from src.ff_video_io import dump
from src.ff_video_models import load_raft

from .continuity_inputs import frames, parser
from .cover_eval import read_heads
from .davis import EXAMPLES
from .edge_sequence_score import load_frames
from .motion_replay import Models
from .motion_variants import PRIORS, frame_path, store_arrays
from .overall_real import version_frames
from .stats import read
from .step_real import byte, original, unpack_inputs


def frozen_step(step, j, rgb, c, scene, flow):
    # Match the source benchmark operation order including its quantization
    # at comparison boundaries (see visibility_sequence.process).
    x, d, m = unpack_inputs(rgb, c, j)
    d = d * (step.strength / step.unit)
    exclude = m | (scene.alpha > 0.01)
    if scene.blocker is not None:
        exclude |= scene.blocker[0][None, 3:4] > 0.01
    prop = propose(x, d, exclude, c.radius, step.head, verifier=step.verify)
    if prop is None:
        step.previous = step.current = None
        return
    scores, step.previous = refine_support(prop, flow, d, step.previous, rgb[j])
    step.current = patch(prop, d, scores * prop.learned, step.disk, maximum=step.maximum)


def reference(args, code, p, j):
    if args.series == "real":
        source = SimpleNamespace(
            real=args.real, poles=args.poles, out=args.prior_run, visibility=args.visibility
        )
        return version_frames(source, code, p, j)["latest"]
    src = SimpleNamespace(archive=args.archive, frames=args.previous / "sequence")
    baseline = load_frames(src, code, j, p)["after"]
    with np.load(frame_path(args.visibility / "step-final", code, p, j)) as f:
        return baseline + f["fixed"] if f["active"] else baseline


def compose(scene, ctrl, unit, step, post, raw, j):
    r = ctrl.radius
    t = float(ctrl.amount[j])
    pin = byte(integrate(scene, 0.0, t, unit[:1]))
    np.testing.assert_array_equal(pin, raw[j])
    result = byte(integrate(scene, r, t, unit))
    return overlays(result, r, t, unit, step, post)


def overlays(result, r, t, unit, step, post):
    """Exactly the frozen overlays for any physically rendered candidate."""
    if step is not None and step.current is not None:
        block = step.current
        out = block.paint(unit, r, 1.0 - t)
        source = srgb_to_linear(torch.as_tensor(result[block.roi], device="cuda").float() / 255.0)
        result[block.roi] = colors(torch.lerp(source, out, block.active[..., None]))
    if post is not None:
        layer, layout = post
        result = colors(overlay(result, layer, layout, t, r, unit))
    return result


def uses_steps(args, code, p):
    if args.series == "synth":
        return bool(read(args.visibility / f"step-final/{code}/ready.json")["totals"][p]["active"])
    if code in EXAMPLES:
        return bool(read(args.visibility / f"motion-sites/{code}/ready.json")["totals"][p]["active"])
    return bool(read(args.visibility / f"survey/audit/{code}/summary.json")[p]["frames"])


def posts(args, code, p, ctrl, raw, j):
    # Reuse the actual clip-wide decision recorded in the frozen comparison.
    if args.series != "real":
        return None
    path = args.poles / "series" / code / p / "summary.json"
    if not path.exists():
        return None
    row = read(path)[j]
    if not row["active"]:
        return None
    with np.load(args.poles / f"trace/{code}/{p}/{j:05}.npz") as z:
        guide = z["guide"].astype("f") / 256.0
    layout = propose_posts(raw[j], guide, ctrl.masks[j], [Line(**v) for v in row["lines"]])
    return scene_for_posts(raw[j], layout, ctrl.radius, "cuda"), layout


def plan(args, code, p):
    root = args.out / args.selection / args.series / code
    with np.load(root / (p + ".npz")) as z:
        keys = ("base",) if args.arms == ["local"] else ("base", *args.arms)
        return {k: np.unpackbits(z[k], axis=2).astype(bool) for k in keys}


@torch.no_grad()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    start = time.monotonic()
    nets, raft = Models(), load_raft()
    head = read_heads(args.archive / "models", ["motion_gs"])["motion_gs"][0]
    unit = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    root = args.out / args.render / args.series
    with ThreadPoolExecutor(4) as pool, ThreadPoolExecutor(2) as writer:
        for code in args.clips:
            status = root / code / "ready.json"
            if status.exists():
                assert read(status)["arms"] == args.arms
                continue
            if not (args.out / args.selection / args.series / code / "ready.json").exists():
                if args.available:
                    continue
                raise FileNotFoundError(code)
            labels = {p: plan(args, code, p) for p in PRIORS}
            local = args.arms == ["local"]
            if local:
                # Freeze the original trigger including its whole-frame
                # fallback. Only recalibrate a confirmed motion proposal.
                from src.ff_surface_separation import separate

                changed = {p: d["base"].any((1, 2)) for p, d in labels.items()}
            else:
                changed = {
                    p: np.logical_or.reduce([(d[k] != d["base"]).any((1, 2)) for k in args.arms])
                    for p, d in labels.items()
                }
            flags = {p: {k: 0 for k in args.arms} for p in PRIORS}
            n_active = sum(int(v.sum()) for v in changed.values())
            n_checks = 0
            max_error = 0
            jobs = []
            if n_active:
                rgb, cameras = frames(args, code)
                steps = {
                    p: StepRenderer(args.steps, unit, 0.8 * CONTROL, c.radius, 1.5 * c.radius)
                    for p, c in cameras.items()
                    if changed[p].any() and uses_steps(args, code, p)
                }
                for j, ids, flow in bidirectional_pairs(rgb, *raft):
                    for p, c in cameras.items():
                        if not changed[p][j] and p not in steps:
                            continue
                        choices = labels[p]
                        before = original(rgb, c, j, flow, nets, head, pool)
                        step = steps.get(p)
                        if step is not None:
                            frozen_step(step, j, rgb, c, before, flow)
                        if not changed[p][j]:
                            continue
                        post = posts(args, code, p, c, rgb, j)
                        frozen = compose(before, c, unit, step, post, rgb, j)
                        archived = reference(args, code, p, j)
                        err = cv2.absdiff(frozen, archived)
                        if err.max() > 1 or err.mean() > 0.001:
                            pre = byte(integrate(before, c.radius, float(c.amount[j]), unit))
                            if args.series == "synth":
                                src = SimpleNamespace(archive=args.archive, frames=args.previous / "sequence")
                                other = load_frames(src, code, j, p)["after"]
                            else:
                                src = SimpleNamespace(
                                    real=args.real,
                                    poles=args.poles,
                                    out=args.prior_run,
                                    visibility=args.visibility,
                                )
                                other = version_frames(src, code, p, j)["previous"]
                            raise ValueError(
                                (
                                    code,
                                    p,
                                    j,
                                    int(err.max()),
                                    float(err.mean()),
                                    "before steps",
                                    cv2.absdiff(pre, other).max(),
                                    int(np.any(archived != other, axis=2).sum()),
                                )
                            )
                        max_error = max(max_error, int(err.max()))
                        variants = {"base": frozen}
                        payload = {}
                        for tag in args.arms:
                            if local:
                                assert before.blocker is not None
                                scene = separate(before)
                            else:
                                sel = choices[tag][j]
                                seen = next((k for k in variants if np.array_equal(choices[k][j], sel)), None)
                                scene = None
                                if seen is not None:
                                    variants[tag] = variants[seen]
                                else:
                                    scene = original(rgb, c, j, flow, nets, head, pool, selected=sel)
                            if scene is not None:
                                variants[tag] = compose(scene, c, unit, step, post, rgb, j)
                                n_checks += 1
                            # Maintain exact equality to the released RGB8 on unchanged pixels.
                            new = np.where(variants[tag] == frozen, archived, variants[tag])
                            delta = new - archived
                            flags[p][tag] += int(delta.any())
                            payload[tag] = delta
                        path = frame_path(root, code, p, j)
                        if not path.exists():
                            if len(jobs) >= 3:
                                jobs.pop(0).result()
                            jobs.append(writer.submit(store_arrays, path, payload))
                        else:
                            with np.load(path) as prior:
                                for k, v in payload.items():
                                    np.testing.assert_array_equal(prior[k], v)
            for t in jobs:
                t.result()
            dump(
                status,
                dict(
                    clip=code,
                    frames=25,
                    arms=args.arms,
                    changes=flags,
                    checks=n_checks,
                    archived_checks=n_active,
                    max_archive_error=max_error,
                    pin_max=0 if n_active else None,
                ),
            )
            print(code, flags, n_checks, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--poles", type=Path, required=True)
    cli.add_argument("--render", default="render")
    cli.add_argument("--selection", default="select")
    cli.add_argument("--arms", nargs="+", default=["loose", "forward", "track"])
    cli.add_argument("--available", action="store_true")
    run(cli.parse_args())
