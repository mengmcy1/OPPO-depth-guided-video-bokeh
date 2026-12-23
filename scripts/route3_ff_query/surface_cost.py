"""Timed 25-frame given-input evaluation of local ordered surfaces.

Run on one explicit idle card. The two branches use the same decoded-frame,
aperture, spatial repair and post-scan conventions as overall_profile.
No cached scene, role map, optical flow or render is used as an input.
Only after timing do we compare the RGB8 images to the evaluation artifacts.
"""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

from src.ff_query_flow import bidirectional_pairs
from src.ff_step_layers import integrate
from src.ff_surface_separation import separate
from src.ff_surface_video import SurfaceVideo, render_byte
from src.ff_video_io import dump

from .cover_eval import prepare_tracked
from .davis import rgb_only
from .edge_profile import exclusive, memory_probe
from .motion_variants import frame_path
from .overall_operators import Count
from .overall_profile import POST, N, components, now, render, schedule, series
from .overall_real import control, parser, version_frames
from .stats import read
from .step_real import byte, original


def local(raw, c, models, session, *, compact=True, diagnostics=None):
    nets, head, flow, step, disk = models
    step.previous = step.current = None
    step.index = -1
    out = []
    with ThreadPoolExecutor(4) as pool:
        for j, _, ff in bidirectional_pairs(raw, *flow):
            motion = {}
            state = original(raw, c, j, ff, nets, head, pool, motion=motion)
            step.observe(j, raw[j], c.guide[j], c.anchors[j], c.masks[j], state, ff)
            updated = separate(state, clear_back=True) if state.blocker_axes is not None else state
            session.observe(
                j,
                flow=ff,
                head=head,
                base=updated,
                guide=c.guide[j],
                original=state,
                scale=c.scale / c.radius,
                anchor=c.anchors[j],
                **motion,
            )
            if session.scene is not None:
                frame = render_byte(session.scene, disk, 1.0, c.radius, cull=compact)
                if diagnostics is not None:
                    check = render_byte(session.scene, disk, 1.0, c.radius, cull=False)
                    diff = cv2.absdiff(check, frame)
                    diagnostics.append(
                        dict(index=j, changed=int(np.count_nonzero(diff)), worst=int(diff.max()))
                    )
                session.scene = None
            else:
                frame = byte(integrate(updated, c.radius, 0.0, disk))
            out.append(step.render(frame, c.radius, 1.0))
            del updated, state, motion
    step.current = step.previous = None
    return np.stack(out)


def examine(args, output, prior, code, arm):
    delta = []
    selected = []
    deployed = args.mode == "verify"
    folder = "deploy" if deployed else args.guard_mode
    if deployed and args.guard_mode != "ordered":
        raise ValueError("Verify the paired deployed guard only")
    if not (args.root / folder / "real" / code / "ready.json").is_file():
        raise FileNotFoundError("Missing full reference for " + code)
    for j in range(N):
        z = version_frames(args, code, prior, j)["latest"]
        path = frame_path(args.root / folder / "real", code, prior, j)
        if arm != "base" and path.is_file():
            with np.load(path) as v:
                z = z + v["live" if deployed else "clear"]
                if "selection" in v:
                    selected.append(j)
        delta.append(cv2.absdiff(output[j], z))
    diff = np.stack(delta)
    return dict(
        maximum=int(diff.max()),
        mean=float(diff.mean()),
        examples=int((diff > 0).any((1, 2, 3)).sum()),
        over_one=int((diff > 1).sum()),
        changed=int((diff > 0).sum()),
        active=selected,
    )


def infer(args, code, signals, models, aux, arm):
    t0 = now()
    inp = rgb_only(code, source=args.source)
    raw, c, *_ = prepare_tracked(args.source, code, *signals, decoded=inp)
    session = None
    if aux is not None:
        video = np.stack([cv2.resize(x, (1280, 720), interpolation=cv2.INTER_AREA)[:, :, ::-1] for x in inp])
    t1 = now()
    if aux is not None:
        session = SurfaceVideo.with_models(aux, video, signals[2], signals[1], guard=args.guard_mode)
        images = local(raw, c, models, session, compact=arm != "dense")
    else:
        images = render(raw, c, models)
    t2 = now()
    outputs, posts = series(raw, c, images, models[-1])
    t3 = now()
    if posts != (N if code == POST else 0):
        raise ValueError((code, posts))
    return outputs, dict(
        input_s=t1 - t0,
        base_s=t2 - t1,
        scan_s=t3 - t2,
        core_s=t3 - t1,
        total_s=t3 - t0,
        raw_hw=list(inp[0].shape[:2]),
        control_hw=list(signals[2].shape[1:]),
        produced_hw=list(outputs.shape[1:3]),
        posts=posts,
        active=session.active if session else [],
    )


def matched(args, models):
    """Separate replay conventions from device arithmetic and culling errors."""
    aux = SurfaceVideo.models(args.weights)
    for p, code in [("dpL", "libby"), ("vda", POST)]:
        dest = args.root / "cost" / args.guard_mode / "matched" / f"{code}-{p}.json"
        if dest.is_file():
            continue
        signals = control(args, code, p)
        inp = rgb_only(code, source=args.source)
        raw, c, *_ = prepare_tracked(args.source, code, *signals, decoded=inp)
        video = np.stack([cv2.resize(x, (1280, 720), interpolation=cv2.INTER_AREA)[:, :, ::-1] for x in inp])
        session = SurfaceVideo.with_models(aux, video, signals[2], signals[1], guard=args.guard_mode)
        original_y = session.context
        with np.load(args.context / "transfer/temporal/real" / code / (p + ".npz")) as z:
            saved = torch.from_numpy(z["y"])
        stats = dict(
            context_different=int(torch.count_nonzero(saved != original_y)),
            context_max=float((saved - original_y).abs().max()),
        )
        for k, y in (("live", original_y), ("archived", saved)):
            session.initialize(aux[1], y, True, args.guard_mode)
            diagnostic = []
            images = local(raw, c, models, session, diagnostics=diagnostic)
            out, _ = series(raw, c, images, models[-1])
            report = examine(args, out, p, code, "compact")
            report["dense_worst"] = max((z["worst"] for z in diagnostic), default=0)
            report["dense_changed"] = sum(z["changed"] for z in diagnostic)
            if k == "live":
                first = out
            else:
                delta = cv2.absdiff(out, first)
                stats.update(hw_worst=int(delta.max()), hw_mae=float(delta.mean()))
            stats[k] = report
            print(code, k, report, flush=True)
        dump(dest, stats)


def evaluate(args, loaded, modules, gpu, p, code, arm, rep, operators=False):
    dest = (
        args.root
        / "cost"
        / args.guard_mode
        / ("operators" if operators else "timing")
        / f"{arm}-{p}-{code}-{rep}.json"
    )
    if dest.exists():
        assert read(dest)["gpu"] == gpu
        return
    exclusive(gpu)
    torch.manual_seed(0)
    signals = control(args, code, p)
    networks = dict(modules)
    aux = None
    if arm != "base":
        aux = SurfaceVideo.models(args.weights)
        networks.update(order=aux[0], surface=aux[1])
    now()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    if operators:
        counter = FlopCounterMode(display=False)
        tracker = Count(networks)
        with counter:
            images, stat = infer(args, code, signals, loaded, aux, arm)
        report = tracker.close(counter)
    else:
        with memory_probe(gpu) as samples:
            images, stat = infer(args, code, signals, loaded, aux, arm)
        report = dict(
            **stat,
            allocated=torch.cuda.max_memory_allocated() / 2**30,
            reserved=torch.cuda.max_memory_reserved() / 2**30,
            sampled=max(samples) / 1024,
        )
    exclusive(gpu)
    diff = examine(args, images, p, code, arm)
    report.update(
        device=torch.cuda.get_device_name(),
        gpu=gpu,
        frames=N,
        prior=p,
        clip=code,
        arm=arm,
        repeat=rep,
        vs_archive=diff,
        active_frames=len(stat["active"]),
        same_support=stat["active"] == diff["active"],
    )
    print(
        code,
        p,
        arm,
        rep,
        round(stat["total_s"], 2),
        len(stat["active"]),
        report["same_support"],
        {k: v for k, v in diff.items() if k != "active"},
        flush=True,
    )
    if arm == "base" and (diff["maximum"] > 1 or diff["mean"] > 0.001):
        raise ValueError("Reference drift")
    if rep >= 0:
        dump(dest, report)


@torch.inference_mode()
def main(args):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    assert gpu.isdecimal() and os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    exclusive(gpu)
    loaded, modules = components(args)
    if args.mode == "verify":
        aux = SurfaceVideo.models(args.weights)
        for p, code in schedule():
            dest = args.root / "cost" / args.guard_mode / "verified" / f"{p}-{code}.json"
            if dest.is_file():
                continue
            output, stats = infer(args, code, control(args, code, p), loaded, aux, "compact")
            diff = examine(args, output, p, code, "compact")
            same = stats["active"] == diff.pop("active")
            print(p, code, diff, same, flush=True)
            if not same or diff["maximum"] > 1 or diff["mean"] > 0.001:
                raise ValueError("Deployed replay drift")
            dump(dest, dict(**diff, device=gpu, matched_support=same, frames=N))
        return
    if args.mode == "matched":
        if args.context is None:
            raise ValueError("Specify the saved context directory")
        return matched(args, loaded)
    if args.mode == "operators":
        for p, code in [("vda", "goat"), ("dpL", "libby"), ("dpL", POST)]:
            for arm in args.arms:
                evaluate(args, loaded, modules, gpu, p, code, arm, 0, True)
        return
    for rep in [-1] if args.mode == "warm" else [-1, 0, 1]:
        cases = [("dpL", "libby"), ("vda", POST)] if rep < 0 else schedule()[:: 1 if rep == 0 else -1]
        for i, (p, code) in enumerate(cases):
            for arm in args.arms if i % 2 == 0 else args.arms[::-1]:
                evaluate(args, loaded, modules, gpu, p, code, arm, rep)


if __name__ == "__main__":
    p = parser()
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--weights", required=True, type=Path)
    p.add_argument("--context", type=Path)
    p.add_argument("--mode", choices=["warm", "time", "operators", "matched", "verify"], default="time")
    p.add_argument("--arms", choices=["base", "compact", "dense"], nargs="+", default=["base", "compact"])
    p.add_argument("--guard-mode", choices=["vacant", "ordered"], default="ordered")
    main(p.parse_args())
