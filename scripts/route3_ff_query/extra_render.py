"""The same track and fixed-focus camera for the two real-video backends.

Use VDA-derived automatic subject support for both depth priors to keep
the depth comparison paired. The DP2-L segmentation is studied separately.
Only the RGB material and controls are opened during inference.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ff_edge_repair import SELECTED, repair_scene
from src.ff_gs_scene import LocalGS
from src.ff_local_occlusion import compose_layers, ownership
from src.ff_occluder_query import recover
from src.ff_query_flow import bidirectional_pairs
from src.ff_query_inference import decode
from src.ff_step_layers import integrate
from src.ff_surface_separation import separate
from src.ff_surface_video import SurfaceVideo, render_byte
from src.ff_video_io import dump
from src.ff_video_priors import focus_curve

from .cover_eval import prepare_tracked
from .davis import rgb_only, scaled
from .edge_control import estimate
from .edge_profile import baseline
from .motion_variants import PRIORS
from .overall_profile import components, series
from .overall_profile import render as original_clip
from .overall_real import parser, put
from .stats import read
from .step_real import byte, original
from .subject_windows import masks

ARMS = ("base", "color", "live", "tent", "without_recovery", "conservative", "exterior")


def controls(root, code, p):
    home = root / "controls"
    path = home / "vda" / code
    selected = read(path / "accepted.json")["selected"]
    with np.load(path / "accepted.npz") as z:
        track = np.unpackbits(z["m"], axis=-1).astype(bool)
    with np.load(home / p / code / "q.npz") as z:
        q = z["q"]
    previous = masks(path)[int(selected["previous"])]
    if track.shape != (25, 720, 1280) or q.shape != track.shape:
        raise ValueError("Control grid changed")
    return ("linked", track, q, focus_curve(q, track)), previous


def supervision_free_arms(raw, c, j, flow, model, pool, session):
    nets, head, _, step, disk = model
    hint = {}
    base, sensor, bank, observations, options = estimate(nets, head, raw, c, j, flow, pool, motion=hint)
    exposed = nets.query(base, sensor, bank)[0]
    cleaned = repair_scene(
        base, exposed, c.masks, c.guide[j], c.anchors[j], c.scale, j, SELECTED, x=sensor, bank=bank
    )
    moving = bool(observations)
    if moving:
        frozen = replace(cleaned, blocker_axes=options["near_axes"])
        state = recover(frozen, *observations)
    else:
        frozen = state = cleaned
    step.observe(j, raw[j], c.guide[j], c.anchors[j], c.masks[j], state, flow)
    revised = separate(state, clear_back=True) if moving else state
    session.observe(
        j,
        flow=flow,
        head=head,
        base=revised,
        guide=c.guide[j],
        original=state,
        scale=c.scale / c.radius,
        anchor=c.anchors[j],
        **hint,
    )
    values = {}
    worst = {}

    def check(tag, z):
        err = cv2.absdiff(z, raw[j])
        worst[tag] = int(err.max())
        if err.max() > 1 or err.mean() > 0.001:
            raise ValueError(("Closed aperture", j, tag, err.max(), err.mean()))

    def output(tag, scene):
        check(tag, byte(integrate(scene, 0.0, 0.0, disk[:1])))
        im = byte(integrate(scene, c.radius, 0.0, disk))
        return step.render(im, c.radius, 1.0)

    def project(tag, loc):
        check(tag, render_byte(loc, disk[:1], 1.0, 0.0))
        im = render_byte(loc, disk, 1.0, c.radius, cull=True)
        return step.render(im, c.radius, 1.0)

    values["base"] = output("base", state)
    values["without_recovery"] = output("without_recovery", frozen) if moving else values["base"]
    values["color"] = output("color", revised) if moving else values["base"]
    values["live"] = project("live", session.scene) if session.scene is not None else values["color"]
    session.scene = None
    # Strong 2D readout, on the same physical surfaces. Match offset
    # and density. Keep learned background steps and post-scan unchanged.
    axes = state.blocker_axes
    if state.blocker is not None and axes is None:
        axes = torch.zeros_like(state.gs[0, :6])

    def tent(disk, radius):
        return decode(
            state,
            0.0,
            disk,
            "push_gated",
            True,
            radius=radius,
            near_mode="push_gated" if state.blocker is not None else None,
            near_axes=axes,
        )

    check("tent", tent(disk[:1], 0.0))
    values["tent"] = step.render(tent(disk, c.radius), c.radius, 1.0)
    if moving and c.blocker:
        broad = original(raw, c, j, flow, nets, head, pool, selected=np.zeros_like(c.masks[j]))
        alt = compose_layers(
            LocalGS.encode(broad, filtered=True),
            LocalGS.encode(state, filtered=True),
            ownership(state, c.masks[j]),
        )
        values["exterior"] = project("exterior", alt)
    else:
        values["exterior"] = values["base"]
    return values, worst, moving


def render_clip(args, code, p, signals, previous, loaded, extra):
    start = time.monotonic()
    home = args.out / "render" / p / code
    marker = home / "record.json"
    if marker.is_file():
        assert read(marker)["arms"] == list(ARMS)
        return
    _, m, q, f = signals
    decoded = rgb_only(code, source=args.source)
    raw, c, *_ = prepare_tracked(args.source, code, *signals, decoded=decoded)
    aux = SurfaceVideo.with_models(extra, scaled(decoded), q, m, guard="ordered")
    nets, head, raft, step, disk = loaded
    step.previous = step.current = None
    step.index = -1
    outputs = {k: [] for k in ARMS}
    hits = []
    closed = {}
    with ThreadPoolExecutor(4) as pool:
        for j, _, flow in bidirectional_pairs(raw, *raft):
            result, pinhole, flag = supervision_free_arms(raw, c, j, flow, loaded, pool, aux)
            hits.append(flag)
            for k, im in result.items():
                outputs[k].append(im)
            for k, v in pinhole.items():
                closed[k] = max(v, closed.get(k, 0))
    step.current = step.previous = None
    for k in ARMS:
        if k != "conservative":
            outputs[k] = np.stack(outputs[k])
    trigger = {}
    raw_unprocessed = outputs["base"]
    outputs["base"], trigger["base"] = series(raw, c, raw_unprocessed, disk)
    for k in ARMS:
        if k in ("base", "conservative"):
            continue
        if np.array_equal(outputs[k], raw_unprocessed):
            outputs[k], trigger[k] = outputs["base"], trigger["base"]
        else:
            outputs[k], trigger[k] = series(raw, c, outputs[k], disk)
    if np.array_equal(m, previous):
        outputs["conservative"], trigger["conservative"] = outputs["base"], trigger["base"]
    else:
        earlier = focus_curve(q, previous)
        _, alt, *_ = prepare_tracked(args.source, code, "conservative", previous, q, earlier, decoded=decoded)
        old = original_clip(raw, alt, loaded)
        outputs["conservative"], trigger["conservative"] = series(raw, alt, old, disk)
    different = {k: int(np.count_nonzero((v != outputs["base"]).any((1, 2, 3)))) for k, v in outputs.items()}
    home.mkdir(exist_ok=True, parents=True)
    from .order_replay import save

    with ThreadPoolExecutor(3) as io:
        jobs = []
        for j in range(25):
            im = outputs["base"][j]
            data = dict(base=im)
            for k, frames in outputs.items():
                if k != "base" and not np.array_equal(frames[j], im):
                    data[k] = frames[j] - im
            jobs.append(io.submit(save, home / f"{j:05}.npz", data))
        for job in jobs:
            job.result()
    dump(
        marker,
        dict(
            clip=code,
            prior=p,
            frames=25,
            samples=32,
            screen=16,
            arms=ARMS,
            source="VDA linked",
            focus=f.tolist(),
            raw_hw=list(decoded[0].shape[:2]),
            closed=closed,
            post=trigger,
            motion=int(sum(hits)),
            mixed=bool(c.blocker and any(hits) and not all(hits)),
            changed=different,
            inserted=len(aux.active),
        ),
    )
    print("render", code, p, different, round(time.monotonic() - start, 1), flush=True)


@torch.inference_mode()
def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    rows = read(args.out / "controls/plan.json")
    assert len(rows) == 40
    if args.mode == "atb":
        generate = baseline(args)
    else:
        loaded, _ = components(args)
        extra = SurfaceVideo.models(args.weights)
    for r in rows[args.start : args.stop]:
        code = r["code"]
        if args.available and not (args.out / "controls/vda" / code / "accepted.json").is_file():
            continue
        for p in args.priors:
            if args.available and not (args.out / "controls" / p / code / "depth.json").is_file():
                continue
            signals, previous = controls(args.out, code, p)
            if args.mode == "ours":
                render_clip(args, code, p, signals, previous, loaded, extra)
                continue
            folder = args.out / "atb" / p / code
            marker = folder / "record.json"
            if marker.is_file():
                continue
            staged = folder
            if args.stage:
                staged = args.out / "later" / p / code
            torch.manual_seed(0)
            frames = generate(code, signals, "ATB")
            if frames.shape != (25, 576, 1024, 3) or frames.dtype != np.uint8:
                raise ValueError("ATB frame format")
            staged.mkdir(exist_ok=True, parents=True)
            for j, im in enumerate(frames):
                put(staged / f"{j:05}.png", im)
            dump(
                staged / "record.json",
                dict(
                    clip=code,
                    prior=p,
                    frames=25,
                    screen=16,
                    source="VDA linked",
                    focus=signals[-1].tolist(),
                    window=4,
                    decode=2,
                    overlap=2,
                ),
            )
            if args.stage:
                if folder.exists():
                    raise FileExistsError(folder)
                folder.parent.mkdir(exist_ok=True, parents=True)
                staged.rename(folder)
            print("ATB", code, p, flush=True)


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("mode", choices=("ours", "atb"))
    cli.add_argument("--weights", type=Path, required=True)
    cli.add_argument("--priors", choices=PRIORS, nargs="+", default=PRIORS)
    cli.add_argument("--start", type=int, default=0)
    cli.add_argument("--stop", type=int, default=40)
    cli.add_argument("--available", action="store_true")
    cli.add_argument(
        "--stage", action="store_true", help="Publish a complete later clip by a same-volume rename"
    )
    run(cli.parse_args())
