"""Shared inference steps for the motion Query and the original rack-focus scripts."""

from dataclasses import replace

import cv2
import numpy as np
import torch

from .ff_alpha import distance
from .ff_disparity import RADIUS as CONTROL_STRENGTH
from .ff_optical_gs import Layers
from .ff_query_surfaces import render
from .ff_rack import display, split_image

SIZE = (1024, 576)
# The original unit aperture is 8 px on the 1280-wide control grid.
RADIUS = 8.0 * SIZE[0] / 1280


def working_size(shape):
    """Width and height the scenes are built at, for a picture of this height and width. Upright pictures stay upright."""
    return SIZE if shape[1] >= shape[0] else SIZE[::-1]


def resize(x):
    return cv2.resize(x, working_size(x.shape), interpolation=cv2.INTER_AREA)


def colors(x):
    return (display(x) * 255 + 0.5).byte().cpu().numpy()


def restore(net, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    net.load_state_dict(state, strict=True)
    return net.eval().to("cuda", memory_format=torch.channels_last)


def predict(net, bgr, mask, q, anchor, strength, *, flat_radius=None, blocker=None):
    """No destination plane or aperture involved in reconstruction."""
    raw = (
        torch.as_tensor(np.ascontiguousarray(bgr[:, :, ::-1]), device="cuda").float().permute(2, 0, 1)[None]
        / 255.0
    )
    dist = torch.as_tensor(distance(mask), device="cuda")[None, None].clamp(-120, 120)
    if flat_radius is None:
        value = torch.as_tensor(q, device="cuda", dtype=torch.float32)[None, None]
        signed = strength * (value - anchor)
    else:
        signed = torch.zeros_like(dist)
    scene = split_image(net, raw, dist, signed, anchor, strength, extend=False)
    if blocker is not None:
        from src.ff_rack_near import add_near

        if flat_radius is not None:
            raise ValueError("Cannot infer occlusion order from a flat portrait")
        track = torch.as_tensor(mask, device="cuda").float()[None, None]
        scene = add_near(scene, blocker, raw, track, signed)
    if flat_radius is not None:
        scene = scene._replace(gap=torch.full_like(scene.gap, flat_radius))
    return scene


def filtered(layers, amount, disk, radius=RADIUS):
    from src.ff_pupil import prefilter

    def smooth(v, idx):
        r = radius * (layers.d[0, idx] + amount - 1)
        return prefilter(v[0].permute(1, 2, 0), r, len(disk), 1.35).permute(2, 0, 1)[None]

    rgba = smooth(torch.cat([layers.fg, layers.alpha], 1), 0)
    top = layers.blocker
    if top is not None:
        color, depth = top
        filt = prefilter(color.permute(1, 2, 0), radius * (depth + amount - 1), len(disk), 1.35)
        top = (filt.permute(2, 0, 1), depth)
    return replace(layers, fg=rgba[:, :3], alpha=rgba[:, 3:], bg=smooth(layers.bg, 1), blocker=top)


def layers(scene, radius=RADIUS):
    a = scene.foreground.permute(2, 0, 1)[None]
    d = torch.stack([torch.ones_like(scene.gap), 1 - scene.gap / radius])[None]
    gs = d.new_zeros(1, 12, *d.shape[-2:])
    gs[:, 5::6] = -1.0
    top = None
    if scene.blocker is not None:
        top = (scene.blocker.rgba.permute(2, 0, 1), 1 + scene.blocker.lead / radius)
    return Layers(
        a[:, :3], scene.backing.permute(2, 0, 1)[None], a[:, 3:4], d, gs, torch.zeros_like(d), top
    )


def decode(out, amount, disk, method, filtered_output, radius=RADIUS, *, near_mode=None, near_axes=None):
    active = filtered(out, amount, disk, radius=radius) if filtered_output else out
    cmd = out.d.new_tensor([[1.0 - amount, radius]])
    im = render(active, cmd, disk, base_mode=method, chunk=8, near_mode=near_mode, near_axes=near_axes)
    if not torch.isfinite(im).all():
        raise FloatingPointError("invalid radiance")
    return colors(im[0].permute(1, 2, 0))


def motion_scenes(
    rgb, disparity, masks, profile, anchors, *,
    motion_weights, plate_weights, near_weights, raft_checkpoint, reuse=False, compact=False, cover_weights=None,
    repair_edges=False, step_renderer=None, separate_occluder=False, surface_video=None, exterior_only=False,
    steady_near=None, repair_borders=True, refine=False, contour_weights=None, amounts=None,
    keep_background=False, update_weights=None, relief_weights=None, relief_source="net", relief_amount=None,
    focus=None, own_motion=None,
):
    """Yield one predicted Layers object per frame, independent of the requested lens settings.

    Cross-frame observations use RGB flow and the original disparity. Plate
    separation uses the calibrated profile. Load each network once per clip.
    Optional cover weights select the experimental near surface and retrieve
    measured colours behind it. Uncertain frames retain the original camera.
    Edge repair reassigns mistaken foreground within that same local scene.
    Border repair (on by default) runs last. It cleans the backing colours and
    the depth steps of each finished scene. See ff_layer_repair. It does not
    touch the separate scene of surface_video.
    refine corrects two mistakes about which surface a pixel belongs to: the
    subject's own rim read as an occluder (ff_rack_near), and background that the
    mask swallowed (ff_motion_ownership). It also carries retrieved backgrounds
    over to the light of the frame, for shadows that travel with the subject.
    contour_weights revises both surfaces at the silhouette together (ff_contour),
    after the border repair. It needs amounts, the focus pull per frame, because the
    subject stays on one plane while the focus is on it.
    keep_background hands the Query two more candidates per pixel, from background
    Gaussians kept over the whole clip (ff_background_store).
    update_weights corrects opacity and the scenery behind the rim of each finished
    scene from up to twelve frames around it (ff_update, ff_layer_motion). It needs refine.
    relief_weights gives the subject its own depth in the end (ff_relief). The lens then has
    to focus on a part of it. focus (ff_focus.Focus) reads that depth from each finished scene.
    relief_source is net, the network's own version of the relief in the depth prior, or prior, that relief
    as it is. relief_amount shortens it, by default to MODEST for the network and not at all for the prior.
    own_motion, a dictionary with ratio (ff_own_motion.ratios), lets a subject that moves as one piece
    take its relief from that motion. Its verdict on the clip is written back into it as log.
    """
    from .ff_exposure_query import ExposureQuery
    from .ff_near import NearLayer
    from .ff_query_flow import stream_banks
    from .ff_query_observations import sensor_channels
    from .ff_shutter import ShutterPlate
    from .ff_video_models import load_raft

    if (separate_occluder or surface_video is not None) and cover_weights is None:
        raise ValueError("Occluder color separation needs motion cover weights")
    if contour_weights is not None and (amounts is None or not (refine and repair_borders)):
        raise ValueError("The contour network was trained behind the refined and repaired scene, and needs the focus pull")
    if update_weights is not None and not (refine and repair_borders):
        raise ValueError("The update network was trained behind the refined and repaired scene")
    query = restore(ExposureQuery(), motion_weights)
    query.match_exposure = refine
    plate = restore(ShutterPlate(), plate_weights)
    blocker = restore(NearLayer(), near_weights) if near_weights is not None else None
    if blocker is not None:
        blocker.skip_own_rim = refine
    contour = None
    if contour_weights is not None:
        from .ff_contour import load_contour, video_scene
        from .ff_relief import scale_cues

        contour = load_contour(contour_weights).net
    update = None
    if update_weights is not None:
        from .ff_layer_motion import update_moving
        from .ff_update import load_update

        update = load_update(update_weights)
    relief = None
    if relief_weights is not None:
        from .ff_relief import MODEST, ReliefNet, Steady, apply as raise_front, measured, predict as predict_relief

        relief = restore(ReliefNet(), relief_weights)
        if relief_source not in ("net", "prior"):
            raise ValueError(relief_source)
        if relief_amount is None:
            relief_amount = MODEST if relief_source == "net" else 1.0
    cover = None
    if cover_weights is not None:
        from .ff_motion_cover import MotionCover, proposal, sensor_inputs
        from .ff_occluder_query import recover, retrieve
        from .ff_rack_near import block

        cover = restore(MotionCover(), cover_weights)
    raft, transform = load_raft(raft_checkpoint)
    steady = Steady((raft, transform)) if relief is not None else None
    if own_motion is not None and relief is None:
        raise ValueError("Relief from the subject's motion needs the lens with relief")

    z = np.stack([resize(v) for v in disparity])
    mask = np.stack(
        [cv2.resize(v.astype("uint8"), working_size(v.shape), interpolation=cv2.INTER_NEAREST_EXACT) > 0 for v in masks]
    )
    solved = None
    if own_motion is not None:
        from .ff_alpha import distance
        from .ff_own_motion import OwnMotion

        def singles(j):
            field = torch.as_tensor(distance(mask[j]).clip(-120, 120), device="cuda").float()
            signed = 0.8 * CONTROL_STRENGTH * (torch.as_tensor(resize(profile[j].astype("f") / 255.0), device="cuda")[None, None].float() - float(anchors[j]))
            return measured(signed, field[None, None], RADIUS)[2][0, 0], field

        solved = OwnMotion(rgb, singles, own_motion["ratio"], (raft, transform), RADIUS, **own_motion.get("options", {}))
        own_motion["log"] = solved.log()
    store = None
    if keep_background:
        from .ff_background_store import BackgroundStore

        store = BackgroundStore(rgb, z.astype("f") / 255, mask, raft, transform)
    scheduled, flow_source = None, None
    if steady_near is not None:
        from .ff_switch_surface import apply, scan

        scheduled, flow_source = scan(rgb, profile, mask, anchors, cover, raft, transform, RADIUS,
                                      steady_near, reuse=reuse or compact)
    for j, bank, *fields in stream_banks(
        rgb, z.astype("f") / 255, mask, raft, transform, reuse=reuse, compact=compact,
        with_flow=cover is not None or step_renderer is not None or refine, flow_source=flow_source,
    ):
        x = rgb[j]
        # The other modules pair the candidates with their source frames and take the retrieved ones only.
        offered = bank if store is None else torch.cat([bank, store.candidates(j, bank)], 1)
        guide = resize(profile[j].astype("f") / 255.0)
        item = None
        if cover is not None:
            flow = fields[0]
            sensor, alignment = sensor_inputs(rgb, mask, guide, anchors[j], RADIUS, j, flow)
            # The local surface branch also needs the unthresholded motion
            # estimate when the original detector decides to abstain.
            prediction = cover(sensor) if surface_video is not None else None
            item = proposal(cover, sensor, alignment, mask[j], prediction=prediction)
        ref = predict(
            plate, x[:, :, ::-1].copy(), mask[j], guide, float(anchors[j]),
            0.8 * CONTROL_STRENGTH, blocker=blocker if item is None else None,
        )
        sensors = np.concatenate(sensor_channels(x, mask[j], z[j]), axis=2)
        signal = torch.as_tensor(sensors, device="cuda").permute(2, 0, 1)[None]
        if item is not None:
            pred, _, opacity, lead = item
            ref = block(ref, opacity, lead * RADIUS, inferred=pred.behind)
        base = layers(ref)
        current = query(base, signal, offered)[0]
        if repair_edges:
            from .ff_edge_repair import SELECTED, repair_scene

            current = repair_scene(base, current, mask, guide, anchors[j], RADIUS, j, SELECTED,
                                   x=signal, bank=bank)
        if item is not None:
            reverse = torch.as_tensor(np.stack([v[1] for v in flow]), device="cuda").permute(0, 3, 1, 2)
            combined = recover(current, *retrieve(*alignment, reverse, opacity))
            current = replace(combined, blocker_axes=pred.axes[0])
        if scheduled is not None and scheduled[j]:
            current = apply(current, scheduled[j], RADIUS)
        if step_renderer is not None:
            step_renderer.observe(j, x, guide, anchors[j], mask[j], current, fields[0])
        original_scene = current
        if separate_occluder and item is not None:
            # Freeze step placement and the original fallback choice. This
            # color decomposition is shared by all subsequent lens settings.
            from .ff_surface_separation import separate

            clear = exterior_only or (surface_video is not None and
                                      surface_video.guard in ("vacant", "ordered", "front"))
            current = separate(current, clear_back=clear)
        if surface_video is not None:
            surface_video.observe(j, sensor, alignment, flow, cover, prediction, current,
                                  guide=guide, original=original_scene, anchor=anchors[j])
        if repair_borders:
            from .ff_alpha import distance
            from .ff_layer_repair import repair_layers

            field = torch.as_tensor(distance(mask[j]).clip(-120, 120), device=current.alpha.device)[None, None]
            if refine:
                from .ff_motion_ownership import give_back, neighbours
                from .ff_query_flow import source_indices

                near = neighbours(rgb, mask, source_indices(j, len(rgb)), fields[0])
                signed = 0.8 * CONTROL_STRENGTH * (torch.as_tensor(guide, device="cuda")[None, None].float() - float(anchors[j]))
                current = give_back(current, field.float(), bank, *near, signed)[0]
            current = repair_layers(current, field.float(), RADIUS, bank)
            if contour is not None:
                shown = torch.as_tensor(x.copy(), device="cuda").permute(2, 0, 1)[None].float() / 255
                current = video_scene(contour, current, shown, signed, field.float(), scale_cues(signed, field.float(), RADIUS),
                                      bank, RADIUS, 1.0 - float(amounts[j]))
            if update is not None:
                current = update_moving(update, current, rgb, mask, j, signed, field, (raft, transform), RADIUS)[0]
        if relief is not None:
            from .ff_alpha import distance

            field = torch.as_tensor(distance(mask[j]).clip(-120, 120), device="cuda")[None, None].float()
            signed = 0.8 * CONTROL_STRENGTH * (torch.as_tensor(guide, device="cuda")[None, None].float() - float(anchors[j]))
            shown = torch.as_tensor(x.copy(), device="cuda").permute(2, 0, 1)[None].float() / 255
            if relief_source == "net":
                height = predict_relief(relief, current, shown, signed, field, RADIUS, RADIUS)[0]
            else:
                height = measured(signed, field, RADIUS)[2][:, :1]
            height = relief_amount * steady(x, height, field)
            current = raise_front(current, height if solved is None else solved(j, height, field))
            if focus is not None:
                focus.observe(current, field, steady.flow)
        yield j, current
