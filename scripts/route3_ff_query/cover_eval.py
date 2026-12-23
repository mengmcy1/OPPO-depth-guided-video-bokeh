"""Motion-conditioned occluding surface. Evaluation images use RGB-derived inputs only.

Apply all learned alternatives to every example including negatives. Rendering
the base and the near layers uses a single camera. Truth is read separately
by motion_scores and cover_metrics.
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from src.ff_disparity import RADIUS as STRENGTH
from src.ff_motion_cover import MotionCover, proposal, sensor_inputs, supported
from src.ff_occluder_query import recover, retrieve
from src.ff_quadrature import pupil
from src.ff_query_flow import bidirectional_pairs, source_indices
from src.ff_query_inference import RADIUS, SIZE, decode, layers, predict, restore
from src.ff_query_observations import sensor_channels
from src.ff_rack import background_plane
from src.ff_rack_near import block, use_blocker
from src.ff_video_models import load_raft

from .davis import EXAMPLES, rgb_only
from .more_inputs import codes
from .motion_davis import evaluate, inputs
from .motion_replay import TIMES, Capture, Models, flow_path, images, observations
from .motion_variants import PRIORS, frame_path, read_frames, store_arrays, store_frames


def prepare(rgb, c, j, flow):
    return sensor_inputs(rgb, c.masks, c.guide[j], c.anchors[j], c.scale, j, flow)


def prepare_real(args, code):
    tag, masks, disparity, focus = inputs(args, code)
    return prepare_tracked(args.source, code, tag, masks, disparity, focus)


def prepare_tracked(source, code, tag, masks, disparity, focus, *, decoded=None):
    """Keep the DAVIS sensor, optics and tracking convention for either prior."""
    if decoded is None:
        decoded = rgb_only(code, source=source)
    rgb = np.stack([cv2.resize(img, SIZE, interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
                    for img in decoded])
    q = np.stack([cv2.resize(z.astype("d") / 255, SIZE, interpolation=cv2.INTER_LINEAR).astype("f")
                  for z in disparity])
    track = np.stack([cv2.resize(z.astype("uint8"), SIZE, interpolation=cv2.INTER_NEAREST_EXACT) > 0
                      for z in masks])
    far, _ = background_plane(disparity, focus, masks)
    gap = max(1.0 / 255, float(np.median(focus - far)))
    rounded = np.rint(255 * q).astype("uint8")
    c = SimpleNamespace(
        q=q, guide=q, masks=track, anchors=focus, amount=np.zeros_like(focus), z=rounded,
        blocker=use_blocker(rounded, track, focus)[0],
        scale=gap * 0.8 * STRENGTH, radius=0.8 * STRENGTH,
    )
    return rgb, c, tag, masks


def read_heads(model_dir, names):
    out = {}
    for name in names:
        folder = model_dir / name
        cfg = json.loads((folder / "config.json").read_text())
        out[name] = restore(MotionCover(), folder / "ema.pt"), cfg
    return out


class Evaluator:
    def __init__(self, args):
        self.nets = Models()
        self.models = read_heads(args.model_dir, args.models)
        self.disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
        self.args = args

    def render(self, rgb, c, j, flow, pool, baseline, path):
        bank, _ = observations(rgb, c.q, c.masks, j, flow, pool)
        sensor, alignment = prepare(rgb, c, j, flow)
        raw = rgb[j]
        scene = predict(self.nets.plate, raw[:, :, ::-1].copy(), c.masks[j], c.guide[j],
                        float(c.anchors[j]), 0.8 * STRENGTH)
        channels = np.concatenate(sensor_channels(raw, c.masks[j], c.z[j]), axis=2)
        x = torch.as_tensor(channels, device="cuda").permute(2, 0, 1)[None]
        # Only reference the images to store byte differences, never inside the head.
        base_pictures = read_frames(baseline)
        outputs = {name: base_pictures[name] for name in ("off", "on")}
        geometry = {}

        def add(name, state, axes=None, method="fixed"):
            kw = dict(near_mode=method, near_axes=axes)
            pinhole = decode(state, 0, self.disk[:1], "adaptive", True, radius=0, **kw)
            np.testing.assert_array_equal(pinhole, raw, err_msg=f"{path} {name}")
            outputs[name] = decode(state, float(c.amount[j]), self.disk, "adaptive", True, radius=c.radius, **kw)

        for name, (net, cfg) in self.models.items():
            primary = name == self.args.primary
            matched = self.args.matched_retrieval
            rule = "lines" if self.args.lines else "thin" if self.args.thin else None
            candidate = proposal(net, sensor, alignment, c.masks[j], temporal=not cfg["single"],
                                 support=rule, relative=self.args.relative)
            if candidate is None:
                # Keep the original (possibly broad) near layer when abstaining.
                outputs[name] = outputs["on"]
                if matched:
                    outputs[name + "_after"] = outputs["on"]
                if primary:
                    outputs.update(fixed_shape=outputs["on"], no_query=outputs["off"],
                                   same_2d=outputs["on"], shared=outputs["on"])
                    if self.args.retrieve:
                        outputs.update(recovered=outputs["on"], shuffled=outputs["on"],
                                       subject=outputs["on"], distant=outputs["on"])
                        if matched:
                            outputs.update(fixed_after=outputs["on"], push_after=outputs["on"])
                    elif self.args.lines:
                        outputs.update(local=outputs["on"], calibrated=outputs["on"])
                geometry[name] = np.zeros((2, *raw.shape[:2]), np.uint8)
                continue
            pred, components, opacity, lead = candidate
            gap = lead * c.scale
            separated = block(scene, opacity, gap, inferred=pred.behind)
            ready = layers(separated, radius=c.radius)
            revised = self.nets.query(ready, x, bank)[0]
            add(name, revised, pred.axes[0], cfg["project"])
            if self.args.retrieve and (primary or matched):
                reverse = torch.as_tensor(np.stack([v[1] for v in flow]), device="cuda").permute(0, 3, 1, 2)
                subject, distant = retrieve(*alignment, reverse, opacity)
                combined = recover(revised, subject, distant)
                if primary:
                    add("recovered", combined, pred.axes[0], cfg["project"])
                    add("shuffled", recover(revised, subject, distant, shuffle=True), pred.axes[0], cfg["project"])
                    add("subject", recover(revised, subject), pred.axes[0], cfg["project"])
                    add("distant", recover(revised, far=distant), pred.axes[0], cfg["project"])
                if matched:
                    if primary:
                        outputs[name + "_after"] = outputs["recovered"]
                        add("fixed_after", combined)
                        add("push_after", combined, pred.axes[0], "push")
                    else:
                        add(name + "_after", combined, pred.axes[0], cfg["project"])
            if primary:
                add("fixed_shape", revised)
                add("no_query", ready, pred.axes[0], cfg["project"])
                add("same_2d", revised, pred.axes[0], "push")
                if self.args.thin or self.args.lines:
                    _, tied, support = supported(pred, components, constant=True)
                    grouped = block(scene, opacity, tied * c.scale, inferred=pred.behind)
                    shared = self.nets.query(layers(grouped, radius=c.radius), x, bank)[0]
                    add("shared", shared, pred.axes[0], cfg["project"])
                    if self.args.lines and not self.args.retrieve:
                        # A real foreground post may be much closer than the
                        # distance between the subject and the far wall.
                        signed = 0.8 * STRENGTH * (c.guide[j] - float(c.anchors[j]))
                        field = torch.as_tensor(signed, device="cuda", dtype=torch.float32)[None, None]
                        measured = float(np.median(signed[components > 0]))
                        values = [(tied * c.scale), (tied * c.scale).clamp_min(max(0., measured))]
                        cover, inferred = opacity, pred.behind
                        if c.blocker:
                            track = torch.as_tensor(c.masks[j], device="cuda").float()[None, None]
                            old = self.nets.near(x[:, :3].float() / 255, track, field)
                            cover = torch.lerp(old.opacity, opacity, support)
                            inferred = torch.lerp(old.sharp, pred.behind, support)
                            values = [torch.lerp(old.radius, v, support) for v in values]
                        for label, radius in zip(("local", "calibrated"), values, strict=True):
                            adjusted = block(scene, cover, radius, inferred=inferred)
                            q = self.nets.query(layers(adjusted, radius=c.radius), x, bank)[0]
                            add(label, q)
            geometry[name] = (torch.cat([opacity, pred.lead / 1.6], 1)[0].clamp(0, 1) * 255).round().byte().cpu().numpy()
        if self.args.matched_retrieval and "recovered" in base_pictures:
            for key in (self.args.primary, "recovered"):
                np.testing.assert_array_equal(outputs[key], base_pictures[key], err_msg=f"{path} {key}")
        label_file = path.with_suffix(".geometry.npz")
        if not label_file.exists():
            store_arrays(label_file, geometry)
        else:
            with np.load(label_file) as saved:
                for name, array in geometry.items():
                    np.testing.assert_array_equal(array, saved[name])
        return outputs


@torch.inference_mode()
def run(args):
    evaluator = Evaluator(args)
    t0 = time.monotonic()
    with ThreadPoolExecutor(4) as pool, ThreadPoolExecutor(1) as writer:
        if args.real:
            raft, transform = load_raft()
            for key in args.clips or EXAMPLES:
                if (args.out / key / "scores.json").exists():
                    continue
                rgb, c, tag, masks = prepare_real(args, key)
                last = None
                for j, ids, flow in bidirectional_pairs(rgb, raft, transform):
                    rel = Path(key) / f"{j:05}.npz"
                    path = args.out / rel
                    if path.exists():
                        continue
                    assert ids == source_indices(j, len(rgb))
                    frames = evaluator.render(rgb, c, j, flow, pool, args.baseline / rel, path)
                    if last is not None:
                        last.result()
                    last = writer.submit(store_frames, path, frames)
                if last is not None:
                    last.result()
                evaluate(args, key, tag, masks, c.anchors)
                print(key, round(time.monotonic() - t0, 1), round(c.scale, 3), flush=True)
        else:
            for key in args.clips or codes():
                root = args.data / "more" / key
                rgb = images(root, TIMES)
                last = None
                for prior in PRIORS:
                    c = Capture(root, prior)
                    c.scale = c.radius = RADIUS
                    for j in TIMES:
                        path = frame_path(args.out, key, prior, j)
                        if path.exists():
                            continue
                        flow = np.load(flow_path(args.flows, key, j), mmap_mode="r")
                        baseline = frame_path(args.baseline, key, prior, j)
                        frames = evaluator.render(rgb, c, j, flow, pool, baseline, path)
                        if last is not None:
                            last.result()
                        last = writer.submit(store_frames, path, frames)
                if last is not None:
                    last.result()
                print(key, round(time.monotonic() - t0, 1), round(torch.cuda.max_memory_reserved() / 2**30, 3), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "baseline", "out", "model-dir"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--primary", default="motion_gs")
    p.add_argument("--real", action="store_true")
    methods = p.add_mutually_exclusive_group()
    methods.add_argument("--thin", action="store_true", help="Only propose thin intrusions crossing the subject")
    methods.add_argument("--lines", action="store_true", help="Allow elongated supports through intersections")
    p.add_argument("--relative", action="store_true", help="Require displacement relative to the tracked object")
    p.add_argument("--retrieve", action="store_true", help="Also query surfaces behind the occluder")
    p.add_argument("--matched-retrieval", action="store_true", help="Apply the same retrieval to every trained head")
    p.add_argument("--flows", type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--guard", type=Path)
    p.add_argument("--clips", nargs="+")
    args = p.parse_args()
    if args.real and not (args.guard and args.source) or not args.real and not args.flows:
        p.error("Supply --source and --guard for DAVIS, or --flows for the motion dataset")
    if (args.relative or args.retrieve) and not (args.lines or args.thin):
        p.error("Use --lines or --thin with relative motion or surface retrieval")
    if args.matched_retrieval and (not args.retrieve or args.primary not in args.models):
        p.error("Matched controls require --retrieve and the primary head")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    run(args)
