"""Paired on/off switches with archived inputs, no external test clips.

The 27 synthetic development clips keep the previous 576p single-pass
protocol. The real controls are 720p and never scored as ground truth.
"""

import argparse
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_atb import put

from route3_ff_motion.camera_report import CODES
from route3_ff_motion.full_review import DEST, LENGTH, camera, control
from route3_ff_motion.input_aperture_budget import fields
from route3_ff_motion.input_aperture_eval import read_input, source
from route3_ff_motion.input_aperture_fast import SAVE
from route3_ff_motion.occlusion_clips import files
from route3_ff_motion.post_factors import simulator
from route3_ff_motion.rack_probe import measure, resize, stats, zones
from route3_ff_motion.stability import read
from src.ff_disparity import RADIUS, background_gain
from src.ff_input_aperture import single
from src.ff_subject import distance_at, pair

ARMS = {
    "single": {},
    "steps": {"guard_steps": True},
    "plate": {"filter_plate": True},
    "both": {"guard_steps": True, "filter_plate": True},
}


def evaluate(net, src, mask, z, focus, adj, level, radius, used, methods, idx):
    raw = cv2.resize(src, (z.shape[1], z.shape[0]), interpolation=cv2.INTER_AREA)[:, :, ::-1]
    gate, d = control(z, focus, mask, level, radius, used)
    frames = {}
    times = {}
    # Rotate timing order within each sequence while retaining a fixed scoring order.
    order = list(methods)
    pivot = idx % len(order)
    for method in order[pivot:] + order[:pivot]:
        start = time.monotonic()
        v = net(
            src,
            None,
            None,
            mask,
            d,
            focus,
            adjacent=adj,
            strength=level,
            samples=32,
            scheme="split",
            **ARMS[method],
        )["adaptive"]
        frames[method] = single(raw, v, used, gate)
        times[method] = time.monotonic() - start
    return {k: frames[k] for k in methods}, times


def synthetic(net, code, export=None):
    from src.ff_alpha import distance

    folder, q, f, m = source(code)
    ratio = read(SAVE.parent / f"augmented/{code}.json")["estimates"]["aug"]["used"]
    radius = background_gain(q, f, m, RADIUS, 8)["native_px"]
    prior = read(SAVE / f"{code}.json")
    assert abs(radius - prior["radius"]) < 1.0e-5
    previous = None
    rows = []
    timing = []
    methods = list(ARMS)
    if export is not None:
        methods.append("ATB")
        clip = np.empty((len(m), len(methods) + 1, 576, 1024, 3), np.uint8)
    for i, mask, z, adj in fields(q, m):
        with np.load(files(code)[0] / f"frames/{i:03}.npz") as x:
            reference = resize(x["ref"])
            region = zones(x["subject"].astype("f"))
            region["boundary4"] = resize((abs(distance(x["subject"].astype("f") > 0.5)) <= 4).astype("f"))
        src = read_input(folder, i)
        frames, seconds = evaluate(
            net, src, mask, z, float(f[i]), adj, RADIUS * 0.8, radius * 0.8, ratio, ARMS, i
        )
        timing.append(seconds)
        if export is not None:
            frames["ATB"] = cv2.imread(str(folder / f"atb/{i + 1:05}.png"))[:, :, ::-1]
            clip[i] = np.stack([reference, *frames.values()])
        record, previous = measure(frames, reference, region, previous)
        rows.append(record)
    metrics = stats(rows, methods)
    np.testing.assert_allclose(
        metrics["full"]["single"], prior["metrics"]["full"]["single"], rtol=0, atol=1.0e-5
    )
    data = dict(
        frames=len(rows),
        metrics=metrics,
        totals={k: np.sum([r[k] for r in rows], 0).tolist() for k in rows[0]},
        seconds=timing,
    )
    if export is not None:
        old = read(DEST / f"checks/{code}.json")["metrics"]
        for name in old:
            for arm in ARMS:
                np.testing.assert_allclose(metrics[name][arm], old[name][arm], rtol=0, atol=1.0e-5)
        with (export / f"{code}.npy").open("xb") as stream:
            np.save(stream, clip)
    return data


def earlier(net, base, code):
    """The original split renderer and the first browser candidate."""
    from route3_ff_motion.edge_cards import refine
    from src.ff_alpha import distance

    folder, q, f, m = source(code)
    used = read(SAVE.parent / f"augmented/{code}.json")["estimates"]["aug"]["used"]
    radius = background_gain(q, f, m, RADIUS, 8)["native_px"] * 0.8
    arrays = np.empty((len(m), 3, 576, 1024, 3), np.uint8)
    rows = []
    last = None
    for i, mask, z, adj in fields(q, m):
        src = read_input(folder, i)
        options = dict(strength=RADIUS * 0.8, adjacent=adj, samples=32, scheme="split")
        original = net(src, None, None, mask, z, float(f[i]), **options)["adaptive"]
        g, d = control(z, float(f[i]), mask, RADIUS * 0.8, radius, used)
        _, mixed, _ = refine(net, (src, None, None, mask, d, float(f[i])), options, "supported")
        frames = dict(original=original, first=single(resize(src)[:, :, ::-1], mixed, used, g))
        with np.load(folder / f"frames/{i:03}.npz") as data:
            reference = resize(data["ref"])
            truth = data["subject"].astype("f")
        regions = zones(truth)
        regions["boundary4"] = resize((abs(distance(truth > 0.5)) <= 4).astype("f"))
        arrays[i] = np.stack([reference, *frames.values()])
        line, last = measure(frames, reference, regions, last)
        rows.append(line)
    metrics = stats(rows, list(frames))
    old = read(DEST.parent / f"route3-ff-camera-2026-12-17/refitsyn/{code}.json")
    np.testing.assert_allclose(metrics["full"]["original"][0], old["mean"]["S32"]["PSNR"], rtol=0, atol=1e-4)
    with (base / f"{code}.npy").open("xb") as fp:
        np.save(fp, arrays)
    return dict(
        frames=len(rows), metrics=metrics, totals={k: np.sum([r[k] for r in rows], 0).tolist() for k in rows[0]}
    )


def real(net, name, base):
    folder, q, f, m = source(name)
    d = distance_at(m)
    used, radius = camera(name)
    rows = []
    for i in range(len(m)):
        j = i + 1
        z = q[i].astype("f") / 255.0
        focus = float(f[i])
        adj = pair(m, i, d)
        src = read_input(folder, i)
        methods = ("steps", "both") if i not in (0, len(m) // 2, len(m) - 1) else tuple(ARMS)
        data, seconds = evaluate(net, src, m[i], z, focus, adj, RADIUS, radius, used, methods, i)
        original = np.load(base / name / f"{j:03}-single.npy", mmap_mode="r")
        if "single" in data:
            np.testing.assert_array_equal(original, data["single"])
        plate = np.load(base / name / f"{j:03}-filter.npy", mmap_mode="r")
        if "plate" in data:
            np.testing.assert_array_equal(plate, data["plate"])
        if name == "goat":
            np.testing.assert_array_equal(
                data["steps"], np.load(base / name / f"{j:03}-guarded-aa.npy", mmap_mode="r")
            )
        item = {}
        for k, before in (("steps", original), ("both", plate)):
            diff = abs(data[k].astype("i") - before).max(-1)
            item[k] = {
                zone: [
                    int(region.sum()),
                    int(np.sum(diff[region] > 0)),
                    int(np.sum(diff[region] > 2)),
                    int(diff[region].max(initial=0)),
                ]
                for zone, region in (("track", m[i]), ("inside", d(i) >= 4), ("frame", m[i] | ~m[i]))
            }
        if i in (0, len(m) // 2, len(m) - 1):
            y = net(
                src,
                None,
                None,
                m[i],
                z,
                focus,
                adjacent=adj,
                strength=RADIUS,
                samples=32,
                scheme="split",
                stop=float("inf"),
                guard_steps=True,
                filter_plate=True,
            )["adaptive"]
            np.testing.assert_array_equal(y, src[:, :, ::-1])
        rows.append(dict(measure=item, times=seconds))
    return dict(frames=len(rows), records=rows, closed=3, matched=len(rows) if name == "goat" else 3)


def coverage_audit(net, code):
    """Replay two failures. Extra sheep clicks are a post-hoc diagnostic.

    Freeze even the adjusted disparity and the final source mix, so that
    the only intervention is the track used by the renderer.
    """
    from route3_ff_atb import ROOT
    from route3_ff_track import subject_track

    from src.ff_alpha import distance

    folder, q, f, m = source(code)
    previous = read(DEST / "checks" / f"{code}.json")
    out = DEST / "masks"
    out.mkdir(exist_ok=True)
    points = []
    if code == "sequence-05":
        points = [(0.455, 0.48), (0.58, 0.51)]
        clip = read(folder / "clip.json")
        source_frames = ((read_input(folder, i), 24.0) for i in range(len(m)))
        weights = ROOT.parent / "ext-sam2-20261216/sam2.1_hiera_large.pt"
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            track = subject_track(
                folder,
                clip,
                clip["point"],
                weights,
                Path(tmp) / "inputs",
                source_frames,
                (1280, 720),
                additional=[(xy, None) for xy in points],
            )
        alt = np.stack([track[i] for i in range(len(m))])
    elif code == "tilt-02":
        with np.load(ROOT / "outputs/route3-ff-motion-2026-12-17/whole/tilt-02.npz") as z:
            alt = z["masks"]
    else:
        raise ValueError("Two diagnosed failures only")
    used = read(SAVE.parent / f"augmented/{code}.json")["estimates"]["aug"]["used"]
    radius = background_gain(q, f, m, RADIUS, 8)["native_px"]
    rows = []
    last = None
    coverage = []
    for normal, extra in zip(fields(q, m), fields(q, alt), strict=True):
        j, mask, z, adj = normal
        focus = float(f[j])
        gate, d = control(z, focus, mask, RADIUS * 0.8, radius * 0.8, used)
        src = read_input(folder, j)
        raw = resize(src)[:, :, ::-1]
        outputs = {}
        for label, record in (("normal", normal), ("expanded", extra)):
            for flag in (False, True):
                pred = net(
                    src,
                    None,
                    None,
                    record[1],
                    d,
                    focus,
                    adjacent=record[3],
                    strength=RADIUS * 0.8,
                    samples=32,
                    scheme="split",
                    guard_steps=flag,
                )["adaptive"]
                outputs[label + ("_steps" if flag else "")] = single(raw, pred, used, gate)
        with np.load(folder / f"frames/{j:03}.npz") as data:
            ref = resize(data["ref"])
            truth = data["subject"].astype("f")
        obj = resize(truth) > 0.5
        areas = zones(truth)
        sd = distance(mask)
        areas["edge_beyond_track"] = areas["edge"] * (sd < -16)
        areas["edge_near_track"] = areas["edge"] * (sd >= -16)
        coverage.append([float(np.sum(obj & candidate) / np.sum(obj)) for candidate in (mask, extra[1])])
        scores, last = measure(outputs, ref, areas, last)
        rows.append(scores)
        if j == 5:
            guide = raw.copy()
            guide[obj & ~mask] = 0.45 * guide[obj & ~mask] + np.array([132, 15, 15])
            guide[mask] = 0.5 * guide[mask] + np.array([0, 118, 65])
            sheet = np.vstack(
                (
                    np.hstack([raw, guide, ref]),
                    np.hstack(
                        [
                            outputs["normal_steps"],
                            outputs["expanded_steps"],
                            cv2.absdiff(outputs["normal"], outputs["normal_steps"]),
                        ]
                    ),
                )
            )
            assert cv2.imwrite(str(out / f"{code}.png"), sheet[:, :, ::-1])
    metrics = stats(rows, list(outputs))
    for key, name in (("single", "normal"), ("steps", "normal_steps")):
        np.testing.assert_allclose(previous["metrics"]["edge"][key], metrics["edge"][name], atol=1.0e-5, rtol=0)
    result = dict(
        extra_points=points,
        mean_recall=np.mean(coverage, 0).tolist(),
        metrics=metrics,
        totals={k: np.sum([r[k] for r in rows], 0).tolist() for k in rows[0]},
    )
    put(out / f"{code}.json", result)
    print(code, result["mean_recall"], metrics["edge"], flush=True)


@torch.inference_mode()
def run(args):
    folder = DEST / "checks"
    folder.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    net = simulator(("adaptive",))
    if args.export_metrics or args.earlier:
        group = "earlier" if args.earlier else "quality"
        inputs = args.temp / group
        inputs.mkdir(exist_ok=True)
        out = DEST / group
        out.mkdir(exist_ok=True)
        for code in args.codes or CODES:
            path = out / (code + ".json")
            if path.exists() and (inputs / (code + ".npy")).exists():
                continue
            result = earlier(net, inputs, code) if args.earlier else synthetic(net, code, inputs)
            if not path.exists():
                put(path, result)
            print(code, [round(d[0], 4) for d in result["metrics"]["boundary4"].values()], flush=True)
        return
    if args.mask_audit:
        for code in ("tilt-02", "sequence-05"):
            if not (DEST / "masks" / f"{code}.json").exists():
                coverage_audit(net, code)
        return
    start = time.monotonic()
    items = [*LENGTH, *CODES]
    if args.codes:
        items = args.codes
    for name in items:
        path = folder / f"{name}.json"
        if path.exists():
            continue
        result = real(net, name, args.temp) if name in LENGTH else synthetic(net, name)
        put(path, result)
        print(
            name,
            round(time.monotonic() - start, 2),
            [round(v[0], 5) for v in result.get("metrics", {}).get("full", {}).values()],
            round(torch.cuda.max_memory_reserved() / 2**30, 2),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("temp", type=Path)
    parser.add_argument("codes", nargs="*")
    parser.add_argument("--mask-audit", action="store_true")
    parser.add_argument("--export-metrics", action="store_true")
    parser.add_argument("--earlier", action="store_true")
    run(parser.parse_args())
