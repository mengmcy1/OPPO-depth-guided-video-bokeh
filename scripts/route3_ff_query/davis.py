"""Fixed-focus, real-video diagnostics using the archived DAVIS-2016 v2 inputs.
The public focal distance is provided. The method never opens a DAVIS mask.
The scoring program is separate from initialization, tracking and rendering.
"""

import argparse
import json
import time

import cv2
import numpy as np
import torch
from route3_ff_optics.data import ROOT, dump

from src.ff_video_priors import focus_curve, fuse, motion_seed

from .inputs import DEST, save
from .more_inputs import sammodel, track

SOURCE = ROOT / "data/processed/davis2016-v2"
RUN = DEST / "davis"
N = 25
EXAMPLES = ("blackswan", "goat", "dog", "libby")


def manifest():
    return json.loads((SOURCE / "source-manifest.json").read_text())["sequences"]


def names():
    s = [v["id"] for v in manifest()]
    if len(s) != 50 or len(set(s)) != 50:
        raise ValueError("The historical 50 sequences are required")
    return s


def rgb_only(name, *, source=None):
    root = SOURCE if source is None else source
    images = [cv2.imread(str(root / "eval" / name / f"rgb/{j:05}.jpg")) for j in range(N)]
    if any(x is None for x in images):
        raise ValueError("Incomplete RGB sequence " + name)
    return images


def archive(name):
    p = SOURCE / "eval" / name
    qfiles = sorted((p / "disparity").glob("*.png"))
    if len(qfiles) != N:
        raise ValueError(name)
    f = np.array([float(x.stem.split("_zf_")[1]) for x in qfiles])
    q = np.stack([cv2.imread(str(t), 0) for t in qfiles])
    rgb = [cv2.imread(str(p / f"rgb/{i:05}.jpg")) for i in range(N)]
    if q.shape[1:] != rgb[0].shape[:2] or any(a.shape != rgb[0].shape for a in rgb):
        raise ValueError(name)
    return rgb, q, f


def shared_input(name, *, run=None, guard=None):
    """One RGB-derived track, disparity and focus shared across the automatic arms."""
    from src.ff_semantic_seed import consistent_support

    path = (RUN if run is None else run) / "controls" / name
    single, multiple = [np.load(path / (tag + ".npy"), mmap_mode="r") for tag in ("semantic", "cluster")]
    lost = [json.loads((path / (tag + ".json")).read_text())["lost"] for tag in ("semantic", "cluster")]
    decision = consistent_support(single, multiple, *lost)
    guard = DEST / "guard-davis.json" if guard is None else guard
    if decision != json.loads(guard.read_text())[name]:
        raise ValueError((name, "Automatic support choice drifted"))
    track = "cluster" if decision["use_expanded"] else "semantic"
    selected = multiple if decision["use_expanded"] else single
    q = np.load(path / "vda.npy", mmap_mode="r")
    focus = focus_curve(q, selected)
    if q.shape != (N, 720, 1280):
        raise ValueError(q.shape)
    return track, selected, q, focus


def seed(q, focus):
    """Choose a point near the frame centre in the provided focal depth band."""
    t = cv2.resize(q.astype("f") / 255, (320, 180), interpolation=cv2.INTER_AREA)
    y, x = np.mgrid[:180, :320].astype("f")
    centre = np.exp(-(((x - 160) / 135) ** 2) - ((y - 90) / 82) ** 2)
    weight = np.exp(-0.5 * ((t - focus) / 0.065) ** 2)
    smoothed = cv2.GaussianBlur(weight, (0, 0), 5.0)
    value = centre * (weight * 0.4 + smoothed * 0.6)
    j, i = np.unravel_index(value.argmax(), value.shape)
    return [int(i * 4 + 2), int(j * 4 + 2)]


def scaled(bgr):
    return np.stack([cv2.resize(v, (1280, 720), interpolation=cv2.INTER_AREA)[:, :, ::-1] for v in bgr])


def points(selected):
    tic = time.monotonic()
    for i, name in enumerate(selected):
        p = RUN / "controls" / name / "motion-point.json"
        if p.exists():
            continue
        bgr, q, f = archive(name)
        (u, v), info = motion_seed(bgr, q, f)
        x = round((u + 0.5) * 1280 / q.shape[2] - 0.5)
        y = round((v + 0.5) * 720 / q.shape[1] - 0.5)
        dump(p, dict(name=name, click=[x, y], **info))
        print("POINT", i + 1, name, x, y, round(time.monotonic() - tic, 2), flush=True)


@torch.inference_mode()
def tracks(selected, source="track"):
    model = sammodel()
    t0 = time.monotonic()
    for i, name in enumerate(selected):
        p = RUN / "controls" / name
        if (p / (source + ".json")).exists():
            continue
        if source == "semantic":
            bgr = rgb_only(name)
            point = json.loads((RUN / "clicks" / "vda" / f"{name}.json").read_text())["subject"]["joint"]
        else:
            bgr, q, f = archive(name)
            point = (
                seed(q[0], f[0])
                if source == "track"
                else json.loads((p / "motion-point.json").read_text())["click"]
            )
        p.mkdir(exist_ok=True, parents=True)
        m, lost = track(model, p, scaled(bgr), point)
        save(p / (source + ".npy"), m)
        dump(
            p / (source + ".json"),
            {
                "name": name,
                "click": point,
                "lost": lost,
                "origin": list(bgr[0].shape),
                "size": model.image_size,
            },
        )
        print("READY", i + 1, name, len(lost), round(time.monotonic() - t0, 2), flush=True)


@torch.inference_mode()
def compare_depth(selected, version):
    """Supplementary controls with identical 25-frame, 720p inference windows."""
    from route3_ff_atb import quantize

    if version == "dp":
        from .depth import init

        net, transform, info = init()
        rev = info["revision"]
    else:
        from route3_v2data_bokeh_dev15_video import load_video_depth_model

        net, rev = load_video_depth_model()
    t0 = time.monotonic()
    for i, name in enumerate(selected):
        p = RUN / "controls" / name
        key = p / (version + ".npy")
        if key.with_suffix(".json").exists():
            continue
        bgr = rgb_only(name)
        x = scaled(bgr)
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        if version == "dp":
            y = net.infer_video((transform(f) for f in x), window=16, overlap=4)
            q = torch.stack([v["inverse_depth"] for v in y]).float().cpu().numpy()
        else:
            q, _ = net.infer_video_depth(x, 1, input_size=518, device="cuda", fp32=False)
        elapsed = time.monotonic() - start
        save(key, quantize(q))
        dump(
            key.with_suffix(".json"),
            {"name": name, "secs": elapsed, "rev": rev, "gib": torch.cuda.max_memory_reserved() / 2**30},
        )
        print("READY", i + 1, name, round(time.monotonic() - t0, 2), flush=True)


def prior(p, key, vda, focus, m):
    if key in ("legacy", "guided"):
        return vda, focus
    if key == "dp":
        q = np.load(p / "dp.npy")
    elif key in ("vda", "automatic", "cluster"):
        q = np.load(p / "vda.npy")
    else:
        q = fuse(np.load(p / "vda.npy"), np.load(p / "dp.npy"), key)
    return q, focus_curve(q, m)


@torch.inference_mode()
def videos(selected, options, track_id="track"):
    from route3_ff_motion.edge_validate import evaluate, simulator
    from route3_ff_motion.input_aperture_train import DEST as TRAIN
    from route3_ff_motion.render import restore

    from src.ff_disparity import RADIUS
    from src.ff_input_aperture import InputAperture
    from src.ff_subject import distance_at, pair

    from .fixed import existing

    engine = simulator(("adaptive",))
    estimator = restore(InputAperture(), TRAIN / "aug/net.pt")
    tic = time.monotonic()
    for i, name in enumerate(selected):
        folder = RUN / "controls" / name
        mask = np.load(folder / (track_id + ".npy"))
        if track_id in ("semantic", "cluster"):
            if list(options) != [("automatic" if track_id == "semantic" else "cluster")]:
                raise ValueError("Use the RGB-only arm with its own tracks")
            bgr, vda, focus = rgb_only(name), None, None
        else:
            bgr, vda, focus = archive(name)
        raw = [cv2.resize(x, (1024, 576), interpolation=cv2.INTER_LINEAR) for x in bgr]
        aux = [r[:, :, ::-1] for r in scaled(bgr)]
        m = np.stack(
            [
                cv2.resize(v.astype("uint8"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 0
                for v in mask
            ]
        )
        dist = distance_at(m)
        for key in options:
            path = RUN / "renders" / key / name
            if (path / "complete.json").exists():
                if json.loads((path / "complete.json").read_text()).get("track", "track") != track_id:
                    raise ValueError(path)
                continue
            q, f = prior(folder, key, vda, focus, mask)
            z = np.stack(
                [
                    cv2.resize(
                        v.astype(np.float64) / 255, (1024, 576), interpolation=cv2.INTER_LINEAR
                    ).astype("f")
                    for v in q
                ]
            )
            guide = (
                q
                if q.shape == mask.shape
                else np.stack([cv2.resize(v, (1280, 720), interpolation=cv2.INTER_AREA) for v in q])
            )
            used = existing(aux, mask, guide, f, RADIUS, estimator)
            # The gap below is used only for edge support, never to rescale
            # the requested aperture. Some real scenes have no distant layer.
            radius = np.concatenate(
                [focus0 - v[(v < focus0) & ~a] for v, a, focus0 in zip(z, m, f, strict=True)]
            )
            support = float(np.median(radius) * RADIUS * 0.8) if len(radius) else 0.0
            path.mkdir(parents=True, exist_ok=True)
            for j in range(N):
                file = path / f"{j:05}.png"
                if file.exists():
                    continue
                result, _ = evaluate(
                    engine,
                    raw[j],
                    m[j],
                    z[j],
                    float(f[j]),
                    pair(m, j, dist),
                    RADIUS * 0.8,
                    support,
                    used,
                    ["single"],
                    j,
                )
                x = result["single"]
                if x.shape != (576, 1024, 3) or not cv2.imwrite(
                    str(file), x[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]
                ):
                    raise ValueError(name)
            dump(
                path / "complete.json",
                {
                    "clip": name,
                    "key": key,
                    "track": track_id,
                    "used": float(used),
                    "support": support,
                    "focus": f.tolist(),
                    "frames": N,
                },
            )
        print(i + 1, name, round(time.monotonic() - tic, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["points", "motion", "track", "dp", "vda", "render", "semantic"])
    p.add_argument("arms", nargs="*", default=["legacy"])
    p.add_argument("--clips", nargs="+")
    p.add_argument("--track", choices=["track", "motion", "semantic", "cluster"], default="track")
    args = p.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    selected = args.clips or names()
    if args.task == "points":
        points(selected)
    elif args.task in ("track", "motion", "semantic"):
        tracks(selected, args.task)
    elif args.task == "render":
        videos(selected, args.arms, args.track)
    else:
        compare_depth(selected, args.task)
