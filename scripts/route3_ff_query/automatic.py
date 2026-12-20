"""End-to-end 48-clip transfer without a supplied subject point.

Reuse only input-end predictions and RGB. Controls, selected point, masks
and optical outputs are generated before the separate quality measurement.
"""

import argparse
import json
import time

import cv2
import numpy as np
import torch
from route3_ff_motion.rack_probe import resize
from route3_ff_motion.rack_video import predict
from route3_ff_motion.render import restore
from route3_ff_optics.data import OUT, dump
from route3_ff_optics.evaluate import load_model
from route3_ff_optics.flow_cases import load_raft
from route3_ff_optics.motion import load_occluder
from route3_ff_optics.prepare import fields

from src.ff_disparity import RADIUS
from src.ff_exposure_query import ExposureQuery
from src.ff_quadrature import pupil
from src.ff_rack import background_plane, pull_curve, reframe, transport
from src.ff_rack_near import use_blocker
from src.ff_video_priors import focus_curve

from .davis import RUN
from .inputs import DEST, save
from .more_inputs import MORE, codes, prompt_stem, read_rgb, sammodel, track
from .transfer import colors, decode, layers
from .video_inputs import stream_banks


@torch.inference_mode()
def automatic(keys, prior):
    net = sammodel()
    start = time.monotonic()
    for i, key in enumerate(keys):
        root = MORE / key
        output = root / f"semantic-{prior}.json"
        if output.exists():
            continue
        point = json.loads((RUN / "clicks" / prior / f"{key}.json").read_text())["subject"]["joint"]
        mask, lost = track(net, root, read_rgb(root), point)
        path = output.with_suffix(".npy")
        if path.exists():
            np.testing.assert_array_equal(np.load(path), mask)
        else:
            save(path, mask)
        dump(output, {"point": point, "prior": prior, "lost": lost, "support": mask.mean((1, 2)).tolist()})
        print(i + 1, key, len(lost), round(time.monotonic() - start, 2), flush=True)


def controls(root, prior, semantic, *, clustered=False, save_control=False):
    q = np.load(root / (prior + ".npy"))
    sel = prompt_stem(prior) if clustered else f"semantic-{prior}" if semantic else "track"
    m = np.load(root / (sel + ".npy"))
    focus = focus_curve(q, m)
    far, _ = background_plane(q, focus, m)
    profile, anchors, target = reframe(q, focus, m, far, 8.0, RADIUS)
    f, t = pull_curve(anchors, target, 5, 21)
    if not semantic:
        with np.load(root / f"camera-{prior}.npz") as arch:
            np.testing.assert_array_equal(profile, arch["q"])
            np.testing.assert_array_equal(f, arch["focus"])
    if save_control:
        if not clustered:
            raise ValueError("Only the multiple-point camera is exported here")
        path = root / f"camera-cluster-{prior}.npz"
        if path.exists():
            with np.load(path) as old:
                np.testing.assert_array_equal(profile, old["q"])
                np.testing.assert_array_equal(f, old["focus"])
        else:
            with path.open("xb") as target:
                np.savez_compressed(target, q=profile, focus=f)
    occ, _ = use_blocker(profile, m, anchors)
    state = {"prompt": sel, "prior": prior, "step": t.tolist(), "focus": f.tolist(), "blocker": bool(occ)}
    mask = np.stack(
        [cv2.resize(x.astype("uint8"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 0 for x in m]
    )
    raw = np.stack([resize(x) for x in q])
    guide = np.stack([resize(x.astype("f") / 255) for x in profile])
    return state, mask, raw, guide, anchors, f, t


@torch.inference_mode()
def render(keys, prior, semantic, *, clustered=False, reuse=False, compact=False):
    start = time.monotonic()
    plate = load_model(OUT, "init").shutter
    blocker = load_occluder()
    net = restore(ExposureQuery(), DEST / "moving/motion/ema.pt")
    raft, transform = load_raft()
    disk = pupil(32, 1.0, device="cuda", dtype=torch.float32, scheme="split")
    prefix = ("cluster-" if clustered else "rgb-" if semantic else "point-") + prior
    for i, key in enumerate(keys):
        root = MORE / key
        path = root / (prefix + ".json")
        if path.exists():
            continue
        state, m, q, d, anchors, focus, amount = controls(root, prior, semantic, clustered=clustered)
        if reuse or compact:
            state["reciprocal_cache"] = True
            state["compact_flow"] = compact
        rgb = np.stack([resize(x) for x in read_rgb(root)])
        r = 0.8 * RADIUS
        movies = {"rack": [], "query": []}
        for j, bank in stream_banks(
            rgb, q.astype("f") / 255, m, raft, transform, reuse=reuse, compact=compact
        ):
            raw = rgb[j]
            plate_scene = predict(
                plate,
                raw[:, :, ::-1].copy(),
                m[j],
                d[j],
                float(anchors[j]),
                r,
                blocker=blocker if state["blocker"] else None,
            )
            out = transport(plate_scene, float(focus[j]), methods=("forward",))["forward"]
            movies["rack"].append(colors(out))
            inputs = torch.as_tensor(fields(raw, m[j], q[j], []), device="cuda").permute(2, 0, 1)[None]
            revised = net(layers(plate_scene), inputs, bank)[0]
            if j == 0:
                np.testing.assert_array_equal(
                    decode(revised, 0.0, disk[:1], "adaptive", True, radius=0), raw
                )
            movies["query"].append(decode(revised, float(amount[j]), disk, "adaptive", True))
        if not semantic and prior not in ("dpL", "dpStable"):
            comparison = "auto" if prior == "vda" else "auto-" + prior
            np.testing.assert_array_equal(
                np.stack(movies["rack"]), np.load(root / (comparison + ".npy"), mmap_mode="r")
            )
            del movies["rack"]
        for arm, frames in movies.items():
            movie = root / f"{prefix}-{arm}.npy"
            if movie.exists():
                np.testing.assert_array_equal(np.stack(frames), np.load(movie, mmap_mode="r"))
            else:
                save(movie, np.stack(frames))
        dump(path, state)
        print(i + 1, key, state["blocker"], round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["points", "rgb", "point", "cluster"])
    p.add_argument("prior", choices=["dp", "vda", "dpL", "dpStable"])
    p.add_argument("--clips", nargs="+")
    p.add_argument("--reuse-flow", action="store_true")
    p.add_argument("--compact-flow", action="store_true")
    args = p.parse_args()
    if args.prior in ("dpL", "dpStable") and args.task not in ("point", "cluster"):
        p.error("This pilot keeps the same tracked first-frame prompt")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    todo = args.clips or codes()
    if args.task == "cluster" and args.prior not in ("vda", "dpL"):
        p.error("The multiple-point controls use VDA or DP2 L")
    if args.task == "points":
        automatic(todo, args.prior)
    else:
        render(
            todo,
            args.prior,
            args.task in ("rgb", "cluster"),
            clustered=args.task == "cluster",
            reuse=args.reuse_flow,
            compact=args.compact_flow,
        )
