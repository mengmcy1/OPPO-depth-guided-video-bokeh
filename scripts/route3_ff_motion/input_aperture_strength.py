"""Near the user-marked post, check fixed-focus correction with the stronger original control."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_atb import OUT as PRIOR_ATB
from route3_ff_atb import put

from route3_ff_motion.input_aperture_equal import DEST
from src.ff_disparity import RADIUS, background_gain

SAVE = DEST / "strength"
SHOTS = {"libby": 27, "dog": 34, "goat": 10, "swan": 16}


def locations():
    return json.loads((PRIOR_ATB / "post-align.json").read_text())["frames"]


def key(name, k, j):
    return SAVE / f"{name}-{k}-{j:02}.npz"


def rect(name, j):
    box = {"dog": (433, 260, 252, 240), "swan": (502, 54, 320, 288), "goat": (128, 399, 316, 284)}
    if name == "libby":
        x, y = next((x, y) for n, x, y, _ in locations() if n == j)
        return x - 94, y - 50, 189, 185
    return box[name]


@torch.inference_mode()
def external():
    import route3_v2data_baseline_dev3_video as video
    from route3_v2data_bokeh_dev15 import configure_gpu

    path = SAVE / "atb32.npz"
    if path.exists():
        return
    data = PRIOR_ATB / "libby/input"
    with np.load(data / "controls.npz") as z:
        q, f = z["q"], z["focus"]
    assert len(q) == 33
    rev = subprocess.check_output(["git", "-C", str(video.REPO), "rev-parse", "HEAD"], text=True).strip()
    assert rev == video.FROZEN["author_commit"]
    ids = [i for i, *_ in locations()]
    images = [data / f"{j + 1:05}.png" for j in range(len(q))]
    configure_gpu(30)
    torch.manual_seed(0)
    pipe = video.get_pipeline()
    with tempfile.TemporaryDirectory(dir=SAVE) as tmp:
        torch.manual_seed(0)
        frames, info = video.run_clip(pipe, Path(tmp), images, q, f, [32.0] * len(q), 4, 2, ids)
        result = {}
        for j in ids:
            x, y, w, h = rect("libby", j)
            result[str(j)] = cv2.resize(frames[j], (1280, 720), interpolation=cv2.INTER_CUBIC)[
                y : y + h, x : x + w
            ]
        with path.open("xb") as stream:
            np.savez_compressed(stream, **result)
        print("ATB 32", len(ids), info["clip_render_s"], flush=True)


def readings(panels):
    from route3_ff_motion.post_factors import luma, scores

    crops = [{k: v[50:135, 74:115] for k, v in row.items()} for row in panels]
    result = {}
    for k, summary in scores(crops).items():
        u = [luma(z[k])[:25, 13:18].mean() for z in crops[3:6]]
        result[k] = dict(
            pulse=float(u[1] - 0.5 * (u[0] + u[2])),
            whole=summary["all"]["centre"]["changed"],
            event=summary["selected"]["centre"]["changed"],
        )
    return result


@torch.inference_mode()
def examine(name, k, net, estimator, angular):
    from route3_ff_motion.input_aperture_eval import blade, predict, read_input, source
    from route3_ff_motion.post_eval import infer
    from route3_ff_motion.post_factors import DEST as LAST
    from src.ff_input_aperture import adjusted, discontinuity, dual, single
    from src.ff_rack_near import use_blocker
    from src.ff_subject import distance_at, pair

    result = SAVE / f"{name}-{k}.json"
    if result.exists():
        return
    folder, q, f, m = source(name)
    level = k / 16.0 * RADIUS
    target = background_gain(q, f, m, level, 8)["native_px"]
    near, _ = use_blocker(q, m, f)
    codes = [j for j, *_ in locations()] if name == "libby" else range(SHOTS[name] - 1, SHOTS[name] + 2)
    options = {"angular": angular} if near else {}
    value = predict(
        f"estimate-{name}-{k}", {"aug": estimator}, folder, q, f, m, group="strength", strength=level
    )["aug"]
    used = value["used"]
    dist = distance_at(m)
    panels = []
    metrics = []
    for j in codes:
        i = j - 1
        x, y, w, h = rect(name, j)
        region = np.s_[y : y + h, x : x + w]
        bgr = read_input(folder, i)
        raw = bgr[:, :, ::-1]
        disparity = q[i].astype("f") / 255
        anchor = float(f[i])
        args = (bgr, m[i], disparity, anchor, pair(m, i, dist), level)
        normal, _ = infer(net, options, *args)
        corr, _ = infer(net, options, *args, stop=blade(used))
        g = discontinuity((disparity - anchor) * level, m[i], target)
        local, _ = infer(net, options, bgr, m[i], adjusted(disparity, anchor, used, g), *args[3:])
        a = "angular" if near else "S32"
        full = normal[a]
        fixed = corr[a]
        fast = single(raw, local[a], used, g)
        both = dual(raw, full, fixed, used, g)
        items = dict(
            raw=raw[region],
            S32=normal["S32"][region],
            selected=full[region],
            uniform=fixed[region],
            dual=both[region],
            single=fast[region],
        )
        if k == 16:
            original = cv2.imread(str(folder / f"atb/{j:05}.png"))[:, :, ::-1]
            items["ATB"] = cv2.resize(original, (1280, 720), interpolation=cv2.INTER_CUBIC)[region]
        else:
            with np.load(SAVE / "atb32.npz") as z:
                items["ATB"] = z[str(j)]
        if name == "libby" and k == 16:
            with np.load(LAST / f"local-{j:02}.npz") as check:
                for r in ("raw", "S32", "ATB"):
                    np.testing.assert_array_equal(items[r], check[r])
            for r, prefix in (("uniform", "fixed"), ("dual", "both")):
                np.testing.assert_array_equal(items[r], np.load(DEST / f"entry/{prefix}-{j:02}.npy"))
        panels.append(items)
        original = items["selected"].astype("f")
        metrics.append({a: float(abs(v - original).mean()) for a, v in items.items()})
        output = key(name, k, j)
        if not output.exists():
            with output.open("xb") as fp:
                np.savez_compressed(fp, **items)
    report = dict(
        k=k,
        radius=target,
        ratio=value["ratio"],
        remaining=value["remaining"],
        angular=near,
        frames=len(panels),
        abs_change={a: float(np.mean([r[a] for r in metrics])) for a in metrics[0]},
    )
    if name == "libby":
        report["post"] = readings(panels)
    put(result, report)
    print(name, k, report, flush=True)


def run():
    from route3_ff_motion.post_factors import DEST as LAST
    from route3_ff_motion.post_factors import simulator
    from route3_ff_motion.render import restore
    from src.ff_aperture_response import Response
    from src.ff_input_aperture import InputAperture

    net = simulator(("adaptive",))
    estimator = restore(InputAperture(), DEST / "aug/net.pt")
    angular = restore(Response(True, normalize=True), LAST / "supervised/angular/net.pt")
    for k in (16, 32):
        examine("libby", k, net, estimator, angular)
    for name in ("dog", "goat", "swan"):
        examine(name, 16, net, estimator, angular)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("atb", "local"))
    args = p.parse_args()
    SAVE.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if args.mode == "atb":
        external()
    else:
        run()
