"""Serial, per-process measurements on a common 25-frame RGB input.

Call once per stage. The common video and track are identical for all arms.
Process import time and final video encoding are outside the stage totals.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from route3_ff_atb import OUT, ROOT, put

WORK = ROOT / "outputs/route3-ff-alpha-2026-12-16/cost"
N = 25
FILES = [OUT / "swan/input" / f"{j:05}.png" for j in range(1, N + 1)]


def start():
    torch.cuda.synchronize()
    return time.monotonic()


def sizes():
    return {
        "allocated": torch.cuda.max_memory_allocated() / 2**30,
        "reserved": torch.cuda.max_memory_reserved() / 2**30,
    }


def frames():
    for p in FILES:
        img = cv2.imread(str(p))
        assert img.shape == (720, 1280, 3)
        yield img


def track(bundle):
    from route3_ff_track import subject_track

    masks = subject_track(
        WORK,
        {"roi": (0, 112, 512, 288), "count": N},
        (0.4, 0.66),
        bundle / "sam2.1_hiera_large.pt",
        WORK / "tracker-input",
        ((bgr, 24) for bgr in frames()),
        (1280, 720),
    )
    stacked = np.stack([masks[i] for i in range(N)])
    assert stacked.any((1, 2)).all()
    np.save(WORK / "mask.npy", stacked)
    return {}


def vda():
    from route3_v2data_bokeh_dev15_video import load_video_depth_model

    net, _ = load_video_depth_model()
    ready = start()
    rgb = np.stack([bgr[:, :, ::-1] for bgr in frames()])
    masks = np.load(WORK / "mask.npy")
    t = start()
    disp, _ = net.infer_video_depth(rgb, 1, input_size=518, fp32=False)
    duration = start() - t
    q = ((disp - disp.min()) / (disp.max() - disp.min()) * 255).astype(np.uint8)
    focus = np.array([round(float(r[m].mean() / 255), 5) for r, m in zip(q, masks)])
    np.savez(WORK / "controls.npz", q=q, focus=focus)
    return {
        "core_s": duration,
        "ready_s": start() - ready,
        "parameters": sum(p.numel() for p in net.parameters()),
    }


def atb():
    import route3_v2data_baseline_dev3_video as video
    from route3_v2data_bokeh_dev15 import configure_gpu

    configure_gpu(30)
    torch.manual_seed(0)
    pipe = video.get_pipeline()
    t = start()
    c = np.load(WORK / "controls.npz")
    seq, stats = video.run_clip(
        pipe, WORK / "atb-run", FILES, c["q"], c["focus"], [16.0] * N, 4, 2, range(1, N + 1)
    )
    ready = start() - t
    assert all(x.shape == (576, 1024, 3) for x in seq.values())
    return {
        "core_s": stats["clip_render_s"],
        "ready_s": ready,
        "loaded_modules": {
            k: sum(p.numel() for p in v.parameters())
            for k, v in pipe.components.items()
            if isinstance(v, torch.nn.Module)
        },
    }


def da3():
    from depth_anything_3.api import DepthAnything3
    from route3_ff_video import clip_ranges, letters
    from route3_v2data_prior_da3 import run_mode

    model = DepthAnything3.from_pretrained(str(ROOT / "models/DA3NESTED-GIANT-LARGE-1.1")).eval().cuda()
    ready = start()
    folder = WORK / "inputs"
    folder.mkdir()
    rgb = []
    for j, x in enumerate(frames()):
        a, roi = letters(x)
        assert tuple(roi) == (0, 112, 512, 288)
        np.save(folder / f"{j:06}.npy", a)
        rgb.append(a)
    chunks = []
    for a, b in clip_ranges(N, 11):
        data, stats = run_mode(model, "estimated", list(range(b - a)), rgb[a:b], None, None, 392)
        np.savez(folder / f"prior-{a:06}.npz", **data)
        chunks.append(dict(start=a, end=b, **stats, **sizes()))
    put(WORK / "prior.json", chunks)
    return {
        "core_s": sum(c["seconds"] for c in chunks),
        "ready_s": start() - ready,
        "parameters": sum(p.numel() for p in model.parameters()),
        **{k: max(c[k] for c in chunks) for k in sizes()},
    }


def geometry():
    from route3_ff_video import DEFAULT, estimate

    for i, _, _ in estimate(WORK, DEFAULT / "layers-v3/step-2400.pt"):
        pass
    assert i == N - 1
    return {}


def render_stage(arm, *, front_raster=None, refine_depth=None, destination=WORK):
    from route3_ff_alpha_render import change, model, predict
    from route3_ff_controlled import RADIUS
    from route3_ff_pupil import encode, render_frame
    from route3_ff_track import extend_background, stabilize
    from route3_ff_video import from_cache

    from src.ff_detail import lift
    from src.ff_disparity import disparity_surfaces
    from src.ff_matte import estimate_silhouette
    from src.ff_splat import build_frame, integrate

    w, h = (1280, 720) if arm.endswith("720") else (1024, 576)
    k = 32 if arm.startswith("C") else 96
    net = model() if arm.startswith("alpha") else None
    controls = np.load(WORK / "controls.npz")
    q, fd = controls["q"], controls["focus"]
    masks = np.load(WORK / "mask.npy")
    times = []
    ready = start()
    output = []
    for source, (i, small, fields) in zip(frames(), from_cache(WORK, N), strict=True):
        t = start()
        m = cv2.resize(masks[i].astype("uint8"), (w, h), interpolation=cv2.INTER_NEAREST_EXACT) > 0
        rgb, f = lift(source, small, fields, (0, 112, 512, 288), (w, h))
        lens = f["K"][0, 0] * 0.025 / 1.4
        if arm.startswith("C"):
            f, focus, _ = stabilize(f, m, 0.5)
            f, _ = extend_background(f, m, rgb, focus)
        else:
            radius = RADIUS * w / 1280
            disparity = cv2.resize(q[i].astype("f") / 255, (w, h), interpolation=cv2.INTER_AREA)
            f, focus = disparity_surfaces(f, disparity, float(fd[i]), radius, lens, m)
            extra, _ = extend_background(f, m, rgb, focus, radius_px=int(np.ceil(radius * fd[i])))
            f["z2"] = np.where(m, extra["z2"], f["z2"])
            f["rear"] = np.where(m[..., None], extra["rear"], f["rear"])
        mat = estimate_silhouette(rgb, m, f["z"], focus, focus, lens, 0.5)
        t1 = start()
        if net is not None:
            obs = cv2.resize(source, (w, h), interpolation=cv2.INTER_AREA)[:, :, ::-1]
            mat = change(rgb, f, focus, m, mat, predict(net, obs, m))
        t2 = start()
        if arm.startswith("C"):
            gs = build_frame(
                *[torch.as_tensor(a, device="cuda") for a in (rgb, f["K"], f["z"], f["z2"], f["rear"])],
                f["tears"],
            )
            result = integrate(gs, focus, 1.4, k, silhouette=mat)["layers"]
            del gs
        else:
            result, _ = render_frame(
                rgb, f, focus, m, mat, samples=k, front_raster=front_raster, refine_depth=refine_depth
            )
        output.append(encode(result))
        times.append([t1 - t, t2 - t1, start() - t2])
        if i % 5 == 0:
            print(arm, i + 1, round(start() - ready, 3), flush=True)
    wall = start() - ready
    assert len(output) == N and all(im.shape == (h, w, 3) for im in output)
    np.save(destination / (arm + "-times.npy"), np.asarray(times))
    np.save(destination / (arm + "-rgb.npy"), np.stack(output))
    return {
        "ready_s": wall,
        "core_s": float(np.sum(times)),
        "components": np.sum(times, 0).tolist(),
        "shape": [h, w],
        "samples": k,
        "steady_frame_s": float(np.median(np.sum(times[1:], 1))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage")
    parser.add_argument("--sam-bundle", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    actions = {
        "track": lambda: track(args.sam_bundle),
        "vda": vda,
        "da3": da3,
        "geometry": geometry,
        "atb": atb,
    }
    torch.cuda.reset_peak_memory_stats()
    begin = start()
    with torch.inference_mode():
        result = actions[args.stage]() if args.stage in actions else render_stage(args.stage)
    elapsed = start() - begin
    report = {**sizes(), **result, "elapsed_s": elapsed, "n": N}
    put(WORK / (args.stage + ".json"), report)
    print(args.stage, report, flush=True)


if __name__ == "__main__":
    main()
