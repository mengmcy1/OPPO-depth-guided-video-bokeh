"""Score fresh inputs independently of the inference process, including mixed visible pixels."""

import argparse
import os
import time

import cv2
import numpy as np
import torch
from route3_ff_expand import ARCHIVE, MIDDLE, ROOT, RUN, read, schedule, write

METHODS = ("atb", "linear", "srgb")
AREAS = ("full", "near", "defocused", "edge", "edge_mixed", "edge_pure", "edge_front_out", "edge_front_sharp")


def load_frame(name, index):
    folder = ARCHIVE / name
    key = f"{index:05}.png"

    def load(p):
        bgr = cv2.imread(str(p / key))
        if bgr is None or bgr.shape != (576, 1024, 3):
            raise ValueError(str(p))
        return bgr[:, :, ::-1]

    return np.stack(
        [
            load(p)
            for p in [
                folder / "gt_mpib_public_srgb",
                folder / "pred_any2bokeh",
                RUN / name / "linear",
                RUN / name / "srgb",
            ]
        ]
    )


def masks(task, index):
    source = ARCHIVE / task["name"]
    path = next((source / "disparity").glob(f"{index:05}_zf_*.png"))
    q = cv2.imread(str(path), 0)
    focus = float(path.stem.split("_zf_")[1])
    diff = cv2.morphologyEx(q, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
    radius = (q.astype("f") / 255 - focus) * task["strength"]
    edge = diff > 0
    focal = abs(radius) <= 1
    frame = read(source / "metadata.json")["frames"][index]
    assert frame["foreground_depths_m"] == sorted(frame["foreground_depths_m"])
    # Estimate fractional coverage from the archived independent layer labels.
    # Include the background in the identity test so that an opaque background is pure.
    trans = np.ones_like(radius)
    maximum = np.zeros_like(radius)
    for file in frame["foreground_files"]:
        coverage = cv2.imread(str(source / file), -1)[:, :, 3].astype("f") / 255
        maximum = np.maximum(maximum, trans * coverage)
        trans *= 1 - coverage
    mixed = np.maximum(maximum, trans) < 0.95
    return {
        "full": np.ones_like(edge),
        "near": ~edge & focal,
        "defocused": ~edge & ~focal,
        "edge": edge,
        "edge_mixed": edge & mixed,
        "edge_pure": edge & ~mixed,
        "edge_front_out": edge & ~focal,
        "edge_front_sharp": edge & focal,
    }


def zones(task, index, frames):
    y = frames.astype("f") / 255.0
    err = np.square(y[1:] - y[:1]).sum(-1)
    out = {}
    for label, mask in masks(task, index).items():
        out[label] = [int(mask.sum()), *err[:, mask].sum(1, dtype="float64").tolist()]
    for labels in [
        ("near", "defocused", "edge"),
        ("edge_mixed", "edge_pure"),
        ("edge_front_out", "edge_front_sharp"),
    ]:
        np.testing.assert_allclose(
            sum(np.array(out[k]) for k in labels), out["full" if len(labels) == 3 else "edge"], rtol=1.0e-7
        )
    return out


def load_metrics():
    os.environ.setdefault("TORCH_HOME", str(ROOT / "models/metrics"))
    import lpips
    from torchmetrics.functional.image import structural_similarity_index_measure

    return lpips.LPIPS(net="squeeze", version="0.1").eval().cuda(), structural_similarity_index_measure


def tensor(x):
    return torch.from_numpy(x).cuda().float().permute(0, 3, 1, 2).contiguous() / 255


def score_frame(t, metrics, methods=METHODS):
    perceptual, ssim = metrics
    scores = {}
    for i, key in enumerate(methods, 1):
        pred = t[i : i + 1]
        truth = t[:1]
        scores[key] = {
            "mse": float((pred - truth).square().mean()),
            "SSIM": float(ssim(pred, truth, data_range=1.0)),
            "LPIPS": float(perceptual(pred * 2 - 1, truth * 2 - 1)),
        }
    return scores


def summarize_series(values, methods=METHODS):
    result = {}
    for key in methods:
        avg = {m: float(np.mean([v[key][m] for v in values])) for m in ("mse", "SSIM", "LPIPS")}
        avg["PSNR"] = float(-10 * np.log10(avg.pop("mse")))
        result[key] = avg
    return result


def wait_frame(name, j):
    trigger = RUN / name / f"{j:05}.json"
    while not trigger.is_file():
        if (RUN / "render.json").exists():
            raise ValueError(f"Missing {name} {j}")
        time.sleep(2)


def middle(plan, metrics):
    for i, row in enumerate(plan, 1):
        name = row["name"]
        target = RUN / name / "check.json"
        if target.exists():
            continue
        wait_frame(name, MIDDLE)
        raw = load_frame(name, MIDDLE)
        record = {
            "areas": zones(row, MIDDLE, raw),
            "scores": summarize_series([score_frame(tensor(raw), metrics)]),
        }
        write(target, record)
        if i % 20 == 0:
            print("middle", i, flush=True)
    print("middle finished", len(plan), flush=True)


def videos(plan, metrics):
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

    weights = Raft_Large_Weights.DEFAULT
    flow = raft_large(weights=weights).eval().cuda()
    preprocess = weights.transforms()
    old = {
        r["scene"]: r
        for r in read(ROOT / "03_实验记录/records/any2bokeh-mpib-public-proxy-200-20260928.json")["rows"]
    }
    for task in plan:
        if not task["video"]:
            continue
        name = task["name"]
        target = RUN / name / "clip-scores.json"
        if target.exists():
            continue
        wait_frame(name, 24)
        prev = None
        values = []
        temporal = []
        for j in range(25):
            wait_frame(name, j)
            raw = load_frame(name, j)
            t = tensor(raw)
            values.append(score_frame(t, metrics))
            if prev is not None:
                motion = {}
                for i, key in enumerate(METHODS, 1):
                    if key == "atb":
                        continue
                    a, b = preprocess(prev[[i, 0]], t[[i, 0]])
                    f = flow(a, b)[-1]
                    motion[key] = float(abs(f[0] - f[1]).mean())
                change = t - prev
                rm = abs(change[1:] - change[:1]).mean((1, 2, 3)).tolist()
                temporal.append({"FD": motion, "RM": dict(zip(METHODS, rm))})
            prev = t
        result = summarize_series(values)
        for key in METHODS:
            result[key]["RM"] = float(np.mean([r["RM"][key] for r in temporal]))
            result[key]["FD"] = (
                old[name]["FD"] if key == "atb" else float(np.mean([r["FD"][key] for r in temporal]))
            )
        for key, attr in [("PSNR", "PSNR_clip_mse"), ("LPIPS", "LPIPS"), ("RM", "RM")]:
            np.testing.assert_allclose(result["atb"][key], old[name][attr], atol=2.0e-5)
        write(target, {"scores": result, "frames": values, "temporal": temporal})
        print("video", name, "ok", flush=True)


def layer_path(name, j):
    return RUN / "edges" / ("all" if j == MIDDLE else "clips") / name


def layer_frame(name, j, include_atb=False):
    folder = layer_path(name, j)
    end = time.monotonic() + 1800
    while not (folder / f"{j:05d}.json").is_file():
        if time.monotonic() > end:
            raise TimeoutError(folder)
        time.sleep(1)
    src = ARCHIVE / name
    files = [src / f"gt_mpib_public_srgb/{j:05d}.png", folder / f"{j:05d}-split.png"]
    if include_atb:
        files.append(src / f"pred_any2bokeh/{j:05d}.png")
    frames = np.stack([cv2.imread(str(path))[:, :, ::-1] for path in files])
    assert frames.shape == (len(files), 576, 1024, 3)
    return frames


def layers(plan, metrics):
    """Score projected two-layer images on exactly the same pixels and transitions."""
    from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

    weights = Raft_Large_Weights.DEFAULT
    flow = raft_large(weights=weights).eval().cuda()
    preprocess = weights.transforms()
    for i, task in enumerate(plan):
        name = task["name"]
        p = layer_path(name, MIDDLE)
        if not (p / "check.json").exists():
            raw = layer_frame(name, MIDDLE)
            result = score_frame(tensor(raw), metrics, ("split",))
            detail = {"scores": summarize_series([result], ("split",)), "areas": zones(task, MIDDLE, raw)}
            ref = read(p / f"{MIDDLE:05}.json")
            np.testing.assert_allclose(
                detail["scores"]["split"]["PSNR"], ref["scores"]["split"]["full"], atol=2.0e-5
            )
            write(p / "check.json", detail)
        if i % 20 == 0:
            print("edge middle", i, flush=True)
    for i, task in enumerate(plan):
        if not task["video"]:
            continue
        name = task["name"]
        d = layer_path(name, 0)
        if (d / "clip-scores.json").exists():
            continue
        values = []
        temporal = []
        prev = None
        for j in range(25):
            t = tensor(layer_frame(name, j, i == 0))
            values.append(score_frame(t, metrics, ("split",)))
            if j > 0:
                delta = t - prev
                a, b = preprocess(prev, t)
                f = flow(a, b)[-1]
                step = {"FD": float(abs(f[0] - f[1]).mean()), "RM": float(abs(delta[0] - delta[1]).mean())}
                if i == 0:
                    step["atb_verification"] = float(abs(f[0] - f[2]).mean())
                temporal.append(step)
            prev = t
        summary = summarize_series(values, ("split",))
        for key in ["FD", "RM"]:
            summary["split"][key] = float(np.mean([z[key] for z in temporal]))
        record = {"scores": summary, "frames": values, "temporal": temporal}
        if i == 0:
            original = read(RUN / name / "clip-scores.json")["scores"]["atb"]["FD"]
            measured = float(np.mean([x["atb_verification"] for x in temporal]))
            record["atb_FD_check"] = [original, measured]
            print("FD cross check", original, measured)
        write(d / "clip-scores.json", record)
        print("edge video", name, "ok", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["middle", "video", "both", "layers"])
    opt = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    plan = schedule()
    assert plan == read(RUN / "plan.json")
    with torch.inference_mode():
        models = load_metrics()
        if opt.mode == "layers":
            layers(plan, models)
        else:
            if opt.mode != "video":
                middle(plan, models)
            if opt.mode != "middle":
                videos(plan, models)
