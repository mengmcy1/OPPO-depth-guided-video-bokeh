"""Inspect real part/whole clicks and high RAFT distance on moving development shots."""

import argparse
import json

import cv2
import numpy as np
import torch
from route3_ff_atb import put

from route3_ff_motion.metrics import (
    METHODS,
    MOVIE,
    RUN,
    N,
    models,
    outputs,
    quality,
    sample,
)
from route3_ff_motion.whole import DEST, changed


def load(path):
    return json.loads(path.read_text())


def check_motion(root, mode, flow, preprocess):
    info = load(root / "scene.json")
    assert info["kind"] in ("motion", "tilt")
    frames = []
    masks = []
    for i in range(N):
        images, a = outputs(root, mode, i)
        frames.append(images)
        masks.append(cv2.resize(a, (1024, 576), interpolation=cv2.INTER_AREA))
    prev = None
    sums = []
    static_counts = np.zeros(3, dtype=np.int64)
    for i, packed in enumerate(frames):
        curr = torch.from_numpy(packed).cuda().permute(0, 3, 1, 2).contiguous().float() / 255
        if prev is not None:
            a, b = preprocess(prev, curr)
            result = flow(a, b)[-1]
            fd = (result - result[0:1]).abs().mean(1)
            static = cv2.dilate(np.maximum(masks[i - 1], masks[i]), np.ones((49, 49), "uint8")) < 0.001
            static_counts += [
                int(static.sum()),
                int((static & np.any(packed[2] != packed[-1], axis=-1)).sum()),
                int((static & np.any(frames[i - 1][2] != frames[i - 1][-1], axis=-1)).sum()),
            ]
            # Keep fully covered pixels around the source point. The foreground
            # translates by a known velocity. The background stays stationary.
            body = cv2.erode(masks[i - 1], np.ones((11, 11), "uint8")) > 0.999
            if not body.any() or not static.any():
                raise ValueError(root)
            expected = result.new_tensor(info["velocity"])[None, :, None, None] * 0.8
            measures = {
                "fd": fd.mean((1, 2)),
                "fd_static": fd[:, static].mean(1),
                "static_contribution": fd[:, static].sum(1) / fd.shape[1:].numel(),
                "background_flow": result.abs().mean(1)[:, static].mean(1),
                "foreground_flow_error": (result - expected).abs().mean(1)[:, body].mean(1),
                "static_image_change": abs(prev - curr).mean(1)[:, static].mean(1),
            }
            sums.append({k: v.cpu().numpy().tolist() for k, v in measures.items()})
        prev = curr
    summary = {k: np.array([r[k] for r in sums]).mean(0).tolist() for k in sums[0]}
    actual = load(RUN / "metrics" / mode / (root.name + ".json"))["mean"]
    np.testing.assert_allclose(
        summary["fd"][1:], [actual[name]["FD"] for name in METHODS], rtol=0.001, atol=1.0e-5
    )
    put(RUN / "metrics" / mode / (root.name + "-flow.json"), sums)
    return summary, static_counts.tolist()


@torch.inference_mode()
def numeric():
    nets = models()
    root = DEST / "tilt-02"
    frames, areas, iou = sample(root, "tilt-vda", reference=RUN / "tilt/tilt-02")
    current = quality(frames, nets)
    put(DEST / "rabbit.json", {"mean": current, "edge": {k: v.tolist() for k, v in areas.items()}, "iou": iou})
    print("whole", current, flush=True)
    checked = {}
    studies = {"methods": ["reference", *METHODS]}
    for root, tag in [
        (MOVIE / "sequence-13", "flat"),
        (RUN / "tilt/tilt-10", "tilt-vda"),
        (RUN / "tilt/tilt-07", "tilt-vda"),
    ]:
        stats, checked[root.name] = check_motion(root, tag, nets[2], nets[3])
        studies[root.name] = stats
        print(
            root.name,
            "FD",
            np.round(stats["fd"], 3),
            "static",
            np.round(stats["static_contribution"], 3),
            flush=True,
        )
    put(RUN / "metrics/flow-issues.json", studies)
    put(RUN / "metrics/static-check.json", checked)


def real():
    from route3_ff_visuals import grid

    from route3_ff_motion.scores import average, full_measure
    from route3_ff_motion.validation import check_annotation, load_images
    from src.ff_alpha import distance

    out = {}
    panels = []
    for code, source in changed():
        root = DEST / code
        count = len(np.load(root / "track.npz")["masks"])
        synthetic = code.startswith("tilt-")
        prev = None
        values = []
        for i in range(count):
            if synthetic:
                raw = cv2.imread(str(source / f"input/{i + 1:05}.png"))[:, :, ::-1]
                before = np.load(source / f"joint-vda/{i:03}.npz")["adaptive"]
                methods = {
                    "atb": cv2.resize(
                        cv2.imread(str(source / f"atb/{i + 1:05}.png")),
                        (1280, 720),
                        interpolation=cv2.INTER_CUBIC,
                    )[:, :, ::-1]
                }
            else:
                d, methods, _ = load_images(code, i + 1, ["evidence"])
                before = methods["adaptive"]
                raw = d["raw"]
            now = np.load(root / f"joint-vda/{i:03}.npz")["adaptive"]
            anew = cv2.resize(
                cv2.imread(str(root / f"atb/{i + 1:05}.png")), (1280, 720), interpolation=cv2.INTER_CUBIC
            )[:, :, ::-1]
            if i == count // 2:
                panels.append([raw, methods["atb"], anew, before, now])
            if synthetic:
                continue
            track = distance(check_annotation(code, i + 1)[0])
            flow = None
            if i > 0:
                with np.load(source.parent / f"flow-{code}/{i:02}.npz") as x:
                    flow = x["p"], x["valid"]
            result, prev = full_measure(
                raw, track, {"ATB": methods["atb"], "ATB-wide": anew, "R3": before, "R3-wide": now}, prev, flow
            )
            values.append(result)
        if not synthetic:
            out[code] = average(values)
    grid(
        "同一次点击 / 通过跟踪重新计算焦点",
        ["原片", "ATB · 原选择", "ATB · 整体", "R3 · 原选择", "R3 · 整体"],
        panels,
        337,
        "前两行是实拍，底行是合成诊断。每一对共用输入深度，只改变首帧的主体选择。",
    ).save(DEST / "views.png")
    put(DEST / "real.json", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["real", "numeric"])
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if parser.parse_args().mode == "numeric":
        numeric()
    else:
        real()
