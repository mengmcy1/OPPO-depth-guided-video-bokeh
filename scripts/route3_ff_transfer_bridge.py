"""Post-hoc window transition check on the libby clip, including a matched movie."""

import json

import cv2
import numpy as np
from route3_ff_flicker import ROOT, raw, score, zones
from route3_ff_track_review import TRANSFER as RUN
from route3_ff_track_review import webm
from route3_ff_transfer import annotations
from route3_ff_visuals import grid, video_frames, writer


def film():
    folder = RUN / "web/libby"
    inputs = raw("libby", 33)
    normal, extra = [video_frames(RUN / f"libby-{k}/bokeh.mp4", 33) for k in ["C", "bridge"]]
    with writer(folder / "bridge.mp4", 24) as movie:
        for i, (a, b, c) in enumerate(zip(inputs, normal, extra, strict=True), 1):
            sub = np.s_[330:600, 360:840]
            sheet = grid(
                f"隔栏奔跑    /    第 {i:02d} 帧    ·    11 帧一组",
                ["输入原片", "C    分窗直切", "C    跨窗融合"],
                [[a, b, c], [a[sub], b[sub], c[sub]]],
                624,
                "下排取固定位置。第 11 到 12 帧和第 22 到 23 帧切换预测窗口。",
            )
            movie.append_data(np.asarray(sheet))
            if not cv2.imwrite(str(folder / f"bridge-{i}.webp"), c[:, :, ::-1], [cv2.IMWRITE_WEBP_QUALITY, 93]):
                raise OSError("Failed to save bridge view")
    webm("libby", "bridge.mp4")


def evaluate():
    normal, bridge = RUN / "libby-C", RUN / "libby-bridge"
    truth = annotations("libby", 33)
    with np.load(normal / "track.npz") as f, np.load(bridge / "track.npz") as g:
        np.testing.assert_array_equal(f["masks"], g["masks"])
    dest = RUN / "libby-bridge-score.json"
    if not dest.exists():
        score("libby", bridge, dest, root=RUN, count=33, manual=truth)
    results = {}
    for label, root, path in [("C", normal, RUN / "libby-guard-score.json"), ("bridge", bridge, dest)]:
        render = json.loads((root / "render.json").read_text())
        assert render["bridge"] == (label == "bridge") and render["soft_silhouette"] and render["smooth"] == 1
        frames = []
        for i, (mask, v) in enumerate(zip(truth, render["frames"], strict=True)):
            with np.load(root / "gaussians" / f"{i:06d}.npz") as f:
                depth = f["z"][112:400]
            far = (
                cv2.resize(
                    zones(mask, "libby")["distant"].astype("uint8"),
                    (512, 288),
                    interpolation=cv2.INTER_NEAREST_EXACT,
                )
                > 0
            )
            radius = v["fx"] * 0.025 / 1.4 * abs(1 / depth[far] - 1 / v["focus"])
            frames.append(
                {"frame": i + 1, "focus": v["focus"], "fx": v["fx"], "radius": float(np.median(radius))}
            )
        with (RUN / f"libby-{label}-radius.json").open("x") as f:
            json.dump(frames, f, indent=2)
        ref = json.loads(path.read_text())
        pair_scores = {}
        for name in ("edge", "distant"):
            rows = [t for t in ref["pairs"] if t["zone"] == name]
            splits = {
                "all": rows,
                "others": [r for r in rows if r["pair"][0] not in (11, 22)],
                "11-12": [rows[10]],
                "22-23": [rows[21]],
            }
            pair_scores[name] = {
                key: {
                    measure: float(
                        np.average(
                            [r[measure]["mean"] for r in group], weights=[r[measure]["n"] for r in group]
                        )
                    )
                    for measure in ["delta", "temporal"]
                }
                for key, group in splits.items()
            }
        dr = np.abs(np.diff([f["radius"] for f in frames]))
        results[label] = {
            "seam_neighbours": [frames[j] for j in [10, 11, 21, 22]],
            "mean_radius_step": float(dr.mean()),
            "max_step": float(dr.max()),
            "pooled_mean": pair_scores,
            "pooled_delta_p95": {k: v["delta"]["p95"] for k, v in ref["merged"].items()},
        }
    record = {
        "base": "79ef96e",
        "protocol": "Exploratory follow-up to route3-ff-transfer-2026-12-16. Same libby autofocus, same 33 frames and masks. C versus C plus two extra overlapping DA3 windows. Region statistics from the same annotation bands, scored with source-only flow. Radius on predicted visible layer, before background extension. Masks are evaluation-only.",
        "results": results,
        "outputs": str(RUN.relative_to(ROOT)),
        "film": "web/libby/bridge.mp4",
    }
    print(json.dumps(results), flush=True)
    with (ROOT / "03_实验记录/records" / f"{RUN.name}-bridge.json").open("x") as f:
        json.dump(record, f, indent=2)


if __name__ == "__main__":
    cv2.setNumThreads(2)
    evaluate()
