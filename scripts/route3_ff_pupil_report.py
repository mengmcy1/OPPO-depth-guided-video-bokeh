"""Compare the earlier and revised 3DGS + VDA renders on identical DAVIS frames."""

import argparse
import json

import cv2
import numpy as np
import torch
from route3_ff_atb import OUT, ROOT, origin, put
from route3_ff_atb_report import contour, residual
from route3_ff_atb_review import SIZES, common, frames
from route3_ff_flicker import luma, zones
from route3_ff_pupil import DEST, encode, inputs, render_frame
from route3_ff_visuals import grid

PROBES = {"goat": (10, (330, 0, 390, 525)), "swan": (16, (0, 230, 305, 610))}


@torch.inference_mode()
def probes():
    """Use the very same ray integrator for all ablations, including its centre gate."""
    directory = DEST / "ablation"
    directory.mkdir()
    for code, (number, box) in PROBES.items():
        args = next(rest for i, *rest in inputs(code) if i + 1 == number)
        y, x, h, w = box
        area = np.s_[y : y + h, x : x + w]
        fields, focus = args[1:3]
        z = fields["z"][area]
        data = {"coc": fields["K"][0, 0] * 0.025 / 1.4 * (1 / z - 1 / focus)}
        for n in [32, 96, 256, 1024]:
            value, _ = render_frame(*args, samples=n, scale=0, backing="none", crop=box)
            data[f"k{n}"] = encode(value)
        for name, mode in [("filtered", "none"), ("back", "back"), ("full", "resolve")]:
            value, _ = render_frame(*args, backing=mode, crop=box)
            data[name] = encode(value)
        exact = cv2.imread(str(DEST / code / f"{number:03d}.png"))[area][:, :, ::-1]
        error = np.abs(data["full"].astype("f") - exact)[24:-24, 24:-24]
        print(code, "full frame and crop mean interior difference", error.mean(), flush=True)
        np.savez(directory / f"{code}.npz", **data)


def probe_stats(code, row):
    index, (y, x, h, w) = PROBES[code]
    area = np.s_[y : y + h, x : x + w]
    data = dict(np.load(DEST / "ablation" / f"{code}.npz"))
    yx = np.s_[25:170, 30:382] if code == "swan" else np.s_[25:145, 30:420]
    data["new"] = cv2.imread(str(DEST / code / f"{index:03d}.png"))[area][:, :, ::-1]
    for k, im in row.items():
        if k == "atb":
            im = cv2.resize(im, (1280, 720), interpolation=cv2.INTER_CUBIC)
        data[k] = im[area]
    column = np.arange(25, 225)
    top = np.argmax(data.pop("coc")[:, column] > -4, axis=0)
    stats = {}
    for name, rgb in data.items():
        mono = cv2.cvtColor(rgb.astype("f"), cv2.COLOR_RGB2GRAY)
        stats[name] = {
            "hp": float(abs(mono - cv2.blur(mono, (3, 3)))[yx].mean()),
            "mad1024": float(abs(rgb.astype("f") - data["k1024"])[yx].mean()),
        }
        if code == "goat":
            assert np.all((top > 165) & (top < 240))
            band = mono[top[:, None] - np.arange(4, 9), column[:, None]]
            ref = mono[top[:, None] - np.arange(12, 17), column[:, None]]
            stats[name]["outer_minus_far"] = float((band - ref).mean())
    title = "山羊第 10 帧 · 石头外侧亮带" if code == "goat" else "黑天鹅第 16 帧 · 背景颗粒"
    grid(
        title,
        ["输入原片", "ATB", "3DGS + VDA · 旧版", "3DGS + VDA · 修正版"],
        [[data[key] for key in ["raw", "atb", "vda", "hq"]]],
        w=w,
        sub="与播放器同帧。ATB 放大至 720p 取同一裁块。高斯两版均从各自的 720p 视频解码。",
    ).save(DEST / f"{code}-review.png")
    grid(
        title,
        ["旧版 32 点", "只增至 1024 点", "96 点加同层预滤", "修正版 96 点"],
        [[data[key] for key in ["k32", "k1024", "filtered", "new"]]],
        w=w,
        sub="编码前对照，未对成片做平滑。1024 点只用于估计积分误差。",
    ).save(DEST / f"{code}-samples.png")
    return stats


def scene(code):
    root = origin(code)
    masks = np.load(root / "track.npz")["masks"]
    cap = cv2.VideoCapture(str(DEST / code / "bokeh.mp4"))
    history = []
    prev = before = None
    rail = json.loads((OUT / "post-align.json").read_text())
    pole = {j: (x, y) for j, x, y, _ in rail["frames"] if j in (26, 27, 28)}
    pole_values = {}
    checks = {}
    for j, row in frames(code, ["raw", "vda", "atb"]):
        ok, img = cap.read()
        assert ok and img.shape == (720, 1280, 3)
        row["hq"] = img[:, :, ::-1].copy()
        if code in PROBES and j == PROBES[code][0]:
            checks["crop"] = probe_stats(code, row)
        mask = masks[j - 1]
        area = contour(cv2.resize(mask.astype("uint8"), (1024, 576), interpolation=cv2.INTER_NEAREST_EXACT) > 0)
        hf = {}
        for name, im in common(row).items():
            hp = residual(im)
            for zone, selected in area.items():
                hf[f"{zone}_{name}"] = float(hp[selected].mean())
        gray = {k: luma(v).astype("f") for k, v in row.items() if k != "atb"}
        if code == "libby" and j in pole:
            x, y = pole[j]
            for name, image in gray.items():
                for key, a, b in [("centre", -7, 8), ("left", -20, -7), ("band", -20, 21)]:
                    pole_values.setdefault((name, key), []).append(image[y : y + 85, x + a : x + b])
        temporal = {}
        now = zones(mask, code)
        if prev:
            with np.load(root.parent / ("flow-" + code) / f"{j - 1:02d}.npz") as flow:
                p, valid = flow["p"], flow["valid"]
            diff = {k: prev[k] - cv2.remap(v, p, None, cv2.INTER_LINEAR) for k, v in gray.items()}
            for key in ["edge", "distant"] + (["neck_edge"] if code == "swan" else []):
                selected = valid & before[key]
                if key == "distant":
                    selected &= cv2.remap(now[key].astype("f"), p, None, cv2.INTER_LINEAR) > 0.5
                temporal[key + "_n"] = int(selected.sum())
                for name in ("vda", "hq"):
                    temporal[key + "_" + name] = float(
                        abs(diff[name] - diff["raw"])[selected].sum(dtype="float64")
                    )
        prev, before = gray, now
        history.append({"frame": j, "residual": hf, "motion": temporal})
    assert not cap.read()[0] and len(history) == SIZES[code]
    cap.release()
    put(DEST / code / "measurements.json", history)
    if code == "libby":
        checks["pole"] = {}
        for key, ref in rail["summaries"].items():
            steps = {m: np.diff(pole_values[m, key], axis=0) for m in gray}
            values = {m: float(abs(steps[m] - steps["raw"]).mean()) for m in ["vda", "hq"]}
            np.testing.assert_allclose(values["vda"], ref["vda"]["excess27"]["avg"])
            checks["pole"][key] = dict(values, atb=ref["atb"]["excess27"]["avg"])
    avg = {k: np.mean([r["residual"][k] for r in history]) for k in hf}
    ref = json.loads((OUT / code / "summary.json").read_text())
    for region in ["interior", "exterior"]:
        values = {m: float(avg[region + "_" + m] / avg[region + "_raw"]) for m in row if m != "raw"}
        for m in ["atb", "vda"]:
            np.testing.assert_allclose(values[m], ref[region][m])
        checks[region] = values
    motion = {k: sum(r["motion"][k] for r in history[1:]) for k in temporal}
    for key in ["edge", "distant"] + (["neck_edge"] if code == "swan" else []):
        checks[key] = {m: motion[key + "_" + m] / motion[key + "_n"] for m in ["vda", "hq"]}
    render = json.loads((DEST / code / "render.json").read_text())
    assert len(render["frames"]) == len(history)
    zero = [r["zero_psnr"] for r in render["frames"] if "zero_psnr" in r]
    assert len(zero) == 4 and min(zero) > 60
    checks.update(
        n=len(history),
        zero_min=min(zero),
        zero_n=len(zero),
        wall_s=render["seconds"],
        reserved_gib=render["peak_gib"],
    )
    put(DEST / code / "stats.json", checks)
    print(code, checks, flush=True)


def report():
    scenes = {k: json.loads((DEST / k / "stats.json").read_text()) for k in SIZES}
    assert all(v["n"] == SIZES[k] for k, v in scenes.items())
    assert (DEST / "publish/index.html").is_file()
    info = {
        "base": "45c5b28",
        "date": "2026-12-16",
        "run": "Re-use route3-ff-atb-2026-12-16. Frozen v3, VDA disparity, focal target and point track, 50 mm f/1.4. DAVIS 720p, no training or bokeh targets. GPU 0, RTX 5090. Overlapping jobs, wall times are not throughput benchmarks.",
        "old": "vda = 3DGS + VDA, K32. atb = existing Any-to-Bokeh K16, W4, decoding 2, overlap 2. No ATB outputs used to synthesize layers.",
        "candidate": "hq = K96, 16 rays per batch. Source radiance prefilter sigma = 1.35 |r| / (2 sqrt(K)), signed radius range bandwidth 0.7 px. Untracked depth steps only, use far-side support for rear RGB and depth, resolve front ownership on ambiguous narrow strips with RGB and disparity, add disconnections. C unchanged.",
        "diagnostics": {
            "crop": "goat f010 (y330,x0,h390,w525), swan f016 (y0,x230,h305,w610). kN = earlier renderer before encoding. filtered = K96 plus prefilter, back adds rear donors, full adds front resolution, new = full-frame PNG cropped. vda and hq are decoded 720p. ATB bicubic to 720p.",
            "outer_minus_far": "Goat x25:225 only. First y with original signed radius > -4 px in crop. Luma 4-8 rows above minus luma 12-16 rows above, mean, 8-bit units. Post-hoc halo proxy, scene colour also contributes.",
            "hp": "Mean absolute residual of floating-point luma (0-255) against 3x3 box filter. Crop-relative y25:170 x30:382 (swan), y25:145 x30:420 (goat). mad1024 = mean absolute RGB difference from original K1024, not ground truth.",
            "interior_exterior": "Common 1024x576. Frame means of |gray8 - 3x3 mean| averaged over sequence, normalized by raw. Track interior >4 px and exterior >20 px. High texture can be useful detail or noise.",
            "temporal": "720p on input DIS flow with cycle error <=1 px. Mean absolute difference of luma changes versus raw. edge <=2px, distant >24px at both ends. Pole: re-use post-align.json template centers at frames 26-28. Not a pure measure of flicker.",
            "zero": "Check frames 1, 10, 16 and last per clip at zero aperture with centre ray, displayed sRGB PSNR capped at 120 dB.",
        },
        "scenes": scenes,
        "decision": "Comparison candidate only. Pupil undersampling contributes to swan texture. Rock exterior brightness depends on rear and front assignment. Risks include hard contours, darker rim and moving occluders. No promotion to C.",
        "player": "First view per clip embedded, 512x288 tiles in a WebP atlas with JPEG fallback, independent high-resolution WebP on pause, 432x384 rail zoom. Video decoder needed only for optional downloads.",
        "artifacts": {
            "root": str(DEST.relative_to(ROOT)),
            "review": "publish/index.html",
            "summary": "汇总.md",
            "video": "{code}/bokeh.mp4",
            "full": "{code}/measurements.json",
            "crops": "{code}-review.png",
            "ablations": "{code}-samples.png",
        },
    }
    record = ROOT / "03_实验记录/records" / f"{DEST.name}.json"
    if len(json.dumps(info, ensure_ascii=False, indent=2).encode()) >= 300000:
        raise ValueError("Record too large")
    put(record, info)
    print(record, record.stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["probes", *SIZES, "report"])
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    action = parser.parse_args().mode
    if action == "probes":
        probes()
    elif action == "report":
        report()
    else:
        scene(action)
