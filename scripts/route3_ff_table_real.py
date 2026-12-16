"""Replay the synthetic table's sRGB renderer with the existing real VDA controls.

The reference track may provide the archived focus scalar. Neither that
mask, silhouette protection nor the learned alpha network enters this arm.
"""

import argparse
import time

import cv2
import numpy as np
import torch
from route3_ff_atb import OUT, origin
from route3_ff_controlled import RADIUS
from route3_ff_edge_layers import display, simulate
from route3_ff_edge_review import EDGE, WINDOWS
from route3_ff_expand import ROOT, write
from route3_ff_video import from_cache

from src.ff_coverage_splat import assign, split
from src.ff_detail import lift
from src.ff_disparity import disparity_surfaces
from src.ff_pupil import step_backing
from src.ff_small_splat import SmallSplat

RUN = ROOT / "outputs/route3-ff-table-real-2026-12-17"


@torch.inference_mode()
def render():
    dest = RUN / "frames"
    dest.mkdir(parents=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    fast = SmallSplat(RUN / "kernel")
    t = time.monotonic()
    rows = []
    for code, windows in WINDOWS.items():
        take = {j for a, b, _ in windows for j in range(a, b + 1)}
        folder = OUT / code / "input"
        with np.load(folder / "controls.npz") as con:
            q, zf = con["q"], con["focus"]
        for index, small, prior in from_cache(origin(code), len(q)):
            j = index + 1
            if j not in take:
                continue
            im = cv2.imread(str(folder / f"{j:05d}.png"))
            rgb, f = lift(im, small, prior, (0, 112, 512, 288), (1280, 720))
            assert q[index].shape == rgb.shape[:2] and q[index].dtype == np.uint8
            mask = np.zeros(rgb.shape[:2], bool)
            lens = float(f["K"][0, 0]) * 0.025 / 1.4
            f, focus = disparity_surfaces(
                f, q[index].astype("f") / 255, float(zf[index]), RADIUS, lens, mask, None
            )
            radius = (1 / f["z"] - 1 / focus) * lens
            base, layer, _ = step_backing(rgb, f, mask, focus, lens, resolve=True)
            img = display(rgb)
            base = display(base)
            layer = dict(layer, rear=display(layer["rear"]))
            part = split(img, radius)
            fg, fields, alpha, edit = assign(part, img, base, layer, focus, lens)
            split_image = simulate(fg, fields, focus, alpha, fast)
            plain = simulate(base, layer, focus, None, fast)
            # Select evaluation crops only after rendering the full image.
            with np.load(EDGE / code / f"{j:02}.npz") as ref:
                y, x, h, w = ref["box"]
                sl = np.s_[y : y + h, x : x + w]
                np.testing.assert_array_equal(im[sl][:, :, ::-1], ref["raw"])
                err = float(abs(radius[sl] - ref["unprotected"]).max())
                assert err < 1.0e-4
                band = abs(ref["distance"]) <= 2
            np.savez(
                dest / f"{code}-{j:02}.npz",
                table=split_image[sl],
                plain=plain[sl],
                edit=edit[sl],
                radius=radius[sl],
            )
            row = {
                "clip": code,
                "frame": j,
                "max_coc_error": err,
                "edited": int(edit[sl].sum()),
                "band_pixels": int(band.sum()),
                "band_edited": int((edit[sl] & band).sum()),
            }
            rows.append(row)
            print(code, j, row["band_edited"], row["band_pixels"], round(time.monotonic() - t, 1), flush=True)
    assert len(rows) == 22
    write(
        RUN / "render.json",
        {"rows": rows, "seconds": time.monotonic() - t, "calls": fast.calls, "fallbacks": fast.fallbacks},
    )


def report():
    """Use identical crops and optical flow to compare the old A/B and table renderer."""
    import base64
    import json
    from pathlib import Path

    from route3_ff_edge_report import SCENES, measure
    from route3_ff_expand import RUN as PRIOR
    from route3_ff_expand import read
    from route3_ff_visuals import grid

    render_stats = read(RUN / "render.json")
    old = read(PRIOR / "edges/real-summary.json")
    figures = RUN / "panels"
    figures.mkdir()
    methods = ("raw", "atb", "hq", "network", "table", "plain")
    clips = []
    scores = {}
    for code, idx, n, label, note in SCENES:
        key = code + str(n)
        a, b, _ = WINDOWS[code][idx]
        images = []
        steps = []
        prev = None
        total = changed = 0
        ring = []
        activity = []
        texture = []
        for j in range(a, b + 1):
            with np.load(EDGE / code / f"{j:02}.npz") as d:
                data = {k: d[k] for k in ("raw", "hq", "atb", "distance", "box")}
            with np.load(PRIOR / "edges/narrow" / f"{code}-{j:02d}.npz") as old_b:
                data["network"] = old_b["network"]
            with np.load(RUN / "frames" / f"{code}-{j:02}.npz") as arms:
                data.update(arms)
            row, prev = measure(data, code, j, prev, extra_methods=methods[3:])
            steps.append(row)
            band = abs(data["distance"]) <= 2
            total += int(band.sum())
            changed += int(data["edit"][band].sum())
            diff = abs(data["table"].astype("f") - data["plain"])
            ring.append(float(diff[band].mean()))
            activity.append(int((diff[band].max(-1) > 3).sum()))
            inside = (data["distance"] > 4) & (data["distance"] <= 16)
            texture.append(float((abs(data["radius"][inside]) > 1).mean()))
            ok, img = cv2.imencode(
                ".png", np.hstack([data[x] for x in methods])[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 4]
            )
            if not ok:
                raise OSError(key)
            images.append("data:image/png;base64," + base64.b64encode(img).decode())
            if j == n:
                grid(
                    label + f"    /    第 {j} 帧",
                    ["原片", "ATB", "A · 实拍原版", "B · 网络窄边", "表格方法 · 实拍"],
                    [[data[k] for k in methods[:5]]],
                    320,
                    "B 使用线性光、主体保护和学习覆盖率。最右列使用 sRGB 与颜色分层，沿用同一实拍视差和焦点。",
                ).save(figures / f"{key}.png")
        clips.append({"title": label, "first": a, "last": b, "target": n, "note": note, "images": images})
        temporal = {k: float(np.mean([step[k]["temporal"] for step in steps[1:]])) for k in methods[1:]}
        for arm in ("hq", "network", "atb"):
            np.testing.assert_allclose(temporal[arm], old["means"][key][arm]["temporal"], rtol=1.0e-5)
        scores[key] = {
            "range": [a, b],
            "rim_pixels": total,
            "edited_at_source": changed,
            "over3_on_output": sum(activity),
            "mean_abs_split_difference_8bit": float(np.mean(ring)),
            "interior_over_one_px": float(np.mean(texture)),
            "temporal": temporal,
        }
        print(
            key,
            changed,
            total,
            sum(activity),
            round(np.mean(ring), 3),
            round(np.mean(texture), 3),
            [round(t, 3) for t in temporal.values()],
        )
    template = Path(__file__).with_suffix(".html").read_text()
    with (RUN / "index.html").open("x") as f:
        f.write(template.replace("__DATA__", json.dumps(clips, ensure_ascii=False)))
    record = {
        "run": RUN.name,
        "base": "bab917e",
        "date": "2026-12-17",
        "previous": PRIOR.name,
        "scope": "22 local frames, 6 previous windows. 720p, frozen cached v3, same VDA, scalar focus, aperture radius and 96 pupil samples. No real GT or real PSNR.",
        "methods": {
            "hq": "Previous A, linear with track protection",
            "network": "Prior default B, linear narrow band using learned coverage, track protection",
            "table": "Previous synthetic split algorithm with real VDA. sRGB colour separation, no mask processing after focus selection.",
            "plain": "Table control without split/assign.",
            "atb": "Stored real baseline enlarged from 576p.",
        },
        "measure": "2px on each side of the tracked boundary. Count source edits and actual output differences >3/255 in any channel relative to plain separately. Mean abs RGB in byte levels. Interior 4-16 px absolute VDA radius above 1px. Temporal = input-flow aligned change error in gray levels, lower is closer to source change.",
        "radius": RADIUS,
        "max_radius_error_px": max(row["max_coc_error"] for row in render_stats["rows"]),
        "frames": len(render_stats["rows"]),
        "calls": render_stats["calls"],
        "fallbacks": render_stats["fallbacks"],
        "scores": scores,
        "review": "User still observes a conspicuous translucent rim in previous B. Retain A. Do not attribute synthetic scores to B or to these real crops.",
        "outputs": str(RUN.relative_to(ROOT)),
        "index": ["index.html", "panels/", "render.json"],
    }
    write(ROOT / "03_实验记录/records" / (RUN.name + ".json"), record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["render", "report"])
    if parser.parse_args().mode == "render":
        render()
    else:
        report()
