"""Render the reference arms and pool the camfix-compatible development scores."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from time import monotonic
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image, ImageDraw

from route3_v2data_bokeh_dev15 import (
    CAMFIX, FRAMES, IDEAL, OUR, PANEL_SCENES, ROOT, SAME_DEPTH, arrays, configure_gpu,
    output_frame, packets, read, write,
)

RECORD = ROOT / "03_实验记录/records/route3-v2data-bokeh-baselines-dev15-2026-11-30.json"
IDEAL_ARM = "drbokeh-ideal"
DISPLAY = {
    OUR: "v2@4k＋Query", "bokehme-native": "BokehMe", "mpib-native": "MPIB",
    "drbokeh-native": "Dr.Bokeh", "bokehdiff-native": "BokehDiff", "deeplens-native": "DeepLens",
    "magicbokeh-native": "MagicBokeh", "bokehme-shared-depth": "BokehMe 同深度",
    "mpib-shared-depth": "MPIB 同深度", "drbokeh-shared-depth": "Dr.Bokeh 同深度",
    IDEAL_ARM: "Dr.Bokeh 理想输入", "any2bokeh-native": "Any-to-Bokeh",
}
REGIONS = ("near_in_focus", "far_recoverable", "boundary_2px", "full_image")


def selected_jobs(output):
    from route3_v2data_ffgs import jobs

    prepared = {(scene, frame):meta for scene, frame, _, meta in packets(output)}
    for cohort, scene, frame, unit, entry, _ in jobs():
        if cohort == "development" and (scene, frame) in prepared:
            yield scene, frame, unit, entry, prepared[scene, frame]["cases"]


def save_frame(output, method, scene, frame, images, rows):
    dest = output_frame(output, method, scene, frame)
    arrays(dest.with_suffix(".npz"), **images)
    write(dest.with_suffix(".json"), dict(rows=rows))


def ours(output):
    import torch

    import route3_v2data_E0_v4_optics as optics
    from route3_v2data_E0_evaluate import EInputs
    from route3_v2data_ffgs import aperture_disk, f2_for
    from route3_v2data_B_batch import sha256

    configure_gpu(12)
    started = monotonic()
    net = optics.query_net()
    model, tear, geometry_sha = optics.checkpoint("v2", 4000, stitch=True)
    inputs = EInputs(optics.v3.MODE)
    failures, evaluated = [], 0
    scene_context = None
    last_scene = None
    with torch.inference_mode():
        for scene, frame, unit, entry, cases in selected_jobs(output):
            dest = output_frame(output, OUR, scene, frame)
            if dest.with_suffix(".json").is_file():
                evaluated += len(read(dest.with_suffix(".json"))["rows"])
                continue
            rows, pictures = [], {}
            try:
                x, _ = optics.base.sample(("B", scene, optics.base.ovg.TRAIN_FRAMES.index(frame)))
                K = x["K"][0]
                visible, depth, maximum = optics.build_visible(model, tear, inputs.native(scene, frame), x)
                depth_np = depth.cpu().numpy()
                if scene != last_scene:
                    scene_context = optics.base.gallery.scene_views(dict(unit=unit))
                    last_scene = scene
                views, memory = scene_context
                work = [(case, mode, focus, optics.base.optical_band(depth_np, K, focus, case["fstop"]))
                        for case in cases for mode, focus in (("P", case["our_focus"]), ("G", case["gt_focus"]))]
                store = optics.base.FrameQueries(views, optics.base.pack_frame(
                    views, frame, depth_np, [item[3] for item in work], memory))
            except (ValueError, KeyError, OSError, RuntimeError, FloatingPointError) as error:
                failures.append(dict(scene=scene, frame=frame, reason=str(error)))
                print("QUERY_FRAME_SKIP", scene, frame, str(error), flush=True)
                torch.cuda.empty_cache()
                continue
            for case, mode, focus, band in work:
                try:
                    torch.cuda.synchronize()
                    begin = monotonic()
                    points = store.active("native", focus, case["fstop"])
                    chosen = optics.base.hidden_cloud(net, store, dict(frame=frame, input="native",
                        case=dict(case, focus_m=focus)), K, depth, band, indices=points, placement_depth=maximum)
                    pupil = aperture_disk(64, .05 / (2 * case["fstop"]), device=K.device, dtype=K.dtype)
                    fill = f2_for(unit, entry, frame, x, focus, pupil, version="v1")
                    image = optics.render(visible, chosen, K, focus, pupil, fill)[0]
                    torch.cuda.synchronize()
                    if not np.isfinite(image).all():
                        raise FloatingPointError("Nonfinite RGB")
                    pictures[f"{case['id']}/{mode}"] = image
                    rows.append(dict(case=case["id"], mode=mode, focus_m=focus, protocol=mode,
                                     fstop=case["fstop"], focus_index=case["focus_index"], seconds=monotonic() - begin))
                    del chosen, fill
                except (ValueError, KeyError, OSError, RuntimeError, FloatingPointError) as error:
                    failures.append(dict(scene=scene, frame=frame, case=case["id"], mode=mode, reason=str(error)))
                    print("QUERY_CASE_SKIP", scene, case["id"], mode, str(error), flush=True)
                    torch.cuda.empty_cache()
            save_frame(output, OUR, scene, frame, pictures, rows)
            evaluated += len(rows)
            print("QUERY_RENDERED", scene, frame, evaluated, flush=True)
    write(output / "inventory" / f"{OUR}.json", dict(completed=evaluated, failures=failures,
        geometry_sha256=geometry_sha, query_sha256=sha256(optics.base.QUERY), wall_seconds=monotonic() - started))


def ideal(output):
    from route3_v2data_baseline_dev3_extended import DrBokehWorker, foreground_coverage
    from route3_v2data_ffgs import reference

    started = monotonic()
    worker = DrBokehWorker(output)
    completed, failures, reused = 0, [], 0
    try:
        for scene, frame, unit, _, cases in selected_jobs(output):
            dest = output_frame(output, IDEAL_ARM, scene, frame)
            if dest.with_suffix(".json").is_file():
                completed += len(read(dest.with_suffix(".json"))["rows"])
                continue
            with np.load(output / "inputs" / scene / f"f{frame:03d}.npz") as prepared:
                rgb, K = prepared["rgb"], prepared["K"]
            gt = reference(unit, scene, frame, K)
            depth = np.where(gt["valid"], gt["gt"], 1e4)
            alpha = foreground_coverage(unit, frame)
            support = CAMFIX / "optical-support" / scene / f"f{frame:03d}.npz"
            pictures, rows = {}, []
            with np.load(support) as cached:
                for case in cases:
                    key = case["id"]
                    try:
                        begin = monotonic()
                        row = dict(case=key, mode="G", protocol="G", fstop=case["fstop"],
                                   focus_m=case["gt_focus"], focus_index=case["focus_index"])
                        source = IDEAL / "cases" / scene / f"{key}.json"
                        archived = read(source).get("scores", {}).get("DrBokeh") if source.is_file() else None
                        archived_metrics = archived["metrics"] if archived else None
                        region = REGIONS[case["focus_index"]]
                        if archived and abs(archived["focus_m"] - case["gt_focus"]) < 1e-7 and all(
                            archived_metrics[g]["pixels"] == int(cached[f"{key}/{g}"].sum())
                            for g in ("full_image", "boundary_2px", region)
                        ):
                            row["archived_metrics"] = {k:archived_metrics[k] for k in ("full_image", "boundary_2px", region)}
                            reused += 1
                        if "archived_metrics" not in row or (frame == 30 and scene.split("-")[1] in PANEL_SCENES and case["fstop"] == 1.4):
                            image, _, _ = worker.render(rgb, depth, alpha, case["gt_focus"], K[0, 0], .05 / (2 * case["fstop"]))
                            pictures[f"{key}/G"] = image
                            if "archived_metrics" in row:
                                from src.c1_bokehme import region_sse
                                check = region_sse(image, cached[f"{key}/truth"], cached[f"{key}/full_image"])
                                if abs(check["psnr"] - row["archived_metrics"]["full_image"]["psnr"]) > .01:
                                    del row["archived_metrics"]
                                    reused -= 1
                        rows.append(dict(**row, seconds=monotonic() - begin))
                    except (ValueError, KeyError, OSError, RuntimeError, FloatingPointError) as error:
                        failures.append(dict(scene=scene, frame=frame, case=key, reason=str(error)))
                        print("IDEAL_CASE_SKIP", scene, key, str(error), flush=True)
            save_frame(output, IDEAL_ARM, scene, frame, pictures, rows)
            completed += len(rows)
            print("IDEAL_RENDERED", scene, frame, completed, reused, flush=True)
    finally:
        worker.close()
    write(output / "inventory" / f"{IDEAL_ARM}.json", dict(completed=completed, archived_cases=reused,
        source="2026-11-24 Stage 3 development baselines, GT axial depth and GT foreground coverage",
        failures=failures, wall_seconds=monotonic() - started))


def init_score():
    import cv2
    import torch

    from route3_ldr_u1r import model

    global LPIPS
    cv2.setNumThreads(1)
    LPIPS = model()
    torch.set_num_threads(1)


def score_frame(file):
    from route3_upper_bound_evaluate import score

    scene = file.parent.name
    method = file.parent.parent.name
    support = CAMFIX / "optical-support" / scene / file.with_suffix(".npz").name
    rows, skips = [], []
    cache = file.parents[3] / "score-cache" / method / scene / file.name
    input_meta = file.parents[3] / "inputs" / scene / file.name
    selected = {case["id"] for case in read(input_meta)["cases"]}
    stamp = [file.stat().st_mtime_ns, file.with_suffix(".npz").stat().st_mtime_ns, input_meta.stat().st_mtime_ns]
    if cache.is_file():
        saved = read(cache)
        if saved["source_mtime_ns"] == stamp:
            return saved["rows"], saved["skips"]
    with np.load(support) as cached, np.load(file.with_suffix(".npz")) as image:
        for row in read(file)["rows"]:
            cid, mode = row["case"], row["mode"]
            if cid not in selected:
                continue
            try:
                if "archived_metrics" in row:
                    metrics = row["archived_metrics"]
                else:
                    regions = ("full_image", "boundary_2px", REGIONS[row["focus_index"]])
                    masks = {k:cached[f"{cid}/{k}"] for k in regions}
                    metrics = score(image[f"{cid}/{mode}"], cached[f"{cid}/truth"], masks, LPIPS)
                    if any(metrics[k]["pixels"] != int(mask.sum()) for k, mask in masks.items()):
                        raise FloatingPointError("Score has changed the camfix pixel support")
                rows.append(dict(scene=scene, method=method, case=cid, mode=mode, fstop=row["fstop"],
                                 protocol=row["protocol"], focus_index=row["focus_index"], metrics=metrics))
            except (ValueError, KeyError, OSError, RuntimeError, FloatingPointError) as error:
                skips.append(dict(scene=scene, method=method, case=cid, mode=mode, reason=str(error)))
    write(cache, dict(rows=rows, skips=skips, source_mtime_ns=stamp))
    return rows, skips


def compare(cur, base):
    from route3_v2data_ffgs_report import contrast, pool

    paired = contrast(cur, base)
    shared = [key for key in sorted(cur.keys() & base.keys())
              if cur[key]["pixels"] and cur[key]["pixels"] == base[key]["pixels"]]
    p = pool(cur[key] for key in shared)["psnr"]
    q = pool(base[key] for key in shared)["psnr"]
    return dict(**paired, pooled_db=p - q if p is not None and q is not None else None)


def summarize(rows):
    from route3_v2data_ffgs_report import pool

    tables = {}
    for stop in (1.4, 2.):
        for mode in ("P", "G"):
            runs = [r for r in rows if r["fstop"] == stop and r["mode"] == mode]
            table = {}
            for arm in DISPLAY:
                if not any(r["method"] == arm for r in runs):
                    continue
                table[arm] = {}
                for region in REGIONS:
                    def lookup(which):
                        return {(r["scene"], r["case"]):r["metrics"][region] for r in runs
                                if r["method"] == which and region in r["metrics"]}
                    arm_data = lookup(arm)
                    table[arm][region] = dict(**pool(arm_data.values()), paired=compare(arm_data, lookup(OUR)))
            tables[f"{stop:g}/{mode}"] = table
    return tables


def panel(output, scene, case, all_scores):
    from route3_v2data_ffgs_report import draw_grid, image_scalar
    import route3_v2data_stage1_visualize as gallery
    import cv2

    focus_index = int("focus1" in case)
    support = CAMFIX / "optical-support" / scene / "f030.npz"
    with np.load(support) as cached:
        if f"{case}/truth" not in cached:
            return None
        truth, mask = cached[f"{case}/truth"], cached[f"{case}/{REGIONS[focus_index]}"]
    with np.load(output / "inputs" / scene / "f030.npz") as data:
        rgb = data["rgb"]
    images = [rgb, truth]
    captions = ["输入", "Cycles"]
    for arm, name in DISPLAY.items():
        mode = "G" if arm == IDEAL_ARM else "P"
        source = output_frame(output, arm, scene, 30).with_suffix(".npz")
        image = None
        if source.is_file():
            with np.load(source) as a:
                image = a[f"{case}/{mode}"] if f"{case}/{mode}" in a else None
        if image is None and arm == "any2bokeh-native":
            continue
        metrics = all_scores.get((arm, scene, case, mode), {})
        value = metrics.get(REGIONS[focus_index], {}).get("psnr")
        captions.append(f"{name} {value:.1f}" if value is not None else name)
        images.append(image)
    ours = images[2]
    box = gallery.largest_error_crop(ours if ours is not None else rgb, truth, mask)
    whole = [gallery.rgb_image(a) if a is not None else None for a in images]
    local = [a.crop(box) if a is not None else None for a in whole]
    errors = [image_scalar(np.abs(a - truth).mean(-1), .25, cv2.COLORMAP_INFERNO).crop(box)
              if a is not None else None for a in images]
    ImageDraw.Draw(whole[1]).rectangle(box, outline="yellow", width=2)
    identifier = "dev" + scene.split("-")[1]
    file = output / "panels" / f"{identifier}-{case}.png"
    draw_grid(file, f"{identifier} {case} · P/P1 · Dr.Bokeh 理想输入用 G", captions, [
        ("整图", whole), ("同框局部", local), ("绝对误差 0–0.25", errors),
    ])
    with Image.open(file) as image:
        image.verify()
    return str(file.relative_to(output))


def text_row(out, table):
    from route3_v2data_ffgs_report import show, text_pair

    out.extend(["| 方法 | 近焦焦内 | 远焦可恢复 | 边界 ±2 px | 全图 | 逐场景配对近／远／边界／全图 |",
                "|---|---:|---:|---:|---:|---|"])
    for arm, metrics in table.items():
        values = [f"{show(metrics[r]['psnr'])}／{show(metrics[r]['patch_lpips'], 3)}" for r in REGIONS]
        delta = "／".join(text_pair(metrics[r]["paired"]) for r in REGIONS) if arm != OUR else "基准"
        out.append("| " + " | ".join([DISPLAY[arm], *values, delta]) + " |")


def collect(output):
    from route3_v2data_ffgs_report import contrast, pool

    begun = monotonic()
    rows, scoring_failures = [], []
    files = sorted((output / "predictions").glob("*/development-*/*.json"))
    with ProcessPoolExecutor(max_workers=6, initializer=init_score) as workers:
        for index, (scored, failures) in enumerate(workers.map(score_frame, files), 1):
            rows.extend(scored)
            scoring_failures.extend(failures)
            if index % 40 == 0:
                print("SCORED_FRAMES", index, len(files), "cases", len(rows), flush=True)
    write(output / "scores.json", dict(rows=rows, failures=scoring_failures))
    tables = summarize(rows)
    images = []
    view = {(r["method"], r["scene"], r["case"], r["mode"]):r["metrics"] for r in rows}
    for scene, frame, _, _ in packets(output):
        if frame == 30 and scene.split("-")[1] in PANEL_SCENES:
            for case in ("f030-focus0-N1.4", "f030-focus1-N1.4"):
                link = panel(output, scene, case, view)
                if link:
                    images.append(link)
    inventory = {f.stem:read(f) for f in sorted((output / "inventory").glob("*.json"))}
    skips = [dict(scene=scene, frame=frame, **s) for scene, frame, _, meta in packets(output) for s in meta["skips"]]
    coverage = dict(Counter(r["method"] for r in rows))
    baseline = ROOT / "outputs/route3-v2data-E-query-2026-11-27-01/C/frames"
    replay_pairs = {}
    for mode in ("P", "G"):
        for region in REGIONS[:2]:
            existing = {}
            for file in sorted(baseline.glob("development-*/*.json")):
                for row in read(file):
                    if row["status"] == "evaluated" and row["focus_mode"] == mode and REGIONS[row["focus_index"]] == region:
                        val = row.get("Query") or row.get("far", {}).get("Query")
                        if val:
                            existing[file.parent.name, row["case"]] = val
            current = {(r["scene"],r["case"]):r["metrics"][region] for r in rows if r["method"] == OUR and
                       r["mode"] == mode and r["fstop"] == 1.4 and region in r["metrics"]}
            replay_pairs[f"{mode}/{region}"] = dict(
                current_psnr=pool(current.values())["psnr"], archived_psnr=pool(existing.values())["psnr"],
                **contrast(current, existing))
    atb = inventory.get("any2bokeh-native", dict(status="待跑"))
    record = dict(at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        protocol=dict(development_scenes=15, test=0, frames=FRAMES, stops=[1.4, 2.0], focus=["P", "G"],
                      sensor_size=512, reference="FFGS camfix Cycles 64 pupil samples and optical-support masks",
                      relative_focusing="P1 robust affine disparity fit on common visible GT background; G uses GT subject median",
                      shared_depth=SAME_DEPTH, shared_front="v2@4k decoded front", patch_lpips="AlexNet, 64×64 fixed grid",
                      psnr_pool="SSE/(3*pixels)", radius_mapping="Frozen 11-20 per adapter and stored diffusion calibration"),
        preparation=read(output / "preparation.json"), coverage=coverage, tables=tables, panels=images,
        any_to_bokeh=atb, camfix_baseline_replay=replay_pairs,
        inventory={k:dict(**{a:b for a,b in v.items() if a not in {"failures"}}, failure_count=len(v.get("failures",[])))
                   for k,v in inventory.items()}, score_failures=len(scoring_failures),
        unscored_shared=len(skips), scoring_seconds=monotonic() - begun)
    failures = dict(preparation=record["preparation"]["failures"], shared_cases=skips,
        methods={k:v.get("failures",[]) for k,v in inventory.items()}, scoring=scoring_failures)
    write(output / "failures.json", failures)
    lines = ["# 15 个开发场景的专门虚化基线", "", "## 怎么读", "",
        "读数为合并 PSNR（dB，越高越好）／patch LPIPS（越低越好）。光学参考、评分像素和目标帧沿用 camfix。"
        "近焦焦内和远焦可恢复区对应各自的焦点，边界与全图合并两个焦点。逐场景配对相对 v2@4k＋Query，括号是改善／下降场景数。",
        "原生专用方法输出相对视差，P 栏按登记的 P1 在共同可见背景上用真值拟合。G 使用共享主体上的真值焦距。"
        "同深度的 P 行使用 v2@4k 前层与相同 P 焦距。理想输入行额外使用真值深度、真值前景覆盖率，列在 G 表。",
        "Any-to-Bokeh " + atb.get("status","已评") + "。完整跳过清单见 [failures.json](failures.json)。"]
    for heading, table in tables.items():
        lines.extend(["", f"## f/{heading.replace('/', ' · ')}", ""])
        text_row(lines, table)
    lines.extend(["", "## f/1.4 对照图", "",
        "图中框选 v2@4k＋Query 在目标区域误差最大的 96×96 局部，所有方法共用该框和 0–0.25 色标。"
        "数字为各焦点对应的区域 PSNR。"])
    for image in images:
        scene = image.split("/")[1].split("-")[0]
        focus = "远焦可恢复区" if "focus1" in image else "近焦焦内"
        note = {"dev003":"栏杆与缝隙", "dev004":"网格和细线", "dev005":"细轮廓及其后方背景", "dev008":"船体边缘和周边小结构"}[scene]
        observed = {
            ("dev005", "远焦可恢复区"):"原生 BokehMe 的杆边保持锐利。同深度 BokehMe 的散焦宽度更接近 Cycles，v2@4k 的左侧第一根杆仍有亮段。",
            ("dev008", "近焦焦内"):"Cycles 中船体虚化、下方米色小件较锐利。v2@4k 恢复了船体的散焦，船下白边仍比参照宽。"
        }.get((scene,focus),"")
        lines.append(f"- {scene} 的{focus}，对比{note}。{observed} [{Path(image).stem}]({image})")
    (output / "汇总.md").write_text("\n".join(lines) + "\n")
    write(output / "summary.json", record)
    write(RECORD, record)
    print("BOKEH_SUMMARY", coverage, len(images), round(record["scoring_seconds"],1), flush=True)
