"""Summarize DA3 conditioning and line up the image evidence."""
import argparse
from collections import Counter, defaultdict
import json

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from route3_ovg_subpixel import save_json
from route3_v2data_A_modules import A_SHA, FROZEN, OUT as MODULES
from route3_v2data_B_inputs import cameras, formal_unit
from route3_v2data_da3_conditioning_eval import ARMS, BRANCHES, FITTED, OUT, PANELS, ROOT, TRAIN_FRAMES, dev_jobs, read
from route3_v2data_ffgs import reference
from route3_v2data_ffgs_report import draw_grid, image_scalar, pool
from route3_v2data_stage1_visualize import largest_error_crop, rgb_image
from route3_v2data_thin_depth_report import joined_pairs

REGIONS = {"near_in_focus": "焦内", "far_recoverable": "可恢复",
           "boundary_2px": "边界 ±2 px", "full_image": "全图"}
KEY_SCENES = ("002", "004", "005")
STAGES = ("DA3", "A_fixed_focus", "A_actual_focus")
COMPARE = list(dict.fromkeys(
    [(a, b) for a in ARMS for b in ("E0", "E1") if a != b]
    + [("E6", "E4b"), ("E6s", "E1"), ("X1", "E0"), ("X2", "E1"), ("E6s", "E6")]
))
RECORD = ROOT / "03_实验记录/records/route3-v2data-da3-conditioning-2026-12-14.json"


def slug(scene):
    return scene.split("-")[1]


def setting(row, region):
    return f"{row['mode']}/f{row['stop']:g}/focus{row['focus_index']}/{region}"


def optical(rows):
    result = defaultdict(lambda: defaultdict(dict))
    for arm, scene, row in rows:
        for region in REGIONS:
            if region in row["scores"]:
                key = scene, row["case"], row["mode"]
                result[setting(row, region)][arm][key] = row["scores"][region]
    return result


def score_pool(rows):
    return pool([row for row in rows if row["pixels"]])


def summarize_cells(cells, comparisons):
    result = {}
    for cell, arms in sorted(cells.items()):
        absolute = {}
        for arm, rows in arms.items():
            by_scene = defaultdict(list)
            for (scene, _, _), row in rows.items():
                by_scene[scene].append(row)
            scenes = {s: score_pool(v) for s, v in by_scene.items()}
            values = [v["psnr"] for v in scenes.values() if v["psnr"] is not None]
            absolute[arm] = dict(**score_pool(rows.values()), per_scene=scenes,
                                 scene_median=float(np.median(values)) if values else None)
        paired = {f"{a}-{b}": joined_pairs(arms[a], arms[b])
                  for a, b in comparisons if a in arms and b in arms}
        result[cell] = dict(absolute=absolute, paired=paired)
    return result


def recovery(cells):
    result = {}
    for cell, arms in cells.items():
        if not {"E0", "E1"} <= arms.keys():
            continue
        scopes = {}
        for scope in ("all", "key-scenes", *KEY_SCENES):
            values = {}
            for arm, rows in arms.items():
                shared = rows.keys() & arms["E0"].keys() & arms["E1"].keys()
                shared = sorted(k for k in shared if scope == "all" or
                                (slug(k[0]) in KEY_SCENES if scope == "key-scenes" else slug(k[0]) == scope))
                scores = [score_pool([arms[a][k] for k in shared]) for a in ("E0", "E1", arm)]
                if not shared or not scores[0]["pixels"]:
                    continue
                if len({x["pixels"] for x in scores}) != 1:
                    raise ValueError(f"Recovery score support differs in {cell}/{scope}/{arm}")
                base, worse, new = [v["sse"] for v in scores]
                denom = worse - base
                values[arm] = dict(E0_sse=base, E1_sse=worse, sse=new,
                                   recovered=(worse-new)/denom if denom > 0 else None,
                                   psnr=scores[2]["psnr"], pixels=scores[2]["pixels"], cases=scores[2]["cases"])
            scopes[scope] = values
        result[cell] = scopes
    return result


def quantile(values, ranks):
    return [float(x) for x in np.quantile(values, ranks)] if len(values) else [None] * len(ranks)


def vector(parts):
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.float32)


def coc_stats(pred, truth):
    diff = pred - truth
    eligible = np.abs(truth) > 1
    n = int(eligible.sum())
    signed, = quantile(diff, [.5])
    absolute, tail = quantile(np.abs(diff), [.5, .9])
    return dict(n=len(diff), signed_p50=signed, abs_p50=absolute, abs_p90=tail, gt_over1=n,
                wrong_sign=int((eligible & (pred * truth < 0)).sum()) / n if n else None,
                underblur=int((eligible & (np.abs(pred) <= 1)).sum()) / n if n else None)


def delta_stats(values):
    a, b = quantile(np.abs(values), [.5, .9])
    return dict(signed_p50=quantile(values, [.5])[0], abs_p50=a, abs_p90=b)


def reference_focus_offsets(frames):
    """Translate the stored G/P2 CoC vectors to the physical Cycles focus."""
    planned = {(name, frame): {c["id"]: c["focus_m"] for c in cases}
               for _,name,frame,_,_,cases in dev_jobs()}
    result = {}
    for _,row in frames:
        scene,frame = row["scene"],row["frame"]
        K,_ = cameras(formal_unit(scene))
        values = {}
        for case, meta in row["arms"]["E0"]["coc"].items():
            reference_m = planned[scene,frame][case]
            g_m = meta["GT_focus"]
            delta = float(K[0,0])*.05/(2*meta["stop"])*(1/g_m-1/reference_m)
            values[case] = dict(G_P2_m=g_m, Cycles_m=reference_m, add_to_stored_truth_px=delta)
        result[scene,frame] = values
    return result


def coc_tables(frames, strength, offsets):
    vectors = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(lambda: defaultdict(int))
    alignment = defaultdict(lambda: defaultdict(list))
    for path, row in frames:
        scene = row["scene"]
        tag = slug(scene)
        scopes = ("all", tag) if tag in KEY_SCENES else ("all",)
        with np.load(path.parent / "coc.npz") as data:
            for arm, values in row["arms"].items():
                for case, meta in values["coc"].items():
                    base = f"{arm}/{case}/"
                    cell = f"f{meta['stop']:g}/focus{meta['focus_index']}"
                    available = base + "truth" in data
                    cols = {key[len(base):]: data[key] for key in data.files if key.startswith(base)} if available else {}
                    if available:
                        cols["truth"] += offsets[scene,row["frame"]][case]["add_to_stored_truth_px"]
                    for scope in scopes:
                        key = f"{scope}/{arm}/{cell}"
                        for target in ("support", "missing", "valid"):
                            counts[key][target] += meta[target]
                        for column, samples in cols.items():
                            vectors[key][column].append(samples)
        align_path = path.parent / "DA3-alignment.npz"
        if align_path.is_file():
            with np.load(align_path) as data:
                for name in data.files:
                    arm, key = name.split("/", 1)
                    samples = data[name]
                    if key.endswith("_log_depth_ratio"):
                        alignment[scene, arm][key].append(samples)
                        continue
                    case, term = key.split("/", 1)
                    if term=="truth":
                        samples += offsets[scene,row["frame"]][case]["add_to_stored_truth_px"]
                    meta = row["arms"][arm]["coc"][case]
                    for scope in scopes:
                        cell = f"align/{scope}/{arm}/f{meta['stop']:g}/focus{meta['focus_index']}"
                        vectors[cell][term].append(samples)
    by_frame = frames_by_key(frames)
    for path, row in strength:
        scene = row["scene"]
        frame = by_frame[scene, 30]
        held = path.parent / "held-CoC.npz"
        if not held.is_file():
            continue
        with np.load(held) as data:
            for name in data.files:
                arm, case, term = name.split("/")
                meta = frame["arms"][arm]["coc"][case]
                cell = f"strength/{arm}/f{meta['stop']:g}/focus{meta['focus_index']}"
                vectors[cell][term].append(data[name])
    detailed = {}
    for key in sorted(counts.keys() | vectors.keys()):
        vals = {k: vector(v) for k, v in vectors[key].items()}
        truth = vals.get("truth", np.empty(0, np.float32))
        stages = ("pre", "post") if key.startswith("align/") else (
            ("before", "after") if key.startswith("strength/") else STAGES)
        count = dict(counts[key])
        if count:
            count["missing_ratio"] = count["missing"]/count["support"] if count["support"] else None
        detailed[key] = dict(count, stages={s: coc_stats(vals.get(s, np.empty(0, np.float32)), truth) for s in stages})
        for inc in ("depth_increment", "focus_increment"):
            if inc in vals:
                detailed[key][inc] = delta_stats(vals[inc])
    depth = defaultdict(dict)
    shapes = defaultdict(list)
    for (scene, arm), raw in alignment.items():
        values = {}
        for label in ("pre", "post"):
            lr = vector(raw[f"{label}_log_depth_ratio"])
            bias, = quantile(lr, [.5])
            if bias is None:
                values[label] = dict(pixels=0, depth_ratio_p50=None, absrel_p50_p90=[None, None],
                                     scene_centered_abs_log_p50_p90=[None, None])
                continue
            shape = abs(lr-bias)
            shapes[arm, label].append(shape)
            values[label] = dict(pixels=len(lr),depth_ratio_p50=float(np.exp(bias)),
                                 absrel_p50_p90=quantile(abs(np.expm1(lr)), [.5, .9]),
                                 scene_centered_abs_log_p50_p90=quantile(shape, [.5, .9]))
        depth[arm][scene] = values
    shape_pool = {f"{arm}/{kind}": quantile(vector(v), [.5, .9]) for (arm, kind), v in shapes.items()}
    return detailed, dict(per_scene=depth, scene_centered_abs_log_p50_p90=shape_pool)


def frames_by_key(frames):
    return {(r["scene"], r["frame"]): r for _, r in frames}


def resource_tables(frames, strength):
    second = [read(p) for p in sorted((OUT / "second-pass").glob("*/*/receipt.json"))]
    first_times = {r["scene"]: r["first_pass_archived_seconds"] for r in second}
    rendering = defaultdict(list)
    for _, f in frames:
        for arm, dt in f["seconds"].items():
            rendering[arm].append(dt)
    strength_receipt = OUT/"strength-receipt.json"
    run_seconds = [float(line.split()[-1]) for line in (OUT/"evaluate.log").read_text().splitlines()
                   if line.startswith("DA3_CONDITION_EVAL ")]
    return dict(second_pass={
                    a: dict(windows=len(rows), inference_total_seconds=sum(v["inference_seconds"] for v in rows),
                            inference_median_seconds=float(np.median([v["inference_seconds"] for v in rows])),
                            max_allocated_gib=max(v["peak"]["allocated_gib"] for v in rows),
                            max_reserved_gib=max(v["peak"]["reserved_gib"] for v in rows))
                    for a in BRANCHES if (rows := [v for v in second if v["arm"] == a])},
                second_pass_wall=read(OUT / "second-pass-receipt.json"),
                first_pass_archived=dict(windows=len(first_times),
                                         median_seconds=quantile([v for v in first_times.values() if v is not None], [.5])[0],
                                         added_forward_count=0),
                evaluation=dict(
                    wall_seconds=max(run_seconds,default=None),
                    arm_wall_seconds={a: sum(v) for a, v in rendering.items()},
                    arm_median_seconds={a: float(np.median(v)) for a, v in rendering.items()},
                    convention="Archive reuse or A forward plus optics, depending on arm. Excludes CoC and artifact serialization."),
                strength_held_optics_seconds=sum(a["seconds"] for _, d in strength for a in d["arms"].values()),
                strength_run=read(strength_receipt) if strength_receipt.is_file() else None)


def camera_tables(frames):
    entries = defaultdict(dict)
    for p in sorted((OUT / "second-pass").glob("*/*/receipt.json")):
        row = read(p)
        render = {f["frame"]: f["arms"][row["arm"]]["fx_ratio"]
                  for _, f in frames if f["scene"] == row["scene"] and row["arm"] in f["arms"]}
        fields = ("camera_alignment_scale", "depth_post_over_pre", "validity", "first_fx_ratio",
                  "pre_fx_ratio", "api_final_fx_ratio")
        entries[row["arm"]][row["scene"]] = dict({k:row[k] for k in fields}, render_fx_ratio=render)
    result = {}
    for arm, rows in entries.items():
        result[arm] = {}
        for k in ("first_fx_ratio", "pre_fx_ratio", "api_final_fx_ratio", "render_fx_ratio"):
            x = [y for r in rows.values() for y in (r[k].values() if isinstance(r[k], dict) else r[k])]
            result[arm][k] = quantile(x, [0, .5, 1])
    return dict(per_scene=entries, min_median_max=result)


def zero_tables(frames):
    result = {}
    for arm in ARMS:
        results = {}
        for tag, threshold in (("visible",50), ("combined",60)):
            rows = [(r["scene"],r["frame"],r["arms"][arm]["zero"][tag]) for _, r in frames
                    if arm in r["arms"] and r["arms"][arm].get("zero")]
            failures = [dict(scene=s,frame=f,psnr=v["psnr"]) for s,f,v in rows
                        if v["psnr"] is not None and v["psnr"]<threshold]
            results[tag] = dict(**score_pool([v for _,_,v in rows]), threshold=threshold,
                                passed=sum(v["psnr"] is not None and v["psnr"]>=threshold for _,_,v in rows),
                                failures=failures)
        result[arm] = results
    return result


def held_zero(frames, strength):
    by_frame = frames_by_key(frames)
    result = defaultdict(dict)
    for _, row in strength:
        scene = row["scene"]
        base = by_frame[scene,30]["arms"]
        for arm, changed in row["arms"].items():
            result[arm][scene] = {
                label: dict(before=base[arm]["zero"][label]["psnr"],after=score["psnr"])
                for label,score in changed["zero"].items()
            }
    return result


def gather(partial=False):
    frames = [(p, read(p)) for p in sorted((OUT/"evaluate").glob("*/f*/report.json"))]
    strength = [(p, read(p)) for p in sorted((OUT/"strength").glob("*/report.json"))]
    skipped_frames = list((OUT/"evaluate").glob("*/f*/skipped.json"))
    skipped_strength = list((OUT/"strength").glob("*/skipped.json"))
    if not partial and (len(frames)+len(skipped_frames)!=45 or len(strength)+len(skipped_strength)!=15):
        raise ValueError(f"Expected 45 scored/skipped frames and 15 calibrated/skipped scenes, got {len(frames)}/{len(strength)}")
    scores = optical((a,r["scene"],o) for _,r in frames for a,v in r["arms"].items() for o in v["optical"])
    held_base = [(a+"-before",r["scene"],o) for _,r in frames if r["frame"]==30
                 for a,v in r["arms"].items() if a in FITTED for o in v["optical"] if o["mode"]=="P"]
    held_new = [(a+"-after",r["scene"],o) for _,r in strength for a,v in r["arms"].items() for o in v["optical"]]
    held = summarize_cells(optical(held_base+held_new), [(a+"-after",a+"-before") for a in FITTED])
    for v in held.values():
        v.pop("absolute")
    offsets = reference_focus_offsets(frames)
    coc, alignment = coc_tables(frames, strength, offsets)
    skips = [read(p) for p in skipped_frames + skipped_strength + list((OUT/"second-pass").glob("*/skipped.json"))]
    for _,r in frames:
        items = [dict(**err) for err in r["skips"]]
        items.extend(dict(arm=a,**err) for a,v in r["arms"].items() for err in v["skips"])
        skips.extend(dict(scene=r["scene"],frame=r["frame"],**err) for err in items)
    for _,r in strength:
        skips.extend(dict(scene=r["scene"],scope="aperture",arm=a,**err)
                     for a,v in r["arms"].items() for err in v["skips"])
    panels = {} if partial else make_panels(frames, strength, offsets)
    if not partial:
        save_json(OUT/"CoC-reference-focus.json",{f"{s}/f{f:03d}":v for (s,f),v in offsets.items()})
    return dict(config=configuration(),frames=len(frames),strength_scenes=len(strength),
                optical=summarize_cells(scores,COMPARE),recovered=recovery(scores),coc=coc,
                second_depth_alignment=alignment,
                aperture=dict(fits={r["scene"]:r["fits"] for _,r in strength},optical=held,
                              zero=held_zero(frames,strength)),
                depth_swap={p.stem:read(p) for p in sorted((OUT/"depth-swap").glob("*.json"))},
                camera=camera_tables(frames),zero=zero_tables(frames),
                reference_focus_offset_abs_p50_p95_max=quantile(
                    [abs(v["add_to_stored_truth_px"]) for r in offsets.values() for v in r.values()],[.5,.95,1]),
                costs=resource_tables(frames,strength),skips=skips,panels=panels)


def configuration():
    return dict(archive_commits=["96b88f2","245ba9f"], model="DA3NESTED-GIANT-LARGE-1.1",
                frames=[1,30,60],development_scenes=15,da3_views=13,da3_process_res=504,
                A=dict(checkpoint=str(FROZEN.relative_to(ROOT)), sha256=A_SHA, weights="EMA"),
                tear=dict(checkpoint=str((MODULES/"tear/step-018000.pt").relative_to(ROOT)),channels=75,weights="EMA"),
                samples=64,
                f2="v2 via manifest, constructed with sensor cameras for every arm",
                score_coordinates="fixed sensor images, subject masks and optical supports",
                valid_prior="historical raw confidence >1, finite depth within [0.05,200] m, q=1-1/conf",
                E0="Provided pose and sensor K, provided-camera DA3 depth and confidence",
                E1="Raw first-pass pose, sensor K, unconditioned DA3 depth and confidence",
                E4b="Raw first-pass pose, predicted K in matching and rendering, unconditioned DA3 depth/confidence",
                E6="First-pass pose and predicted K condition DA3. A uses final aligned depth and confidence with first-pass pose and predicted K",
                E6s="First-pass pose and sensor K condition DA3. A uses final aligned depth and confidence with first-pass pose and sensor K",
                E7="Cancelled. Current DA3 generates camera conditions only when extrinsics is provided",
                X1="Provided pose and sensor K, scene-scaled first-pass unconditioned DA3 depth, unconditioned confidence",
                X2="Raw first-pass pose and sensor K, inversely scene-scaled provided-camera DA3 depth, corresponding confidence",
                swaps="s = median(z_E0/z_E1) over 13 common valid static views. Both target and neighbours replaced",
                CoC="fx × 0.05/(2N) × (1/z−1/focus), signed positive toward camera. Stages use the same support per arm. "
                    "GT CoC uses the physical Cycles focus. Archived optical G uses P2 on GT depth",
                aperture="Oracle one positive radius multiplier per scene/arm, fit f001+f060, evaluate f030 at fixed P. Same shared valid fitting supports",
                comparison="Depth source includes shape, confidence and validity. The depth swaps and aperture fits are GT-assisted diagnostics")


def scalar_crop(data, box):
    x,y,X,Y = box
    return data[y:Y, x:X]


def signed_image(values, maximum=8.):
    import matplotlib as mpl
    normal=np.clip((np.nan_to_num(values)/maximum+1)*.5,0,1)
    img=mpl.colormaps["coolwarm"](normal,bytes=True)[...,:3].copy()
    img[~np.isfinite(values)] = (36,40,48)
    return Image.fromarray(img)


def save_scatter(path, scene, frame, rng):
    unit = formal_unit(scene)
    K, _ = cameras(unit)
    truth = reference(unit,scene,frame,K)
    z = truth["gt"]
    fig, axes = plt.subplots(1,2,figsize=(10,4.5),sharex=True,sharey=True,layout="constrained")
    samples = []
    for arm, ax in zip(BRANCHES,axes,strict=True):
        directory = OUT/"second-pass"/scene/arm
        with np.load(directory/"downstream.npz") as d:
            i = TRAIN_FRAMES.index(frame)
            mask = truth["valid"] & (z > 0) & d["pre_valid"][i] & d["valid"][i]
            inds = np.flatnonzero(mask)
            if len(inds)>10000:
                inds=rng.choice(inds,10000,replace=False)
            x=z.ravel()[inds]
            pre=d["pre_depth"][i].ravel()[inds]
            post=d["aligned_depth"][i].ravel()[inds]
        for y,label,color in ((pre,"Pre alignment","#cd501a"),(post,"API final","#2171b5")):
            ax.scatter(x,y,s=3,alpha=.09,label=label,c=color,rasterized=True)
        samples.extend((x,pre,post))
        factor=read(directory/"receipt.json")["depth_post_over_pre"]
        ax.set(title=f"{arm}    depth post/pre {factor:.3f}",xlabel="GT axial depth (m)",xscale="log",yscale="log")
        ax.legend(loc="upper left")
        ax.grid(alpha=.25,which="both")
    lo=min(float(s.min()) for s in samples if len(s))
    hi=max(float(s.max()) for s in samples if len(s))
    for ax in axes:
        ax.plot([lo,hi],[lo,hi],c="#444444",lw=1,ls="--")
        ax.set(xlim=(lo*.92,hi*1.08),ylim=(lo*.92,hi*1.08),ylabel="DA3 axial depth (native units)")
    fig.suptitle(f"dev{slug(scene)} f030    common valid pixels")
    fig.savefig(path,dpi=155)
    plt.close(fig)


def arrays(path):
    if not path.is_file():
        return {}
    with np.load(path) as d:
        return {key:d[key] for key in d.files}


def make_panels(frames, strength, offsets):
    result = {}
    folder = OUT/"panels"
    folder.mkdir(parents=True,exist_ok=True)
    fits = {r["scene"]:(p,r) for p,r in strength}
    for p,r in frames:
        scene = r["scene"]
        tag = slug(scene)
        if r["frame"] != 30 or tag not in PANELS:
            continue
        imgs = arrays(p.parent/"pictures.npz")
        signed = arrays(p.parent/"signed-errors.npz")
        tuned = arrays(fits[scene][0].parent/"pictures.npz") if scene in fits else {}
        result[tag] = {}
        for focus,label in ((0,"near"),(1,"far")):
            case = f"f030-focus{focus}-N1.4"
            truth = imgs.get(f"E0/{case}/truth")
            if truth is None:
                continue
            pred = [imgs.get(f"{a}/{case}/P") for a in ARMS]
            if pred[1] is None:
                continue
            box = largest_error_crop(pred[1],truth,np.isfinite(pred[1]).all(-1))
            title = f"dev{tag} f030 {label} · P f/1.4"
            captions = ["Cycles",*ARMS]
            target = folder/f"dev{tag}-{label}-P.png"
            shift = offsets[scene,30][case]["add_to_stored_truth_px"]
            draw_grid(target,title,captions, [
                ("整图", [rgb_image(truth)]+[rgb_image(v) if v is not None else None for v in pred]),
                ("共同放大", [rgb_image(scalar_crop(v,box)) if v is not None else None for v in [truth,*pred]]),
                ("|RGB 误差| 0–0.25", [None]+[
                    image_scalar(scalar_crop(abs(v-truth).mean(-1),box),.25,cv2.COLORMAP_MAGMA) if v is not None else None for v in pred]),
                ("CoC Δ 蓝 −8 / 红 +8 px", [None]+[
                    signed_image(signed[f"{a}/{case}"]-shift) if f"{a}/{case}" in signed else None for a in ARMS])])
            result[tag][label]=dict(path=str(target.relative_to(OUT)),crop_xyxy=box)
            if tuned:
                before=[imgs.get(f"{a}/{case}/P") for a in FITTED]
                after=[tuned.get(f"{a}/{case}/P") for a in FITTED]
                gains=fits[scene][1]["fits"]
                cols=[f"{a} 原样" for a in FITTED]+[
                    f"{a} ×{gains[a]['k']:.3g}" if gains[a]["k"] is not None else f"{a} N/A" for a in FITTED]
                images = [truth,*before,*after]
                path = folder/f"dev{tag}-{label}-strength.png"
                draw_grid(path,title+" · f001/f060 拟合的光圈倍率",["Cycles",*cols], [
                     ("共同放大",[rgb_image(scalar_crop(v,box)) if v is not None else None for v in images]),
                     ("|RGB 误差| 0–0.25",[None]+[
                         image_scalar(scalar_crop(abs(v-truth).mean(-1),box),.25,cv2.COLORMAP_MAGMA)
                         if v is not None else None for v in images[1:]])])
                result[tag][f"{label}_strength"]=dict(path=str(path.relative_to(OUT)),crop_xyxy=box)
        if all((OUT/"second-pass"/scene/a/"downstream.npz").is_file() for a in BRANCHES):
            scatter=folder/f"dev{tag}-DA3-scatter.png"
            save_scatter(scatter,scene,30,np.random.default_rng(20261214))
            result[tag]["depth_scatter"]=dict(path=str(scatter.relative_to(OUT)))
    return result


def num(value, digits=3, signed=False):
    if value is None:
        return "N/A"
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def percent(value):
    return "N/A" if value is None else f"{value*100:.1f}%"


def paired(value):
    if not value:
        return "N/A"
    return (f"{num(value['median_db'],3,True)} "
            f"({value['positive']}/{value['negative']}/{value['tied']})")


def table(lines, headers, rows):
    lines.append("| "+" | ".join(headers)+" |")
    lines.append("|"+"|".join("---" for _ in headers)+"|")
    for row in rows:
        lines.append("| "+" | ".join(map(str,row))+" |")
    lines.append("")


def report(data, observations):
    md=["# 怎么读","",
        "光学读数为合并 PSNR（dB），越高越好。逐场景先按像素合并，然后取场景中位。配对比按共同案例计算，括号为变好／变差／持平的场景数。分子是 RGB 平方误差和（SSE），分母是 3 × 像素数。P 用各臂 P2 选焦，G 用真值公制焦距。自估相机的 G 含尺度错位，供诊断。",
        "",
        "E0 给定相机，E1 自估位姿配传感器内参，E4b 自估位姿与预测内参。E6 在 DA3 第二遍同时回灌第一遍预测的位姿和内参，E6s 回灌第一遍位姿和传感器内参。两者将第二遍 API 输出的深度及置信度送入 A。E6 仅几何前端是 RGB 输入候选，所有 F2 v2 仍用传感器相机构建。",
        "",
        "X1 用 E0 相机和放缩后的 E1 深度，X2 用 E1 相机和反向放缩的 E0 深度。目标及邻帧同步更新。交叉组含深度、置信度及有效性差异，并使用 E0 信息。E7 取消，因为此版 DA3 需传入外参才会生成相机条件。",
        "",
        "带符号弥散圈（CoC）用像素表示。正值在焦平面前方。误差取预测减真值。DA3 自选焦 → A 深度固定 DA3 焦距 → A 深度重新选焦，三个阶段用同一支持域。符号反转和过小模糊只在真值 |CoC| > 1 px 时计分。CoC 真值用 Cycles 实际焦距，归档 G 光学仍用真值深度的 P2 焦距。两套焦距及 CoC 平移量见 [对应表](CoC-reference-focus.json)。光圈倍率用首尾帧拟合，只对中间帧打分，属于真值辅助诊断。",
        "",
        "## 四区光学","",
        f"开发集输出 {data['frames']}／45 帧。近焦和远焦的边界与全图分别计算。零光圈使用原有评分约定。全部逐场景、配对标准差、同案例合并差及跳过项见 [明细](summary.json)。",""]
    for cell,d in data["optical"].items():
        mode,stop,focus,region=cell.split("/")
        md.extend([f"### {mode} · {stop} · {focus} · {REGIONS[region]}",""])
        table(md,["组","合并","场景中位","案例","像素","对 E0 配对中位","对 E1 配对中位"],
              [(arm,num(r["psnr"]),num(r["scene_median"]),r["cases"],r["pixels"],
                paired(d["paired"].get(f"{arm}-E0")),paired(d["paired"].get(f"{arm}-E1")))
               for arm in ARMS if (r:=d["absolute"].get(arm))])
        extra=[(label,v) for label,v in d["paired"].items() if label in ("E6-E4b","E6s-E1","X1-E0","X2-E1","E6s-E6")]
        table(md,["指定对照","同案例合并差 dB","配对中位 dB（正／负／平）"],
              [(label,num(v["delta_db"],3,True),paired(v)) for label,v in extra])
    md.extend(["## dev002、dev004、dev005 的 SSE 补回","",
               "补回率 = (E1 SSE − 该组 SSE) / (E1 SSE − E0 SSE)。分母非正时显示 N/A。以下按区域给出 PSNR／相对新增 SSE 的补回率。",""])
    for scope in (*KEY_SCENES,"key-scenes"):
        md.extend([f"### {scope}",""])
        table(md,["条件与区域",*ARMS],[(k,*[
            f"{num(items[a]['psnr'])}／{percent(items[a]['recovered'])}" if a in items else "N/A" for a in ARMS])
            for k,v in data["recovered"].items() if (items:=v.get(scope))])
    md.extend(["## 零光圈","",
               "仅可见层按 50 dB、完整合成按 60 dB 检查。显示合并 PSNR 和达到下限的帧数。",""])
    table(md,["组","仅可见层 dB","过线","完整合成 dB","过线"],
          [(a,num(v["visible"]["psnr"]),f"{v['visible']['passed']}/{v['visible']['cases']}",
            num(v["combined"]["psnr"]),f"{v['combined']['passed']}/{v['combined']['cases']}")
           for a,v in data["zero"].items()])
    md.extend(["## 带符号离焦量","",
               "数值为预测减真值的带符号中位、绝对误差中位及 p90，单位 px。相反号和模糊过小列以真值 |CoC| > 1 px 的像素为分母。",""])
    table(md,["范围／组／设置","阶段","共同像素","DA3 缺失率","误差中位","|误差| 中位","|误差| p90","真值 >1 px","相反号","模糊过小"],
          [(k,s,v["n"],percent(r.get("missing_ratio")),num(v["signed_p50"]),num(v["abs_p50"]),num(v["abs_p90"]),
            v["gt_over1"],percent(v["wrong_sign"]),percent(v["underblur"]))
           for k,r in data["coc"].items() for s,v in r["stages"].items()])
    md.extend(["每一项增量与真值无关。深度增量固定 DA3 焦距，选焦增量固定 A 深度。",""])
    table(md,["范围／组／设置","Δ 深度 signed / abs p50 / abs p90","Δ 选焦 signed / abs p50 / abs p90"],
          [(k,*[" / ".join(num(r[s][p]) for p in ("signed_p50","abs_p50","abs_p90"))
                 for s in ("depth_increment","focus_increment")])
           for k,r in data["coc"].items() if "depth_increment" in r])
    md.extend(["## 第二遍输出的尺度与内参","",
               "深度比取同一有效像素上 DA3／GT 的中位。形状误差先去除本场 log 深度比的中位，后报告绝对残差中位／p90。API 返回相机列是实际条件相机；第二遍新预测的 fx 取 API 覆盖前的值。",""])
    table(md,["组／场景","API 深度乘数","对齐前／后深度比","对齐前形状 p50／p90","对齐后形状 p50／p90",
              "第一遍 fx","第二遍预测 fx","API 最终 fx","实际渲染 fx"],
          [(f"{a}/{slug(s)}",num(v["depth_post_over_pre"]),
            "／".join(num(d[k]["depth_ratio_p50"]) for k in ("pre","post")),
            *["／".join(num(x) for x in d[k]["scene_centered_abs_log_p50_p90"]) for k in ("pre","post")],
            *[num(quantile(v[k],[.5])[0]) for k in ("first_fx_ratio","pre_fx_ratio","api_final_fx_ratio")],
            num(quantile(list(v["render_fx_ratio"].values()),[.5])[0]))
           for a,rows in data["camera"]["per_scene"].items() for s,v in rows.items()
           if (d:=data["second_depth_alignment"]["per_scene"].get(a,{}).get(s))])
    table(md,["场景","深度交换倍率 s","13 帧共同有效像素","逐帧倍率中位范围"],
          [(slug(s),num(v["scale"]),v["valid_pixels"],
            "–".join(num(x) for x in quantile([r["p50"] for r in v["frames"] if r["p50"] is not None],[0,1])))
           for s,v in data["depth_swap"].items()])
    md.extend(["## 场景级光圈倍率","",
               "倍率同时作用于可见层和 F2 的 K64 子视角。焦距、几何与 F2 v2 内容按原 f030 固定。带符号 CoC 的 f030 结果位于离焦表 strength 行。",""])
    table(md,["组／场景","倍率 k","拟合样本","分母 px²","状态"],
          [(f"{a}/{slug(s)}",num(v["k"]),v["sampled"],num(v["squared"],1),v["reason"] or "有效")
           for s,rows in data["aperture"]["fits"].items() for a,v in rows.items()])
    table(md,["区域","组","前 dB","后 dB","同案例合并差","配对中位（正／负／平）","像素"],
          [(cell,k.split("-")[0],num(v["base"]["psnr"]),num(v["new"]["psnr"]),num(v["delta_db"],3,True),paired(v),v["new"]["pixels"])
           for cell,d in data["aperture"]["optical"].items() for k,v in d["paired"].items()])
    table(md,["组","有配对零光圈的场景","仅可见层最大 |ΔdB|","完整合成最大 |ΔdB|"],
          [(a,len(rows),*[num(max(abs(v[label]["after"]-v[label]["before"]) for v in rows.values()),6)
                         for label in ("visible","combined")]) for a,rows in data["aperture"]["zero"].items()])
    md.extend(["## 耗时、产物与核查","",
               f"第二遍含模型加载与落盘共 {num(data['costs']['second_pass_wall']['wall_seconds'],1)} s。"
               f"第一遍复用缓存，归档单窗口中位 {num(data['costs']['first_pass_archived']['median_seconds'])} s。"
               f"强度诊断 f030 光学计时累计 {num(data['costs']['strength_held_optics_seconds'],1)} s。",""])
    table(md,["组","新增 DA3 窗口","DA3 前向中位／总秒数","峰值分配／预留 GiB","评价每帧中位秒数"],
          [(a,v["windows"],f"{num(v['inference_median_seconds'])}／{num(v['inference_total_seconds'],1)}",
            f"{num(v['max_allocated_gib'],2)}／{num(v['max_reserved_gib'],2)}",
            num(data["costs"]["evaluation"]["arm_median_seconds"].get(a))) for a,v in data["costs"]["second_pass"].items()])
    md.extend(["评价每帧计时覆盖 A 前向和光学渲染；历史臂使用归档时包含归档读取。", "",
               f"共有 {len(data['skips'])} 条无主体、不可评分或异常记录，按案例、臂和焦距标记。参见 [明细](summary.json)。",""])
    for tag, panels in data["panels"].items():
        md.append(f"- dev{tag}　"+" · ".join(f"[{kind}]({v['path']})" for kind,v in panels.items()))
    if observations:
        md.extend(["","## 图像观察","",*["- "+v for v in observations.get("images",[])],
                   "","## 判读","",*["- "+v for v in observations.get("findings",[])]])
    (OUT/"汇总.md").write_text("\n".join(md)+"\n")


def compact(data, observations):
    def score(r):
        return [r["psnr"],r["pixels"],r["cases"],r["sse"]]

    def pair(v):
        return [v["delta_db"],v["median_db"],v["sd_db"],v["positive"],v["negative"],v["tied"],
                v["n_scenes"],v["common_cases"],v["new"]["psnr"],v["base"]["psnr"],v["new"]["pixels"]]

    rows = {}
    for k,v in data["optical"].items():
        rows[k] = dict(absolute={a:[*score(r),r["scene_median"]] for a,r in v["absolute"].items()},
                       paired={a:pair(r) for a,r in v["paired"].items()})
        if k.startswith("P/"):
            rows[k]["per_scene"] = {a:{slug(s):score(t) for s,t in r["per_scene"].items()}
                                    for a,r in v["absolute"].items()}
    hard={cell:{scope:{a:[r["psnr"],r["pixels"],r["cases"],r["recovered"],r["sse"],r["E0_sse"],r["E1_sse"]]
                      for a,r in v.items()} for scope,v in scopes.items() if scope!="all"}
          for cell,scopes in data["recovered"].items()}
    return dict(config=data["config"],frames=data["frames"],strength_scenes=data["strength_scenes"],
                schema=dict(optical_absolute=["PSNR","pixels","cases","SSE","scene_median"],
                            per_scene=["PSNR","pixels","cases","SSE"],
                            paired=["pooled_delta_db","scene_median_db","scene_sd_db","positive","negative","tied",
                                    "scenes","shared_cases","new_psnr","base_psnr","pixels"],
                            recovery=["PSNR","pixels","cases","recovered","SSE","E0_SSE","E1_SSE"]),
                optical=rows,key_scene_recovery=hard,coc=data["coc"],DA3_alignment=data["second_depth_alignment"],
                camera={a:{slug(s):dict(scale=r["camera_alignment_scale"], depth_multiplier=r["depth_post_over_pre"],
                                       fx_first_pre_final_render=[quantile(list(r["render_fx_ratio"].values()) if k=="render_fx_ratio"
                                                                         else r[k],[.5])[0] for k in ("first_fx_ratio","pre_fx_ratio",
                                                                                                    "api_final_fx_ratio","render_fx_ratio")])
                           for s,r in rows.items()} for a,rows in data["camera"]["per_scene"].items()},
                camera_ranges=data["camera"]["min_median_max"],
                reference_focus_offset_abs_p50_p95_max=data["reference_focus_offset_abs_p50_p95_max"],
                swaps={slug(s):dict(s=r["scale"],pixels=r["valid_pixels"],frame_medians=[f["p50"] for f in r["frames"]])
                       for s,r in data["depth_swap"].items()},
                aperture=dict(fits={slug(s):{a:{k:v[k] for k in ("k","dot","squared","sampled","reason")} for a,v in r.items()}
                                    for s,r in data["aperture"]["fits"].items()},
                              optical={cell:{a:pair(v) for a,v in r["paired"].items()}
                                       for cell,r in data["aperture"]["optical"].items()},
                              zero=data["aperture"]["zero"]),
                zero=data["zero"],costs=data["costs"],
                anomalies=dict(count=len(data["skips"]), reasons=dict(Counter(r["reason"] for r in data["skips"])),
                               frames=sorted({f"{slug(r['scene'])}/f{r['frame']:03d}" for r in data["skips"] if "frame" in r}),
                               details="summary.json/skips"),
                results=observations,
                artifacts=dict(root=str(OUT.relative_to(ROOT)),summary="汇总.md",details="summary.json",
                               panels=data["panels"],CoC_reference_focus="CoC-reference-focus.json",
                               frame_reports="evaluate/*/f*/report.json",
                               fit_reports="strength/*/report.json",DA3_cache="second-pass/*/*/capture.npz"))


def compact_floats(value):
    if isinstance(value,float):
        return float(f"{value:.8g}")
    if isinstance(value,dict):
        return {k:compact_floats(v) for k,v in value.items()}
    if isinstance(value,list):
        return [compact_floats(v) for v in value]
    return value


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("check","collect","register"))
    stage=parser.parse_args().stage
    if stage=="check":
        result=gather(partial=True)
        print("Frames",result["frames"],"strength scenes",result["strength_scenes"],"cells",len(result["optical"]),
              "exceptions",len(result["skips"]))
    elif stage=="collect":
        result=gather()
        save_json(OUT/"summary.json",result)
        report(result,{})
    else:
        result=read(OUT/"summary.json")
        observations=read(OUT/"observations.json")
        report(result,observations)
        payload=json.dumps(compact_floats(compact(result,observations)),ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n"
        size=len(payload.encode())
        if size>300_000:
            raise ValueError(f"Compact record exceeds 300 KB: {size:,} bytes")
        RECORD.write_text(payload,encoding="utf-8")
        print(f"Registered {RECORD.name}: {size:,} bytes")
