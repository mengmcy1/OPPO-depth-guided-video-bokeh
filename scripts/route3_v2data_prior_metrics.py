"""Score Stage 1 priors with a fixed visible layer and the existing F2 background."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import fcntl
from hashlib import sha256 as hash_bytes
import json
from pathlib import Path
import time
from zoneinfo import ZoneInfo

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import torch

import route3_ovg_data as observations
from route3_ovg_1c import aligned_sample
from route3_ovg_subpixel import save_json, save_npz
from route3_v2data_B_batch import sha256
from route3_v2data_E_labels import inverse, stats
from route3_v2data_ffgs import aperture_image, jobs, legacy_camera, reference, score_support
from route3_v2data_ffgs_export import align_estimated_poses
from route3_v2data_ffgs_report import contrast, draw_grid, image_scalar, pool, show, text_pair
import route3_v2data_stage1_visualize as gallery
from route3_v2data_stage1_evaluate import load_paired_checkpoint, near_subject, p2_focus
from route3_v2data_stage2_eval import f2_for, optical_target
from route3_v2data_stage2_train import INITIAL
from route3_v2data_stage3a import gpu_setup, thin_surface_ids
from route3_v2data_stage3a_prior_diagnostic import gt_regions, thin_regions
from route3_v2data_prior_ablation import (ACTIVE_SLOTS, OUT, PHASE_STEPS, ROOT, adapted,
                                         cache_dir, load_da3, observation, read, stage1)
from route3_v2data_loader import MIX
from src.aperture_renderer import aperture_disk
from src.c1_bokehme import region_sse
from src.ovg_optics import fixed_visible_surfels


SENSITIVITY = ("full", "no-sharp", "no-depthsplat", "no-triangulation", "sharp-only")
TRAINED = tuple(f"R{i}" for i in range(7))
REGION_NAMES = ("rod", "gap", "normal", "boundary")
PANEL_SCENES = {"003", "004", "005", "008"}
SCOPES = ("development", "legacy")


def regions(name, unit, ref, valid):
    rod, gap = (np.zeros_like(valid) for _ in range(2))
    if unit:
        tag = unit.name.split("-")[1]
        ids = thin_surface_ids(unit)
        if tag in PANEL_SCENES:
            masks, _ = thin_regions("dev"+tag, unit, ref)
            rod, gap = masks["foreground"], masks["gap_background"]
        elif len(ids):
            masks, _ = gt_regions(ref, ids)
            rod, gap = masks["foreground"], masks["gap_background"]
    boundary = ref["edge2"]
    normal = ~(rod | gap | boundary)
    return {k: m & valid for k,m in zip(REGION_NAMES,(rod,gap,normal,boundary),strict=True)}


def focus_support(path, unit, name, cases, K, ref):
    """Reuse immutable target images and masks across the scored ablation arms."""
    if path.is_file():
        with np.load(path) as saved:
            rows=[]
            for case in cases:
                key=case["id"]
                if key+"/focus" not in saved:
                    continue
                area="near_in_focus" if case["focus_index"]==0 else "far_recoverable"
                rows.append((case,saved[key+"/subject"],saved[key+"/truth"],saved[key+"/support"],area,
                             float(saved[key+"/focus"])))
            return rows,json.loads(saved["skips"].item())

    rows,skips=[],[]
    for case in cases:
        try:
            subject=near_subject(ref["gt"],ref["valid"],K,case["focus_m"])
            truth=optical_target(unit,name,case)
            support=score_support(unit,name,case,ref,K)
            area="near_in_focus" if case["focus_index"]==0 else "far_recoverable"
            focus=p2_focus(ref["gt"],subject)
            if focus is not None:
                rows.append((case,subject,truth,support[area],area,focus))
            else:
                skips.append(dict(case=case["id"],reason="No valid P2 evaluation subject"))
        except (OSError,RuntimeError,ValueError,KeyError) as error:
            skips.append(dict(case=case["id"],reason=str(error)))

    fields={"skips":np.asarray(json.dumps(skips,ensure_ascii=False))}
    for case,subject,truth,support,_,focus in rows:
        key=case["id"]
        fields.update({key+"/subject":subject,key+"/truth":truth,key+"/support":support,key+"/focus":focus})
    save_npz(path,**fields)
    return rows,skips


def area_data(job,root):
    cohort, name, frame, unit, entry, cases = job
    index = observations.TRAIN_FRAMES.index(frame)
    item = ("B",name,index)
    x, _ = aligned_sample(item,"cuda")
    if not unit:
        # Evaluation only. Keep the pixel/sensor convention shared with the external baselines.
        K, _ = legacy_camera(name,frame)
    else:
        K = x["K"][0].cpu().numpy()
    ref = reference(unit,name,frame,K)
    valid = ref["valid"] & (ref["gt"] > 0) & np.isfinite(ref["gt"])
    features = regions(name,unit,ref,valid)
    path=root/"optical-support"/name/f"f{frame:03d}.npz"
    case_data,skips=focus_support(path,unit,name,cases,K,ref)
    return item, x, K, ref, valid, features, case_data, skips


def pose_error(output, name):
    directory = cache_dir(output,"B",name)
    data = load_da3(directory/"estimated.npz")
    prior = data["pose"].astype(np.float64)
    expected = np.stack([observation("B",name,int(i))["pose"] for i in data["indices"]]).astype(np.float64)
    (scale, rotation, offset, _), rank1 = align_estimated_poses(prior,expected)
    centers = scale*prior[:,:3,3] @ rotation.T + offset
    residual = centers-expected[:,:3,3]
    angles = Rotation.from_matrix(expected[:,:3,:3].transpose(0,2,1) @ rotation @ prior[:,:3,:3]).magnitude()
    return dict(native_to_gt_sim3_scale=scale,collinear_roll_resolved=rank1,
                translation_m=np.linalg.norm(residual,axis=-1).tolist(),rotation_deg=np.rad2deg(angles).tolist(),
                frames=[observations.TRAIN_FRAMES[i] for i in data["indices"]])


@torch.inference_mode()
def evaluate_job(net, arm, job, root, data, *, prediction=None, panel=None, focus_modes=("P","G")):
    cohort, name, frame, unit, entry, _ = job
    item, x, K_numpy, ref, valid, masks, cases, skipped = data
    destination = root/"evaluation"/arm/name/f"f{frame:03d}"
    if prediction is None:
        inputs = adapted(x,item,arm,root)
        prediction = net(inputs,protect_residual=True,render_heads=False)
    z = prediction["depth1"][0].cpu().numpy()
    rho_gt = inverse(ref["gt"])
    err = prediction["inverse1"][0].cpu().numpy()-rho_gt
    if not np.isfinite(err[valid]).all():
        raise FloatingPointError("Non-finite inverse depth in valid truth pixels")
    rmse_values = err[valid].astype(np.float64)
    K = x["K"].new_tensor(K_numpy)[None]
    optics = dict(x,K=K)
    cloud = fixed_visible_surfels(prediction,optics)
    rows, skips = [],list(skipped)
    panels = {}
    selected = (unit and frame==30 and name.split("-")[1] in PANEL_SCENES) if panel is None else panel
    if selected:
        panels.update(depth=z,gt=ref["gt"],inverse_error=np.where(valid,abs(err),0.))
    for case, subject, truth, support, area, gt_focus in cases:
        own_focus = p2_focus(z,subject)
        rays = aperture_disk(64,.05/(2*case["fstop"]),device=K.device,dtype=K.dtype)
        for mode,focus in (("P",own_focus),("G",gt_focus)):
            if mode not in focus_modes:
                continue
            fields = dict(case=case["id"],region=area,fstop=case["fstop"],focus_mode=mode)
            try:
                if focus is None:
                    raise ValueError("No positive predicted depth on the shared P2 subject")
                background = f2_for(unit,entry,frame,optics,focus,rays, version="v1")
                rendered = aperture_image(cloud,K[0],focus,rays,background)
                metric = region_sse(rendered,truth,support)
                rows.append(dict(**fields,**metric,focus_m=focus,gt_focus_m=gt_focus,
                                 focus_error_m=abs(focus-gt_focus),focus_error_inverse_m=abs(1/focus-1/gt_focus)))
                if selected and area=="far_recoverable" and mode=="P" and case["fstop"]==1.4:
                    panels.update(far=rendered,cycles=truth,far_support=support)
            except (ValueError,RuntimeError,FloatingPointError,OSError) as error:
                skips.append(dict(**fields,reason=str(error)))
                torch.cuda.empty_cache()
    save_npz(destination/"errors.npz", **{key:err[mask] for key,mask in masks.items()})
    if panels:
        save_npz(destination/"panel.npz",**panels)
    save_json(destination/"report.json",dict(cohort=cohort,scene=name,frame=frame,arm=arm,
              inverse_pixels=len(rmse_values),inverse_sse=float(rmse_values @ rmse_values),rows=rows,skips=skips))


def evaluate(root, group, only=()):
    gpu_setup(dict(training=dict(max_process_gpu_gib=20)))
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    arms = SENSITIVITY if group=="sensitivity" else (group,)
    checkpoint = INITIAL if group=="sensitivity" else (root / "training" / group / "1b" /
                         "checkpoints" / f"step-{PHASE_STEPS:06d}.pt")
    net = load_paired_checkpoint(checkpoint,"ema").eval()
    started = time.monotonic()
    for job in jobs():
        cohort, name, frame, _, _, _ = job
        if only and f"{name.split('-')[1]}/{frame}" not in only:
            continue
        active = [arm for arm in arms if not (root/"evaluation"/arm/name/f"f{frame:03d}/report.json").is_file()]
        if not active:
            continue
        try:
            data = area_data(job,root)
        except (ValueError,RuntimeError,KeyError,OSError) as error:
            for arm in active:
                save_json(root/"evaluation"/arm/name/f"f{frame:03d}/failure.json",dict(reason=str(error)))
            continue
        for arm in active:
            try:
                evaluate_job(net,arm,job,root,data)
                if arm=="R6" and not (root/"evaluation/R6"/name/"pose.json").is_file():
                    save_json(root/"evaluation/R6"/name/"pose.json",pose_error(root,name))
                print("ABLATION_FRAME",arm,cohort,name,frame,round(time.monotonic()-started,1),flush=True)
            except (ValueError,RuntimeError,KeyError,OSError,FloatingPointError) as error:
                save_json(root/"evaluation"/arm/name/f"f{frame:03d}/failure.json",dict(reason=str(error)))
                torch.cuda.empty_cache()


def optics_summary(cur, base):
    result = {}
    for stop in (1.4,2.):
        for mode in ("P","G"):
            for region in ("near_in_focus","far_recoverable"):
                def lookup(rows):
                    return {(scene, r["case"]):r for scene,r in rows
                            if (r["fstop"],r["focus_mode"],r["region"])==(stop,mode,region)}
                current, control = lookup(cur),lookup(base)
                distances = [v["focus_error_m"] for v in current.values()]
                inverse_errors = [v["focus_error_inverse_m"] for v in current.values()]
                result[f"{stop:g}/{mode}/{region}"] = dict(**pool(current.values()),
                    paired=contrast(current,control),
                    focus_error_m_p50=float(np.median(distances)) if distances else None,
                    focus_error_inverse_m_p50=float(np.median(inverse_errors)) if inverse_errors else None)
    return result


def collect(root):
    reports = {}
    for arm in (*SENSITIVITY,*TRAINED):
        files = sorted((root/"evaluation"/arm).glob("*/*/report.json"))
        for file in files:
            row = read(file)
            reports.setdefault(arm,{}).setdefault(row["cohort"],[]).append((file.parent,row))
    result = {}
    for cohort in SCOPES:
        group = {}
        for arm,datasets in reports.items():
            rows = datasets.get(cohort,[])
            if not rows:
                continue
            baseline = "full" if arm in SENSITIVITY else "R0"
            base_rows = reports.get(baseline,{}).get(cohort,[])
            raw = [(d["scene"],r) for _,d in rows for r in d["rows"]]
            controls = [(d["scene"],r) for _,d in base_rows for r in d["rows"]]
            pixels = sum(r["inverse_pixels"] for _,r in rows)
            groups = defaultdict(list)
            for path,_ in rows:
                with np.load(path/"errors.npz") as e:
                    for key in REGION_NAMES:
                        groups[key].append(e[key])
            group[arm] = dict(frames=len(rows),inverse_rmse=float((sum(r["inverse_sse"] for _,r in rows)/pixels)**.5),
                depth_regions={k:stats(parts) for k,parts in groups.items()},optics=optics_summary(raw,controls),
                skips=[dict(scene=r["scene"],frame=r["frame"],**s) for _,r in rows for s in r["skips"]])
        result[cohort] = group
    return result


def panels(root, arms, name):
    output = []
    for job in jobs():
        _, scene, frame, unit, _, _ = job
        if not unit or frame!=30 or scene.split("-")[1] not in PANEL_SCENES:
            continue
        panels = []
        for arm in arms:
            item = root/"evaluation"/arm/scene/"f030/panel.npz"
            if not item.is_file():
                panels.append({})
                continue
            with np.load(item) as a:
                panels.append({k:a[k] for k in a.files})
        first = next((p for p in panels if "far" in p),None)
        if first is None:
            continue
        d = first["gt"]
        truth = first["cycles"]
        scale = float(np.percentile(d[d>0],99))
        box = gallery.largest_error_crop(first["far"],truth,first["far_support"])
        depth = [image_scalar(p["depth"],scale,cv2.COLORMAP_VIRIDIS) if "depth" in p else None for p in panels]
        errors = [image_scalar(p["inverse_error"],.25,cv2.COLORMAP_INFERNO) if "inverse_error" in p else None for p in panels]
        image = [gallery.rgb_image(p["far"]).crop(box) if "far" in p else None for p in panels]
        short = "dev"+scene.split("-")[1]
        path = root/"panels"/f"{name}-{short}.png"
        draw_grid(path,f"{short} f030 · 远焦 P · f/1.4",("真值",*arms),[
            ("轴向深度 m",[image_scalar(d,scale,cv2.COLORMAP_VIRIDIS),*depth]),
            ("逆深度绝对误差 m⁻¹（0–0.25）",[None,*errors]),
            ("远焦近裁块",[gallery.rgb_image(truth).crop(box),*image]),
        ])
        output.append(path)
    return output


def write_summary(root, result, illustrations, pose=(), performance=()):
    lines = ["# 几何先验与 DA3 替换", "", "## 怎么读", "",
             "敏感性各行共用正式阶段 1 权重，读数表示已训练网络对输入的依赖。R0–R6 用相同 10k 日程重训。"
             "深度误差单位为 m⁻¹，越低越好。光学为全体像素 SSE 合并 PSNR，单位 dB，越高越好。"
             "P 使用各模型自己的主体焦距，G 使用真值主体焦距。配对括号是变好／变差场景数。"
             "边界为独立的 ±2 px 支持，可与杆或缝重合。",
             "B、G 依原加载器读取三路先验。C、R 的原加载器只给 DepthSplat，去掉这一路时对应样本没有深度先验。"
             "R5、R6 在这些样本上使用 DA3。R 的保留帧只用于原有多视角损失。", ""]
    failed = root / "failed-arms.json"
    available = set().union(*(set(arms) for arms in result.values()))
    missing = [arm for arm in TRAINED if arm not in available]
    if missing:
        faults = read(failed) if failed.is_file() else {}
        states = "、".join(f"{arm}（{faults[arm]} 阶段失败）" if arm in faults else f"{arm}（待出结果）" for arm in missing)
        lines.extend([f"重训结果状态 {states}。", ""])
    for cohort,arms in result.items():
        lines.extend([f"## {'新开发场景' if cohort=='development' else '原三场'}", "",
            "| 组 | 逆深度 RMSE | 杆 p50／p95 | 缝 p50／p95 | 普通 p50／p95 | 边界 p50／p95 |",
            "|---|---:|---:|---:|---:|---:|"])
        for arm,row in arms.items():
            vals=[f"{show(row['depth_regions'][k]['p50'],4)}／{show(row['depth_regions'][k]['p95'],4)}" for k in REGION_NAMES]
            lines.append("| "+" | ".join([arm,show(row["inverse_rmse"],4),*vals])+" |")
        lines.append("")
        for stop in (1.4,2.):
            lines.extend([f"### f/{stop:g}","", "| 组 | P 近／远 | G 近／远 | P 近／远配对 | G 近／远配对 | P 焦距误差近／远 m |",
                          "|---|---:|---:|---|---|---:|"])
            for arm,row in arms.items():
                cols=[[row["optics"][f"{stop:g}/{mode}/{region}"] for region in ("near_in_focus","far_recoverable")]
                      for mode in ("P","G")]
                psnr=["／".join(show(x["psnr"]) for x in mode) for mode in cols]
                paired=["／".join(text_pair(x["paired"]) for x in mode) for mode in cols]
                focus="／".join(show(x["focus_error_m_p50"],3) for x in cols[0])
                lines.append("| "+" | ".join([arm,*psnr,*paired,focus])+" |")
            lines.append("")
    if pose:
        lines.extend(["## R6 位姿","", "| 场景 | 缩放到参考的倍数 | 平移 p50／p95 m | 旋转 p50／p95 度 |",
                      "|---|---:|---:|---:|"])
        for row in pose:
            pq = lambda values: "／".join(f"{q:.4f}" for q in np.percentile(values,(50,95)))
            lines.append("| "+" | ".join((row["scene"],show(row["native_to_gt_sim3_scale"],4),
                        pq(row["translation_m"]),pq(row["rotation_deg"])))+" |")
        lines.append("")
    if performance:
        lines.extend(["## RTX 5090 前端耗时","", "| 前端 | 每帧中位 s | 峰值显存 GiB |",
                      "|---|---:|---:|"])
        for row in performance:
            lines.append(f"| {row['name']} | {show(row['per_frame_seconds'],4)} | {show(row['peak_reserved_gib'])} |")
        lines.append("")
    lines.extend(["## 对照图",""])
    notes={"003":"看杆间背景和小方块前缘。","004":"看一像素细线是否在深度里断开。",
           "005":"看栏杆与缝内背景的深度差。","008":"看船沿和下方小部件。"}
    observed={"003":"去掉 SHARP 后，杆间出现成片斑驳；只保留 SHARP 时，杆间深度误差仍大。",
              "004":"五档在杆间留下不同宽度的前景深度带。",
              "005":"所有档位在格栅内都有明显深度误差，部分远焦裁块呈亮直线。",
              "008":"只保留 SHARP 时，墙地分界附近出现大面积逆深度误差。"}
    for file in illustrations:
        short=file.stem[-3:]
        note=notes.get(short,"四个场景的 R0、R5、R6 并列。")
        if file.stem.startswith("sensitivity-"):
            note+=observed[short]
        lines.append(f"- {note} [{file.stem}]({file.relative_to(root)})")
    (root/"汇总.md").write_text("\n".join(lines)+"\n")


def register(root, result, illustrations):
    plan = read(root / "da3-plan.json")
    used = read(root / "training-windows.json")
    qualification = read(root / "da3-qualification.json")
    da3_timing_file = root / "da3-benchmark-B.json"
    da3_timing = read(da3_timing_file) if da3_timing_file.is_file() else qualification["samples"]["B"]
    mode_times = []
    for mode in ("provided","estimated"):
        timing = [p[mode] for p in da3_timing]
        mode_times.append(dict(name=f"DA3 {mode}",per_frame_seconds=float(np.median([v["seconds"]/v["frames"] for v in timing])),
                               peak_reserved_gib=max(v["peak_reserved_gib"] for v in timing)))
    original_timing = root / "original-frontend-timing.json"
    baseline_timing = []
    if original_timing.is_file():
        baseline_timing = read(original_timing)
        mode_times.insert(0,dict(name="SHARP＋DepthSplat＋三角化",
            per_frame_seconds=float(np.median([v["seconds"]/v["frames"] for v in baseline_timing])),
            peak_reserved_gib=max(v["peak_reserved_gib"] for v in baseline_timing)))
    poses = [dict(scene=p.parent.name,**read(p)) for p in sorted((root/"evaluation/R6").glob("*/pose.json"))]
    status = {}
    batch_ids = defaultdict(dict)
    for arm in TRAINED:
        output = root / "training" / arm
        stages = {name:read(output/name/"progress.json") for name in ("1a","1b") if (output/name/"progress.json").is_file()}
        checkpoint = output / "1b" / "checkpoints" / f"step-{PHASE_STEPS:06d}.pt"
        status[arm] = dict(phases=stages, checkpoint_sha256=sha256(checkpoint) if checkpoint.is_file() else None)
        for phase in stages:
            file=output/phase/"checkpoints"/f"step-{PHASE_STEPS:06d}.pt"
            if file.is_file():
                state=torch.load(file,map_location="cpu",weights_only=True)
                if len(state["batches"])!=PHASE_STEPS:
                    raise ValueError(f"Wrong number of {phase} batch receipts for {arm}")
                batch_ids[phase][arm]=hash_bytes("\n".join(state["batches"]).encode()).hexdigest()
    if any(len(set(arms.values()))>1 for arms in batch_ids.values()):
        raise ValueError("The completed arms have different frozen batch sequences")
    failures = {}
    for arm in (*SENSITIVITY,*TRAINED):
        for file in sorted((root/"evaluation"/arm).glob("*/*/failure.json")):
            failures.setdefault(arm,[]).append(dict(scene=file.parent.parent.name,frame=file.parent.name,**read(file)))
    aborts = root / "failed-arms.json"
    failed_arms = {}
    if aborts.is_file():
        for arm,stage in read(aborts).items():
            suffix = "train" if stage == "training" else "evaluation"
            log = ROOT/"logs"/"priors"/f"{arm}-{suffix}.log"
            lines = log.read_text().splitlines() if log.is_file() else []
            failed_arms[arm] = dict(stage=stage, reason=lines[-1] if lines else "No output in the stage log")
    config_path = root / "run-config.json"
    gradient_path = root / "loader-grad-check.json"
    config = read(config_path) if config_path.is_file() else {}
    record = dict(at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        evaluation=dict(development=15,legacy=3,test=0,frames=[1,30,60],pupil_samples=64,
                        hidden="F2 residual only",pose_alignment="Sim3 for diagnostics only"),
        recipe=dict(geometry_sha256=sha256(INITIAL), total_steps=2*PHASE_STEPS, seed=stage1.SEED,
                    stages=["1a","1b"],ema=.999,mix=MIX,prior_slots=ACTIVE_SLOTS,
                    native_prior_slots={"B":[0,1,2],"C":[1],"G":[0,1,2],"R":[1]},
                    sharp_without_depthsplat="native SHARP for R2/R4; official aligned cache for the frozen sensitivity",
                    da3_confidence="1-1/max(c,1) from the official exponential confidence head",
                    da3_prior_slot=1,r6_inference="input RGB only in DA3; OVG uses estimated extrinsics and common sensor intrinsics",
                    r_observed_static="R5/R6 recompute static support on their DA3 depths and poses. R2/R4 have no R prior; unknown static support disables local correction. Original held-out L_mv supervision remains fixed."),
        qualified=qualification, da3_configuration=config.get("da3"),dispatch=config.get("dispatch"),
        loader_gradient_check=read(gradient_path) if gradient_path.is_file() else [],
        estimated_full_cache_seconds=plan["estimate_all_seconds"],
        planned_windows=dict(Counter(tier for tier,_ in plan["planned"])),
        used_windows=dict(Counter(tier for tier,_ in used["usable"])),
        cache_skips=[dict(row,window=Path(row["window"]).stem if row["tier"]=="B" else Path(row["window"]).parent.name)
                     for row in used["skipped"]],
        data_fraction=plan["fraction"],training=status,batch_receipts_sha256=dict(batch_ids),failed_arms=failed_arms,
        results=result,pose_errors=poses,frontend_resources=mode_times,frame_failures=failures,
        frontend_benchmark=dict(original=baseline_timing,da3=da3_timing,
             boundary="13 observed B frames on RTX 5090, synchronized model and alignment only, excluding weights and output I/O; shared GPU"),
        panels=[str(p.relative_to(root)) for p in illustrations])
    save_json(ROOT/"03_实验记录/records/route3-v2data-prior-ablation-da3-2026-11-30.json",record)
    return poses,mode_times


def comparison_sheet(root, files):
    images = []
    for path in files:
        with Image.open(path) as raw:
            images.append(raw.convert("RGB"))
    width = max(im.width for im in images)
    height = max(im.height for im in images)
    sheet = Image.new("RGB", (2*width, ((len(images)+1)//2)*height),(19,24,32))
    for i,im in enumerate(images):
        sheet.paste(im, ((i%2)*width,(i//2)*height))
    path = root/"panels/DA3-overview.png"
    sheet.save(path)
    return path


def measure_original(root):
    from route3_depthsplat_depth import network
    from route3_ovg_1c import fit
    from route3_ovg_r2_priors import MODEL, support_map
    from route3_v2data_B_inputs import calculate_depths, library_unit_paths
    from route3_v2data_G_priors import models, sharp_prior, triangulation
    from route3_v2data_prior_da3 import load_views

    def timed(call):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        value = call()
        torch.cuda.synchronize()
        return value, time.monotonic()-start, torch.cuda.max_memory_reserved()/2**30

    gpu_setup(dict(training=dict(max_process_gpu_gib=24)))
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    target = root/"original-frontend-benchmark"
    units = library_unit_paths("train")
    reports = []
    for i in (0,len(units)//2,len(units)-1):
        source = units[i]
        audit = target/source.name/"timing.json"
        if not audit.is_file():
            _, images, K, poses = load_views("B",source.name)
            images = np.stack(images)
            net, _ = network(ROOT.parent/"depthsplat-r13-20261117", ROOT.parent/"dinov2-depthsplat-r13",
                             ROOT/"models/DepthSplat"/MODEL)
            net = net.cuda().eval()
            ds, ds_time, ds_peak = timed(lambda: calculate_depths(net,images,K,poses))
            del net
            torch.cuda.empty_cache()
            sharp, raft, transform = models()
            tri, tri_time, tri_peak = timed(lambda: triangulation(raft,transform,images,K,poses))
            del raft
            torch.cuda.empty_cache()

            def sharp_and_alignment():
                seed = int(read(source/"scene-spec.json")["seed"])
                for index,frame in enumerate(observations.TRAIN_FRAMES):
                    z, conf = sharp_prior(sharp,images[index],K[index],reference=True)
                    votes = support_map(ds,K,poses,index)
                    valid = np.isfinite(ds[index]) & (ds[index]>=.05) & (ds[index]<=200) & (votes>=2)
                    evidence = dict(depth=np.stack([z,np.where(valid,ds[index],0),tri[index][0]]),
                                    confidence=np.stack([conf,np.where(valid,np.minimum(votes/7.,1.),0),tri[index][1]]))
                    fit(source.name,frame,evidence,scene_seed=seed)

            _, sharp_time, sharp_peak = timed(sharp_and_alignment)
            del sharp
            torch.cuda.empty_cache()
            save_json(audit,dict(scene=source.name,frames=len(images),seconds=ds_time+tri_time+sharp_time,
                                depth_splat_seconds=ds_time,triangulation_seconds=tri_time,
                                sharp_and_alignment_seconds=sharp_time, excludes_checkpoint_load_and_disk_io=True,
                                peak_reserved_gib=max(ds_peak,tri_peak,sharp_peak)))
        reports.append(read(audit))
    save_json(root/"original-frontend-timing.json",reports)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("evaluate","collect","time-original"))
    p.add_argument("--output",type=Path,default=OUT)
    p.add_argument("--group",choices=("sensitivity",*TRAINED))
    p.add_argument("--only",nargs="*",default=())
    p.add_argument("--register",action="store_true")
    args = p.parse_args()
    if args.command=="time-original":
        measure_original(args.output)
        return
    if args.command=="evaluate":
        if args.group is None:
            p.error("--group is needed for evaluation")
        directory=args.output/"evaluation"/args.group
        directory.mkdir(parents=True,exist_ok=True)
        with (directory/"run.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            evaluate(args.output,args.group,args.only)
        return
    result = collect(args.output)
    figures = panels(args.output,SENSITIVITY,"sensitivity") + panels(args.output,TRAINED,"training")
    da3_panels = panels(args.output,("R0","R5","R6"),"DA3")
    figures.extend(da3_panels)
    if da3_panels:
        figures.append(comparison_sheet(args.output,da3_panels))
    report = register(args.output,result,figures) if args.register else ((),())
    write_summary(args.output,result,figures,*report)
    save_json(args.output/"summary.json",result)


if __name__=="__main__":
    main()
