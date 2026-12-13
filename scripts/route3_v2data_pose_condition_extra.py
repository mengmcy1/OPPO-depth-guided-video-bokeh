"""Frozen A diagnostic variants for metric translation and predicted intrinsics."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
import torch

import route3_v2data_prior_metrics as metrics
from route3_ovg_subpixel import save_json, save_npz
from route3_v2data_A_video import head
from route3_v2data_B_inputs import cameras
from route3_v2data_da3_pose_audit import camera_intrinsics
from route3_v2data_da3_pose_correction import set_scale
from route3_v2data_ffgs_report import draw_grid, image_scalar, pool
from route3_v2data_pose_condition import (ABLATION, AUDIT, FOUR_REGIONS, OUT, PAIR, ROOT,
    TRAIN_FRAMES, cache_dir, dev_jobs, inputs_for, load_da3, neighbor_ids, optical_table, optics, quant, read)
from route3_v2data_pose_condition_report import REGION_LABELS, n, percentage, sname
from route3_v2data_pose_f2 import device_wait
from route3_v2data_stage1_evaluate import p2_focus
from route3_v2data_stage1_visualize import largest_error_crop, rgb_image
from route3_v2data_thin_match_train import frozen, setup
from src.ovg_net import project, rays

EXTRA = OUT / "pose-calibration"
RECORD=ROOT/"03_实验记录/records/route3-v2data-pose-condition-2026-12-13.json"
ARMS = ("E0","E1","E2","E3","E4a","E4b","E5")
NEW = ARMS[3:]
ROD_CASES = {"003","005"}
HARD_SCENES = {"002","004","005"}
# E4a and E4b share inference and reprojection, followed by different optical K.
REPROJECTION_GEOMETRIES = {
    "E1": ("sensor",False),
    "E3": ("sensor",True),
    "E4a": ("DA3",False),
    "E4b": ("DA3",False),
    "E5": ("DA3",True),
}
MEASURES = ("metric_raw", "metric_sim3", "DA3_gauge_used")


def estimate_for(scene, shape):
    cache=cache_dir(ABLATION,"B",scene)
    estimate=load_da3(cache/"estimated.npz")
    ids=np.asarray(estimate["indices"])
    if sorted(ids.tolist())!=list(range(len(TRAIN_FRAMES))):
        raise ValueError(f"Incomplete DA3 camera coordinates {scene}")
    order=np.argsort(ids)
    K=camera_intrinsics(read(cache/"estimated.json"),estimate,shape)[order]
    if not np.isfinite(K).all() or not (K[:,0,0]>0).all() or not (K[:,1,1]>0).all():
        raise ValueError(f"Invalid DA3 sensor-grid intrinsic matrices {scene}")
    return estimate["pose"][order], K


def estimated_with_K(inputs,item,matrices):
    tier,scene,index=item
    other=neighbor_ids(tier,scene,index)
    return dict(inputs,K=inputs["K"].new_tensor(matrices[index])[None],
                neighbor_K=inputs["neighbor_K"].new_tensor(matrices[other])[None])


def scaled_rho(measured_K, depth, focus, stop, region):
    keep=region & np.isfinite(depth) & (depth>0)
    size=np.count_nonzero(keep)
    if focus is None or focus <= 0 or not size:
        return np.empty(0,dtype=np.float32),keep
    values=measured_K[0,0]*.05/(2*stop)*abs(1/depth[keep]-1/focus)
    return values.astype(np.float32),keep


def radial_stats(got,truth,sensor_fx_version):
    diff=got-truth
    return dict(predicted_px=quant(got),truth_px=quant(truth),
                absolute_error_px=quant(abs(diff)),signed_error_px=quant(diff),
                same_depth_K_only_shift_px=quant(got-sensor_fx_version) if sensor_fx_version is not None else None,
                within_1px=int((got<=1).sum()),truth_within_1px=int((truth<=1).sum()),
                predicted_fraction_le_1px=float((got<=1).mean()) if len(got) else None,
                truth_fraction_le_1px=float((truth<=1).mean()) if len(truth) else None)


def coc_cases(z, arm, rK, sensor, ref, valid, zones, cases, *, anomaly):
    """Evaluate horizontal thin-lens radii on the fixed sensor-coordinate support."""
    output=[]
    arrays={}
    for case,subject,_,support,region,gt_focus in cases:
        if not anomaly and arm!="E4b":
            continue
        focus=p2_focus(z,subject)
        if focus is None:
            continue
        for zone in ("rod","gap"):
            mask=valid & zones[zone] & np.isfinite(z) & (z>0)
            if not mask.any():
                continue
            pred,_=scaled_rho(rK,z,focus,case["fstop"],mask)
            truth,_=scaled_rho(sensor,ref["gt"],gt_focus,case["fstop"],mask)
            other,_=scaled_rho(sensor,z,focus,case["fstop"],mask)
            if pred.shape!=truth.shape or other.shape!=pred.shape:
                raise ValueError("CoC support mismatch")
            output.append(dict(case=case["id"],stop=case["fstop"],focus_index=case["focus_index"],
                               zone=zone,focus_m=focus,gt_focus_m=gt_focus,focus_mask_pixels=int(support.sum()),
                               **radial_stats(pred,truth,other if arm=="E4b" else None)))
            if arm=="E4b":
                key=case["id"]+"/"+zone
                arrays[key+"/abs"]=abs(pred-truth)
                arrays[key+"/signed"]=pred-truth
                arrays[key+"/Konly"]=pred-other
    return output,arrays


def camera_maps(item, unit, sensor, matrices, poses, ref, valid, rods, audit, device):
    """Fixed GT camera points are primary. Match-ray E4 diagnostics also substitute target K."""
    tier,name,index=item
    nearest=sorted((i for i in range(len(TRAIN_FRAMES)) if i!=index),
                   key=lambda i:(abs(TRAIN_FRAMES[i]-TRAIN_FRAMES[index]),i))[:4]
    local=neighbor_ids(tier,name,index)
    ids=list(dict.fromkeys((*local,*nearest)))
    _,ground_truth=cameras(unit)
    gt=torch.as_tensor(ground_truth[np.asarray(TRAIN_FRAMES)-1],device=device,dtype=torch.float32)
    est=torch.as_tensor(poses,device=device,dtype=torch.float32)
    K=torch.as_tensor(sensor,device=device,dtype=torch.float32)
    estimate_K=torch.as_tensor(matrices,device=device,dtype=torch.float32)
    z=torch.as_tensor(np.where(valid,ref["gt"],0),device=device,dtype=torch.float32)
    xyz=rays(K[None],z.shape,K.dtype,device)[0]*z[...,None]
    replaced_xyz=rays(estimate_K[index][None],z.shape,K.dtype,device)[0]*z[...,None]
    gt_proj={j:project(xyz,gt[index],gt[j],K,z.shape)[:2] for j in ids}
    reference=np.stack([gt_proj[j][1].cpu().numpy() & valid for j in ids])
    data=dict(rod=rods, gt_valid=valid,gt_in_view=reference,neighbors=ids,local=local,nearest=nearest)
    metric=audit["sim3_metric_scale"]
    unit_scale=audit["raw_da3_depth"]["scene_scale"]
    # The published field is applied directly to translations; it is never inverted.
    oracle_translation=audit["sim3_in_da3_depth_units"]
    sensor_matrices=K[None].expand(len(poses),-1,-1)
    saved=set()
    for arm,(kind,calibrated) in REPROJECTION_GEOMETRIES.items():
        if arm=="E4b":
            continue
        intrinsic=sensor_matrices if kind=="sensor" else estimate_K
        for mode in MEASURES:
            scales={"metric_raw":(1.,1.),"metric_sim3":(1.,metric),
                    "DA3_gauge_used":(unit_scale,oracle_translation if calibrated else 1.)}
            point_scale,trans_scale=scales[mode]
            P=est.clone()
            P[:,:3,3]*=trans_scale
            for target,points in (("fixed_GT",xyz),("matching_ray",replaced_xyz)):
                if target=="matching_ray" and kind=="sensor":
                    continue
                # E1/E3 and E4/E5 share these two pose settings.
                canonical=("E1" if kind=="sensor" else "E4a") if mode!="DA3_gauge_used" else arm
                key=f"{canonical}/{mode}/{target}"
                if key in saved:
                    continue
                saved.add(key)
                errors=[]
                for j in ids:
                    xy,inside,_=project(points*point_scale,P[index],P[j],intrinsic[j],z.shape)
                    ref_grid,ref_inside=gt_proj[j]
                    delta=(xy-ref_grid)*K.new_tensor([z.shape[1]/2,z.shape[0]/2])
                    error=torch.linalg.norm(delta,dim=-1).cpu().numpy()
                    use=(inside & ref_inside).cpu().numpy() & valid & np.isfinite(error)
                    errors.append(np.where(use,error,np.nan))
                data[key]=np.stack(errors)
    return data


def projection_key(arm,mode,kind):
    if arm=="E4b":
        arm="E4a"
    if mode!="DA3_gauge_used":
        if arm=="E3":
            arm="E1"
        elif arm=="E5":
            arm="E4a"
    return f"{arm}/{mode}/{kind}"


@torch.inference_mode()
def evaluate(only=()):
    # This stage deliberately waits for the full P3 receipt.
    if not (OUT/"step1-summary.json").is_file():
        raise FileNotFoundError("The P3 cross-evaluation must finish before the calibration supplement")
    setup(10.)
    net=frozen()
    tear=head()
    blind=read(AUDIT/"blind-scales.json")
    audit=read(AUDIT/"audit.json")["scenes"]
    began=monotonic()
    for job in dev_jobs():
        _,scene,frame,unit,_,_=job
        tag=scene.split("-")[1]
        if only and tag not in only:
            continue
        folder=EXTRA/"frames"/scene/f"f{frame:03d}"
        if (folder/"report.json").is_file():
            continue
        device_wait(6.)
        try:
            item,x,k,ref,valid,zones,cases,skip=metrics.area_data(job,PAIR)
            K=x["K"].new_tensor(k)
            poses,pred_K=estimate_for(scene,ref["gt"].shape)
            index=item[2]
            rK=K.new_tensor(pred_K[index])
            archived=read(OUT/"step0"/scene/f"f{frame:03d}"/"report.json")
            data=camera_maps(item,unit,k,pred_K,poses,ref,valid,zones["rod"],audit[scene],x["rgb"].device)
            base=inputs_for(x,item,blind[scene]["multiplier"])
            matching=estimated_with_K(base["E1"],item,pred_K)
            scale=audit[scene]["sim3_in_da3_depth_units"]
            optical=dict(archived["arms"])
            diagnostic_input=dict(E3=set_scale(base["E1"],scale),
                                  E4a=matching,E5=set_scale(matching,scale))
            pictures={}
            radii={}
            pixels={}
            measured={}
            anomaly=tag in ROD_CASES and frame==30
            for arm in NEW:
                predict=arm if arm!="E4b" else "E4a"
                if predict not in measured:
                    measured[predict]=net(diagnostic_input[predict],protect_residual=True,
                                          render_heads=False,return_features=True)
                render_K=rK if arm in ("E4b","E5") else K
                obs=dict(x,K=render_K[None])
                rr,pics,zero,failed=optics(measured[predict],tear,unit,frame,obs,render_K,
                                           ref,zones,cases,panel=anomaly,score_intrinsics=k)
                optical[arm]=dict(optical=rr,zero=zero,skips=failed)
                pictures.update({f"{arm}/{key}":img for key,img in pics.items()})
                if anomaly or arm=="E4b":
                    radii[arm],values=coc_cases(measured[predict]["depth1"][0].cpu().numpy(),
                                               arm,render_K.cpu().numpy(),k,ref,valid,zones,cases,anomaly=anomaly)
                    pixels.update(values)
                if arm=="E4b":
                    del measured["E4a"]
                elif arm!="E4a":
                    del measured[predict]
            if anomaly:
                for arm in ("E0","E1","E2"):
                    pred=net(base[arm],protect_residual=True,render_heads=False,return_features=True)
                    radii[arm],_=coc_cases(pred["depth1"][0].cpu().numpy(),arm,k,k,ref,valid,zones,cases,anomaly=True)
                    # E0/E1/E2 near panels were only retained for dev004/005;
                    # re-render f030 with the exact phase-0 settings for parity.
                    result,ims,_,problems=optics(pred,tear,unit,frame,x,K,ref,zones,
                                                  [c for c in cases if c[4]=="near_in_focus" and c[0]["fstop"]==1.4],
                                                  modes=("P",),panel=True)
                    old={x["case"]:x for x in optical[arm]["optical"] if x["mode"]=="P"}
                    for rr in result:
                        p=rr["scores"]["near_in_focus"]
                        q=old[rr["case"]]["scores"]["near_in_focus"]
                        if p["pixels"]!=q["pixels"] or abs(p["psnr"]-q["psnr"])>1e-4:
                            raise ValueError(f"Panel replay mismatch {arm}/{scene}")
                    pictures.update({f"{arm}/{key}":im for key,im in ims.items()})
                    optical[arm]["panel_skips"]=problems
                    del pred
            save_npz(folder/"reprojection.npz",**data)
            if pictures:
                save_npz(folder/"pictures.npz",**pictures)
            if pixels:
                save_npz(folder/"coc-E4b.npz",**pixels)
            save_json(folder/"report.json",dict(scene=scene,frame=frame,arms=optical,
                        intrinsic_ratio=dict(fx=float(pred_K[index,0,0]/k[0,0]),fy=float(pred_K[index,1,1]/k[1,1])),
                        radii=radii,support_skips=skip))
            print("POSE_CALIBRATION",scene,frame,{arm:len(optical[arm]["optical"]) for arm in NEW},
                  round(monotonic()-began,1),flush=True)
        except (OSError,RuntimeError,ValueError,KeyError) as error:
            if "mismatch" in str(error):
                raise
            save_json(folder/"skipped.json",dict(scene=scene,frame=frame,reason=repr(error)))
            print("POSE_CALIBRATION_SKIP",scene,frame,repr(error),flush=True)
        finally:
            torch.cuda.empty_cache()
    if not list((EXTRA/"frames").glob("*/f*/report.json")):
        raise RuntimeError("No viable supplementary frame")


def reprojection_summary(reports):
    scenes=sorted({r["scene"] for r in reports})
    units={job[1]:job[3] for job in dev_jobs()}
    summary={}
    for scene in scenes:
        pooled=defaultdict(lambda:defaultdict(list))
        visible=Counter()
        ratios=[]
        for r in reports:
            if r["scene"]!=scene:
                continue
            ratios.append(r["intrinsic_ratio"]["fx"])
            p=EXTRA/"frames"/scene/f"f{r['frame']:03d}"/"reprojection.npz"
            with np.load(p) as a:
                slots={i:k for k,i in enumerate(a["neighbors"])}
                selections={k:[slots[j] for j in a[k]] for k in ("local","nearest")}
                arrays={k:a[k] for k in a.files}
                for k,ids in selections.items():
                    family="local2" if k=="local" else "nearest4"
                    for area,mask in (("all",arrays["gt_valid"]),("rod",arrays["rod"])):
                        region=f"{family}/{area}"
                        visible[region]+=int(arrays["gt_in_view"][ids][:,mask].sum())
                        for arm,(intrinsic,_) in REPROJECTION_GEOMETRIES.items():
                            for mode in MEASURES:
                                for geometry in ("fixed_GT","matching_ray"):
                                    if geometry=="matching_ray" and intrinsic=="sensor":
                                        continue
                                    key=projection_key(arm,mode,geometry)
                                    part=arrays[key][ids][:,mask].ravel()
                                    pooled[f"{arm}/{mode}/{geometry}"][region].append(part[np.isfinite(part)])
        folder=cache_dir(ABLATION,"B",scene)
        K,_=cameras(units[scene])
        estimate=load_da3(folder/"estimated.npz")
        kpred=camera_intrinsics(read(folder/"estimated.json"),estimate,(512,512))
        summary[scene]=dict(
            targets_fx_DA3_over_sensor=quant(ratios),all13_fx_DA3_over_sensor=quant(kpred[:,0,0]/K[0,0]),
            target_frames=len(ratios),
            projections={m:{r:dict(**quant(np.concatenate(v)),GT_in_view=visible[r])
                             for r,v in zones.items()} for m,zones in pooled.items()})
    return summary


def optical_reports(reports):
    table=defaultdict(lambda:defaultdict(list))
    cells=defaultdict(lambda:defaultdict(dict))
    for r in reports:
        scene=r["scene"]
        for arm,val in r["arms"].items():
            table[arm][scene].extend(val["optical"])
            for row in val["optical"]:
                for zone,v in row["scores"].items():
                    if zone not in FOUR_REGIONS:
                        continue
                    key=f"{row['mode']}/f{row['stop']:g}/focus{row['focus_index']}/{zone}"
                    cells[key][arm][scene,row["case"]]=v
    comparisons=[(a,"E1") for a in ARMS if a!="E1"]
    comparisons.extend((("E4a","E1"),("E4b","E4a"),("E5","E3"),("E5","E4b")))
    comparisons=list(dict.fromkeys(comparisons))
    optical=optical_table(table,comparisons)
    recovery={}
    for key,arms in cells.items():
        common=set.intersection(*(set(arms.get(arm,{})) for arm in ARMS))
        if not common:
            continue
        for case in common:
            if len({arms[arm][case]["pixels"] for arm in ARMS})!=1:
                raise ValueError(f"Supplement score support mismatch {case}/{key}")
        results={}
        for scope in ("all","hard_three",*sorted(HARD_SCENES)):
            use=[c for c in common if scope=="all" or
                 (c[0].split("-")[1] in HARD_SCENES if scope=="hard_three" else c[0].split("-")[1]==scope)]
            if not use:
                continue
            sums={arm:pool([arms[arm][c] for c in use]) for arm in ARMS}
            baseline=sums["E1"]["sse"];excess=baseline-sums["E0"]["sse"]
            results[scope]=dict(
                cases=len(use), E1_minus_E0_SSE=excess,
                arms={a:dict(**sums[a],E1_minus_arm_SSE=baseline-sums[a]["sse"],
                             fraction_of_E1_excess_recovered=(baseline-sums[a]["sse"])/excess if excess>0 else None,
                             fraction_of_E1_total_SSE_reduced=(baseline-sums[a]["sse"])/baseline if baseline>0 else None)
                      for a in ARMS})
        recovery[key]=results
    historic=read(OUT/"step0-summary.json")["optical"]["P/f1.4/focus1/far_recoverable"]["E1-E0"]["per_scene"]
    diffs={scene:v["new"]["sse"]-v["base"]["sse"] for scene,v in historic.items()}
    added=sum(max(0,v) for v in diffs.values())
    top=sum(max(0,v) for scene,v in diffs.items() if scene.split("-")[1] in HARD_SCENES)
    net_added=sum(diffs.values())
    net_top=sum(v for scene,v in diffs.items() if scene.split("-")[1] in HARD_SCENES)
    shares=dict(positive_SSE_total=added,positive_SSE_hard_three=top,
                positive_SSE_fraction=top/added if added else None,net_SSE_total=net_added,net_SSE_hard_three=net_top,
                net_SSE_fraction=net_top/net_added if net_added>0 else None,scene_signed_deltas=diffs)
    return optical,recovery,shares


def anomaly_records(reports):
    response={}
    for r in reports:
        scene=r["scene"]
        if scene.split("-")[1] not in ROD_CASES:
            continue
        pool_cases=defaultdict(dict)
        for arm,data in r["arms"].items():
            for row in data["optical"]:
                if row["mode"]=="P" and row["focus_index"]==0:
                    pool_cases[row["case"]][arm]=dict(focus_m=row["对焦距离"],gt_focus_m=row["gt_focus"],
                                                       in_focus_pixels=row["scores"]["near_in_focus"]["pixels"],
                                                       psnr=row["scores"]["near_in_focus"]["psnr"])
        response.setdefault(scene,{})[str(r["frame"])]=dict(cases=dict(pool_cases), cocr=r["radii"] if r["frame"]==30 else {})
    return response


def E4b_radii(reports):
    pooled=defaultdict(lambda:defaultdict(list))
    per_scene=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for r in reports:
        scene,frame=r["scene"],r["frame"]
        p=EXTRA/"frames"/scene/f"f{frame:03d}"/"coc-E4b.npz"
        if not p.is_file():
            continue
        with np.load(p) as a:
            for row in r["radii"]["E4b"]:
                key=f"P/f{row['stop']:g}/focus{row['focus_index']}/{row['zone']}"
                for m in ("abs","signed","Konly"):
                    arr=a[row["case"]+"/"+row["zone"]+"/"+m]
                    pooled[key][m].append(arr)
                    per_scene[scene][key][m].append(arr)
    def summarize(data):
        return {cell:{m:quant(np.concatenate(v)) for m,v in lookup.items()} for cell,lookup in data.items()}
    return dict(all=summarize(pooled),by_scene={s:summarize(v) for s,v in per_scene.items()})


def near_panels(reports):
    results=[]
    for r in reports:
        scene,frame=r["scene"],r["frame"]
        if frame!=30 or scene.split("-")[1] not in ROD_CASES:
            continue
        dest=EXTRA/"panels"/f"{sname(scene)}-f030-near-P.png"
        folder=EXTRA/"frames"/scene/"f030"
        case="f030-focus0-N1.4"
        key=f"{case}/P"
        truth_key=f"E1/{case}/truth"
        try:
            with np.load(folder/"pictures.npz") as imgs:
                truth=imgs[truth_key]
                preds=[imgs[f"{arm}/{key}"] if f"{arm}/{key}" in imgs else None for arm in ARMS]
                crop=largest_error_crop(imgs[f"E1/{key}"],truth,np.ones(truth.shape[:2],bool))
        except (OSError,KeyError) as e:
            print("POSE_CALIBRATION_PANEL_SKIP",scene,repr(e),flush=True)
            continue
        captions=["Cycles"]
        for arm in ARMS:
            row=next((x for x in r["arms"][arm]["optical"] if x["case"]==case and x["mode"]=="P"),None)
            captions.append(f"{arm} · {n(row['对焦距离'])} m" if row else arm)
        ims=[rgb_image(truth),*[rgb_image(v) if v is not None else None for v in preds]]
        if not dest.is_file():
            draw_grid(dest,f"{sname(scene)} f030 · near P · f/1.4",captions,[
                ("Full image",ims),
                ("Shared crop",[im.crop(crop) if im is not None else None for im in ims]),
                ("RGB error 0–0.25",[None,*[image_scalar(abs(v-truth).mean(-1),.25,cv2.COLORMAP_INFERNO).crop(crop)
                                          if v is not None else None for v in preds]])])
        results.append(str(dest.relative_to(OUT)))
    return results


def recommendations(optical,reproj):
    far=optical["P/f1.4/focus1/far_recoverable"]
    names={"E3-E1":"尺度统一","E4a-E1":"匹配内参一致性","E4b-E4a":"渲染内参一致性",
           "E5-E3":"联合校准相对 E3","E5-E4b":"联合校准相对 E4b"}
    rows={}
    for pair,name in names.items():
        r=far.get(pair)
        if r is not None:
            rows[name]=dict(comparison=pair,pooled_delta_db=r["delta_db"],median_delta_db=r["median_db"],
                            improved=r["positive"],worse=r["negative"])
    above={}
    for arm in REPROJECTION_GEOMETRIES:
        tag=f"{arm}/metric_sim3/fixed_GT"
        above[arm]={area:[s for s,v in reproj.items() if (p:=v["projections"][tag][area]["p50"]) is not None and p>2]
                    for area in ("local2/all","local2/rod","nearest4/all","nearest4/rod")}
    return dict(optical_evidence=rows,metric_sim3_p50_over_2px=above,
                rule="Evaluate P focus first. G remains a metric-focus diagnostic with depth-unit mismatch.")


def summarize():
    reports=[read(p) for p in sorted((EXTRA/"frames").glob("*/f*/report.json"))]
    if not reports:
        raise RuntimeError("No supplementary frames to summarize")
    optical,recovery,shares=optical_reports(reports)
    reproj=reprojection_summary(reports)
    skips=[read(p) for p in (EXTRA/"frames").glob("*/f*/skipped.json")]
    for row in reports:
        skips.extend(dict(scene=row["scene"],frame=row["frame"],**x) for x in row["support_skips"])
        for arm in NEW:
            skips.extend(dict(scene=row["scene"],frame=row["frame"],arm=arm,**x) for x in row["arms"][arm]["skips"])
    result=dict(
        configuration=dict(arms=dict(E3="E1 rotations and depth with recorded sim3_in_da3_depth_units on translations",
            E4a="E1 with DA3 K for input reprojection and sensor K for rendering",
            E4b="E4a with DA3 K for optical rendering",E5="E4b plus E3 translation factor"),
            F2="Registered given-pose F2 v2 cache constructed with sensor K. Render its fixed contents with each arm's render K.",
            scoring="Sensor-K support, same subject pixels, same apertures, P primary and G diagnostic",
            E3_E5_use_GT=True,weight_updates=False),
        evaluated_frames=len(reports),optical=optical,hard_scene_recovery=recovery,
        E1_positive_SSE_concentration=shares,reprojection=reproj,
        E4b_coc=E4b_radii(reports),near_anomaly=anomaly_records(reports),
        recommendations=recommendations(optical,reproj),panels=near_panels(reports),skips=skips)
    save_json(EXTRA/"summary.json",result)
    return result


def signed(v, places=2):
    return "—" if v is None else f"{v:+.{places}f}"


def addendum(result):
    lines=[
        "## 追加诊断 · 平移单位与相机内参", "",
        "同一评分区和 F2 v2 缓存用于全部对照。E3 把 E1 的平移乘记录中的 `sim3_in_da3_depth_units`，保留旋转和深度。"
        "E4a 使用 DA3 预测内参做跨帧匹配，以传感器内参渲染。E4b 和 E5 用 DA3 内参渲染可见层与固定 F2 缓存，"
        "E5 额外采用 E3 的平移换算。DA3 内参从模型输出尺寸缩放回 512×512。F2 缓存的构建内参仍为传感器内参。"
        "这些组混用诊断条件，E3 和 E5 的尺度来自真值。P 为主，G 数值保留在机器记录，可能包含焦距与深度单位错位。",
        "",
        "### P 对焦全开发集配对",
        "",
        "| 口径 | 对照 | 基线 dB | 对比 dB | 合并差 dB | 配对中位 dB | 正／负／平 | 共同案例 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label,table in result["optical"].items():
        if not label.startswith("P/"):
            continue
        for comp,v in table.items():
            if comp in ("E0-E1","E2-E1"):
                continue
            config,zone=label.rsplit("/",1)
            lines.append(f"| {config}/{REGION_LABELS[zone]} | {comp} | {n(v['base']['psnr'])} | "
                         f"{n(v['new']['psnr'])} | {signed(v['delta_db'])} | {signed(v['median_db'])} | "
                         f"{v['positive']}/{v['negative']}/{v['tied']} | {v['common_cases']} |")
    influence=result["E1_positive_SSE_concentration"]
    lines.extend(["","### dev002、dev004、dev005 的四区结果与 SSE 补回","",
        f"f/1.4 P 远焦的 E1 相对 E0 正向新增 SSE 中，三场合计占 {percentage(influence['positive_SSE_fraction'])}，"
        f"按带符号的净新增 SSE 计占 {percentage(influence['net_SSE_fraction'])}。"
        "表格每格给合并 PSNR 和补回率。补回率为 (E1 SSE−该组 SSE) / (E1 SSE−E0 SSE)，仅在分母为正时定义，"
        "各组取共同案例和相同像素。负值表示相对 E1 新增误差。原始 SSE 和相对于 E1 总 SSE 的变化比例均已记录。",
        "",
        "| 场景／条件 | 区域 | 像素数 | "+" | ".join(ARMS)+" |",
        "|---|---|---:|"+"---:|"*len(ARMS)])
    for label,cells in result["hard_scene_recovery"].items():
        if not label.startswith("P/"):
            continue
        condition,zone=label.rsplit("/",1)
        for tag in ("002","004","005","hard_three"):
            r=cells.get(tag)
            if not r:
                continue
            vals=[f"{n(r['arms'][a]['psnr'])} / {percentage(r['arms'][a]['fraction_of_E1_excess_recovered'])}" for a in ARMS]
            lines.append(f"| {('三场合计' if tag=='hard_three' else 'dev'+tag)}/{condition} | {REGION_LABELS[zone]} | "
                         f"{r['arms']['E1']['pixels']:,} | "+" | ".join(vals)+" |")
    lines.extend(["","### 重投影与内参","","主表固定米制真值相机点。预测平移按三种口径处理。",
        "",
        "- 米制点和原始预测平移。作为历史可复现参照，E3/E5 在这行也用未缩放平移。",
        "- 米制点和乘 `sim3_metric_scale` 的预测平移。比较对齐尺度后相对轨迹与旋转的几何误差。",
        "- 真值点乘记录的 DA3 深度单位比例，平移使用各臂对应的量。E1/E4 保持原始值，E3/E5 读已登记的 DA3 单位 Sim3 倍率。",
        "",
        "只在真值投影和对应预测投影均落在画内的点计误差。E4a 和 E4b 的匹配投影相同。机器记录也保留用预测内参反投影目标像素的匹配射线诊断。",
        "",
        "| 场景 | 13 帧 DA3 fx / 传感器 fx p10/p50/p90 |",
        "|---|---:|"])
    for s,u in result["reprojection"].items():
        f=u["all13_fx_DA3_over_sensor"]
        lines.append(f"| {sname(s)} | {n(f['p10'],4)} / {n(f['p50'],4)} / {n(f['p90'],4)} |")
    lines.extend(["","各格为误差 p50/p90（px）。",
                  "", "| 场景 | 臂／单位 | local2 全图 | local2 杆 | nearest4 全图 | nearest4 杆 |",
                  "|---|---|---:|---:|---:|---:|"])
    for s,d in result["reprojection"].items():
        for arm in REPROJECTION_GEOMETRIES:
            for mode in MEASURES:
                a=d["projections"][f"{arm}/{mode}/fixed_GT"]
                vals=[f"{n(a[k]['p50'])}/{n(a[k]['p90'])}" for k in ("local2/all","local2/rod","nearest4/all","nearest4/rod")]
                lines.append(f"| {sname(s)} | {arm}/{mode} | "+" | ".join(vals)+" |")
    lines.extend(["","### E4b 杆、缝的弥散圈半径误差","",
                  "采用横向半径 fx·0.05/(2N)·|1/z−1/z_focus|。真值用传感器 fx、真值 z 与真值焦距。"
                  "内参单独变化列保持 E4b 深度和 P 焦距，以 DA3 fx 与传感器 fx 的半径差计量。",
                  "", "| 口径 | 像素 | 对真值绝对误差 p50/p90 px | 有符号误差 p50 px | 内参单独变化 p50 px |",
                  "|---|---:|---:|---:|---:|"])
    for cell,r in sorted(result["E4b_coc"]["all"].items()):
        lines.append(f"| {cell} | {r['abs']['n']:,} | {n(r['abs']['p50'])}/{n(r['abs']['p90'])} | "
                     f"{signed(r['signed']['p50'])} | {signed(r['Konly']['p50'])} |")
    lines.extend(["","### dev003、dev005 近焦异常","","各组焦距使用相同主体掩码，PSNR 使用固定焦内评分区。",
                  "", "| 场景／案例 | 真值焦距 m | 焦内像素 | "+" | ".join(f"{a} 焦距 m／dB" for a in ARMS)+" |",
                  "|---|---:|---:|"+"---:|"*len(ARMS)])
    for scene,frames in result["near_anomaly"].items():
        for frame,d in sorted(frames.items(),key=lambda v:int(v[0])):
            for case,arms in sorted(d["cases"].items()):
                ref=next(iter(arms.values()))
                values=[f"{n(arms[a]['focus_m'],3)} / {n(arms[a]['psnr'])}" if a in arms else "—" for a in ARMS]
                lines.append(f"| {sname(scene)}/{case} | {n(ref['gt_focus_m'],3)} | {ref['in_focus_pixels']:,} | "+" | ".join(values)+" |")
    lines.extend(["","| 场景 f030 / 光圈 | 臂/区域 | 像素 | 预测半径 p50 px / ≤1 px | 真值半径 p50 px / ≤1 px |",
                  "|---|---|---:|---:|---:|"])
    for scene,frames in result["near_anomaly"].items():
        for arm in ARMS:
            for r in frames.get("30",{}).get("cocr",{}).get(arm,[]):
                if r["focus_index"]!=0:
                    continue
                lines.append(f"| {sname(scene)} f030/f{r['stop']:g} | {arm}/{r['zone']} | {r['predicted_px']['n']:,} | "
                             f"{n(r['predicted_px']['p50'],3)} / {percentage(r['predicted_fraction_le_1px'])} | "
                             f"{n(r['truth_px']['p50'],3)} / {percentage(r['truth_fraction_le_1px'])} |")
    for p in result["panels"]:
        lines.append(f"- [{Path(p).name}]({p})")
    lines.extend(["","### 下一步判据","","| 对照 | f/1.4 P 远焦合并差／配对中位 dB | 正／负 | 方向 |",
                  "|---|---:|---:|---|"])
    suggestions={
        "尺度统一":"E3 明显改善时，优先统一相机与深度尺度。",
        "匹配内参一致性":"E4a 明显改善时，先校正匹配内参。",
        "渲染内参一致性":"E4b 相对 E4a 明显改善时，先校正光学内参。",
        "联合校准相对 E3":"E5 明显优于 E3 和 E4b 时，考虑联合校准。",
        "联合校准相对 E4b":"E5 明显优于 E3 和 E4b 时，考虑联合校准。"}
    for name,r in result["recommendations"]["optical_evidence"].items():
        lines.append(f"| {r['comparison']} | {signed(r['pooled_delta_db'])}/{signed(r['median_delta_db'])} | "
                     f"{r['improved']}/{r['worse']} | {suggestions[name]} |")
    for arm in ("E3","E5"):
        flagged=result["recommendations"]["metric_sim3_p50_over_2px"][arm]
        counts=[len(flagged[key]) for key in ("local2/all","local2/rod","nearest4/all","nearest4/rod")]
        lines.append(f"- {arm} 米制对齐后 p50 > 2 px 的场景数（local2 全图、杆，nearest4 全图、杆）为 "
                     f"{counts[0]}/{counts[1]}、{counts[2]}/{counts[3]}。偏差仍大的场景可考虑 BA。"
                     "重投影已准确、成片仍差的场景可检查深度形状、可见层和 F2。")
    lines.append("- 逐帧评分、射线误差和 CoC 数字见 [追加机器结果](pose-calibration/summary.json)。")
    if result["skips"]:
        details=Counter(e["reason"] for e in result["skips"])
        lines.append("- 跳过项："+ "，".join(f"{k}（{v} 条）" for k,v in details.items())+"。")
    return "\n".join(lines)+"\n"


def register(result):
    if not RECORD.is_file() or not (OUT/"汇总.md").is_file():
        raise FileNotFoundError("Main pose condition record must be available before appending its supplement")
    # Preserve previous evaluation and cache artifacts. Only append to the
    # two requested shared deliverables.
    original=read(RECORD)
    tracked={k:v for k,v in result.items() if k!="skips"}
    tracked["skips_by_reason"]=dict(Counter(x["reason"] for x in result["skips"]))
    tracked["artifacts"]=dict(results="pose-calibration/summary.json",
                              frame_details="pose-calibration/frames/<scene>/<frame>/report.json")
    original["pose_calibration_supplement"]=tracked
    original["panels"]=list(dict.fromkeys([*original["panels"],*result["panels"]]))
    destination=OUT/"汇总.md"
    text=destination.read_text()
    marker="## 追加诊断 · 平移单位与相机内参"
    section=addendum(result)
    (EXTRA/"汇总追加.md").write_text(section)
    if marker not in text:
        staging=destination.with_suffix(".append.part")
        staging.write_text(text.rstrip()+"\n\n"+section)
        staging.replace(destination)
    save_json(RECORD,original)
    save_json(EXTRA/"registered.json",dict(frames=result["evaluated_frames"],panels=result["panels"],
                                           record=str(RECORD.relative_to(ROOT))))
    print("POSE_CALIBRATION_REGISTERED",result["evaluated_frames"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("evaluate","summary","register"))
    parser.add_argument("--only",nargs="*")
    args=parser.parse_args()
    if args.action=="evaluate":
        evaluate(args.only)
    elif args.action=="summary":
        summarize()
    else:
        register(read(EXTRA/"summary.json"))
