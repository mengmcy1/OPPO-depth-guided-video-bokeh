"""Evaluate the paired 60k DA3 models, and compare the pose scale in R6b."""
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from time import monotonic
from zoneinfo import ZoneInfo

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
import torch

import route3_v2data_prior_metrics as metrics
import route3_v2data_stage1_visualize as gallery
from route3_v2data_B_batch import sha256, write_json
from route3_v2data_E_labels import inverse, stats
from route3_v2data_ffgs_report import draw_grid, image_scalar, text_pair
from route3_v2data_prior_ablation import adapted
from route3_v2data_stage1_da3_farhyp import ABLATION, ORIGINAL, RECORD, TOTAL, far_model, model, read
from src.ovg_far_hypothesis import diagnostic


PANEL = {"003","004","005","008","010","014"}
ARCHIVED = ("full","R0","R5","R6")
ARMS = ("A","B","R6b")
ABLATION_RECORD = RECORD.with_name("route3-v2data-prior-ablation-da3-2026-11-30.json")


def checkpoint(output, arm, phase="1b"):
    parent = output / ("training-r6b" if arm=="R6b" else "training")
    step = 5000 if arm=="R6b" else TOTAL
    return parent / arm / phase / "checkpoints" / f"step-{step:06d}.pt"


def load_net(output, arm):
    path = ORIGINAL if arm=="full" else checkpoint(output,arm)
    ck = torch.load(path,map_location="cpu",weights_only=True)
    build = far_model if arm=="B" else model
    net = build("cuda")
    expected = set(net.state_dict())
    required = {name for name in expected if not name.startswith("encoder.")}
    if set(ck["model"])!=required or not set(ck["ema"]).issubset(required):
        raise ValueError(f"Unexpected state layout for {arm}")
    net.load_state_dict(dict(ck["model"],**ck["ema"]),strict=False)
    return net.eval()


def paired_rods(ref, masks, predicted):
    rod, gap = masks["rod"],masks["gap"]
    result = Counter(pairs=0,correct=0,rod_to_back=0,gap_to_front=0,matched_pixel_pairs=0)
    if not rod.any() or not gap.any():
        return dict(result)
    dist, target = distance_transform_edt(~gap,return_indices=True)
    rho = inverse(ref["gt"])
    gy, gx = target
    depth_gap = rho[gy,gx]
    close = rod & (dist <= 6.) & (rho > 1.03*depth_gap)
    midpoint = .5 * (rho + depth_gap)
    # Treat each connected foreground segment in a 16px tile as a local rod.
    # Nearest GT gaps supply the two depth identities before predictions are read.
    for y in range(0,rod.shape[0],16):
        for x in range(0,rod.shape[1],16):
            tile=np.s_[y:y+16,x:x+16]
            if not close[tile].any():
                continue
            for identity in np.unique(ref["object_id"][tile][close[tile]]):
                local=(rod[tile] & (ref["object_id"][tile]==identity)).astype(np.uint8)
                size, components=cv2.connectedComponents(local,connectivity=4)
                for index in range(1,size):
                    sample = (components==index) & close[tile]
                    n=int(sample.sum())
                    if not n:
                        continue
                    sy,sx=np.where(sample)
                    yy,xx=sy+y,sx+x
                    threshold=midpoint[yy,xx]
                    rod_ok=float(np.mean(predicted[yy,xx]>threshold))>.5
                    gap_ok=float(np.mean(predicted[gy[yy,xx],gx[yy,xx]]<threshold))>.5
                    result.update(pairs=1,correct=int(rod_ok and gap_ok),rod_to_back=int(not rod_ok),
                                  gap_to_front=int(not gap_ok),matched_pixel_pairs=n)
    return dict(result)


def frame_details(prediction, inputs, ref, valid, masks, cases, scoring):
    rho_gt = inverse(ref["gt"])
    decoded = prediction["inverse1"][0].cpu().numpy()
    raw, confidence = (inputs[k][0,1].cpu().numpy() for k in ("prior_depth","prior_conf"))
    shared = valid & (raw > 0) & np.isfinite(raw) & (confidence > 0)
    count = int(shared.sum())
    errors = dict(pixels=count, da3_sse=float(np.square((inverse(raw)-rho_gt)[shared].astype(np.float64)).sum()),
                  output_sse=float(np.square((decoded-rho_gt)[shared].astype(np.float64)).sum()))
    details = dict(input_output_rmse=errors, rod_gap=paired_rods(ref,masks,decoded))
    proposals = prediction.get("far_hypothesis")
    if proposals is not None:
        t=prediction["inverse1"].new_tensor(ref["gt"])[None]
        details["pathways"]={name:diagnostic(proposals,t,torch.as_tensor(masks[name],device=t.device)[None])
                             for name in ("rod","gap")}
    psnr = {(r["case"],r["focus_mode"]):r for r in scoring}
    severe = []
    for case,subject,_,_,_,gt_focus in cases:
        p,g = (psnr.get((case["id"],mode)) for mode in ("P","G"))
        if p and g and p["focus_error_m"] > .25*gt_focus:
            absolute=np.abs((decoded-rho_gt)[subject])
            inv_abs=stats([absolute])
            severe.append(dict(case=case["id"],focus_index=case["focus_index"],fstop=case["fstop"],
                P_m=p["focus_m"],G_m=gt_focus,relative=p["focus_error_m"]/gt_focus,subject_inverse_m=inv_abs,
                P_psnr=p["psnr"],G_psnr=g["psnr"],
                P_minus_G_db=p["psnr"]-g["psnr"] if p["psnr"] is not None and g["psnr"] is not None else None))
    details["severe_focus"] = severe
    return details


def link_support(output, scene, frame):
    file=Path(scene)/f"f{frame:03d}.npz"
    source=ABLATION/"optical-support"/file
    dest=output/"optical-support"/file
    if source.is_file() and not dest.is_file():
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.symlink_to(source.resolve())


@torch.inference_mode()
def evaluate(output, arm, only=()):
    from route3_v2data_da3_translation import rescaled_input

    metrics.gpu_setup(dict(training=dict(max_process_gpu_gib=17)))
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    net=load_net(output,arm)
    start=monotonic()
    for job in metrics.jobs():
        cohort,scene,frame,unit,_,_=job
        slug=scene.split("-")[1]
        if only and f"{slug}/{frame}" not in only:
            continue
        if arm=="full" and (not unit or frame!=30 or slug not in PANEL):
            continue
        dest=output/"evaluation"/arm/scene/f"f{frame:03d}"
        if (dest/"details.json").is_file():
            continue
        link_support(output,scene,frame)
        data=metrics.area_data(job,output)
        item,x,_,ref,valid,masks,cases,_=data
        if arm=="full":
            inputs=x
        else:
            inputs=adapted(x,item,"R6" if arm=="R6b" else "R5",ABLATION)
            if arm=="R6b":
                inputs=rescaled_input(inputs,item,output)
        prediction=net(inputs,protect_residual=True,render_heads=False)
        selected=bool(unit and frame==30 and slug in PANEL)
        metrics.evaluate_job(net,arm,job,output,data,prediction=prediction,panel=selected)
        if selected and arm=="B":
            metrics.save_npz(dest/"selector.npz", probability=prediction["far_hypothesis"]["probability"][0].cpu().numpy())
        row=read(dest/"report.json")
        values=frame_details(prediction,inputs,ref,valid,masks,cases,row["rows"])
        if arm=="R6b":
            from route3_v2data_da3_translation import destination
            values["scale"]=read(destination(output,"B",scene))
        write_json(dest/"details.json",values)
        print("FAR_EVAL",arm,cohort,scene,frame,round(monotonic()-start,1),flush=True)


def score_sets(output, arm):
    path=(ABLATION if arm in ARCHIVED else output)/"evaluation"/arm
    return [(read(p),p.parent) for p in sorted(path.glob("*/*/report.json"))]


def sum_dict(parts):
    total=Counter()
    for part in parts:
        total.update(part)
    return dict(total)


def rmse(sse, n):
    return float(np.sqrt(sse/n)) if n else None


def rod_summary(counts):
    n=counts.get("pairs",0)
    return dict(**counts, **{k+"_fraction":counts.get(k,0)/n if n else None
        for k in ("correct","rod_to_back","gap_to_front")})


def summarize(output):
    results={}
    archives={arm:score_sets(output,arm) for arm in ARCHIVED}
    prior=read(ABLATION_RECORD)["results"]
    for scope in ("development","legacy"):
        arm_rows={}
        for arm in (*ARCHIVED,*ARMS):
            source=archives[arm] if arm in ARCHIVED else score_sets(output,arm)
            arm_rows[arm]=[(row,dest) for row,dest in source if row["cohort"]==scope]
        def optical_rows(arm):
            return [(row["scene"],metric) for row,_ in arm_rows[arm] for metric in row["rows"]]
        result={arm:prior[scope][arm] for arm in ARCHIVED}
        for arm in ARMS:
            pairs=arm_rows[arm]
            groups=defaultdict(list)
            scene_data=defaultdict(list)
            severe=[]
            for row,path in pairs:
                source=read(path/"details.json")
                scene=row["scene"]
                scene_data[scene].append((row,source))
                severe.extend(dict(scene=scene,frame=row["frame"],**f) for f in source["severe_focus"])
                with np.load(path/"errors.npz") as e:
                    for k in metrics.REGION_NAMES:
                        groups[k].append(e[k])
            per_scene={}
            for scene,d in sorted(scene_data.items()):
                combined=sum_dict(v["input_output_rmse"] for _,v in d)
                n=combined["pixels"]
                item=dict(da3_input_rmse=rmse(combined["da3_sse"],n),output_rmse_shared=rmse(combined["output_sse"],n),
                    shared_pixels=n,rod_gap=rod_summary(sum_dict(v["rod_gap"] for _,v in d)))
                if arm=="B":
                    item["pathways"]={tag:sum_dict(v["pathways"][tag] for _,v in d) for tag in ("rod","gap")}
                if arm=="R6b":
                    item["translation"]=d[0][1]["scale"]
                    item["meter_focus_error"]=[dict(frame=r["frame"],case=q["case"],error_m=q["focus_error_m"],
                        error_inverse_m=q["focus_error_inverse_m"]) for r,_ in d for q in r["rows"] if q["focus_mode"]=="P"]
                per_scene[scene]=item
            n=sum(r["inverse_pixels"] for r,_ in pairs)
            result[arm]=dict(frames=len(pairs), inverse_rmse=rmse(sum(r["inverse_sse"] for r,_ in pairs),n),
                optics=metrics.optics_summary(optical_rows(arm),optical_rows("full")),
                depth_regions={k:stats(groups[k]) for k in metrics.REGION_NAMES},
                rod_gap=rod_summary(sum_dict(v["rod_gap"] for d in scene_data.values() for _,v in d)), per_scene=per_scene,
                severe_focus=severe, skips=[dict(scene=r["scene"],frame=r["frame"],**s) for r,_ in pairs for s in r["skips"]])
            if arm=="R6b":
                result[arm]["comparisons"]={a:metrics.optics_summary(optical_rows(arm),optical_rows(a)) for a in ("R5","R6")}
        results[scope]=result
    return results


def panels(output):
    files=[]
    for _,scene,frame,unit,_,_ in metrics.jobs():
        slug=scene.split("-")[1]
        if not unit or slug not in PANEL or frame!=30:
            continue
        path=output/"evaluation"
        maps=[]
        for arm in ("full","A","B"):
            file=path/arm/scene/"f030/panel.npz"
            with np.load(file) as data:
                maps.append({k:data[k] for k in data.files})
        full,a,b=maps
        depth=full["gt"]
        limit=float(np.quantile(depth[depth>0],.99))
        truth=full["cycles"]
        box=gallery.largest_error_crop(b["far"],truth,full["far_support"])
        cols=("GT","dfb1d7e5","A DA3","B DA3＋远深度")
        depth_images=[image_scalar(x,limit,cv2.COLORMAP_VIRIDIS) for x in (depth,*(m["depth"] for m in maps))]
        err_images=[None,*[image_scalar(m["inverse_error"],.25,cv2.COLORMAP_INFERNO) for m in maps]]
        far_images=[gallery.rgb_image(x).crop(box) for x in (truth,*(m["far"] for m in maps))]
        grids=[("轴向深度 m",depth_images),("逆深度绝对误差 0–0.25 m⁻¹",err_images),("远焦 P、f/1.4，同框",far_images)]
        if slug=="005":
            with np.load(path/"B"/scene/"f030/selector.npz") as s:
                grids.append(("远深度选择概率 s（0–1）",[None,None,None,image_scalar(s["probability"],1.,cv2.COLORMAP_VIRIDIS)]))
        file=output/"panels"/f"dev{slug}-f030.png"
        draw_grid(file,f"dev{slug} f030 · 固定可见层与 F2",cols,grids)
        files.append(str(file.relative_to(output)))
    return files


def receipts(output, arm, phase):
    ck = torch.load(checkpoint(output,arm,phase),map_location="cpu",weights_only=True)
    from hashlib import sha256
    return dict(steps=ck["step"], seconds=ck["measured_seconds"], counts=ck["counts"],
                batches_sha256=sha256("\n".join(ck["batches"]).encode()).hexdigest())


def collect(output):
    config=read(output/"run-config.json")
    result=summarize(output)
    charts=panels(output)
    training={arm:{phase:receipts(output,arm,phase) for phase in ("1a","1b")} for arm in ARMS}
    for phase in ("1a","1b"):
        if training["A"][phase]["batches_sha256"]!=training["B"][phase]["batches_sha256"]:
            raise ValueError(f"Paired arms did not consume the same {phase} batches")
    diagnostics={}
    for phase in ("1a","1b"):
        log=output/"training"/"B"/phase/"steps.jsonl"
        import json
        lines=[json.loads(line) for line in log.read_text().splitlines()]
        sampled=[x for x in lines if x.get("pathways")]
        diagnostics[phase]=dict(periodic_batches=len(sampled),
            groups={k:sum_dict(row["pathways"][k] for row in sampled) for k in ("rod","gap")})
    status=read(output/"translation-summary.json")
    record=dict(**{k:v for k,v in config.items() if k!="stage"},stage="completed",
        completed_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"), training=training,
        qualification={a:read(output/f"qualification-{a}.json") for a in ("A","B")},results=result,
        panels=charts,training_pathways=diagnostics,translation=status)
    write_summary(output,record)
    write_json(output/"summary.json",record)
    write_json(RECORD,record)


def number(x, digits=2):
    return "—" if x is None else f"{x:.{digits}f}"


def write_summary(output, record):
    lines=["# DA3 完整配方和远深度假设", "", "## 怎么读", "",
        "A 和 B 使用同一给定位姿的 DA3 先验、每阶段 30,000 步。B 额外学习可见像素的远深度选择。"
        "R6b 用 10k 配方和经留出帧对检验的平移倍率。P 取各几何自己的主体焦距，G 固定真值焦距。"
        "光学列为合并 PSNR（dB），越高越好，括号为配对改善／下降场景数。逆深度误差单位 m⁻¹，越低越好。"
        "杆缝指标先在 16×16 格内用前景物体 ID 与连通分量定义杆段，再配对 ≤6 px 的最近 GT 缝隙。"
        "杆和缝各有超过一半配对点归到 GT 正确层才算该段成功。"]
    for scope,title in (("development","新开发 15 场"),("legacy","原 3 场")):
        data=record["results"][scope]
        lines.extend(["",f"## {title}","",
            "| 组 | 逆深度 RMSE | 杆 p50／p95 | 缝 p50／p95 | 普通 p50／p95 | 边界 p50／p95 |",
            "|---|---:|---:|---:|---:|---:|"])
        for arm,row in data.items():
            region=row["depth_regions"]
            rounded=["／".join(number(region[k][q],4) for q in ("p50","p95")) for k in metrics.REGION_NAMES]
            lines.append("| "+" | ".join([arm,number(row["inverse_rmse"],4),*rounded])+" |")
        for stop in (1.4,2):
            lines.extend(["",f"### f/{stop:g}","","| 组 | P 近／远 | G 近／远 | P 配对近／远 | G 配对近／远 |",
                          "|---|---:|---:|---|---|"])
            for arm,row in data.items():
                active=[[row["optics"][f"{stop:g}/{mode}/{k}"] for k in ("near_in_focus","far_recoverable")] for mode in ("P","G")]
                ps=["／".join(number(v["psnr"]) for v in part) for part in active]
                pairs=["／".join(text_pair(v["paired"]) for v in part) for part in active]
                if arm in ARCHIVED and arm!="full":
                    pairs=["—","—"]
                lines.append("| "+" | ".join([arm,*ps,*pairs])+" |")
    data=record["results"]["development"]
    lines.extend(["","## 逐场景误差放大与杆缝","","| 场景 | DA3 输入 RMSE | A 输出 RMSE | B 输出 RMSE | A 杆缝成功／杆错／缝错 | B 杆缝成功／杆错／缝错 |","|---|---:|---:|---:|---|---|"])
    def rod(row):
        return f"{row.get('pairs',0)} 对，"+"／".join(number(100*row[k],1)+"%" if row[k] is not None else "—"
             for k in ("correct_fraction","rod_to_back_fraction","gap_to_front_fraction"))
    for scene,a in data["A"]["per_scene"].items():
        b=data["B"]["per_scene"][scene]
        lines.append("| "+" | ".join(["dev"+scene.split("-")[1],number(a["da3_input_rmse"],4),
                      number(a["output_rmse_shared"],4),number(b["output_rmse_shared"],4),rod(a["rod_gap"]),rod(b["rod_gap"])])+" |")
    lines.extend(["","## B 组远深度分支","",
                  "| 杆缝 | 像素 | 细搜覆盖 | 有匹配 | 胜过局部 | 被选中 |","|---|---:|---:|---:|---:|---:|"])
    for k in ("rod","gap"):
        pathways=sum_dict(v["pathways"][k] for v in data["B"]["per_scene"].values())
        lines.append("| "+" | ".join([k,*[str(pathways.get(key,0)) for key in ("pixels","fine_covered","matched","beats_local","selected")]])+" |")
    lines.extend(["","## 严重失焦","", "| 组 | 场景 | 帧与焦点 | P／G m | 相对误差 | 主体逆深度 p50／p95 | P−G dB |","|---|---|---|---:|---:|---:|---:|"])
    for arm in ARMS:
        for row in data[arm]["severe_focus"]:
            lines.append("| "+" | ".join([arm,"dev"+row["scene"].split("-")[1],row["case"],
                f"{row['P_m']:.3f}／{row['G_m']:.3f}",f"{row['relative']:.0%}",
                "／".join(number(row["subject_inverse_m"][k],4) for k in ("p50","p95")),number(row["P_minus_G_db"])])+" |")
    lines.extend(["", "## R6b 留出重投影", "",
        "| 场景 | 倍率 | 传感器内参前／后 px | DA3 内参前／拟合后 px |",
        "|---|---:|---:|---:|"])
    for scene, values in data["R6b"]["per_scene"].items():
        entry=values["translation"]
        sensor,own = entry["sensor"],entry["predicted_intrinsics"]
        lines.append("| "+" | ".join(["dev"+scene.split("-")[1],number(sensor["used_scale"],3),
            "／".join(number(sensor[k],3) for k in ("held_median_before","held_median_used")),
            "／".join(number(own[k],3) for k in ("held_median_before","held_median_fitted"))])+" |")
    lines.extend(["", "## 面板", ""])
    lines.extend(f"- [{Path(p).stem}]({p})" for p in record["panels"])
    (output/"汇总.md").write_text("\n".join(lines)+"\n")
