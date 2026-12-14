"""Aggregate the reserved E1 scale experiments and their image evidence."""
import argparse
from collections import Counter, defaultdict
import json

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from route3_ovg_subpixel import save_json, save_npz
from route3_v2data_B_inputs import formal_unit, supervision
from route3_v2data_da3_conditioning_report import (
    arrays, coc_stats, compact_floats, delta_stats, num, optical, paired, percent,
    quantile, scalar_crop, score_pool, signed_image, slug, summarize_cells, table, vector,
)
from route3_v2data_e1_scale import ARCHIVE, ARMS, BASE, DP, NEW, OUT, PANELS, ROOT, TRAIN_FRAMES, first_pass, positive, read
from route3_v2data_ffgs_report import draw_grid,image_scalar
from route3_v2data_stage1_visualize import largest_error_crop,rgb_image

RECORD=ROOT/"03_实验记录/records/route3-v2data-e1-scale-2026-12-14.json"
KEYS=("002","004","005")
DISPLAY=("E0","E1","S-in","S-post","S-DP","X1")
STAGES=("DA3","A_fixed_focus","A_actual_focus")
COMPARE=tuple((a,b) for a in (*ARMS,"BokehMe@E0","BokehMe@E1") for b in ("E0","E1") if a!=b)+(
    ("S-in","S-post"),("S-DP","S-in"))


def is_case(key,scales,scope):
    scene,case,_=key
    if scope=="all":
        return True
    if scope=="exclude_key":
        return slug(scene) not in KEYS
    if scope in KEYS:
        return slug(scene)==scope
    group,_,time=scope.partition("/")
    return scales[scene]["direction"]==group and (time!="f030" or case.startswith("f030-"))


def with_absolutes(cells,comparisons):
    data=summarize_cells(cells,comparisons)
    for v in data.values():
        for stats in v["paired"].values():
            stats["abs_median_db"]=quantile([abs(q["delta_db"]) for q in stats["per_scene"].values()],[.5])[0]
    return data


def scoped_scores(frames,scales):
    data=optical((a,r["scene"],row) for _,r in frames for a,v in r["arms"].items() for row in v["optical"])
    groups=("all",*KEYS,"exclude_key","same","opposite","unit","same/f030","opposite/f030","unit/f030")
    scopes={}
    for scope in groups:
        cells={}
        for cell,index in data.items():
            if scope.split("/")[0] in ("same","opposite","unit") and (
                    not cell.startswith("P/") or not cell.endswith(("near_in_focus","far_recoverable"))):
                continue
            parts={a:{k:v for k,v in arm.items() if is_case(k,scales,scope)} for a,arm in index.items()}
            parts={a:part for a,part in parts.items() if part}
            if parts:
                cells[cell]=parts
        comparisons=tuple((a,"E1") for a in NEW) if scope.split("/")[0] in ("same","opposite","unit") else COMPARE
        scopes[scope]=with_absolutes(cells,comparisons)
    recovery={}
    for scope in ("all",*KEYS,"exclude_key","key_combined"):
        recovery[scope]={}
        for cell,index in data.items():
            if not {"E0","E1"} <= index.keys():
                continue
            values={}
            for arm in (*NEW,"X1"):
                if arm not in index:
                    continue
                shared=index["E0"].keys() & index["E1"].keys() & index[arm].keys()
                shared=sorted(k for k in shared if (slug(k[0]) in KEYS if scope=="key_combined" else
                                                    is_case(k,scales,scope)))
                pooled=[score_pool([index[a][k] for k in shared]) for a in ("E0","E1",arm)]
                if len({v["pixels"] for v in pooled})!=1:
                    raise ValueError(f"Unequal paired pixel support {scope}/{cell}/{arm}")
                if not pooled[0]["pixels"]:
                    continue
                old,base,new=[v["sse"] for v in pooled]
                denom=base-old
                values[arm]=dict(recovered=(base-new)/denom if denom>0 else None,
                                 denominator=denom,E0_sse=old,E1_sse=base,sse=new,pixels=pooled[2]["pixels"],
                                 cases=pooled[2]["cases"],psnr=pooled[2]["psnr"])
            if values:
                recovery[scope][cell]=values
    return scopes,recovery


def case_cell(case):
    _,focus,stop=case.split("-")
    return f"f{float(stop[1:]):g}/{focus}"


def coc_collect(frames):
    values=defaultdict(lambda: defaultdict(list))
    provenance=defaultdict(Counter)
    clip=defaultdict(Counter)
    replay=defaultdict(lambda:dict(cases=0,max_abs_px=0.))
    for p,r in frames:
        s=slug(r["scene"])
        scopes=("all",s) if s in KEYS else ("all",)
        with np.load(p.parent/"coc.npz") as d:
            for key in d.files:
                arm,case,kind,term=key.split("/")
                value=d[key]
                for scene in scopes:
                    values[f"{scene}/{arm}/{case_cell(case)}/{kind}"][term].append(value)
        for arm,meta in r["coc"].items():
            clip[arm].update(meta["clipping"])
            for case,v in meta["cases"].items():
                for scope in scopes:
                    provenance[f"{scope}/{arm}/{case_cell(case)}"].update({k:v[k] for k in ("total","prior","missing")})
        source=ARCHIVE/"evaluate"/r["scene"]/p.parent.name/"coc.npz"
        with np.load(p.parent/"coc.npz") as current,np.load(source) as old:
            for arm in BASE:
                for case in r["coc"][arm]["cases"]:
                    key=f"{arm}/{case}/prior/A_actual_focus"
                    if key not in current:
                        continue
                    a=current[key]
                    if not len(a):
                        continue
                    b=old[f"{arm}/{case}/A_actual_focus"]
                    if a.shape!=b.shape or not np.allclose(a,b,atol=2e-4,rtol=0):
                        raise ValueError(f"Archived predicted CoC mismatch on shared support {r['scene']}/{arm}/{case}")
                    replay[arm]["cases"]+=1
                    replay[arm]["max_abs_px"]=max(replay[arm]["max_abs_px"],float(np.max(abs(a-b))))
    report={}
    for key,parts in sorted(values.items()):
        truth=vector(parts["truth"])
        stages={stage:coc_stats(vector(parts[stage]),truth) for stage in STAGES if stage in parts}
        c=provenance[key.rsplit("/",1)[0]]
        report[key]=dict(stages=stages,**c,missing_fraction=c["missing"]/c["total"] if c["total"] else None)
    return report,clip,replay


def geometry_collect(frames):
    values=defaultdict(lambda: defaultdict(list))
    counts=defaultdict(Counter)
    per_focus=defaultdict(lambda:defaultdict(list))
    separation=defaultdict(lambda:defaultdict(list))
    for path,r in frames:
        s=slug(r["scene"])
        scopes=("all",s)
        g=path.parent/"geometry-response.npz"
        if not g.is_file():
            continue
        with np.load(g) as d:
            for key in d.files:
                bits=key.split("/")
                is_coc=bits[0].startswith("f") and "-focus" in bits[0]
                if is_coc and s not in KEYS:
                    cases=("all",)
                else:
                    cases=scopes
                arr=d[key]
                for scope in cases:
                    if is_coc:
                        group=f"{scope}/fixed/{case_cell(bits[0])}/{bits[1]}"
                        values[group][bits[2]].append(arr)
                    else:
                        area,status,*terms=bits
                        values[f"{scope}/depth/{area}/{status}"]["/".join(terms)].append(arr)
        for area,groups in r["direct"]["edge_counts"].items():
            for status,v in groups.items():
                for scope in scopes:
                    counts[f"{scope}/depth/{area}/{status}"].update(v)
        for case,v in r["direct"]["focus_ratios"].items():
            for scope in scopes:
                per_focus[scope][case_cell(case)].append(v["P_in_over_scaled_E1"])
        # Positive values mean the near subject is closer than the far subject.
        for arm,meta in r["coc"].items():
            for stop in ("N1.4","N2"):
                near=f"f{r['frame']:03d}-focus0-{stop}"
                far=f"f{r['frame']:03d}-focus1-{stop}"
                if near not in meta["cases"] or far not in meta["cases"]:
                    continue
                n,f=(meta["cases"][k] for k in (near,far))
                pred=1/n["A_focus"]-1/f["A_focus"]
                gt=1/n["Cycles_focus"]-1/f["Cycles_focus"]
                for scope in scopes:
                    separation[scope][arm].append([pred,gt])
    result={}
    for key,samples in sorted(values.items()):
        if "/depth/" in key:
            n=counts[key]
            dev=vector(samples["log_response"])
            gaps={a:vector(samples[f"{a}/front_minus_F2_inv"]) for a in ("E1","S-post","S-in")}
            result[key]=dict(n=len(dev),**delta_stats(dev),**n,
                             flip_fraction=n["flips"]/n["edges"] if n["edges"] else None,
                             front_minus_F2_inv={a:dict(pixels=len(v),p10_p50_p90=quantile(v,[.1,.5,.9])) for a,v in gaps.items()})
        else:
            truth=vector(samples["truth"])
            result[key]=dict(stages={a:coc_stats(vector(samples[a]),truth) for a in ("S-post","S-in_fixed","S-in_P")},
                             **{a:delta_stats(vector(samples[a])) for a in ("geometry_increment","focus_increment")})
    separation={s:{a:dict(n=len(v),pred_p50=float(np.median(np.asarray(v)[:,0])),
                            truth_p50=float(np.median(np.asarray(v)[:,1])),
                            pred_minus_truth_p50=float(np.median(np.diff(np.asarray(v),axis=1)[:,0]*-1)))
                   for a,v in arms.items()} for s,arms in separation.items()}
    return dict(response=result,focus_ratios={s:{k:dict(n=len(v),p10_p50_p90=quantile(v,[.1,.5,.9])) for k,v in t.items()}
                                             for s,t in per_focus.items()},foreground_background_focus_gap=separation)


def zero(frames):
    result={}
    for arm in ARMS:
        by_kind={}
        for label,cutoff in (("visible",50),("combined",60)):
            values=[(r["scene"],r["frame"],r["arms"][arm]["zero"][label]) for _,r in frames
                    if arm in r["arms"] and r["arms"][arm]["zero"]]
            fail=[dict(scene=s,frame=f,psnr=v["psnr"]) for s,f,v in values
                  if v["psnr"] is None or v["psnr"]<cutoff]
            by_kind[label]=dict(**score_pool([v for _,_,v in values]),threshold=cutoff,
                                pass_frames=len(values)-len(fail),failures=fail)
        result[arm]=by_kind
    return result


def dp_panel(scene,rng,p):
    packet=DP/scene/"native.npz"
    if not packet.is_file():
        return None
    unit=formal_unit(scene)
    fields=supervision(unit,30,("depth_axial_m","center_visible","valid"))
    truth=fields["depth_axial_m"]
    with np.load(packet) as d:
        i=list(d["frames"]).index(30)
        z=d["depth"][i]
        fx=float(d["sensor_fx"][i])
    good=positive(z)&positive(truth)&fields["center_visible"]&fields["valid"]
    inds=np.flatnonzero(good)
    if len(inds)>12000:
        inds=rng.choice(inds,12000,replace=False)
    if not len(inds):
        return None
    a,b=truth.ravel()[inds],z.ravel()[inds]
    lo=min(float(a.min()),float(b.min()))
    hi=max(float(a.max()),float(b.max()))
    fig,ax=plt.subplots(figsize=(5.7,5.1),layout="constrained")
    ax.scatter(a,b,s=3,alpha=.10,color="#2475ae")
    ax.plot([lo,hi],[lo,hi],"--",lw=1,color="#252525")
    ax.set(xlabel="GT axial depth (m)",ylabel="Depth Pro 2 native axial depth (m)",xscale="log",yscale="log",
           title=f"dev{slug(scene)} f030  ·  sensor fx {fx:.1f} px\n"
                 f"DP valid {positive(z).mean():.1%}  ·  paired visible valid {good.mean():.1%}")
    ax.grid(alpha=.23,which="both")
    fig.savefig(p,dpi=155)
    plt.close(fig)
    return dict(path=str(p.relative_to(OUT)),DP_valid_fraction=float(positive(z).mean()),paired_fraction=float(good.mean()))


def panels(frames):
    result={}
    folder=OUT/"panels"
    folder.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(20261214)
    for p,r in frames:
        tag=slug(r["scene"])
        if tag not in PANELS or r["frame"]!=30:
            continue
        ims=arrays(p.parent/"pictures.npz")
        signed=arrays(p.parent/"signed-errors.npz")
        result[tag]={}
        for focus,label in ((0,"near"),(1,"far")):
            case=f"f030-focus{focus}-N1.4"
            target=ims.get(f"E0/{case}/truth")
            if target is None:
                continue
            images=[ims.get(f"{a}/{case}/P") for a in DISPLAY]
            box=largest_error_crop(images[1],target,np.isfinite(images[1]).all(-1))
            output=folder/f"dev{tag}-{label}-P.png"
            draw_grid(output,f"dev{tag} f030 · {label} · P f/1.4",["Cycles",*DISPLAY],[
                ("整图",[rgb_image(v) if v is not None else None for v in [target,*images]]),
                ("同位置放大",[rgb_image(scalar_crop(v,box)) if v is not None else None for v in [target,*images]]),
                ("|RGB 误差| 0–0.25",[None]+[image_scalar(scalar_crop(abs(v-target).mean(-1),box),.25,cv2.COLORMAP_MAGMA)
                                          if v is not None else None for v in images]),
                ("CoC Δ 蓝 −8 / 红 +8 px",[None]+[signed_image(signed[f"{a}/{case}"]) if f"{a}/{case}" in signed else None for a in DISPLAY])])
            result[tag][label]=dict(path=str(output.relative_to(OUT)),crop_xyxy=box)
        scatter=dp_panel(r["scene"],rng,folder/f"dev{tag}-DP2-scatter.png")
        if scatter:
            result[tag]["DP2_scatter"]=scatter
    return result


def dev005_support(scales):
    scene=next((s for s in scales if slug(s)=="005"),None)
    if scene is None:
        return {}
    unit=formal_unit(scene)
    e0,e1=(first_pass(scene,k) for k in ("provided","estimated"))
    dp_path=DP/scene/"native.npz"
    dp=None
    if dp_path.is_file():
        with np.load(dp_path) as d:
            dp=d["depth"]
    result={}
    for i,frame in enumerate(TRAIN_FRAMES):
        fields=supervision(unit,frame,("depth_axial_m","center_visible","valid"))
        gt=fields["depth_axial_m"].astype(np.float32)
        a,b=(r["depth"][i].astype(np.float32) for r in (e0,e1))
        va,vb=(positive(z)&(r["confidence"][i]>0) for z,r in ((a,e0),(b,e1)))
        vg=positive(gt)&fields["valid"]&fields["center_visible"]
        raw={"GT":(gt,vg),"E0":(a,va),"E1":(b,vb)}
        if dp is not None:
            raw["DP2"]=(dp[i],positive(dp[i]))
        result[f"f{frame:03d}"]=dict(valid={k:dict(pixels=int(v.sum()),p10_p50_p90_m=quantile(z[v],[.1,.5,.9]))
                                            for k,(z,v) in raw.items()},
                                     GT_E1=int((vg&vb).sum()),E0_GT_E1=int((va&vg&vb).sum()),
                                     DP2_E1=int((raw["DP2"][1]&vb).sum()) if dp is not None else None)
    return result


def save_prior_masks(frames,scales):
    by_scene=defaultdict(list)
    for path,r in frames:
        by_scene[r["scene"]].append((path,r))
    for scene,rows in by_scene.items():
        one=first_pass(scene,"estimated")
        s=scales[scene]
        for p,r in rows:
            index=TRAIN_FRAMES.index(r["frame"])
            depth=one["depth"][index].astype(np.float32)
            valid=positive(depth)&(one["confidence"][index]>0)
            output={"E1/valid":valid}
            for a,scale in (("E1",1.),("S-in",s["gt"]["scale"]),("S-DP",s["dp"]["scale"])):
                if scale is not None:
                    output[f"{a}/clamped_prior_min"]=valid&(depth*scale<.05)
                    output[f"{a}/clamped_evidence_max_inverse"]=valid&(depth*scale<.2)
            save_npz(p.parent/"prior-masks.npz",**output)


def collect(partial=False):
    frames=[(p,read(p)) for p in sorted((OUT/"evaluate").glob("*/f*/report.json"))]
    missing=[read(p) for p in (OUT/"evaluate").glob("*/f*/skipped.json")]
    if not partial and (len(frames)+len(missing)!=45 or not frames):
        raise ValueError(f"Expected 45 processed target frames, got {len(frames)}+{len(missing)}")
    scales={p.stem:read(p) for p in sorted((OUT/"scales").glob("development-*.json")) if not p.name.endswith(".skipped.json")}
    optics,recovered=scoped_scores(frames,scales)
    coc,clipping,replay=coc_collect(frames)
    if not partial:
        save_prior_masks(frames,scales)
    current=[float(l.split()[-1]) for l in (OUT/"evaluate.log").read_text().splitlines() if l.startswith("E1_SCALE_EVAL ")]
    dp=read(DP/"receipt.json") if (DP/"receipt.json").is_file() else None
    f2_frames={f"{r['scene']}/f{r['frame']:03d}":r["f2"] for _,r in frames}
    skips=[*missing]
    for _,r in frames:
        skipped=list(r["skips"])
        skipped.extend(dict(arm=a,**e) for a,v in r["arms"].items() for e in v.get("skips",[]))
        skips.extend(dict(scene=r["scene"],frame=r["frame"],**s) for s in skipped)
    directions=Counter(v["direction"] or "missing" for v in scales.values())
    return dict(frames=len(frames),scales=scales,scale_groups={k:directions[k] for k in ("same","opposite","unit","missing")},
                dev005_support=dev005_support(scales) if not partial else {},
                optics=optics,recovery=recovered,coc=coc,clipping=clipping,archive_replay=replay,geometry=geometry_collect(frames),
                zero=zero(frames),f2=dict(counts=dict(Counter(r["policy"] for r in f2_frames.values())),frames=f2_frames),
                projection=read(OUT/"projection-check.json") if (OUT/"projection-check.json").is_file() else None,
                coc_post_parity_max_px=max((r["coc_post_parity_px"] for _,r in frames if r["coc_post_parity_px"] is not None),default=None),
                costs=dict(evaluation_seconds=max(current,default=None),
                           optical_arm_seconds={a:sum(r["seconds"].get(a,0) for _,r in frames) for a in NEW},
                           DP2=dp),
                skips=skips,panels=panels(frames) if not partial else {})


def conditions():
    return dict(
        source_commit="7583765",archive={"commit":"1f39d66","arms":list(BASE)},
        development_scenes=15,observations=[1,6,11,16,21,26,30,35,40,45,50,55,60],
        scored_frames=[1,30,60],stops=[1.4,2.],A="1b 30k EMA",tear="18k EMA d_full",
        K64="original physical pupil and sensor intrinsics",
        E0="Provided sensor pose and intrinsics, with predicted DA3 depth",
        E1="Unconditioned DA3 depth and original estimated translation. Sensor intrinsics downstream",
        X1="E0 camera with E1 depth scaled by median E0/E1, diagnostic",
        S_post="E1-M: fixed E1 Gaussians and P focus, scale centres, spatial deviations and P by s_gt",
        S_in="Scale E1 target/neighbor depth and translations by s_gt, recompute A and tear",
        S_DP="Same input operation with Depth Pro 2 ratio from all 13 static frames using only native predictions, confidence and sensor fx",
        G="Archived P2 focus on GT centre depth. Unscaled in all groups",
        CoC_GT="Actual Cycles focus and fixed sensor coordinate system",
        F2="Registered v2 sensor-camera asset using observed RGB, SHARP/DepthSplat and guarded depth alignment, LaMa and frozen A-color. "
           "Asset coordinates and physical aperture are fixed. Every P/G setting samples it with its own actual focus",
        s_gt="Median pixelwise GT/E1 over valid static pinhole centres and positive finite confidence-bearing E1 inputs",
        s_dp="Median positive finite DP2/E1 over the shared static input support, with positive E1 confidence. No GT in the fit",
        alpha_thresholds="Original network unchanged. Prior clamp 0.05 m, evidence inverse clamp 5 m⁻¹, "
                         "selected/final inverse clamp [0.005,20] m⁻¹. Missing positions retain original masks and default")

def pair_txt(v):
    if not v:
        return "N/A"
    return f"{num(v['delta_db'],3,True)}／{paired(v)}／{num(v['abs_median_db'])}"


def spread(v):
    return "／".join(num(p) for p in v)


def md_report(data,obs):
    md=["# 怎么读","",
        "每行按同一批有效像素合并 PSNR（dB），越高越好。SSE 除以 3 × 像素数后换算。配对列依次给同案例合并差、逐场景差中位数（胜／负／平）、逐场景绝对差中位数。近焦、远焦、边界与全图沿用固定传感器评分支持。",
        "",
        "S-post 也记为 E1-M，缩放 E1 已生成的可见高斯与 P 焦距。S-in 先缩放 DA3 深度和相机平移再通过 A，S-DP 在相同入口改用 Depth Pro 2 的倍率。P 取各条件的对焦距离。G 使用原真值 P2 焦距，作尺度诊断。CoC 的真值和正负号由实际 Cycles 焦距决定。",
        "",
        "S-post 和 S-in 都用真值标尺。S-DP 的倍率只看 13 帧原生 DP2 与 E1 的共同有效输入像素。E0 的 DA3 深度是预测值，X1 的交换倍率也不是公制真值标尺。",
        "",
        "## 条件与 F2 缓存","",
        "F2 v2 在给定传感器相机下构建，来源为观测 RGB、SHARP／DepthSplat 先验、LaMa 填色和 A-color 点云。对齐时用高置信 DepthSplat 拟合 SHARP 逆深度，注册表记录仿射映射或原尺度回退。给定相机与通过仿射检查均无法单独确认缓存处于准确公制尺度。三组保留同一缓存和物理光圈，各按自己的实际焦距采样 F2。",
        "",
        f"已评价 {data['frames']} 帧。F2 清单接受仿射 {data['f2']['counts'].get('accepted_affine',0)} 帧，原尺度回退 {data['f2']['counts'].get('native_return',0)} 帧。S-post 的成片变化包含可见层和 F2 的相对尺度变化。S-in 与 S-post 的焦点与透射率也可改变 F2 的贡献，因此用固定焦点的直接几何读数判断 A 的尺度响应。逐帧完整注册见 [明细](summary.json)。",""]
    table(md,["场景","s_X","s_gt","s_dp","s_dp/s_gt","|log 比值|","GT 有效","DP 有效","三者交集像素",
              "交集 GT/E1","交集 GT/E0","上一轮 k","1/s_gt","方向","log(k·s_gt)"],
          [(slug(s),num(v["s_X"]),num(v["gt"]["scale"]),num(v["dp"]["scale"]),num(v["dp_over_gt"]),num(v["abs_log_dp_over_gt"]),
            v["gt"]["n"],v["dp"].get("n",0),v["shared"]["pixels"],num(v["shared"]["GT_E1"]["p50"]),num(v["shared"]["GT_E0"]["p50"]),
            num(v["k"]),num(v["inverse_s_gt"]),{"same":"一致","opposite":"冲突","unit":"单位倍率"}.get(v["direction"],"无"),
            num(v["log_k_times_s_gt"])) for s,v in data["scales"].items()])
    md.extend(["dev005 的 13 帧掩码核对。深度列显示有效像素数及原生深度 p10／p50／p90，单位 m。",""])
    table(md,["帧","GT","E0","E1","DP2","GT 与 E1 交集","GT、E0、E1 交集","DP2 与 E1 交集"],
          [(f,*[f"{raw[k]['pixels']} · {spread(raw[k]['p10_p50_p90_m'])}" if k in raw else "N/A"
                for k in ("GT","E0","E1","DP2")],v["GT_E1"],v["E0_GT_E1"],v["DP2_E1"])
           for f,v in data["dev005_support"].items() if (raw:=v["valid"])])
    md.extend(["## 全开发集光学","",
               "BokehMe@E0 与 BokehMe@E1 复用相应 A 自身几何、观测及焦点的既有同深度结果。三种新尺度条件的 BokehMe 同深度格记为缺项。",""])
    for cell,d in data["optics"]["all"].items():
        md.extend([f"### {cell}",""])
        table(md,["条件","合并","场景中位","案例数","像素数","相对 E1","相对 E0"],
              [(a,num(r["psnr"]),num(r["scene_median"]),r["cases"],r["pixels"],pair_txt(d["paired"].get(f"{a}-E1")),
                pair_txt(d["paired"].get(f"{a}-E0"))) for a,r in d["absolute"].items()])
        table(md,["条件差","合并差／配对中位（胜负平）／绝对差中位"],
              [(k,pair_txt(d["paired"].get(k))) for k in ("S-in-S-post","S-DP-S-in")])
    md.extend(["## 三个重点场景与剔除后的敏感性","",
               "重点场景和剔除后的 P 读数如下。每格同全开发集配对口径。同时给出 G 和各臂合并值的完整 [逐场景明细](summary.json)。",""])
    for scope in (*KEYS,"exclude_key"):
        md.extend([f"### {scope}",""])
        table(md,["设置","E0 dB","E1 dB","X1 dB","S-post dB／对 E1","S-in dB／对 E1","S-DP dB／对 E1"],
              [(cell,*[num(d["absolute"][a]["psnr"]) for a in BASE],
                *[(f"{num(d['absolute'][a]['psnr'])}／{pair_txt(d['paired'].get(a+'-E1'))}"
                   if a in d["absolute"] else "N/A") for a in NEW])
               for cell,d in data["optics"][scope].items() if cell.startswith("P/") and all(a in d["absolute"] for a in BASE)])
    md.extend(["## SSE 补回与倍率方向","",
               "补回率使用同案例的 (E1 SSE − 候选 SSE) / (E1 SSE − E0 SSE)。分母非正标 N/A，原始分子和分母可在明细核对。"
               "倍率方向按上一轮 log(k) 与 log(1/s_gt) 的符号分组。f030 单列时，该帧未参与上一轮 k 的拟合。",
               "",f"倍率方向一致 {data['scale_groups']['same']} 场，冲突 {data['scale_groups']['opposite']} 场，"
               f"单位倍率 {data['scale_groups']['unit']} 场，倍率缺失 {data['scale_groups']['missing']} 场。",""])
    table(md,["范围／设置","条件","补回率","分母 SSE","原 E0／E1／新 SSE"],
          [(f"{scope}/{cell}",arm,percent(v["recovered"]),num(v["denominator"],4),
            spread([v["E0_sse"],v["E1_sse"],v["sse"]])) for scope,groups in data["recovery"].items()
           for cell,arms in groups.items() if cell.startswith("P/") for arm,v in arms.items()])
    table(md,["方向／设置",*NEW],
          [(f"{scope}/{k}",*[pair_txt(v["paired"].get(f"{a}-E1")) for a in NEW])
           for scope,cells in data["optics"].items() if scope.split("/")[0] in ("same","opposite","unit")
           for k,v in cells.items()])
    md.extend(["## A 的尺度响应","",
               "下表在同一像素上比较 S-in 与 s_gt × E1 的最终深度。误差是自然对数深度比，越接近零表示越接近比例等变。撕裂改变只统计两个端点都在该区域的有效边。前层与 F2 的逆深度差指注册的 LaMa 背景深度图。"
               "网络对缺失先验的处理和绝对裁剪保持原样。",""])
    table(md,["场景／区域／先验","像素","带符号中位","绝对 p50／p90","改变撕裂边／有效边","改变率",
              "E1／S-post／S-in 的前层减 F2 逆深度中位"],
          [(key,v["n"],num(v["signed_p50"]),spread([v["abs_p50"],v["abs_p90"]]),
            f"{v.get('flips',0)}/{v.get('edges',0)}",percent(v["flip_fraction"]),
            spread([v["front_minus_F2_inv"][a]["p10_p50_p90"][1] for a in ("E1","S-post","S-in")]))
           for key,v in data["geometry"]["response"].items() if "/depth/" in key and key.split("/")[0] in ("all",*KEYS)])
    table(md,["范围／设置","有效案例","P_in / (s_gt P_E1) p10／p50／p90"],
          [(f"{s}/{k}",v["n"],spread(v["p10_p50_p90"]))
           for s,cells in data["geometry"]["focus_ratios"].items() for k,v in cells.items()])
    table(md,["范围／组","配对读数","近／远焦点逆深度差中位（m⁻¹）","真值中位","配对误差中位"],
          [(f"{s}/{a}",v["n"],num(v["pred_p50"]),num(v["truth_p50"]),num(v["pred_minus_truth_p50"]))
           for s,arms in data["geometry"]["foreground_background_focus_gap"].items() for a,v in arms.items()])
    md.extend(["固定焦点比较以 S-post 的 P 焦距为共同锚点。几何增量为 S-in 固定焦点减 S-post，选焦增量为 S-in 自有焦点减 S-in 固定焦点。显示的 CoC 单位为 px。",""])
    table(md,["范围／区域／先验","S-post |误差| p50/p90","S-in 固定焦点","S-in 实际 P",
              "几何增量 signed p50／abs p50／p90","选焦增量 signed p50／abs p50／p90"],
          [(k,*[spread([v["stages"][a]["abs_p50"],v["stages"][a]["abs_p90"]])
                for a in ("S-post","S-in_fixed","S-in_P")],
            *[spread([v[a][label] for label in ("signed_p50","abs_p50","abs_p90")])
              for a in ("geometry_increment","focus_increment")])
           for k,v in data["geometry"]["response"].items() if "/fixed/" in k])
    md.extend(["## 带符号 CoC","",
               "正值指焦平面前方。误差为预测减真值。三阶段只在同一先验有效支持上比较。另列最终 A 的全评分区和先验缺失区。反号与模糊过小率以真值 |CoC| > 1 px 的像素为分母。",""])
    table(md,["范围／组／区域／支持","阶段","像素","带符号 p50","绝对 p50／p90","真值 >1 px 像素","反号","模糊过小","DA3 缺失率"],
          [(k,a,q["n"],num(q["signed_p50"]),spread([q["abs_p50"],q["abs_p90"]]),q["gt_over1"],
            percent(q["wrong_sign"]),percent(q["underblur"]),percent(v["missing_fraction"]))
           for k,v in data["coc"].items() for a,q in v["stages"].items()])
    md.extend(["## 零光圈、耗时与异常","",
               f"S-post 的预测 CoC 对 E1 预测 CoC / s_gt 的最大差为 {num(data['coc_post_parity_max_px'],7)} px。",
               "光学计时包含冻结网络前向、撕裂和渲染，各臂共用同焦距的 G 缓存，臂间时间不直接作为速度对比。",""])
    table(md,["归档臂","核对的先验有效案例","冻结预测 CoC 最大差 px"],
          [(a,v["cases"],num(v["max_abs_px"],7)) for a,v in data["archive_replay"].items()])
    table(md,["组","仅可见 PSNR／过线","完整 PSNR／过线"],
          [(a,*[f"{num(p['psnr'])}／{p['pass_frames']}/{p['cases']}" for p in v.values()]) for a,v in data["zero"].items()])
    bad=[(a,t,x["scene"],x["frame"],num(x["psnr"])) for a,v in data["zero"].items() for t,q in v.items() for x in q["failures"]]
    if bad:
        table(md,["组","检查","场景","帧","PSNR"],bad)
    costs=data["costs"]
    dp=costs["DP2"]
    if dp is None:
        md.append("Depth Pro 2 缺少运行回执。S-DP 缺项见明细。")
    else:
        t=[r["seconds"] for r in dp["frames"]]
        m=max((r["peak_reserved_gib"] for r in dp["frames"]),default=None)
        md.append(f"Depth Pro 2 共 {len(t)} 窗，窗口推理与写盘中位 {num(quantile(t,[.5])[0])} 秒，预留显存峰值 {num(m,2)} GiB。")
        specs=sorted({(tuple(r["input_resolution"]),tuple(r["output_resolution"]),r["views"],r["sensor_fx_px"])
                      for r in dp["frames"]})
        if specs:
            table(md,["DP 输入 H×W","DP 输出 H×W","联合帧数","传感器 fx（px）"],
                  [("×".join(map(str,i)),"×".join(map(str,o)),views,num(fx)) for i,o,views,fx in specs])
    md.extend([f"全量评价耗时 {num(costs['evaluation_seconds'],1)} 秒。",
               f"共 {len(data['skips'])} 条异常或无主体记录。详情见 [明细](summary.json)。","","## 图片",""])
    for s,images in data["panels"].items():
        md.append(f"- dev{s}　"+" · ".join(f"[{kind}]({v['path']})" for kind,v in images.items()))
    if obs:
        md.extend(["","## 看图记录","",*["- "+v for v in obs["images"]],
                   "","## 判读","",*["- "+v for v in obs["findings"]]])
    (OUT/"汇总.md").write_text("\n".join(md)+"\n",encoding="utf-8")


def compact(data,obs):
    def pack_score(q):
        return [q["psnr"],q["pixels"],q["cases"],q["sse"]]
    def pack_pair(q):
        return [q[k] for k in ("delta_db","median_db","abs_median_db","positive","negative","tied","common_cases")]+[q["new"]["pixels"]]
    def pack_coc(r):
        return [r[k] for k in ("n","signed_p50","abs_p50","abs_p90","gt_over1","wrong_sign","underblur")]
    optics={}
    for scope,cells in data["optics"].items():
        optics[scope]={}
        for key,d in cells.items():
            primary=key.startswith("P/") and key.endswith(("near_in_focus","far_recoverable"))
            if scope!="all" and not primary:
                continue
            paired_rows={a:pack_pair(v) for a,v in d["paired"].items()
                         if scope=="all" or a.startswith(("S-post-","S-in-","S-DP-"))}
            row=dict(abs={a:[*pack_score(v),v["scene_median"]] for a,v in d["absolute"].items()},paired=paired_rows)
            if scope=="all" and primary:
                row["scene"]={a:{slug(s):[q["psnr"],q["pixels"]] for s,q in v["per_scene"].items()}
                              for a,v in d["absolute"].items()}
            optics[scope][key]=row
    geometry={}
    for k,v in data["geometry"]["response"].items():
        if "/fixed/" in k:
            geometry[k]=dict(stages={a:pack_coc(t) for a,t in v["stages"].items()},geometry=v["geometry_increment"],
                             focus=v["focus_increment"])
        elif k.split("/")[0] in ("all",*KEYS) or k.endswith("/depth/all/all") or k.endswith("/depth/far-f1.4/all"):
            geometry[k]=[v.get(a) for a in ("n","signed_p50","abs_p50","abs_p90","edges","flips","flip_fraction")]+[
                v["front_minus_F2_inv"][a]["p10_p50_p90"][1] for a in ("E1","S-post","S-in")]
    scale={}
    for s,v in data["scales"].items():
        scale[slug(s)]=dict(s_gt={k:q for k,q in v["gt"].items() if k!="per_frame"},
                           s_dp={k:q for k,q in v["dp"].items() if k not in ("per_frame","sensor_fx_px")},
                           dp_sensor_fx_px=quantile(v["dp"].get("sensor_fx_px",[]),[.5])[0],
                           **{k:v[k] for k in ("s_X","s_X_pixels","dp_over_gt","abs_log_dp_over_gt","k","inverse_s_gt",
                                                "direction","log_k_times_s_gt","shared")})
    costs=dict(data["costs"])
    if costs["DP2"]:
        dp=costs["DP2"]
        costs["DP2"]=dict(model=dict(dp["model"]),repo_commit=dp["repo_commit"],windows=len(dp["frames"]),
                          logged_seconds=sum(q["seconds"] for q in dp["frames"]),
                          window_median_seconds=quantile([q["seconds"] for q in dp["frames"]],[.5])[0],
                          peak_reserved_gib=max((q["peak_reserved_gib"] for q in dp["frames"]),default=None),
                          skips=dp["skips"])
        if dp["frames"]:
            costs["DP2"]["resolution"]={k:dp["frames"][0][k] for k in ("input_resolution","output_resolution","views")}
        costs["DP2"]["model"]["checkpoint"]=costs["DP2"]["model"]["checkpoint"].rsplit("/",1)[-1]
    return dict(config=conditions(),frames=data["frames"],scales=scale,scale_groups=data["scale_groups"],optics=optics,
                recovery={s:{k:{a:[v[f] for f in ("recovered","denominator","E0_sse","E1_sse","sse","pixels","cases")]
                                 for a,v in d.items()} for k,d in rows.items()
                             if k.startswith("P/") and k.endswith(("near_in_focus","far_recoverable"))}
                          for s,rows in data["recovery"].items()},
                coc={k:dict(support=[v["total"],v["prior"],v["missing"]],stages={a:pack_coc(q) for a,q in v["stages"].items()})
                     for k,v in data["coc"].items()},
                geometry=geometry,focus_ratios=data["geometry"]["focus_ratios"],
                foreground_background_focus_gap=data["geometry"]["foreground_background_focus_gap"],
                clipping=data["clipping"],projection=data["projection"],coc_parity_max_px=data["coc_post_parity_max_px"],
                archive_replay=data["archive_replay"],
                zero=data["zero"],F2=data["f2"]["counts"],costs=costs,
                skips=dict(count=len(data["skips"]),reasons=dict(Counter(v["reason"] for v in data["skips"]))),
                conclusions=obs,
                schema=dict(abs=["PSNR","pixels","cases","SSE","scene_median"],per_scene=["PSNR","pixels"],
                            pair=["pooled_delta","scene_median_delta","scene_abs_median_delta","wins","losses","ties","cases","pixels"],
                            CoC=["pixels","signed_p50","abs_p50","abs_p90","gt_abs_over_1_pixels","wrong_sign","underblur"],
                            scale_response=["pixels","signed_p50","abs_p50","abs_p90","edges","flips","flip_ratio","E1_F2_rho",
                                            "S_post_F2_rho","S_in_F2_rho"],
                            recovery=["fraction","denominator","E0_SSE","E1_SSE","new_SSE","pixels","cases"]),
                artifacts=dict(root=str(OUT.relative_to(ROOT)),report="汇总.md",details="summary.json",scales="scales",
                               input_only_DP_scales="scales-input-only",frames="evaluate",panels=data["panels"]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("check","collect","register"))
    mode=p.parse_args().stage
    if mode=="check":
        r=collect(partial=True)
        payload=json.dumps(compact_floats(compact(r,{})),ensure_ascii=False,separators=(",",":"),allow_nan=False)
        print("Frame reports",r["frames"],"optical cells",len(r["optics"]["all"]),"compact bytes",len(payload.encode()))
    elif mode=="collect":
        r=collect()
        save_json(OUT/"summary.json",r)
        md_report(r,{})
    else:
        if RECORD.exists():
            raise FileExistsError(f"Record already exists: {RECORD}")
        r=read(OUT/"summary.json")
        obs=read(OUT/"observations.json")
        data=json.dumps(compact_floats(compact(r,obs)),ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n"
        n=len(data.encode())
        if n>300_000:
            raise ValueError(f"Compact record exceeds 300,000 bytes: {n}")
        md_report(r,obs)
        RECORD.write_text(data,encoding="utf-8")
        print(f"Registered {RECORD.name}: {n} bytes")
