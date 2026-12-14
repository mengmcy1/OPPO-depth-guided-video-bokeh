"""Tables and panels for the H1g, qualification, crossing and ray-bound diagnostics."""
import argparse
from collections import defaultdict
import json

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from route3_ovg_subpixel import save_json
from route3_v2data_da3_conditioning_report import compact_floats,num,percent,scalar_crop,score_pool,slug,table
from route3_v2data_ffgs_report import draw_grid,image_scalar
from route3_v2data_hidden_h1g import ARMS,FIRST,GATED,OUT,ROOT,SCENES,SCALES,array,read
from route3_v2data_hidden_h1g_optics import CROSS
from route3_v2data_stage1_visualize import largest_error_crop,rgb_image

RECORD=ROOT/"03_实验记录/records/route3-v2data-hidden-h1g-2026-12-15.json"
FORMAL=("H0",*GATED)
NAMES={"H0":"H0","H1g":"H1g","H1g-A1":"A1 真值来源","H1g-A2":"A2 真值代理",
       "H1g-A3":"A3 自有模型","H1g-A3-shuffle":"A3 打乱","S2":"S2@0.90"}
GEOMETRY=("预测深度 · 预测连接","真值深度 · 真值连接","预测深度 · 真值连接","真值深度 · 预测连接")
EFFECT_NAMES=("深度效应，预测连接","深度效应，真值连接","连接效应，预测深度","连接效应，真值深度","交互")


def records(stage):
    return [(p,read(p)) for p in sorted((OUT/stage).glob("*/*/f030-*/report.json"))]


def prefix(r):
    return f"{slug(r['scene'])}/{r.get('arm','E0')}/{r['case']}"


def groups(formal):
    grouped=defaultdict(list)
    for r in formal:
        grouped[r["arm"],r["stop"],r["focus_index"]].append(r)
    summary={}
    for (arm,stop,focus),rows in grouped.items():
        region=rows[0]["region"]
        values={}
        for a in FORMAL:
            same=[r for r in rows if a in r["scores"]]
            if not same:
                continue
            per_scene={slug(r["scene"]):r["scores"][a][region]["psnr"]-r["scores"]["H0"][region]["psnr"]
                       for r in same if r["scores"][a][region]["psnr"] is not None}
            delta=np.asarray(list(per_scene.values()))
            pooled=score_pool([r["scores"][a][region] for r in same])
            base=score_pool([r["scores"]["H0"][region] for r in same])
            values[a]=dict(pooled=pooled["psnr"],paired_H0=base["psnr"],
                           delta=pooled["psnr"]-base["psnr"] if pooled["psnr"] is not None else None,
                           psnr_delta_scene_median=float(np.median(delta)) if len(delta) else None,
                           wins=int((delta>0).sum()),ties=int((delta==0).sum()),losses=int((delta<0).sum()),
                           per_scene=per_scene,pixels=pooled["pixels"])
        summary[f"{arm}/f{stop:g}/focus{focus}"]=values
    return summary


def zeros():
    out={}
    for p in sorted((OUT/"zero").glob("*/*.json")):
        r=read(p)
        prior=read(FIRST/"evaluate"/r["scene"]/r["arm"]/"zero.json")
        out[f"{slug(r['scene'])}/{r['arm']}"]=dict(r,old_H1=prior["H1"]["psnr"],
            correction="已修正版本" if prior["H1"]["psnr"]<60<=r["scores"]["H1g"]["psnr"] else None)
    return out


def image_mask_crop(d,region):
    mask=d["mask/"+region]|d["mask/boundary_2px"]
    return largest_error_crop(d["H0"],d["truth"],mask)


def formal_figures(entries):
    result={}
    folder=OUT/"panels"
    for path,r in entries:
        key=prefix(r)
        d=array(path.parent/"images.npz")
        use=("H0","H1g","H1g-A3","S2") if "S2" in d else ("H0","H1g","H1g-A3")
        box=image_mask_crop(d,r["region"])
        gt=d["truth"]
        file=folder/f"{key.replace('/','-')}.png"
        result[key]=dict(path=str(file.relative_to(OUT)),crop_xyxy=box,versions=list(use))
        if file.is_file():
            continue
        weight_rows=[image_scalar(scalar_crop(d[f"weight/{a}"],box),.15,cv2.COLORMAP_MAGMA)
                     if f"weight/{a}" in d else None for a in use]
        purity_rows=[image_scalar(scalar_crop(d[f"purity/{a}"],box),1,cv2.COLORMAP_VIRIDIS)
                     if f"purity/{a}" in d else None for a in use]
        draw_grid(file,key+" · P",["Cycles",*[NAMES[a] for a in use]],
                  [("整图",[rgb_image(gt),*[rgb_image(d[a]) for a in use]]),
                   ("同区域放大",[rgb_image(scalar_crop(gt,box)),*[rgb_image(scalar_crop(d[a],box)) for a in use]]),
                   ("RGB 绝对误差 0–0.25",[None,*[image_scalar(scalar_crop(abs(d[a]-gt).mean(-1),box),.25,cv2.COLORMAP_MAGMA) for a in use]]),
                   ("w_H 0–0.15",[None,*weight_rows]),("贡献加权纯度 0–1",[None,*purity_rows])])
    return result


def scan_figures(scans):
    by=defaultdict(list)
    for r in scans:
        by[slug(r["scene"]),r["arm"]].append(r)
    folder=OUT/"panels"
    folder.mkdir(parents=True,exist_ok=True)
    result={}
    for (scene,arm),rows in by.items():
        path=folder/f"dev{scene}-{arm}-aperture.png"
        result[f"{scene}/{arm}"]=str(path.relative_to(OUT))
        if path.is_file():
            continue
        fig,ax=plt.subplots(2,3,figsize=(12,6.9),layout="constrained")
        for r in rows:
            index=int(r["case"].split("-focus")[1][0])
            for j,(k,title) in enumerate((("mean_abs_rgb_diff","Mean absolute RGB delta"),("max_abs_rgb_diff","Max absolute RGB delta"),
                                         ("PSNR_H1g_vs_H0","PSNR vs H0 (dB)"))):
                a=ax[index,j]
                a.plot([v["scale"] for v in r["rows"]],[v[k] for v in r["rows"]],marker="o",ms=3,label=f"f/{r['stop']:g}")
                a.set_xscale("symlog",linthresh=.001)
                a.set_title(f"{'near' if index==0 else 'far'} · {title}")
                a.set_xlabel("Physical aperture scale")
                a.grid(alpha=.25)
                a.legend()
        fig.suptitle(f"dev{scene} {arm} · H1g versus same-aperture H0")
        fig.savefig(path,dpi=145)
        plt.close(fig)
    return result


def cross_figures(crosses):
    output=OUT/"panels"
    result={}
    for p,r in crosses:
        key=f"{slug(r['scene'])}/{r['case']}"
        d=array(p.parent/"images.npz")
        gt=d["truth"]
        box=largest_error_crop(d["fixed/1-pred-pred/H0"],gt,(d["mask/"+r["region"]]|d["mask/boundary_2px"]))
        backgrounds=tuple(r["scores"][CROSS[0]]["fixed"])
        panels={}
        for label in ("fixed","P"):
            path=output/f"{key.replace('/','-')}-cross-{label}.png"
            panels[label]=str(path.relative_to(OUT))
            if path.is_file():
                continue
            fig,ax=plt.subplots(2,2,figsize=(8.3,8.1),layout="constrained")
            for i,(a,arm) in enumerate(zip(ax.flat,CROSS,strict=True)):
                im=d[f"{label}/{arm}/H1g-A3"]
                a.imshow(scalar_crop(im,box))
                psnr=r["scores"][arm][label]["H1g-A3"][r["region"]]["psnr"]
                # Keep these plot labels readable without requiring a CJK Matplotlib font.
                a.set_title(f"{i+1}. depth {'GT' if i in (1,3) else 'A'}, links {'GT' if i in (1,2) else 'pred'}"
                            f" · {num(psnr,2)} dB",fontsize=9)
                a.axis("off")
            fig.suptitle(f"dev{key} · {label} focus · H1g-A3")
            fig.savefig(path,dpi=140)
            plt.close(fig)
        path=output/f"{key.replace('/','-')}-effects.png"
        panels["effects"]=str(path.relative_to(OUT))
        result[key]=panels
        if path.is_file():
            continue
        fig,ax=plt.subplots(figsize=(10,4.2),layout="constrained")
        keys=("depth_pred_links","depth_GT_links","links_pred_depth","links_GT_depth","interaction")
        english=("Depth at pred links","Depth at GT links","Links at pred depth","Links at GT depth","Interaction")
        x=np.arange(len(keys))
        width=.23
        for j,a in enumerate(backgrounds):
            v=r["effects"][a][r["region"]]["MSE"]
            ax.bar(x+j*width,[v[k] for k in keys],width=width,label=a)
        ax.set_xticks(x+(len(backgrounds)-1)*width/2,english,rotation=10)
        ax.set_ylabel("MSE reduction / interaction")
        ax.axhline(0,color="#454545",linewidth=.8)
        ax.set_title(f"dev{key} · fixed Cycles focus · {r['region']}")
        ax.legend()
        fig.savefig(path,dpi=145)
        plt.close(fig)
    return result


def bound_figures(bounds):
    out={}
    for p,r in bounds:
        key=prefix(r)
        d=array(p.parent/"images.npz");gt=d["truth"]
        crop=image_mask_crop(d,r["region"])
        columns=("reveal_inside","blocked","outside_only","unknown","ordinary_background")
        path=OUT/"panels"/f"{key.replace('/','-')}-ray-bounds.png"
        out[key]=str(path.relative_to(OUT))
        if path.is_file():
            continue
        draw_grid(path,key+" · K16 同焦 · 上限",["Cycles", "H0", "应露出", "应挡住","仅窗口外","未知","正常背景"],
            [("宽上限 · 放大",[rgb_image(scalar_crop(d[a],crop)) for a in ("truth","H0",*[c+"/wide" for c in columns])]),
             ("固定 H1g 权重",[rgb_image(scalar_crop(d[a],crop)) for a in ("truth","H0",*[c+"/fixed_H1g_coverage" for c in columns])]),
             ("宽上限误差 0–0.25",[None,*[image_scalar(scalar_crop(abs(d[a]-gt).mean(-1),crop),.25,cv2.COLORMAP_MAGMA)
                        for a in ("H0",*[c+"/wide" for c in columns])]])])
    return out


def environment():
    return dict(precondition="96a8fe9",first_archive="e7fb47b",frame=30,scenes=list(SCENES),geometry=list(ARMS),
        optics="f/1.4 and f/2, sensor K, K64 and archived F2 v2; P except fixed focus in crossing",
        zero="tau is zero-pupil T p99 on alpha>=0.99, frozen per scene and geometry. Smoothstep physical offset gate. T=0 contributes zero",
        candidate="Filter independent source z-buffer candidates, then recompute nearest depth, 3% membership and median",
        A1="E0 source depth set to GT, frozen source tear exclusion and target geometry. E1 has incompatible depth/pose gauge",
        A2="GT geometric proxy only, computed after native source projection",
        A3="Input-only support in at least one of the other eleven source frames with relative axial gap <=3%, "
           "and target tear distance <= the maximum visible CoC at the nominal P pupil. Truth proxy annotates evaluation only",
        proxy="Physical truth reprojection compared to original projected uv within 2 px and relative target truth depth gap >3%. "
              "Source and target GT hit must be known. Member rate uses known denominator. Point fraction uses all members, then actual ray mass",
        crossing="Same E0 A3 candidate set per case and tau reused for all four depth/connection combinations and focus variants. "
                 "Invalid GT centre uses registered 10 km fallback. Unknown GT tears are disconnected. ",
        S2="Cache view-specific S2@0.90 RGB and depth as a diagnostic after-visible layer, only f/1.4",
        bounds="K16 registered positions and physical Cycles focus. Other rays remain H0. Fixed coverage uses H1g ray weights. "
               "E1 native-unit replay is an indexed diagnostic without verified metric correspondence",
        scan_scales=list(SCALES))


def gather(partial=False):
    formal=records("formal")
    cross=sorted((OUT/"cross").glob("*/f030-*/report.json"))
    crosses=[(p,read(p)) for p in cross]
    bounds=records("bounds")
    scans=[read(p) for p in sorted((OUT/"scan").glob("*/*/f030-*.json"))]
    if not partial and not formal:
        raise ValueError("No completed gated cases")
    skip=[dict(stage=stage,**read(p)) for stage in ("formal","cross","bounds","scan")
          for p in (OUT/stage).glob("**/skipped.json")]
    times={}
    for k in ("zero","candidate-audit","formal","cross","bounds","scan"):
        marker="AUDIT" if k=="candidate-audit" else k.upper()
        runs=[max((float(s.split()[-1]) for s in log.read_text().splitlines() if s.startswith(f"H1G_{marker} ")),default=0.)
              for log in OUT.glob(f"{k}*.log")]
        times[k]=round(sum(runs),2) if runs else None
    d=dict(config=environment(),zero=zeros(),formal={prefix(r):r for _,r in formal},optical=groups([r for _,r in formal]),
           crossing={f"{slug(r['scene'])}/{r['case']}":r for _,r in crosses},
           bounds={prefix(r):r for _,r in bounds},scan={prefix(r):r for r in scans},skips=skip,timing=times)
    if not partial:
        d["panels"]=dict(formal=formal_figures(formal),scan=scan_figures(scans),cross=cross_figures(crosses),
                         bounds=bound_figures(bounds))
    return d


def signed(value,digits=3):
    return num(value,digits,signed=True)


def psnrs(scores,region,base=None):
    x=scores[region]["psnr"]
    if base is None or x is None:
        return num(x)
    ref=base[region]["psnr"]
    return f"{num(x)} ({signed(x-ref)})" if ref is not None else num(x)


def scan_tables(lines,scans):
    table(lines,["光圈倍率","组合数","平均绝对差的范围","最大绝对差的最高值","最低 PSNR"],
          [(str(s),len(entries),
            f"{min(v['mean_abs_rgb_diff'] for v in entries):.6f}–{max(v['mean_abs_rgb_diff'] for v in entries):.6f}",
            f"{max(v['max_abs_rgb_diff'] for v in entries):.6f}",
            num(min(v["PSNR_H1g_vs_H0"] for v in entries)))
           for s in SCALES if (entries:=[v for r in scans.values() for v in r["rows"] if v["scale"]==s])])


def qualification_rows(formal):
    for key,r in formal.items():
        row=r["candidates"]
        region=r["region"]
        for version,d in row.items():
            if version not in FORMAL:
                continue
            for support,metrics in d.items():
                member=metrics["fused_members"]
                delta=metrics["member_deltas_qualified"]
                weight=r["weights"][version]["full_image" if support=="full" else region]
                a3=row["A3a_b"][support] if version=="H1g-A3" else None
                yield (key,support,version,
                       f'{delta["retained"]:,} / {delta["removed"]:,} / {delta["added"]:,}',
                       f'{metrics["fused_points"]:,} / {metrics["pixels"]:,} ({percent(metrics["coverage"])})',
                       percent(metrics["pool"]["purity"]),percent(member["purity"]),
                       percent(weight["weighted_purity"]),percent(member["same_surface_fraction"]),member["unknown"],
                       f'{percent(a3["rate_a"])} / {percent(a3["rate_b"])}' if a3 else "—")


def crossing_rows(results,mode):
    for key,r in results.items():
        region=r["region"]
        for version in r["scores"][CROSS[0]][mode]:
            for area in (region,"boundary_2px","full_image"):
                yield (key,version,area,*[
                    f'{num(r["focuses"][a][mode],4)} m · {psnrs(r["scores"][a][mode][version],area)}'
                    for a in CROSS])


def effect_rows(results):
    for key,r in results.items():
        for name,areas in r["effects"].items():
            for area,v in areas.items():
                yield (key,name,area,v["pixels"],*[
                    f'{signed(sse)} / {v["MSE"][label]:+.4e}' if v["MSE"][label] is not None else "N/A"
                    for label,sse in v["SSE"].items()])


def bound_rows(data):
    for key,r in data.items():
        region=r["region"]
        base=r["scores"]["H0"][region]["sse"]
        for group,n in r["ray_counts"].items():
            variants=(group+"/wide",group+"/fixed_H1g_coverage")
            vals=[r["scores"][v][region] for v in variants]
            validity=[r["legal"][v][region] for v in variants]
            yield (key,group,f"{n:,}",num(r["scores"]["H0"][region]["psnr"]),
                   *[f'{num(q["psnr"])} / {signed(base-q["sse"])}' for q in vals],
                   *[f'{v["out_of_range"]} / {signed(v["H0_SSE"]-v["bound_SSE"])}' for v in validity])


def md_report(d,notes):
    lines=["# 怎么读","",
           "E0 用给定位姿。E1 用原始自估位姿、倍率 1 和传感器内参。H0 为冻结可见层和 F2 v2。H1g 在可见层之后混合 12 个来源帧的最近背景层。A1 改用来源真值深度，A2 使用真值几何纯度代理，A3 两条资格均使用预测几何。A3 打乱在融合后置换 RGB 三元组。S2@0.90 用真值筛出的干净见证颜色，适用于 f/1.4 的诊断。E1 的 H1g 和 A3 读取历史 F2 v2，F2 的构建仍使用传感器相机。","",
           "PSNR 以 dB 计，越高越好。合并 PSNR 先累加 RGB SSE，再除以 3 × 像素数。括号中的分差以同一组合的 H0 为基准。时序未纳入本轮。每个组合的主区是近焦焦内或远焦可恢复区。覆盖率以该区域的目标像素为分母。来源纯度以真值对应已知的融合前候选或入层成员为分母。融合点按实际光线权重 T·g·α_H 加权。几何纯度代理要求真值重投影与预测落点差 ≤ 2 px、且深度比目标真值表面远 3% 以上。‘同一表面错位’使用相同物体编号、深度差 ≤ 1% 的已知入层成员。","",
           "2×2 主表四臂共用 Cycles 的实际对焦距离。自身 P 对焦另列。效应以 SSE 和 MSE 的下降量表示，正值表示误差减少。K16 上限每次只放开一个光线类别，和同焦距同一组 K16 样本的 H0 比较。各类改善量不可相加。E1 的 K16 行沿传感器像素索引回放。自估几何的米制尺度未经对齐，光线实体对应限于 E0。","",
           "## 成片与看图记录",""]
    lines.extend(f"- {v['text']} [{v['label']}]({v['path']})" for v in notes)
    lines.extend(["","## 1. 门控和光圈连续性","",
        "合成按 V + T·F + T·g·(H − α_H·F) 计算。阈值取零光圈上 α_vis ≥ 0.99 支持内 T 的 p99，每个场景与条件冻结一次。零偏移 b=0，两个正式 K64 光圈的 128 个 b 均为 1。颜色差在与 H0 相同的显示 RGB 空间测量。逐像素相同的 PSNR 按项目口径记为 120 dB。",""])
    table(lines,["场景/条件","τ","阈值支持像素","u₀ (m)","可见层","旧 H1 完整","H0 完整","H1g 完整","最大差","核对"],
          [(k,num(r["tau"],8),r["opaque_pixels"],num(r["u0"],8),num(r["scores"]["visible"]["psnr"]),
            num(r["old_H1"]),num(r["scores"]["H0"]["psnr"]),num(r["scores"]["H1g"]["psnr"]),
            r["max_abs_diff"],r["correction"] or ("通过" if r["raw_bitwise_equal"] else "显示值一致"))
           for k,r in d["zero"].items()])
    scan_tables(lines,d["scan"])
    lines.extend(["逐组合的九点扫描见 [summary.json](summary.json) 的 scan。各线为同倍率 H1g 与 H0 的比较。",""])
    lines.extend(f"- [{k} 光圈扫描]({path})" for k,path in d["panels"]["scan"].items())
    lines.extend(["","## 2. 候选资格与成片","",
        "各规则独立作用于单来源 z-buffer 后的候选。过滤后重算 z_min，按 z_min 至 1.03·z_min 重新选层并取中位数。A1 只对 E0 运行。A3 (a) 检查其他来源帧的预测深度支持，(b) 核对目标像素距预测撕裂边的距离。通过率以候选成员为分母。",""])
    table(lines,["条件/光圈/焦点","版本","主区合并","Δ 合并","逐场景 Δ 中位","正/负/平","像素"],
          [(k,a,num(r["pooled"]),signed(r["delta"]),signed(r["psnr_delta_scene_median"]),
            f'{r["wins"]}/{r["losses"]}/{r["ties"]}',f'{r["pixels"]:,}')
           for k,values in sorted(d["optical"].items()) for a,r in values.items()])
    lines.extend(["同场景 PSNR（相对 H0），按主区、边界、全图分别读。",""])
    table(lines,["场景/条件/组合","区域",*FORMAL],
          [(key,region,*[psnrs(r["scores"][v],region,None if v=="H0" else r["scores"]["H0"])
                          if v in r["scores"] else "—" for v in FORMAL])
           for key,r in d["formal"].items() for region in (r["region"],"boundary_2px","full_image")])
    table(lines,["案例","支持","资格","合格成员留/删/新增","点覆盖","融合前纯度","入层纯度","贡献加权纯度",
                 "同表面错位","真值未知成员","A3a / A3b 通过率"],qualification_rows(d["formal"]))
    audit_rows=[]
    for key,r in d["formal"].items():
        audit=r["candidates"].get("offline")
        if audit is None:
            continue
        c=r["candidates"]
        old=c["H1g"]["primary"]["fused_members"]
        new=c["H1g-A3"]["primary"]["fused_members"]
        audit_rows.append((key,old["qualified"],new["qualified"],f'{100*old["purity"]:.4f} → {100*new["purity"]:.4f}%',
                           f'{100*audit["original_purity"]:.4f} → {100*audit["A3_purity"]:.4f}%',
                           f'{100*audit["A3_difference"]:+.4f} pp'))
    table(lines,["离线审计匹配格","原合格成员","A3 合格成员","实测纯度","离线纯度","A3 差值"],audit_rows)
    lines.extend(["dev005 E0 的边界个例与离线表相差 0.0041 个百分点，3% 层内门槛处存在浮点比较差。正式成片统一使用本轮 3% 规则。",""])
    lines.extend(f"- [{k} 成片、误差、w_H 和纯度]({v['path']})" for k,v in d["panels"]["formal"].items())
    lines.extend(["","## 3. E0 可见层 2×2 交叉","",
        "H1g-A3 候选从预测深度与预测连接臂一次检索。四臂使用同一份冻结预测撕裂场或真值撕裂场，τ 固定为预测深度与预测连接臂。所有 S2 都在本轮门控合成中重算。f/2 缺 S2 对应缓存，表中留空。真值不可见中心沿用归档的 10 km 填充值。",""])
    for mode,title in (("fixed","固定 Cycles 焦距"),("P","各臂自身 P 对焦")):
        lines.extend([f"### {title}",""])
        table(lines,["案例","背景","区域",*GEOMETRY],crossing_rows(d["crossing"],mode))
    lines.extend(["### 固定焦距效应","",
                  "列内为 SSE / MSE。交互项按 (1) − (3) − (4) + (2) 计算。",""])
    table(lines,["案例","背景","区域","像素",*EFFECT_NAMES],effect_rows(d["crossing"]))
    lines.extend(f"- {k} [固定焦距四宫格]({v['fixed']}) · [自身焦距四宫格]({v['P']}) · [效应图]({v['effects']})"
                 for k,v in d["panels"]["cross"].items())
    lines.extend(["","## 4. K16 按光线类型拆分上限","",
        "仅 f/1.4。宽上限允许指定类别在可见层之后取任意 [0,1] RGB。固定权重上限保持 H1g 的 w_H，只允许该覆盖内取任意颜色。其他光线保留 H0。未知栏纳入已知无观测的光线并在原始汇总单列其数量。已有标签没有逐光线颜色真值，目标仍为积分 Cycles RGB。最后两列为 H0 背景在可替换光线上落到 [0,1] 外的像素数，以及只在合法支持上计算的 SSE 降低量。明细含边界和全图。",""])
    table(lines,["场景/条件/组合","光线类","光线数","H0 PSNR","宽上限 PSNR/ΔSSE","固定覆盖 PSNR/ΔSSE",
                 "宽上限 非法数/合法 ΔSSE","固定覆盖 非法数/合法 ΔSSE"],bound_rows(d["bounds"]))
    lines.extend(f"- [{k} K16 分类上限局部]({v})" for k,v in d["panels"]["bounds"].items())
    lines.extend(["","## 验证与产物","",
        f"正式 P 组合 {len(d['formal'])}/24。交叉 {len(d['crossing'])}/12。光线拆分 {len(d['bounds'])}/12。"
        f"连续扫描 {len(d['scan'])}/24。跳过 {len(d['skips'])}。计时为各入口内从初始化完成到最后落盘的秒数。",
        "",*[f"- {k} {num(v,1)} s" for k,v in d["timing"].items()],
        "",*[f"- 跳过 {s}" for s in d["skips"]],
        "","[全量数字与面板索引](summary.json)",""])
    return "\n".join(lines)


def compact_result(d,notes):
    formal={key:dict(focus_m=r["focus"],scores={
        a:{region:[s["pixels"],s["sse"],s["psnr"]] for region,s in scores.items()}
        for a,scores in r["scores"].items()},
        qualification={
            a:{support:[v["fused_points"],v["pixels"],v["pool"]["purity"],v["fused_members"]["purity"],
                        v["fused_members"]["same_surface_fraction"],*[v["member_deltas_qualified"][k]
                         for k in ("retained","removed","added")],r["weights"][a][r["region"] if support=="primary" else "full_image"]["weighted_purity"]]
               for support,v in qualified.items()}
            for a,qualified in r["candidates"].items() if a in FORMAL},
        a3=r["candidates"]["A3a_b"],offline_audit=r["candidates"].get("offline"))
        for key,r in d["formal"].items()}
    cross={key:dict(focuses=r["focuses"],primary_psnr={
        a:{m:{v:s[r["region"]]["psnr"] for v,s in bg.items()}
           for m,bg in scores.items()} for a,scores in r["scores"].items()},
        effects=r["effects"]) for key,r in d["crossing"].items()}
    bounds={key:dict(gauge=r["gauge"],focus_m=r["focus"],counts=r["ray_counts"],
                known_no_observation_in_unknown=r["known_no_observation_in_unknown"],
                primary={v:[s[r["region"]][k] for k in ("pixels","sse","psnr")] for v,s in r["scores"].items()})
            for key,r in d["bounds"].items()}
    scans={key:[[v[k] for k in ("scale","mean_abs_rgb_diff","max_abs_rgb_diff","PSNR_H1g_vs_H0")]
                for v in r["rows"]] for key,r in d["scan"].items()}
    return compact_floats(dict(config=d["config"],schema=dict(
        score=["pixels","SSE","PSNR_dB"],
        qualification=["fused_points","pixels","source_pool_purity","fused_member_purity","same_surface_fraction",
                       "qualified_retained","qualified_removed","qualified_added","contribution_weighted_fused_purity"],
        scan=["aperture_scale","mean_abs_rgb_delta","max_abs_rgb_delta","PSNR_vs_H0"]),
        zero=d["zero"],optical=d["optical"],qualification_and_scores=formal,crossing=cross,bounds=bounds,
        scan=scans,skips=d["skips"],timing_seconds=d["timing"],observations=notes,
        outputs=dict(root=str(OUT.relative_to(ROOT)),summary="汇总.md",details="summary.json",panels=d["panels"])))


def check(d,partial=False):
    expected={"zero":6,"formal":24,"crossing":12,"bounds":12,"scan":24}
    actual={k:len(d[k]) for k in expected}
    print(actual,"skips",d["skips"])
    if len(d["zero"])!=6:
        raise ValueError("Six complete zero-aperture checks are required")
    for k,r in d["zero"].items():
        if (not r["raw_bitwise_equal"] or r["max_abs_diff"] or not r["formal_b_is_one"]
                or r["scores"]["visible"]["psnr"]<50 or r["scores"]["H1g"]["psnr"]<60):
            raise ValueError(f"Zero-aperture invariant or threshold failed: {k}")
    if partial:
        return
    if any(not count for count in actual.values()) or (actual!=expected and not d["skips"]):
        raise ValueError(f"Incomplete run without a recorded skip: {actual}")
    for path,r in records("formal"):
        with np.load(path.parent/"images.npz") as ap:
            if not np.array_equal(ap["weight/H1g-A3"],ap["weight/H1g-A3-shuffle"]):
                raise ValueError(f"Shuffle changed candidate weights: {prefix(r)}")
    for r in d["scan"].values():
        if len(r["rows"])!=len(SCALES) or r["rows"][0]["max_abs_rgb_diff"]!=0:
            raise ValueError(f"Incomplete or unequal aperture-zero scan: {prefix(r)}")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("check","collect","register"))
    action=parser.parse_args().stage
    if action=="check":
        check(gather(partial=True),partial=True)
    elif action=="collect":
        result=gather()
        check(result)
        save_json(OUT/"summary.json",result)
    else:
        result=read(OUT/"summary.json")
        check(result)
        notes=read(OUT/"observations.json")
        payload=json.dumps(compact_result(result,notes),ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n"
        size=len(payload.encode())
        if size>300000:
            raise ValueError(f"Record exceeds 300,000 bytes: {size}")
        with (OUT/"汇总.md").open("x") as stream:
            stream.write(md_report(result,notes))
        with RECORD.open("x") as stream:
            stream.write(payload)
        print(f"Wrote {size:,} bytes to {RECORD.relative_to(ROOT)}")
