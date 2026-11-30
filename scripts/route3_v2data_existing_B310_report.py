"""Pool the B310 benchmark, bootstrapping independent scenes."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from time import sleep
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image

from route3_v2data_existing_B310 import BOOTSTRAP, DEV15, MAIN, OPTIONAL, OUT, RECORD, REGIONS, SEED, packets, read, write


DISPLAY = dict(bokehme="BokehMe",mpib="MPIB",drbokeh="Dr.Bokeh",
               deeplens="DeepLens",bokehdiff="BokehDiff",magicbokeh="MagicBokeh")


def pred_path(output,method,item):
    train=item["partition"]=="training"
    if method in DISPLAY:
        base=output if train else DEV15
        label=method+"-native"
    else:
        base,label=output,method
    return base/"predictions"/label/item["scene"]/"f030"


def init_worker():
    import cv2
    import torch
    from route3_ldr_u1r import model

    global LPIPS
    cv2.setNumThreads(1)
    LPIPS=model()
    torch.set_num_threads(1)


@lru_cache(maxsize=20)
def failures_by_scene(base,method):
    label=method+"-native" if method in DISPLAY else method
    path=base/"inventory"/(label+".json")
    grouped=defaultdict(list)
    if path.is_file():
        for failure in read(path).get("failures",[]):
            if failure.get("frame",30)==30:
                grouped[failure.get("scene")].append(failure)
    return grouped


def packet_score(job):
    from route3_upper_bound_evaluate import score

    output,method,meta=job
    scene=meta["scene"]
    source=pred_path(output,method,meta)
    dest=output/"scores"/method/scene/"f030.json"
    if dest.is_file():
        return read(dest)
    support=output/"optical-support"/scene/"f030.npz"
    notes=dict(scene=scene,method=method,category=meta["category"],partition=meta["partition"],
               expected=2*len(meta["cases"]),rows=[],failures=[])
    valid={c["id"]:c for c in meta["cases"]}
    if source.with_suffix(".json").is_file():
        raw=read(source.with_suffix(".json"))
        notes["failures"].extend(raw.get("failures",[]))
        with np.load(source.with_suffix(".npz")) as rgb,np.load(support) as exact:
            for row in raw["rows"]:
                key,mode=row["case"],row["mode"]
                if key not in valid:
                    continue
                f=valid[key]["focus_index"]
                fields=(REGIONS[f],*REGIONS[2:])
                try:
                    masks={k:exact[f"{key}/{k}"] for k in fields}
                    target=exact[f"{key}/truth"]
                    image=rgb[f"{key}/{mode}"]
                    metrics=score(image,target,masks,LPIPS)
                    if any(metrics[k]["pixels"]!=int(v.sum()) for k,v in masks.items()):
                        raise ValueError("A rendered image lost part of the frozen support")
                    actual=row.get("focus_used_m") if method in DISPLAY else row["focus_m"]
                    g=valid[key]["gt_focus"]
                    data=dict(case=key,mode=mode,focus_index=f,psnr_metrics=metrics,gt_focus_m=g,
                              actual_focus_m=actual,focus_relative_error=abs(actual-g)/g if actual is not None else None,
                              seconds=row.get("seconds"))
                    if "camfix_full_F2" in row:
                        data["camfix_full_F2"]=row["camfix_full_F2"]
                    if f"{key}/{mode}/F2" in rgb:
                        data["matched_F2"]=score(rgb[f"{key}/{mode}/F2"],target,masks,LPIPS)
                    elif "camfix_full_F2" in data and method not in {"SHARP","Flash3D"}:
                        data["matched_F2"]=data["camfix_full_F2"]
                    notes["rows"].append(data)
                except (ValueError, KeyError, RuntimeError, FloatingPointError, OSError) as error:
                    notes["failures"].append(dict(case=key,mode=mode,reason=str(error)))
    if len(notes["rows"])<notes["expected"] and not notes["failures"]:
        archive=DEV15 if method in DISPLAY and meta["partition"]=="development" else output
        notes["failures"].extend(failures_by_scene(archive,method).get(scene,()))
        if not notes["failures"]:
            notes["failures"].append(dict(reason="No validated native f030 prediction for one or more scored cases"))
    write(dest,notes)
    return notes


def score_all(output,methods,selection=(),*,ready_only=False):
    meta=[item for _,_,_,item in packets(output,selection)]
    with ProcessPoolExecutor(max_workers=6,initializer=init_worker) as workers:
        jobs=[(output,method,scene) for method in methods for scene in meta]
        results=[]
        if ready_only:
            pending={(method,item["scene"]):(output,method,item) for _,method,item in jobs
                     if not (output/"scores"/method/item["scene"]/"f030.json").is_file()}
            while pending:
                ready=[key for key,(_,method,item) in pending.items()
                       if pred_path(output,method,item).with_suffix(".json").is_file()]
                if ready:
                    list(workers.map(packet_score,(pending.pop(key) for key in ready),chunksize=2))
                    print("B310_PRE_SCORED",len(ready),len(pending),flush=True)
                if (output/"scoring-finalize.txt").is_file():
                    break
                sleep(15)
            return []
        for i,result in enumerate(workers.map(packet_score,jobs,chunksize=2),1):
            results.append(result)
            if i%50==0:
                print("B310_SCORED",i,len(jobs),flush=True)
    return results


def bootstrap(rows):
    active=[r for r in rows if r["pixels"]]
    if not active:
        return dict(cases=0,pixels=0,psnr=None,patch_lpips=None,scene_median_psnr=None,scene_median_patch_lpips=None,
                    ci95_psnr=None,ci95_patch_lpips=None)
    value=np.array([[r["pixels"],r["sse"],float(r["patch_lpips"])*r["pixels"]] for r in active],np.float64)
    n,S,L=value.sum(axis=0)
    rng=np.random.default_rng(SEED)
    indices=rng.integers(0,len(active),size=(BOOTSTRAP,len(active)))
    numbers,errors,perceptual=value[indices].sum(1).T
    psnr=-10*np.log10(np.maximum(errors/(3*numbers),1e-12))
    return dict(cases=len(active),pixels=int(n),psnr=float(-10*np.log10(max(S/(3*n),1e-12))),patch_lpips=float(L/n),
                scene_median_psnr=float(np.median([r["psnr"] for r in active])),
                scene_median_patch_lpips=float(np.median([r["patch_lpips"] for r in active])),
                ci95_psnr=np.quantile(psnr,(.025,.975)).tolist(),
                ci95_patch_lpips=np.quantile(perceptual/numbers,(.025,.975)).tolist())


def aggregate(block,methods):
    result={}
    for method in methods:
        frames=[f for f in block if f["method"]==method]
        foci={}
        for mode in ("P","G"):
            for focus in (0,1):
                label=f"{mode}/{'near' if focus==0 else 'far'}"
                records=[r for f in frames for r in f["rows"] if r["mode"]==mode and r["focus_index"]==focus]
                regions=(REGIONS[focus],*REGIONS[2:])
                foci[label]={k:bootstrap([r["psnr_metrics"][k] for r in records]) for k in regions}
        most=[f["scene"] for f in frames if any(r["mode"]=="P" and r["focus_relative_error"] is not None and
                                               r["focus_relative_error"]>.25 for r in f["rows"])]
        p_cases=[r for f in frames for r in f["rows"] if r["mode"]=="P"]
        result[method]=dict(foci=foci,eligible=sum(f["expected"] for f in frames),scored=sum(len(f["rows"]) for f in frames),
            failures=sum(f["expected"]-len(f["rows"]) for f in frames),
            P_over_25pct_scenes=len(most),P_valid_focus_scenes=len({f["scene"] for f in frames for r in f["rows"]
                if r["mode"]=="P" and r["actual_focus_m"] is not None}),
            P_unavailable_focus_cases=sum(r["actual_focus_m"] is None for r in p_cases))
    return result


def consistency(rows):
    from route3_v2data_ffgs_report import pool
    oldpath=DEV15/"scores.json"
    archive={(r["method"].removesuffix("-native"),r["scene"],r["case"],r["mode"]):r["metrics"]
             for r in read(oldpath)["rows"] if r["fstop"]==1.4 and r["case"].startswith("f030")}
    output={}
    for method in (*MAIN,*OPTIONAL):
        part=[f for f in rows if f["method"]==method and f["partition"]=="development"]
        known=[(f["scene"],r) for f in part for r in f["rows"]]
        if not known:
            continue
        if method in DISPLAY:
            matched=0
            difference=0.
            support_errors=0
            for name,row in known:
                old=archive.get((method,name,row["case"],row["mode"]))
                if old is None:
                    continue
                for key,value in row["psnr_metrics"].items():
                    if value["pixels"]!=old[key]["pixels"]:
                        support_errors+=1
                    elif value["psnr"] is not None and old[key]["psnr"] is not None:
                        difference=max(difference,abs(value["psnr"]-old[key]["psnr"]))
                matched+=1
            output[method]=dict(archive="bokeh-dev15 native RGB, rescored on f030 mask",
                                matched_cases=matched,max_abs_psnr_difference_db=difference,support_mismatches=support_errors)
        else:
            result={}
            for mode in ("P","G"):
                for focus in (0,1):
                    label=f"{mode}/{'near' if focus==0 else 'far'}"
                    region=REGIONS[focus]
                    subset=[r for _,r in known if r["mode"]==mode and r["focus_index"]==focus and
                            "camfix_full_F2" in r and "matched_F2" in r]
                    vals={k:pool(r[k][region] for r in subset) for k in ("psnr_metrics","matched_F2","camfix_full_F2")}
                    a,b=vals["matched_F2"]["psnr"],vals["psnr_metrics"]["psnr"]
                    result[label]=dict(**vals,delta_removing_F2=b-a if a is not None and b is not None else None)
            output[method]=dict(archive="Camfix native as-is f030; archived F2 metrics on unchanged masks.",
                matched="Same visible layer control" if method in {"SHARP","Flash3D"} else "Identical full point cloud and F2 as camfix",
                foci=result)
    return output


def panels(output,methods):
    from route3_v2data_ffgs_report import draw_grid
    import route3_v2data_stage1_visualize as gallery

    plot=[]
    plan=read(output/"plan.json")
    wanted=[meta for _,_,_,meta in packets(output,plan["panels"])]
    for scene_meta in wanted:
        scene=scene_meta["scene"]
        with np.load(output/"optical-support"/scene/"f030.npz") as a:
            for case in scene_meta["cases"]:
                key=case["id"]
                values=[]
                region=REGIONS[case["focus_index"]]
                truth=a[key+"/truth"]
                for method in methods:
                    path=pred_path(output,method,scene_meta).with_suffix(".npz")
                    field=f"{key}/P"
                    if path.is_file():
                        with np.load(path) as images:
                            values.append(images[field] if field in images else None)
                    else:
                        values.append(None)
                good=[v for v in values if v is not None]
                if not good:
                    continue
                box=gallery.largest_error_crop(np.mean(good,axis=0),truth,a[f"{key}/{region}"])
                titles=["Cycles",*[DISPLAY.get(m,m) for m in methods]]
                rgb=[gallery.rgb_image(x) if x is not None else None for x in (truth,*values)]
                local=[x.crop(box) if x is not None else None for x in rgb]
                panel=output/"panels"/f"{scene}-{key}.png"
                draw_grid(panel,f"{scene} · {scene_meta['category']} · {key}",titles,[("整图",rgb),("同一 96×96 放大框",local)])
                with Image.open(panel) as im:
                    im.verify()
                plot.append(str(panel.relative_to(output)))
    return plot


def n(x,k=2):
    return "—" if x is None else f"{x:.{k}f}"


def score_cell(metric):
    if not metric["cases"]:
        return "—"
    psnr_ci="–".join(n(v) for v in metric["ci95_psnr"])
    lpips_ci="–".join(n(v,3) for v in metric["ci95_patch_lpips"])
    return (f"{n(metric['psnr'])}／{n(metric['patch_lpips'],3)} "
            f"（中位 {n(metric['scene_median_psnr'])}／{n(metric['scene_median_patch_lpips'],3)}，"
            f"95% CI {psnr_ci}／{lpips_ci}）")


def tables(lines,title,result):
    lines.extend(["",f"## {title}"])
    for mode in ("P","G"):
        for focus in (0,1):
            name=f"{mode}/{'near' if focus==0 else 'far'}"
            lines.extend(["",f"### {name}","","| 方法 | 对焦区域 | 边界 ±2 px | 全图 |",
                          "|---|---|---|---|"])
            for method,item in result.items():
                v=item["foci"][name]
                label=DISPLAY.get(method,method)+("（P1）" if mode=="P" and method in DISPLAY else "")
                lines.append("| "+" | ".join([label,*[score_cell(v[k]) for k in (REGIONS[focus],*REGIONS[2:])]])+" |")


def report(output,methods):
    rows=score_all(output,methods)
    scope=defaultdict(list)
    for item in rows:
        scope[item["category"]].append(item)
    per_category={k:aggregate(v,methods) for k,v in sorted(scope.items())}
    dev=aggregate([x for x in rows if x["partition"]=="development"],methods)
    whole=aggregate(rows,methods)
    show=panels(output,methods)
    conf=consistency(rows)
    timing=read(output/"timing.json") if (output/"timing.json").is_file() else {}
    prep=read(output/"prepared.json")
    plan=read(output/"plan.json")
    focus_skips=[dict(scene=meta["scene"],partition=meta["partition"],**case)
                 for _,_,_,meta in packets(output) for case in meta["skips"]]
    failures=[]
    for r in rows:
        if len(r["rows"])==r["expected"]:
            continue
        base=DEV15 if r["method"] in DISPLAY and r["partition"]=="development" else output
        logged=failures_by_scene(base,r["method"]).get(r["scene"],[])
        failures.append(dict(method=r["method"],scene=r["scene"],expected=r["expected"],scored=len(r["rows"]),
                             errors=logged or r["failures"]))
    write(output/"failures.json",failures)
    result=dict(at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        protocol=dict(train=295,development=15,test=0,frame=30,stop=1.4,mode=["P","G"],views=plan["views"],
                      truth="Cycles K64 and existing K16 masks; use registered B training optical release",
                      main="Specialists use own depth and render. For GS use K64; native colors/cameras/scale, no F2.",
                      GS_focus="Same native expected-depth focus convention as camfix; for single-view, the render uses the visible cloud only.",
                      neutral="Single-view alpha<0.5 pixels get remaining coverage from the closest visible background in the same pupil raster. "
                              "Background is selected by native rendered depth (median-or-farther-side depth rule).",
                      bootstrap=dict(unit="scene",seed=SEED,samples=BOOTSTRAP,CI=.95),
                      focus_failure="Any scored P case per scene above 25% absolute relative focus error; unavailable focuses listed separately.",
                      optional_methods="Deferred after the seven-method main comparison per user instruction."),
        methods=methods,eligible_source=prep,timing=timing,whole=whole,development=dev,by_category=per_category,
        common_missing_focus=focus_skips,
        camfix_bokeh_dev15_consistency=conf,panels=show,scene_categories=dict(Counter(r["category"] for r in plan["scenes"])))
    write(output/"summary.json",result)
    write(RECORD,result)
    lines=["# B310 现有方法对照","","## 怎么读","",
        "295 个训练场景与 15 个开发场景。所有方法评价 f030、f/1.4。P 为方法自身对焦，G 为共同真值焦距。"
        "原生视差方法使用 P1 并在表中标注。近焦、远焦各自统计边界和全图。",
        "表格依次列合并 PSNR（dB）／patch LPIPS、逐场景中位和相应的 95% CI。"
        "置信区间以场景为重采样单位。独立测试场景未参与评价。",
        "前馈点云采用 camfix 相机、原样颜色和原生尺度。单图可见层的中性补洞从同一子视角最近已渲染背景取色。"
        "给定相机的 InfiniSplat 和原生相机 AnySplat 用全云，不加 F2。仅开发集有 F2 对照。"]
    tables(lines,"全体 310 场",whole)
    for name,group in per_category.items():
        tables(lines,name,group)
    tables(lines,"开发集 15 场",dev)
    lines.extend(["","## 失败与焦距误差","","| 方法 | 可评分计划 | 完成 | 失败 | P 超 25% 场景 | 有 P 米制焦距场景 |",
                  "|---|---:|---:|---:|---:|---:|"])
    for method,d in whole.items():
        lines.append("| "+" | ".join([DISPLAY.get(method,method),*[str(d[k]) for k in
            ("eligible","scored","failures","P_over_25pct_scenes","P_valid_focus_scenes")]])+" |")
    lines.append(f"\n另有 {len(focus_skips)} 个近焦或远焦案例缺少共同对焦主体，共 {2*len(focus_skips)} 个 P/G 格，七法均跳过。")
    lines.extend(["","## 开发集复核与 F2 对照",
                  "", "| 方法 | f030 条件 | 主行 PSNR | 同云＋F2 PSNR | 去 F2 差 dB | camfix 原 F2 PSNR |",
                  "|---|---|---:|---:|---:|---:|"])
    for method,values in conf.items():
        if method in DISPLAY:
            continue
        for k,v in values["foci"].items():
            lines.append("| "+" | ".join([method,k,*[n(v[a]["psnr"]) for a in ("psnr_metrics","matched_F2")],
                n(v["delta_removing_F2"]),n(v["camfix_full_F2"]["psnr"])])+" |")
    for method,values in conf.items():
        if method in DISPLAY:
            lines.append(f"\n{DISPLAY[method]} 复核 {values['matched_cases']} 格，PSNR 最大差 {values['max_abs_psnr_difference_db']:.6f} dB，掩码数不一致 {values['support_mismatches']} 格。")
    lines.extend(["","## 面板","",*[f"- [{Path(v).stem}]({v})" for v in show],
                  "", "[逐例原因](failures.json)"])
    (output/"汇总.md").write_text("\n".join(lines)+"\n")
    print("B310_REPORT",[(m,v["scored"],v["failures"]) for m,v in whole.items()],len(show),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("--optional",action="store_true")
    parser.add_argument("--score-as-ready",action="store_true")
    a=parser.parse_args()
    methods=(*MAIN,*OPTIONAL) if a.optional else MAIN
    if a.score_as_ready:
        score_all(a.output,methods,ready_only=True)
    else:
        report(a.output,methods)
