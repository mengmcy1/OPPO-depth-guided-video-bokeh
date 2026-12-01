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

from route3_v2data_existing_B310 import (
    ATB, BOOTSTRAP, CORRECTED_MAIN, DEV15, FULL_CLOUD, MAIN, OUT, RECORD, REGIONS, SEED, packets, read, write,
)


DISPLAY = dict(bokehme="BokehMe",mpib="MPIB",drbokeh="Dr.Bokeh",
               deeplens="DeepLens",bokehdiff="BokehDiff",magicbokeh="MagicBokeh")
CORRECTION="full-cloud-correction"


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
               expected=(1 if method==ATB else 2)*len(meta["cases"]),rows=[],failures=[])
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
                    elif "camfix_full_F2" in data and method not in FULL_CLOUD:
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


def score_all(output,methods,selection=(),*,stop_file=None):
    meta=[item for _,_,_,item in packets(output,selection)]
    with ProcessPoolExecutor(max_workers=6,initializer=init_worker) as workers:
        jobs=[(output,method,scene) for method in methods for scene in meta]
        results=[]
        if stop_file is not None:
            pending={(method,item["scene"]):(output,method,item) for _,method,item in jobs
                     if not (output/"scores"/method/item["scene"]/"f030.json").is_file()}
            while pending:
                ready=[key for key,(_,method,item) in pending.items()
                       if pred_path(output,method,item).with_suffix(".json").is_file()]
                if ready:
                    list(workers.map(packet_score,(pending.pop(key) for key in ready),chunksize=2))
                    print("B310_PRE_SCORED",len(ready),len(pending),flush=True)
                if stop_file.is_file():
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
    for method in CORRECTED_MAIN:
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
                    camfix=vals["camfix_full_F2"]["psnr"]
                    result[label]=dict(**vals,delta_removing_F2=b-a if a is not None and b is not None else None,
                                       full_F2_minus_camfix=a-camfix if a is not None and camfix is not None else None)
            output[method]=dict(archive="Camfix native as-is f030; archived F2 metrics on unchanged masks.",
                matched="Identical full point cloud and F2 as camfix",
                foci=result)
    return output


def panels(output,destination,methods):
    from route3_v2data_ffgs_report import draw_grid
    import route3_v2data_stage1_visualize as gallery

    plot=[]
    picked=[item["scene"] for item in read(output/"plan.json")["scenes"] if item["scene"].startswith("training-000-")]
    wanted=[meta for _,_,_,meta in packets(output,picked)]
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
                titles=["Cycles",*[f"{m}（旧单层）" if m in FULL_CLOUD.values() else DISPLAY.get(m,m) for m in methods]]
                rgb=[gallery.rgb_image(x) if x is not None else None for x in (truth,*values)]
                local=[x.crop(box) if x is not None else None for x in rgb]
                panel=destination/"panels"/f"{scene}-{key}.png"
                draw_grid(panel,f"{scene} · {scene_meta['category']} · {key}",titles,[("整图",rgb),("同一 96×96 放大框",local)])
                with Image.open(panel) as im:
                    im.verify()
                plot.append(str(panel.relative_to(destination)))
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


def common_cases(output):
    common = {}
    for scene, _, _, meta in packets(output):
        rows = [read(output/"scores"/method/scene/"f030.json")["rows"] for method in MAIN]
        keys = set.intersection(*({(r["case"], r["mode"]) for r in values} for values in rows))
        if keys:
            expected = {(case["id"], mode) for case in meta["cases"] for mode in ("P", "G")}
            if keys != expected:
                raise ValueError(f"Incomplete archived common-focus coverage for {scene}")
            common[scene] = keys
    if (len(common), sum(map(len, common.values()))) != (256, 984):
        raise ValueError("The archived seven-method common cohort differs from 256 scenes and 984 P/G cases")
    return common


def method_label(method):
    if method == ATB:
        return "Any-to-Bokeh（P1，8 帧）"
    return DISPLAY[method]+"（P1）" if method in DISPLAY else method


def p_table(block, methods):
    from route3_v2data_ffgs_report import pool

    table = {}
    for method in methods:
        scene_rows = [item["rows"] for item in block if item["method"] == method]
        p_rows = [[r for r in rows if r["mode"] == "P"] for rows in scene_rows]
        results = {}
        for focus in (0, 1):
            focused = [r for rows in p_rows for r in rows if r["focus_index"] == focus]
            results[REGIONS[focus]] = bootstrap([r["psnr_metrics"][REGIONS[focus]] for r in focused])
            results["full_near" if focus == 0 else "full_far"] = bootstrap(
                [r["psnr_metrics"]["full_image"] for r in focused])
        results["full_combined"] = bootstrap([
            pool(r["psnr_metrics"]["full_image"] for r in rows) for rows in p_rows if rows
        ])
        results["scored_scenes"] = sum(bool(rows) for rows in p_rows)
        results["scored_cases"] = sum(map(len, p_rows))
        table[method] = results
    return table


def format_p_table(lines, title, rows):
    lines.extend(["", f"## {title}", "",
        "| 方法 | 场／P 格 | 近焦焦内 | 远焦可恢复区 | 全图近焦 | 全图远焦 | 全图合并 |",
        "|---|---:|---|---|---|---|---|"])
    fields = (*REGIONS[:2], "full_near", "full_far", "full_combined")
    for method, result in rows.items():
        span = f"{result['scored_scenes']}／{result['scored_cases']}"
        lines.append("| "+" | ".join([method_label(method), span, *(score_cell(result[key]) for key in fields)])+" |")


def panel_audit(output, common):
    scene = next(name for name in common if name.startswith("training-000-"))
    values = {}
    for complete, original in FULL_CLOUD.items():
        values[complete] = {}
        for label in (original, complete):
            rows = read(output/"scores"/label/scene/"f030.json")["rows"]
            values[complete][label] = {
                REGIONS[r["focus_index"]]: dict(
                    psnr=r["psnr_metrics"][REGIONS[r["focus_index"]]]["psnr"],
                    focus_m=r["actual_focus_m"], gt_focus_m=r["gt_focus_m"])
                for r in rows if r["mode"] == "P"
            }
    return dict(scene=scene, P=values,
                observation="完整 SHARP 的象身仍有散焦，象牙和耳朵附近的纹理比 Cycles 柔和。")


def report(output, *, include_atb=False):
    common = common_cases(output)
    rows = score_all(output, CORRECTED_MAIN)
    if include_atb:
        rows.extend(score_all(output, [ATB], common))
    methods = (*CORRECTED_MAIN, ATB) if include_atb else CORRECTED_MAIN
    matched = []
    for item in rows:
        keys = common.get(item["scene"])
        if not keys:
            continue
        actual = {(r["case"], r["mode"]) for r in item["rows"]}
        if item["method"] != ATB and actual != keys:
            raise ValueError(f"Corrected seven-method support mismatch for {item['method']}/{item['scene']}")
        matched.append(dict(item, rows=[r for r in item["rows"] if (r["case"], r["mode"]) in keys]))
    specialist_skips = []
    for item in rows:
        if item["method"] != "bokehme" or not item["expected"] or item["rows"]:
            continue
        archive = DEV15 if item["partition"] == "development" else output
        errors = failures_by_scene(archive, "bokehme")[item["scene"]]
        specialist_skips.append(dict(scene=item["scene"], category=item["category"],
                                      reason=errors[0]["reason"]))
    if len(specialist_skips) != 52:
        raise ValueError("The archived specialist exclusion list should contain 52 scenes")
    conf = consistency(rows)
    for label, target in (("P/near", 34.17), ("P/far", 21.58)):
        values = conf["SHARP-full"]["foci"][label]
        if (abs(values["full_F2_minus_camfix"]) > .1 or abs(values["matched_F2"]["psnr"] - target) > .1):
            raise ValueError(f"SHARP full-cloud camfix acceptance check failed for {label}: {values}")

    original = read(output/"summary.json")
    base = output/CORRECTION
    dest = base/"with-any-to-bokeh" if include_atb else base
    dest.mkdir(parents=True, exist_ok=True)
    figures = panels(output, base, (*CORRECTED_MAIN, *FULL_CLOUD.values())) if not include_atb else [
        str(f.relative_to(base)) for f in sorted((base/"panels").glob("*.png"))
    ]
    if len(figures) != 2:
        raise ValueError("Both training-000 panels must exist")
    figures = [f"../{f}" for f in figures] if include_atb else figures

    scoped = defaultdict(list)
    for item in rows:
        scoped[item["category"]].append(item)
    result = dict(
        at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        protocol=dict(original["protocol"], GS_focus="Full native cloud for all four forward Gaussian runners.",
                      neutral="SHARP and Flash3D use both exported layers. Alpha < 0.5 is filled from the closest "
                              "native background pixel in the same subaperture.",
                      primary="Fixed 256-scene intersection of the seven archived methods, P/P1 focus at f030, f/1.4.",
                      optional_methods="Deferred except the explicit Any-to-Bokeh eight-frame supplement."),
        obsolete_single_layer=dict(commit="af08d65", labels=list(FULL_CLOUD.values()),
                                   status="单层口径有误，已作废", original_artifact="summary.json"),
        methods=list(methods), eligible_source=original["eligible_source"], timing=original["timing"],
        full_cloud_rerender={m:read(output/"inventory"/f"{m}.json") for m in FULL_CLOUD},
        common_scenes=len(common), common_PG_cases=sum(map(len,common.values())), common_scene_ids=list(common),
        common_P=p_table(matched, methods), whole_P=p_table(rows, methods),
        whole=aggregate(rows,CORRECTED_MAIN),
        development=aggregate([r for r in rows if r["partition"]=="development"],CORRECTED_MAIN),
        by_category={key:aggregate(block,CORRECTED_MAIN) for key, block in sorted(scoped.items())},
        common_missing_focus=original["common_missing_focus"], scene_categories=original["scene_categories"],
        specialist_skipped_scenes=specialist_skips,
        specialist_skipped_by_category=dict(Counter(e["category"] for e in specialist_skips)),
        camfix_bokeh_dev15_consistency=conf, panels=figures, training_000_panel_audit=panel_audit(output, common),
    )
    if include_atb:
        result["any_to_bokeh"] = read(output/"inventory"/f"{ATB}.json")
    else:
        result["any_to_bokeh"] = dict(status="待补跑")

    lines = ["# B310 现有方法对照 · 完整点云修正", "", "## 怎么读", "",
        "f030、f/1.4。主表固定为七法共有的 256 场，984 个 P/G 格中的 492 个 P 格。"
        "P1 表示相对深度沿登记的背景拟合规则确定焦点。每格依次给合并 PSNR（dB）／patch LPIPS、逐场景中位和 95% CI。"
        "全图近远合并先按场景加 SSE 和像素数，再计算 PSNR，同一个场景作为一个自助采样单位。",
        "SHARP、Flash3D 现在保留两层原生高斯，主行用相同的子视角内中性补洞。旧单层口径有误，已作废。"
        "两种完整点云的开发集 F2 对照与 camfix 使用同一个焦点和掩码。",
    ]
    if include_atb:
        lines.append("Any-to-Bokeh 使用 f027–f034 共 8 帧，窗长 4、重叠 2、解码块 2。只在共同场景的 P1 格评价。")
    else:
        lines.append("Any-to-Bokeh 待补跑。")
    format_p_table(lines,"主表 · 共同 256 场",result["common_P"])
    format_p_table(lines,"附表 · 每个方法各自全部有效场景",result["whole_P"])
    tables(lines,"各自全部有效场景 · P/G 分区",result["whole"])
    for category, values in result["by_category"].items():
        tables(lines,category,values)
    tables(lines,"开发集 15 场",result["development"])

    lines.extend(["","## 开发集 F2 对照","",
                  "| 方法 | 条件 | 主行 PSNR | 同全云＋F2 | 去 F2 差 dB | camfix＋F2 | 本轮−camfix dB |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    for method, values in conf.items():
        for key, v in values.get("foci",{}).items():
            lines.append("| "+" | ".join([method,key,n(v["psnr_metrics"]["psnr"]),n(v["matched_F2"]["psnr"]),
                n(v["delta_removing_F2"]),n(v["camfix_full_F2"]["psnr"]),n(v["full_F2_minus_camfix"],6)])+" |")
    for method, values in conf.items():
        if method in DISPLAY:
            lines.append(f"\n{DISPLAY[method]} 与原开发集对照匹配 {values['matched_cases']} 格，"
                         f"PSNR 最大差 {values['max_abs_psnr_difference_db']:.6f} dB，掩码数不一致 {values['support_mismatches']} 格。")
    lines.extend(["","## 跳过的 52 个场景","",
        "三个单帧虚化方法共用已登记的 P1 条件。51 场参考逆深度跨度低于 0.005，1 场有效背景样本不足。"
        "此外，两个场景无任何有效共同对焦主体。独立测试集未使用。","",
        "类别分布为"+"、".join(f"{k} {v} 场" for k,v in sorted(result["specialist_skipped_by_category"].items()))+"。","",
        "| 场景 | 类别 | 跳过原因 |","|---|---|---|",
        *(f"| {r['scene']} | {r['category']} | {r['reason']} |" for r in specialist_skips),
        "","## training-000 面板","",*(f"- [{Path(p).stem}]({p})" for p in figures)])
    check = result["training_000_panel_audit"]
    sharp = check["P"]["SHARP-full"]
    before = sharp["SHARP"]["near_in_focus"]
    after = sharp["SHARP-full"]["near_in_focus"]
    lines.extend(["", f"SHARP P 近焦焦内 PSNR 从 {n(before['psnr'])} 升到 {n(after['psnr'])} dB。"
                  f"本场原生 P 焦距 {n(after['focus_m'])} m，真值焦距 {n(after['gt_focus_m'])} m。"
                  +check["observation"]])
    if include_atb and result["any_to_bokeh"]["failures"]:
        lines.extend(["", "Any-to-Bokeh 的未评分格和原因见机器记录。"])
    write(dest/"summary.json",result)
    (dest/"汇总.md").write_text("\n".join(lines)+"\n")
    write(RECORD,result)
    print("B310_CORRECTED_REPORT",[(m,v["scored_cases"]) for m,v in result["common_P"].items()],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("--with-any-to-bokeh",action="store_true")
    parser.add_argument("--score-as-ready",choices=("full-cloud","any-to-bokeh"))
    args=parser.parse_args()
    if args.score_as_ready:
        video_only = args.score_as_ready == "any-to-bokeh"
        selected = common_cases(args.output) if video_only else ()
        marker = args.output/CORRECTION/f"scoring-{args.score_as_ready}-finished.txt"
        score_all(args.output,(ATB,) if video_only else FULL_CLOUD,selected,stop_file=marker)
    else:
        report(args.output,include_atb=args.with_any_to_bokeh)
