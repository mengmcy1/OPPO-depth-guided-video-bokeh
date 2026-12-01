"""Compare A's depth correction and oracle-aligned optics on the dev set."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
from time import monotonic

import numpy as np
import torch

import route3_v2data_prior_metrics as metrics
from route3_v2data_B_batch import write_json
from route3_v2data_da3_pose_audit import OUT as PREVIOUS, PAIR, TARGETS, dev_units
from route3_v2data_da3_pose_correction import dev_jobs, set_scale, zero_primary_residual
from route3_v2data_da3_scale_diagnostic import ABLATION, archived_frame, inverse, residual_from_archive
from route3_v2data_da3_scale_supplement import scene_slug
from route3_v2data_da3_two_scene_calibration import audit_two
from route3_v2data_prior_ablation import DA3_SLOT, adapted, read
from route3_v2data_stage1_da3_farhyp_eval import load_net
from src.ovg_net import residual_attenuation


OUT = PREVIOUS.with_name("route3-v2data-da3-aligned-optics-2026-12-01")
RECORD = PAIR.parent.parent / "03_实验记录/records" / (OUT.name+".json")
ARMS = ("A", "A_blind")
SCALED = "A_blind_scene_aligned"
REGIONS = ("near_in_focus", "far_recoverable")
ARCHIVES = {"A": PAIR, "A_blind": PREVIOUS, SCALED: OUT}
PROTOCOL = dict(
    training=False, frames=list(TARGETS), development_scenes=15, test_scenes=0,
    optics="Oracle: scale all visible depths by 1/median(GT inverse depth/predicted inverse depth) per scene. "
           "Rebuild the fixed cloud so XYZ and world footprints scale together. Recompute P and render f/1.4 K64. "
           "Shared masks, RGB and F2. G is an extra diagnostic with fixed GT focus and the same scaled geometry.",
    heads="Compare on identical positive finite GT/DA3 and confidence>0 pixels within each input mode. "
          "Each variant gets its own median-ratio alignment against GT across the three frames. "
          "Report exp(1.25*tanh(primary_logit)) prior to clamp and residual protection, and count attenuation=1.",
    calibration="Diagnostic only. Replays archived R6b calibration and uses GT to label correspondence "
                "visibility and test one-input replacements. No replacements used in optics inference.",
)


@contextmanager
def capture_primary(net):
    captured = {}

    def remember(_module, _inputs, logits):
        captured["multiplier"] = torch.exp(1.25 * logits[0, 0].tanh()).cpu().numpy()

    hook = net.geometry.register_forward_hook(remember)
    try:
        yield captured
    finally:
        hook.remove()


def infer(net, inputs, *, zero_head=False):
    if not zero_head:
        return net(inputs, protect_residual=True, render_heads=False)
    hook = net.geometry.register_forward_hook(zero_primary_residual)
    try:
        return net(inputs, protect_residual=True, render_heads=False)
    finally:
        hook.remove()


def mode_input(arm, data, scale):
    item, inputs, *_ = data
    return (adapted(inputs, item, "R5", ABLATION) if arm == "A" else
            set_scale(adapted(inputs, item, "R6", ABLATION), scale))


def compare_frames(rows, fields):
    keep = [r["common"] for r in rows]
    truth = np.concatenate([r["truth"][m] for r, m in zip(rows, keep, strict=True)]).astype(np.float64)
    result = dict(pixels=len(truth), valid_pixels=sum(int(r["valid"].sum()) for r in rows))
    if not len(truth):
        raise ValueError("No common valid DA3/GT pixels")
    for field in fields:
        pred = np.concatenate([r[field][m] for r, m in zip(rows, keep, strict=True)]).astype(np.float64)
        factor = float(np.median(truth / pred))
        result[field] = dict(rmse=float(np.sqrt(np.mean((pred*factor - truth)**2))), inverse_scale=factor)
    return result


def frame_head(net, inputs, data, arm, job, *, ablate=False):
    _, scene, frame, *_ = job
    _, _, _, ref, valid, masks, *_ = data
    with capture_primary(net) as head:
        result = infer(net, inputs)
    truth = inverse(ref["gt"])
    pred = result["inverse1"][0].cpu().numpy()
    old = residual_from_archive(archived_frame(arm, scene, frame, archives=ARCHIVES), valid, masks)
    if not np.allclose(pred[valid]-truth[valid], old[valid], rtol=1e-5, atol=1e-6):
        raise ValueError(f"Frozen replay differs from {arm} archive in {scene}/f{frame:03d}")
    prior = inverse(inputs["prior_depth"][0, DA3_SLOT].cpu().numpy())
    conf = inputs["prior_conf"][0, DA3_SLOT].cpu().numpy()
    attenuation = residual_attenuation(inputs["prior_depth"], inputs["prior_conf"])[0].cpu().numpy()
    info = dict(truth=truth, valid=valid, common=valid & (prior > 0) & (conf > 0),
                prior=prior, output=pred, attenuation=attenuation, **head)
    if ablate:
        info["without_head"] = infer(net, inputs, zero_head=True)["inverse1"][0].cpu().numpy()
    return result, info


def geometry_receipt(rows):
    result = compare_frames(rows, ("prior", "output"))
    factors = np.concatenate([r["multiplier"][r["common"]] for r in rows])
    attenuation = np.concatenate([r["attenuation"][r["common"]] for r in rows])
    result.update(delta_rmse=result["output"]["rmse"]-result["prior"]["rmse"],
                  unattenuated_fraction=float(np.mean(attenuation == 1)),
                  head_multiplier=dict(p50=float(np.median(factors)), p95=float(np.quantile(factors,.95)),
                                       max=float(factors.max())))
    return result


@torch.inference_mode()
def evaluate():
    metrics.gpu_setup(dict(training=dict(max_process_gpu_gib=17)))
    torch.set_num_threads(2)
    (OUT/"head-scenes").mkdir(parents=True, exist_ok=True)
    scale = read(PREVIOUS/"blind-scales.json")
    aligned = read(PREVIOUS/"geometry/geometry.json")["A_blind"]["scenes"]
    jobs = defaultdict(list)
    for job in dev_jobs():
        jobs[job[1]].append(job)
    net = load_net(PAIR,"A").requires_grad_(False)
    start = monotonic()
    heads = {}
    for scene, scene_jobs in jobs.items():
        receipt = OUT/"head-scenes"/(scene+".json")
        if receipt.is_file():
            heads[scene] = read(receipt)
            continue
        rows = {k:[] for k in ARMS}
        for job in scene_jobs:
            frame = job[2]
            if not (PAIR/"optical-support"/scene/f"f{frame:03d}.npz").is_file():
                raise FileNotFoundError("Expected immutable evaluation support")
            data = metrics.area_data(job,PAIR)
            for arm in ARMS:
                sample = mode_input(arm,data,scale[scene]["multiplier"])
                prediction, stat = frame_head(net,sample,data,arm,job)
                rows[arm].append(stat)
                render_path = archived_frame(SCALED,scene,frame,archives=ARCHIVES)/"report.json"
                if arm != "A_blind" or render_path.is_file():
                    continue
                factor = aligned[scene]["inverse_multiplier"]
                prediction = dict(prediction, depth1=prediction["depth1"]/factor,
                                  inverse1=prediction["inverse1"]*factor)
                metrics.evaluate_job(net,SCALED,job,OUT,data,prediction=prediction,panel=False)
            print("ALIGNED_A_K64", scene, frame, round(monotonic()-start,1), flush=True)
        heads[scene] = {k:geometry_receipt(v) for k,v in rows.items()}
        write_json(receipt,heads[scene])
    worst = max(((s,a) for s in heads for a in ARMS), key=lambda x:heads[x[0]][x[1]]["delta_rmse"])
    scene, arm = worst
    rows = []
    for job in jobs[scene]:
        data = metrics.area_data(job,PAIR)
        sample = mode_input(arm,data,scale[scene]["multiplier"])
        _, row = frame_head(net,sample,data,arm,job,ablate=True)
        rows.append(row)
    receipt = compare_frames(rows,("prior","output","without_head"))
    metrics.save_npz(OUT/"worst-frame.npz",**rows[TARGETS.index(30)])
    write_json(OUT/"head-audit.json",dict(scenes=heads,worst=dict(scene=scene,arm=arm,**receipt),
                                       wall_seconds=monotonic()-start))


def optical_rows():
    rows = defaultdict(dict)
    for _, name, frame, *_ in dev_jobs():
        for arm in ARCHIVES:
            path = archived_frame(arm,name,frame,archives=ARCHIVES)/"report.json"
            for row in read(path)["rows"]:
                if row["fstop"] == 1.4:
                    rows[arm,row["focus_mode"]][name,row["case"]] = row
    anchor = rows["A","P"]
    for group, group_rows in rows.items():
        if (group_rows.keys() != anchor.keys() or
                any(row["pixels"] != anchor[k]["pixels"] for k,row in group_rows.items())):
            raise ValueError(f"Optical support changed in {group}")
    return rows


def optics_report():
    # Verify the P focus scales with the geometry for every scored case.
    geometry = read(PREVIOUS/"geometry/geometry.json")["A_blind"]["scenes"]
    rows_by_arm = optical_rows()
    for k,row in rows_by_arm[SCALED,"P"].items():
        scene = k[0]
        factor = rows_by_arm["A_blind","P"][k]["focus_m"]/row["focus_m"]
        if not np.isclose(factor,geometry[scene]["inverse_multiplier"],rtol=2e-6):
            raise ValueError(f"Scaled P focus verification failed in {scene}")
    summary = {}
    for arm, mode in (("A","P"),("A_blind","P"),(SCALED,"P"),("A","G"),(SCALED,"G")):
        tables = {}
        for region in REGIONS:
            group = defaultdict(list)
            for (scene,_),row in rows_by_arm[arm,mode].items():
                if row["region"]==region:
                    group[scene].append(row)
            pooled = metrics.pool(r for rows in group.values() for r in rows)
            if pooled["cases"] != {"near_in_focus":42,"far_recoverable":45}[region]:
                raise ValueError(f"Wrong optical case count for {arm}/{mode}/{region}")
            scenes = {s:metrics.pool(rows) for s,rows in group.items()}
            for s,row in scenes.items():
                row.update(sse_share=row["sse"]/pooled["sse"],focus_m=[r["focus_m"] for r in group[s]])
            tables[region] = dict(pooled=pooled,scenes=scenes)
        summary[f"{arm}/{mode}"] = tables
    return summary


def head_figure(worst):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    font_manager.fontManager.addfont(font)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
    with np.load(OUT/"worst-frame.npz") as archive:
        mask = archive["common"]
        truth = np.where(mask,archive["truth"],np.nan)
        arms = ("prior","output","without_head")
        depth = [truth] + [np.where(mask,archive[k]*worst[k]["inverse_scale"],np.nan) for k in arms]
    errors = [np.abs(z-truth) for z in depth]
    caption = ("真值","DA3 先验","网络输出","关闭前层乘性修正")
    fig,axes = plt.subplots(2,4,figsize=(12.5,6.8),layout="constrained")
    for ax,group,label,cmap in zip(axes,(depth,errors),("逆深度","绝对误差"),("viridis","inferno"),strict=True):
        high = max(float(np.nanquantile(field,.995)) for field in group)
        for cell, field, title in zip(ax,group,caption,strict=True):
            im = cell.imshow(field,vmin=0,vmax=high,cmap=cmap)
            cell.set_title(f"{title} · {label}")
            cell.set_axis_off()
        fig.colorbar(im,ax=list(ax),extend="max",shrink=.9,pad=.02).set_label(r"$\mathrm{m}^{-1}$")
    figure = f"dev{scene_slug(worst['scene'])}-{worst['arm']}-f030-head-ablation.png"
    fig.suptitle(f"dev{scene_slug(worst['scene'])} f030 · {worst['arm']} · 逐场景尺度对齐")
    fig.savefig(OUT/figure,dpi=150)
    plt.close(fig)
    return figure


def mdrow(*cols):
    return "| " + " | ".join(str(col) for col in cols) + " |"


def report():
    optics = optics_report()
    heads = read(OUT/"head-audit.json")
    regressions = {arm: [s for s,r in heads["scenes"].items() if r[arm]["delta_rmse"] > 0] for arm in ARMS}
    heads["worse_than_prior"] = regressions
    calibration = read(OUT/"calibration-audit.json")
    worst = heads["worst"]
    image = head_figure(worst)
    scale = read(PREVIOUS/"geometry/geometry.json")["A_blind"]["scenes"]
    formats = {"A/P":"A 给定位姿", "A_blind/P":"A 修正自估位姿，未对齐",
               f"{SCALED}/P":"A 修正自估位姿，oracle 对齐",
               "A/G":"A 给定位姿，GT 焦距",f"{SCALED}/G":"A 修正自估位姿，oracle 对齐 + GT 焦距"}
    diagnostics = {}
    for region in REGIONS:
        delta_db = {m:optics[f"{SCALED}/{m}"][region]["pooled"]["psnr"]-
                    optics[f"A/{m}"][region]["pooled"]["psnr"] for m in ("P","G")}
        scaled = optics[f"{SCALED}/P"][region]["scenes"]
        baseline = optics["A/P"][region]["scenes"]
        deltas = {s:v["sse"]-baseline[s]["sse"] for s,v in scaled.items()}
        biggest = sorted(deltas,key=deltas.get,reverse=True)[:3]
        positive = sum(max(d,0) for d in deltas.values())
        diagnostics[region] = dict(aligned_minus_provided_db=delta_db,
                                   scene_excess_SSE=deltas,top_positive_excess_scenes=biggest,
                                   top_positive_share=sum(max(deltas[s],0) for s in biggest)/positive if positive else 0.)
    write_json(RECORD,dict(protocol=PROTOCOL, optics=optics, scale_factors={s:r["inverse_multiplier"] for s,r in scale.items()},
                          depth_head=heads, calibration=calibration, optical_attribution=diagnostics, figure=image))
    lines = ["# DA3 自估位姿尺度与前层修正诊断", "", "## 怎么读", "",
             "只用 15 个开发场景，每场 f001、f030、f060。PSNR 越高越好，深度 RMSE 越低越好。"
             "合并 PSNR 使用各格 SSE 总和除以三倍像素总数。场景 SSE 占比分母为同臂同区域的开发集总 SSE。",
             "Oracle 列使用真值确定每场的逆深度尺度因子。全图可见点和高斯世界尺度均按深度倍率调整，再重算 P 焦距。"
             "G 列额外锁定真值焦距，用于区分焦距误差和固定焦距下仍存在的几何／渲染误差。"
             "全部光学渲染沿用 f/1.4、K64、固定可见基元和 F2。",
             "先验与网络输出在同一 DA3 有效像素上各自作逐场景尺度对齐。"
             "前层倍率为保护和裁剪前的 exp(1.25·tanh(logit))，大于 1 会抬高逆深度。"
             "未衰减占比来自当前保护函数，便于解释同样的倍率何时会更强地传到输出。",
             "", "## 光学", "",
             "| 臂 | 近焦 dB | 远焦 dB |", "|---|---:|---:|"]
    for key, name in formats.items():
        lines.append(mdrow(name,*(f"{optics[key][r]['pooled']['psnr']:.2f}" for r in REGIONS)))
    lines += ["", "P 对焦的逐场景 SSE 占比如下。近焦空格对应原评分口径无合格主体。", "",
              "| 场景 | 逆深度因子 | A 近／远 | 未对齐近／远 | oracle 对齐近／远 |",
              "|---|---:|---:|---:|---:|"]
    for s,r in scale.items():
        shares = []
        for key in ("A/P","A_blind/P",f"{SCALED}/P"):
            values = [optics[key][region]["scenes"].get(s,{}).get("sse_share") for region in REGIONS]
            shares.append("／".join("—" if v is None else f"{v:.1%}" for v in values))
        lines.append(mdrow(f"dev{scene_slug(s)}", f"{r['inverse_multiplier']:.4f}", *shares))
    lines += ["", "### 对齐后与 A 给定位姿的差距", "",
              "| 区域 | P 差 dB | 固定 G 差 dB | 正向额外 SSE 最多的三场 | 占所有正向额外 SSE |",
              "|---|---:|---:|---|---:|"]
    for region,r in diagnostics.items():
        largest = ", ".join(f"dev{scene_slug(s)} ({r['scene_excess_SSE'][s]:+.2f})" for s in r["top_positive_excess_scenes"])
        lines.append(mdrow(region, f"{r['aligned_minus_provided_db']['P']:+.2f}",
                           f"{r['aligned_minus_provided_db']['G']:+.2f}",largest,f"{r['top_positive_share']:.1%}"))
    far = diagnostics["far_recoverable"]
    lines += ["", "远焦在 P 与固定真值焦距 G 下都保留大幅差距。"
               "固定焦距与相同 F2 条件下，分歧已定位到可见几何对离焦和遮挡的表达。"
               "近焦 P 提高、G 下降，读数依赖各臂所选焦距。", "",
              "| 远焦额外 SSE 主要场景 | A P | 未对齐 P | 对齐 P | A G | 对齐 G | 对齐 P f030／G f030 m |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for scene in far["top_positive_excess_scenes"]:
        by_arm = {key:r["far_recoverable"]["scenes"][scene] for key,r in optics.items()}
        p, g = (by_arm[f"{SCALED}/{mode}"]["focus_m"][TARGETS.index(30)] for mode in ("P","G"))
        lines.append(mdrow(f"dev{scene_slug(scene)}",*(f"{r['psnr']:.2f}" for r in by_arm.values()),f"{p:.2f}／{g:.2f}"))
    lines += ["", "## 前层修正头", "",
              "| 场景 | 臂 | 同口径像素覆盖 | 先验 RMSE | 输出 RMSE | 输出减先验 | 倍率 p50／p95／max | 未衰减 |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for s,arms in heads["scenes"].items():
        for arm,r in arms.items():
            factors = "／".join(f"{r['head_multiplier'][k]:.3f}" for k in ("p50","p95","max"))
            lines.append(mdrow(f"dev{scene_slug(s)}",arm,f"{r['pixels']/r['valid_pixels']:.1%}",
                f"{r['prior']['rmse']:.4f}",f"{r['output']['rmse']:.4f}",f"{r['delta_rmse']:+.4f}",
                factors,f"{r['unattenuated_fraction']:.1%}"))
    for a in ARMS:
        worse = [f"dev{scene_slug(s)}" for s in regressions[a]]
        lines += ["", f"{a} 输出 RMSE 高于 DA3 先验的场景共 {len(worse)}/15。"+"、".join(worse)+"。"]
    lines += ["", f"RMSE 增量最大的是 dev{scene_slug(worst['scene'])} 的 {worst['arm']}。"
              f"先验、输出和关闭前层乘性修正的 RMSE 分别为 {worst['prior']['rmse']:.4f}、"
              f"{worst['output']['rmse']:.4f}、{worst['without_head']['rmse']:.4f} m⁻¹，局部多视角代价仍启用。"
              f"这组比较覆盖 {worst['pixels']/worst['valid_pixels']:.1%} 的有效真值像素。图中白色为共同支持域以外的像素。"
              f" [f030 对照图]({image})", "", "## dev004、dev005 校准核查", "",
              "有效 RGB 对应沿用旧 LK 前后向检查。GT 遮挡是指真值重投影的轴向深度超过目标命中深度 3%。"
              "2 px 核对还要求点在目标帧可见，且 LK 目标与真值重投影相差至多 2 px。"
              "所有带真值的拟合只作归因，额外记录拟合值和留出是否接受。", "",
              "| 场景 | RGB／入拟合／两端有 DA3 深度 | GT 遮挡／可核对 | GT 通过 2 px | 源置信度 p50／<0.1 | GT 基线／平移视差 | 对齐先验相对误差 p50／p95 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for s,r in calibration.items():
        c = r["counts"]
        e = r["track_aligned_da3_source_abs_relative_error"]
        lines.append(mdrow(f"dev{scene_slug(s)}",f"{c['rgb_tracks']}／{c['old_tracks']}／{c['both_da3_valid']}",
                     f"{c['gt_occluded']}／{c['gt_support']}",c["gt_clean"],
                     f"{r['track_source_confidence']['p50']:.3f}／{r['track_confidence_below_point_one']:.1%}",
                     f"{r['gt_baseline_m']['p50']*100:.2f} cm／{r['gt_parallax_px']['p50']:.2f} px",f"{e['p50']:.1%}／{e['p95']:.1%}"))
    lines += ["", "| 场景 | 旧重放／深度单位内 Sim(3)／盲拟合 | 换 DA3 内参 | 仅真值核对后的对应 | 再换源深度 | 换相对位姿 | 同换源深度和相对位姿 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for s,r in calibration.items():
        fit = r["replayed_fits"]
        labels = ("da3_intrinsics","oracle_clean_tracks","oracle_source_depth","oracle_pose","oracle_depth_and_pose")
        lines.append(mdrow(f"dev{scene_slug(s)}", f"{fit['all']['used_scale']:.3f}／{r['oracle_sim3_in_da3_gauge']:.3f}／{r['blind_scale']:.3f}",
                          *(f"{fit[k]['fitted_scale']:.3f}"+("¹" if not fit[k]["accepted"] else "") for k in labels)))
    lines += ["", "¹ 留出拒绝时实际倍率回退到 1。", "",
              "- dev004 的旧倍率为同深度单位 Sim(3) 的 2.26 倍。深度先验 p95/p10 只有 1.023，"
              "说明大多数估计值集中在很窄的范围。保留核对通过的对应后倍率降到 0.512，替换源深度后到 0.425，"
              "单独换相对位姿到 0.340。另换内参会把估计推到 1.478。对应质量、内参和位姿都能移动最优值。",
              "- dev005 的基线更长。2,204 条旧对应中只有 91 条通过可见性和坐标核对，78.0% 的源点置信度低于 0.1。"
              "明显遮挡只占 14/2,178，主要损失来自可见点的目标位置不一致。清理对应后拟合仍偏低并被留出拒绝。"
              "在同一组干净对应上，替换源深度仅把 0.274 改到 0.277，替换相对位姿则到 0.508，贴近同单位 Sim(3) 的 0.513。"
              "旧的单向和新的双向拟合都撞到下界，证据支持低质量对应叠加相对位姿误差。", ""]
    (OUT/"汇总.md").write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("evaluate","calibration","report"))
    args = parser.parse_args()
    {"evaluate":evaluate,"calibration":lambda: audit_two(OUT),"report":report}[args.action]()
