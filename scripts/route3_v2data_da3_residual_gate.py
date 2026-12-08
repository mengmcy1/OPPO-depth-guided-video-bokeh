"""Frozen DA3 residual comparisons and the 5k learned-gate follow-up."""
import argparse
from collections import defaultdict
from datetime import datetime
import fcntl
import json
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import torch

import route3_v2data_prior_metrics as metrics
from route3_v2data_B_batch import sha256, write_json
from route3_v2data_B_inputs import cameras
from route3_v2data_da3_aligned_optics import compare_frames
from route3_v2data_da3_pose_audit import OUT as POSE_AUDIT, PAIR, TARGETS
from route3_v2data_da3_pose_correction import dev_jobs, set_scale
from route3_v2data_da3_scale_diagnostic import analyze, archived_frame, inverse, residual_from_archive, region_span
from route3_v2data_da3_scale_supplement import scene_slug
from route3_v2data_E_labels import stats
from route3_v2data_prior_ablation import DA3_SLOT, adapted, read
from route3_v2data_stage1 import MIX, SEED, train
from route3_v2data_stage1_da3_farhyp import ABLATION, RECORD as PAIR_RECORD, data_for, model, seal_reference_pools
from route3_v2data_stage1_da3_farhyp_eval import checkpoint, load_net
from src.ovg_da3_gate import BCE_WEIGHT, INITIAL_GATE, DA3GateOVGNet, gate_loss


OUT = PAIR.with_name("route3-v2data-da3-residual-gate-2026-12-01")
RECORD = PAIR_RECORD.with_name(OUT.name + ".json")
START = checkpoint(PAIR,"A")
STEPS = 5000
LR = 1e-5
TRIAL = ("A","V1","V2","V3")  # A is V0, with replay verified below.
ARMS = (*TRIAL,"Gate")
REGIONS = ("near_in_focus","far_recoverable")
PRIORITY = {"004","005","006","007","011"}
ARCHIVES = {a: PAIR if a == "A" else OUT for a in (*ARMS,"oracle")}
PROTOCOL = dict(
    source="DA3 A 1b step-030000 EMA. V0 is the unchanged A implementation.",
    frames=list(TARGETS), development_scenes=15, test_scenes=0,
    variants=dict(V0="Existing total residual protection.", V1="Use selected inverse depth directly: keep local multiview result.",
                  V2="Use final inverse depth without protection.",
                  V3="fused + clamp(1 - DA3 confidence, 0.05, 1) * (final - fused)."),
    best_frozen_variant="Highest provided-pose far recoverable P PSNR, then G, then earlier variant order.",
    oracle="Re-fit one GT inverse depth alignment multiplier per scene for that variant on self-estimated DA3 with the previously corrected pose, then re-render far at P and G. Diagnostic only.",
    training=dict(steps=STEPS, seed=SEED, mix=MIX["1b"], ema=.999, adamw_lr=LR,
                  initialization=f"A EMA and constant-{INITIAL_GATE:g} residual gate, fresh optimizer.",
                  schedule="First 5k of the frozen 1b schedule and its original optical pool.",
                  trainable="The 66 gate parameters and all existing Stage 1b trainable parameters.",
                  gate="1x1 on native decoded phi and DA3 slot confidence. Decoder receives gate gradients.",
                  bce_weight=BCE_WEIGHT,
                  target="Detached strict comparison of unprotected final vs fused absolute inverse-depth errors using loader depth1, on finite positive valid GT. R has no supervised gate loss."),
    adoption="EMA Gate P and G far PSNR, raw and scene-aligned inverse RMSE all at least as good as A, and at least two fewer scenes with aligned output RMSE worse than the DA3 prior.",
)


def phased_checkpoint(step):
    return OUT/"training/Gate/1b/checkpoints"/f"step-{step:06d}.pt"


def gate_network(device, initial=START, *, fresh=True):
    state = torch.load(initial,weights_only=True,map_location="cpu")
    net = model(device,network=DA3GateOVGNet)
    missing, extra = net.load_state_dict(dict(state["model"],**state["ema"]),strict=False)
    expected = {k for k in net.state_dict() if k.startswith("encoder.") or fresh and k.startswith("da3_gate.")}
    if extra or set(missing) != expected:
        raise ValueError(f"Unexpected gate initialization keys: {set(missing)^expected}, {extra}")
    return net


def extra_objective(prediction, batch, item, _step):
    proposal = prediction["da3_gate"]
    if item[0] == "R":
        return proposal["logits"].sum()*0, dict(gate_bce_pixels=0,gate_bce=None,gate_target_positive=0)
    labels = batch[1]
    value, support, target = gate_loss(proposal, labels["depth1"], labels["valid"])
    return BCE_WEIGHT*value, dict(gate_bce_pixels=int(support.sum()), gate_bce=float(value.detach()),
                                  gate_target_positive=int((support & target).sum()))


def run_training():
    if not (OUT/"trial.json").is_file():
        raise FileNotFoundError("Frozen variants must finish before fine-tuning")
    root = OUT/"training"
    path = phased_checkpoint(STEPS)
    with (OUT/"training.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        if path.is_file():
            return
        if not (OUT/"geometry-trial/geometry.json").is_file():
            analyze(OUT/"geometry-trial", arms=TRIAL, archives=ARCHIVES)
        inventory = data_for("A")
        pools = seal_reference_pools(OUT,inventory)
        write_json(OUT/"training-config.json",dict(**PROTOCOL,source_sha256=sha256(START),
                   recorded_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
                   optical_reference_pools=pools))
        args = SimpleNamespace(run=root,output=path.parent.parent,phase="1b",branch="same-surface",
                               steps=STEPS,start=None,memory_gib=17,threads=3)
        train(args,f2_version="v1",inventory=inventory,network_factory=gate_network,extra_objective=extra_objective,learning_rate=LR)


def decoded(arm, prediction, inputs):
    if arm in ("A","Gate"):
        return prediction
    depth = prediction["depth_candidates"]
    rho = depth["selected"] if arm == "V1" else depth["final"]
    if arm == "V3":
        fused = depth["fused"]
        ratio = (1-inputs["prior_conf"][:,DA3_SLOT]).clamp(.05,1.)
        rho = fused+ratio*(rho-fused)
    rear = prediction["inverse2"] * (rho / prediction["inverse1"])
    return dict(prediction,inverse1=rho,depth1=rho.reciprocal(),inverse2=rear,depth2=rear.reciprocal())


def job_data(job):
    _,scene,frame,*_ = job
    if not (PAIR/"optical-support"/scene/f"f{frame:03d}.npz").is_file():
        raise FileNotFoundError("Expected frozen shared optical masks")
    data = metrics.area_data(job,PAIR)
    return data,adapted(data[1],data[0],"R5",ABLATION)


def shared_arrays(inputs, data, result):
    _,_,_,ref,valid,*_ = data
    truth = inverse(ref["gt"])
    depth = inputs["prior_depth"][0,DA3_SLOT].cpu().numpy()
    confidence = inputs["prior_conf"][0,DA3_SLOT].cpu().numpy()
    prior = inverse(depth)
    return dict(prior=prior,output=result["inverse1"][0].cpu().numpy(),truth=truth,valid=valid,
                confidence=confidence,
                common=valid & (prior>0) & (confidence>0))


@torch.inference_mode()
def evaluate(arms):
    metrics.gpu_setup(dict(training=dict(max_process_gpu_gib=17)))
    torch.set_num_threads(2)
    trained = arms == ("Gate",)
    net = (gate_network("cuda",phased_checkpoint(STEPS),fresh=False) if trained else load_net(PAIR,"A"))
    net.eval().requires_grad_(False)
    scenes = defaultdict(list)
    for job in dev_jobs():
        scenes[job[1]].append(job)
    receipt_name = "gate-head" if trained else "trial-head"
    reports = {}
    for scene,jobs in scenes.items():
        receipt = OUT/receipt_name/(scene+".json")
        if receipt.is_file():
            reports[scene] = read(receipt)
            continue
        arrays = {a:[] for a in arms}
        for job in jobs:
            data,inputs = job_data(job)
            prediction = net(inputs,protect_residual=True,render_heads=False,return_depth_candidates=not trained)
            frame = job[2]
            for arm in arms:
                result = decoded(arm,prediction,inputs)
                row = shared_arrays(inputs,data,result)
                arrays[arm].append(row)
                dest = archived_frame(arm,scene,frame,archives=ARCHIVES)
                if arm == "A":
                    valid = data[4]
                    old = residual_from_archive(dest,valid,data[5])
                    if not np.allclose((row["output"]-row["truth"])[valid],old[valid],rtol=1e-5,atol=1e-6):
                        raise ValueError(f"V0 differs from archived A at {scene}/f{frame:03d}")
                elif not (dest/"report.json").is_file():
                    metrics.evaluate_job(net,arm,job,OUT,data,prediction=result,panel=False)
            if trained and scene_slug(scene)=="005":
                gate = prediction["da3_gate"]["probability"][0].cpu().numpy()
                metrics.save_npz(OUT/"dev005-gate"/f"f{frame:03d}.npz",gate=gate, **arrays["Gate"][-1],
                                 **data[5])
            print("DA3_RESIDUAL_EVAL", "Gate" if trained else "V0-V3",scene,frame,flush=True)
        reports[scene] = {a:compare_frames(rows,("prior","output")) for a,rows in arrays.items()}
        receipt.parent.mkdir(parents=True,exist_ok=True)
        write_json(receipt,reports[scene])
    write_json(OUT/(receipt_name+".json"),reports)


def optical_tables(arms, *, only_far=False):
    tables = {}
    baseline = defaultdict(dict)
    for job in dev_jobs():
        _,scene,frame,*_ = job
        for row in read(archived_frame("A",scene,frame,archives=ARCHIVES)/"report.json")["rows"]:
            if row["fstop"] == 1.4 and (not only_far or row["region"] == "far_recoverable"):
                baseline[row["focus_mode"],row["region"]][scene,row["case"]] = row
    for arm in arms:
        grouped = defaultdict(dict)
        for _,scene,frame,*_ in dev_jobs():
            for row in read(archived_frame(arm,scene,frame,archives=ARCHIVES)/"report.json")["rows"]:
                if row["fstop"] == 1.4 and (not only_far or row["region"] == "far_recoverable"):
                    grouped[row["focus_mode"],row["region"]][scene,row["case"]] = row
        if set(grouped)!=set(baseline):
            raise ValueError(f"Wrong optical strata for {arm}")
        tables[arm] = {}
        for key, rows in grouped.items():
            control = baseline[key]
            if rows.keys() != control.keys() or any(r["pixels"] != control[k]["pixels"] for k,r in rows.items()):
                raise ValueError(f"Shared scoring mask differs for {arm}/{key}")
            scenes = defaultdict(list)
            for (scene,_),row in rows.items():
                scenes[scene].append(row)
            tables[arm]["/".join(key)] = dict(pooled=metrics.pool(rows.values()),
                         scenes={s:metrics.pool(group) for s,group in scenes.items()})
    return tables


def best_trial(tables):
    return max(TRIAL,key=lambda arm:tuple(tables[arm][f"{m}/far_recoverable"]["pooled"]["psnr"] for m in ("P","G")))


@torch.inference_mode()
def evaluate_oracle(winner):
    net = load_net(PAIR,"A").requires_grad_(False)
    blind = read(POSE_AUDIT/"blind-scales.json")
    jobs = defaultdict(list)
    for job in dev_jobs():
        jobs[job[1]].append(job)
    factors = {}
    for scene, scene_jobs in jobs.items():
        selected,ratios = [],[]
        for job in scene_jobs:
            data,_ = job_data(job)
            item,source,_,ref,valid,*_ = data
            inputs = set_scale(adapted(source,item,"R6",ABLATION),blind[scene]["multiplier"])
            prediction = net(inputs,protect_residual=True,render_heads=False,return_depth_candidates=True)
            result = decoded(winner,prediction,inputs)
            ratios.append(inverse(ref["gt"])[valid]/result["inverse1"][0].cpu().numpy()[valid])
            selected.append((job,data,result))
        factor = float(np.median(np.concatenate(ratios)))
        for job,data,result in selected:
            data = (*data[:6],[r for r in data[6] if r[4]=="far_recoverable"], data[7])
            pred = dict(result,depth1=result["depth1"]/factor,inverse1=result["inverse1"]*factor)
            dest = archived_frame("oracle",scene,job[2],archives=ARCHIVES)
            if not (dest/"report.json").is_file():
                metrics.evaluate_job(net,"oracle",job,OUT,data,prediction=pred,panel=False)
        factors[scene] = factor
        print("DA3_RESIDUAL_ORACLE",winner,scene,flush=True)
    return dict(variant=winner,scene_inverse_factors=factors,optics=optical_tables(("oracle",),only_far=True)["oracle"])


def trial():
    if (OUT/"trial.json").is_file():
        return
    OUT.mkdir(parents=True,exist_ok=True)
    write_json(OUT/"protocol.json",PROTOCOL)
    evaluate(TRIAL)
    optics = optical_tables(TRIAL)
    best = best_trial(optics)
    oracle = evaluate_oracle(best)
    write_json(OUT/"trial.json",dict(optics=optics,oracle=oracle))
    print("FROZEN_BEST",best,{k:v["pooled"]["psnr"] for k,v in oracle["optics"].items()},flush=True)


def worse_scenes(scenes, arm):
    return [s for s,rows in scenes.items() if rows[arm]["output"]["rmse"] > rows[arm]["prior"]["rmse"]]


def training_receipt():
    config = read(OUT/"training-config.json")
    reference = torch.load(START,weights_only=True,map_location="cpu")
    final = torch.load(phased_checkpoint(STEPS),weights_only=True,map_location="cpu")
    if final["step"] != STEPS or reference["batches"][:STEPS] != final["batches"]:
        raise ValueError("Fine-tuning did not follow A's first 5,000 receipt hashes")
    if sha256(START) != config["source_sha256"]:
        raise ValueError("Starting EMA changed")
    progress = read(phased_checkpoint(STEPS).parent.parent/"progress.json")
    with (phased_checkpoint(STEPS).parent.parent/"steps.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream]
    if [x["step"] for x in rows] != list(range(1,STEPS+1)):
        raise ValueError("Missing fine-tuning training receipts")
    supervised = [r for r in rows if r["gate_bce_pixels"] > 0]
    if not supervised or not torch.count_nonzero(final["ema"]["da3_gate.weight"]):
        raise ValueError("The trained EMA gate did not learn")

    def window(values):
        labels = [r for r in values if r["gate_bce"] is not None]
        return dict(mean_gate_bce=float(np.mean([r["gate_bce"] for r in labels])),
                    mean_total=float(np.mean([r["total"] for r in values])))

    return dict(steps=final["step"], batches_match_a_first_5000=True, counts=final["counts"],
                wall_seconds=final["measured_seconds"], peak_cuda_reserved_gib=progress["peak_cuda_reserved"]/2**30,
                supervised_batches=len(supervised), supervised_pixels=sum(r["gate_bce_pixels"] for r in supervised),
                target_positive_fraction=sum(r["gate_target_positive"] for r in supervised)/
                                         sum(r["gate_bce_pixels"] for r in supervised),
                first_500=window(rows[:500]), last_500=window(rows[-500:]),
                checkpoint=phased_checkpoint(STEPS).relative_to(OUT).as_posix(),
                source_sha256=config["source_sha256"],checkpoint_sha256=sha256(phased_checkpoint(STEPS)))


def gate_figure():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    font_manager.fontManager.addfont(font)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
    frames = []
    for frame in TARGETS:
        with np.load(OUT/"dev005-gate"/f"f{frame:03d}.npz") as archive:
            frames.append({k:archive[k] for k in archive.files})
    fig,axes = plt.subplots(3,3,figsize=(12,10),layout="constrained")
    for i,(frame,row) in enumerate(zip(TARGETS,frames,strict=True)):
        for j,(key,label) in enumerate((("gate","门控放行比例"),("confidence","DA3 置信度"))):
            heat = axes[i,j].imshow(row[key],vmin=0,vmax=1,cmap="viridis")
            axes[i,j].set_title(f"f{frame:03d} · {label}")
            axes[i,j].set_axis_off()
        plot = axes[i,2]
        plot.hist(row["gate"][row["valid"]],bins=np.linspace(0.,1.,41),range=(0.,1.),histtype="stepfilled")
        plot.set(xlim=(0,1),xlabel="放行比例",ylabel="像素数",title=f"f{frame:03d} · 有效像素门控直方图")
    fig.colorbar(heat,ax=list(axes[:,:2].ravel()),shrink=.8)
    fig.suptitle("dev005 · 5k EMA 门控")
    image = "dev005-gate.png"
    fig.savefig(OUT/image,dpi=130)
    plt.close(fig)
    zones = {}
    for region in ("valid","rod","gap","normal","boundary"):
        values = np.concatenate([r["gate"][r[region]] for r in frames])
        stats = dict(pixels=int(values.size))
        if values.size:
            stats.update(zip(("p10","p50","p90"),map(float,np.quantile(values,[.1,.5,.9])),strict=True))
        zones[region] = stats
    return dict(image=image,zones=zones)


def mdrow(*values):
    return "| " + " | ".join(str(v) for v in values) + " |"


def priority_geometry(geometry):
    regions = defaultdict(lambda:defaultdict(list))
    for _,scene,frame,unit,_,_ in dev_jobs():
        if scene_slug(scene) not in PRIORITY:
            continue
        K,_ = cameras(unit)
        ref = metrics.reference(unit,scene,frame,K)
        truth = inverse(ref["gt"])
        valid = ref["valid"] & (truth>0)
        masks = metrics.regions(scene,unit,ref,valid)
        for a in ARMS:
            folder = archived_frame(a,scene,frame,archives=ARCHIVES)
            error = residual_from_archive(folder,valid,masks)
            scale = geometry[a]["scenes"][scene]["inverse_multiplier"]
            aligned = (scale*(error+truth).astype(np.float64)-truth).astype(np.float32)
            for mode,values in (("raw",error),("scene_aligned",aligned)):
                for zone,mask in masks.items():
                    regions[scene,a][mode,zone].append(values[mask])
    table = defaultdict(dict)
    for (scene,arm), rows in regions.items():
        frames = geometry[arm]["scenes"][scene]["frames"]
        n = sum(r["valid_pixels"] for r in frames)
        rmse = {m:float(np.sqrt(sum(r["rmse"][m]**2*r["valid_pixels"] for r in frames)/n))
                for m in ("raw","scene_aligned")}
        table[scene][arm] = dict(rmse=rmse, regions={m:{z:stats(rows[m,z]) for z in metrics.REGION_NAMES}
                                for m in rmse})
    return dict(table)


def report():
    training = training_receipt()
    trial_result = read(OUT/"trial.json")
    if not (OUT/"geometry-gate/geometry.json").is_file():
        analyze(OUT/"geometry-gate",arms=("Gate",),archives=ARCHIVES)
    geometry = dict(read(OUT/"geometry-trial/geometry.json"),**read(OUT/"geometry-gate/geometry.json"))
    optics = dict(trial_result["optics"],**optical_tables(("Gate",)))
    scenes = {s:dict(v,**read(OUT/"gate-head.json")[s]) for s,v in read(OUT/"trial-head.json").items()}
    worse = {a:worse_scenes(scenes,a) for a in ARMS}
    depths = {k:geometry["Gate"]["rmse"][k]-geometry["A"]["rmse"][k] for k in ("raw","scene_aligned")}
    far = {k:optics["Gate"][f"{k}/far_recoverable"]["pooled"]["psnr"]-
             optics["A"][f"{k}/far_recoverable"]["pooled"]["psnr"] for k in ("P","G")}
    fewer = len(worse["A"])-len(worse["Gate"])
    passed = dict(far=all(x>=0 for x in far.values()), depth=all(x<=0 for x in depths.values()),
                  worse_scenes=fewer>=2)
    adoption = dict(selected="Gate" if all(passed.values()) else "A", passed=passed,
                    far_delta_db=far, inverse_delta_rmse=depths, fewer_worse_scenes=fewer)
    distribution = gate_figure()
    priority = priority_geometry(geometry)
    result = dict(protocol=PROTOCOL,training=training,geometry={a:{k:v for k,v in g.items() if k!="scenes"}
                  for a,g in geometry.items()},optics=optics,prior_pair_by_scene=scenes,worse_scenes=worse,
                  best_frozen_oracle=trial_result["oracle"],adoption=adoption,dev005_gate=distribution,
                  priority_geometry=priority)
    write_json(RECORD,result)
    write_json(OUT/"summary.json",result)

    arms = {"A":"A＝V0","V1":"V1 局部结果","V2":"V2 不保护","V3":"V3 DA3 置信度","Gate":"Gate 5k EMA"}
    lines = ["# DA3 前层修正与门控微调", "", "## 怎么读", "",
             "全部开发评价使用给定位姿、15 场 × f001/f030/f060，f/1.4 K64、固定可见层和同一 F2。"
             "P 按自身深度对焦，G 固定真值焦距。PSNR 按 SSE 除以三倍像素数合并，值越大越好。",
             "逆深度 RMSE 和各区域绝对误差的单位为 m⁻¹，值越小越好。"
             "逐场景对齐为每场三帧以真值／预测逆深度比的中位数定尺度。"
             "判断输出是否劣于 DA3 时，两者在相同有效像素上各自对齐后比较。",
             "V0 为 A 的原保护。V1 直接用局部搜索的 selected，V2 用无保护的 final。"
             "V3 的放行率为 clamp(1−DA3 置信度, 0.05, 1)。Gate 用 phi 和单路置信度经 1×1 卷积学习。",
             "Oracle 只用于最佳零训练变体的自估位姿诊断。", "", "## 主表", "",
             "| 变体 | 原始 RMSE | 对齐 RMSE | P 近焦 | P 远焦 | G 近焦 | G 远焦 | 输出劣于先验 场／15 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for a in ARMS:
        lines.append(mdrow(arms[a],*(f"{geometry[a]['rmse'][k]:.4f}" for k in ("raw","scene_aligned")),
                     *(f"{optics[a][f'{m}/{r}']['pooled']['psnr']:.2f}" for m in ("P","G") for r in REGIONS),len(worse[a])))
    best = result["best_frozen_oracle"]
    p,g = (best["optics"][f"{m}/far_recoverable"]["pooled"]["psnr"] for m in ("P","G"))
    lines += ["", f"零训练远焦按 P 选中 {arms[best['variant']]}。在修正自估位姿上重新拟合逐场景真值尺度，"
              f"oracle 对齐的 P／G 远焦为 {p:.2f}／{g:.2f} dB。", "",
              "| 变体 | 尺度 | 杆 p50／p95 | 缝 p50／p95 | 普通 p50／p95 | 边界 p50／p95 |",
              "|---|---|---:|---:|---:|---:|"]
    for a in ARMS:
        for mode,label in (("raw","原始"),("scene_aligned","对齐")):
            lines.append(mdrow(arms[a],label,*(region_span(geometry[a]["regions"][mode][r]) for r in metrics.REGION_NAMES)))
    lines += ["", "## 重点场景", "",
              "| 场景 | 变体 | 全有效像素 原始／对齐 RMSE | 先验／输出 对齐 RMSE | 共同有效像素 | P 近／远焦 dB | G 近／远焦 dB |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for s, rows in scenes.items():
        if scene_slug(s) not in PRIORITY:
            continue
        for a,v in rows.items():
            scores = []
            for m in ("P","G"):
                scores.append("／".join(f"{optics[a][f'{m}/{r}']['scenes'][s]['psnr']:.2f}" for r in REGIONS))
            full = "／".join(f"{x:.4f}" for x in priority[s][a]["rmse"].values())
            lines.append(mdrow(f"dev{scene_slug(s)}",arms[a],full,f"{v['prior']['rmse']:.4f}／{v['output']['rmse']:.4f}",
                               f"{v['pixels']/v['valid_pixels']:.1%}",*scores))
    for a in ARMS:
        listing = "、".join(f"dev{scene_slug(s)}" for s in worse[a]) or "无"
        lines.append(f"\n{arms[a]} 输出劣于先验的场景为 {listing}。")
    lines += ["", "## 5k 微调与判读", "",
              f"用时 {training['wall_seconds']/60:.1f} 分钟，峰值 PyTorch 保留显存 {training['peak_cuda_reserved_gib']:.2f} GiB。"
              "批次摘要与 A 的 1b 首 5,000 批逐项一致。门控 BCE 权重 0.1，初始放行率 0.20，AdamW 学习率 1e-5。"
              "R 权重与原 1b 相同，门控 BCE 在有真值前层监督的批次计算。",
              f"Gate 相对 A 的 P／G 远焦差为 {far['P']:+.2f}／{far['G']:+.2f} dB，"
              f"原始／对齐 RMSE 差为 {depths['raw']:+.4f}／{depths['scene_aligned']:+.4f}，"
              f"劣于先验的场景减少 {fewer} 场。"
              f"采用判据要求远焦两口径和两项 RMSE 都不退化，且劣于先验的场景减少至少两场。选定 {arms[adoption['selected']]}。",
              "dev005 的放行率 p10／p50／p90 为 " + "／".join(f"{distribution['zones']['valid'][k]:.3f}"
                                                          for k in ("p10","p50","p90")) + "。",
              f"[dev005 三帧门控分布]({distribution['image']})", ""]
    (OUT/"汇总.md").write_text("\n".join(lines))


def evaluate_learned():
    evaluate(("Gate",))
    report()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("trial","train","evaluate","report"))
    {"trial":trial,"train":run_training,"evaluate":evaluate_learned,"report":report}[parser.parse_args().action]()
