"""Rebuild the small result summaries from the local per-scene archives."""

import json
from pathlib import Path

import cv2
import numpy as np

from route3_ff_query.inputs import DEST as Q
from route3_ff_query.stats import by_scene, compare_sse, experiment, read, video_rows

records = Path("03_实验记录/records")
suffix = "2026-12-20"


def load(n):
    return read(Q / "statistics" / (n + ".json"))


def optional(n):
    p = Q / "statistics" / (n + ".json")
    return read(p) if p.is_file() else None


def clean(obj):
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return round(float(obj), 8)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, Path):
        return str(obj.relative_to(Path.cwd()) if obj.is_absolute() else obj)
    return obj


def record(tag, content, write=False):
    doc = {
        "date": suffix,
        "run": "route3-ff-query-" + tag,
        "base_commit": "7db0757",
        "gpu": "NVIDIA GeForce RTX 5090",
        "code": "scripts/route3_ff_query/",
        "status": "开发验证，保留原来的默认入口和历史基线",
        "archive": Q,
        "report": Q / "汇总.md",
        "scope": "无独立封存测试场景。表中数值来自本地运行或已标明的历史归档。逐帧和逐案例原始记录保留在 outputs。",
        **content,
    }
    text = json.dumps(clean(doc), indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    if len(text.encode()) > 296000:
        text = json.dumps(clean(doc), separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n"
    size = len(text.encode())
    assert size < 300000, (tag, size)
    assert not any(
        s in text for s in (str(Path.home()) + "/", ".token", "token=", "Authorization:", "/mnt/" + "data/")
    )
    path = records / f"route3-ff-query-{tag}-{suffix}.json"
    if write:
        if path.exists():
            if json.loads(path.read_text()) != json.loads(text):
                raise ValueError(f"Existing result differs, will not overwrite {path}")
        else:
            with path.open("x") as f:
                f.write(text)
    print(path, size)


def comparison(k1, arm1, k2, arm2):
    def d(k, a):
        rows = read(Q / "static" / k / "scores.json")["rows"]
        return {s: by_scene(rows, a, s) for s in ("all", "edge", "near", "far", "backing")}

    x, y = d(k1, arm1), d(k2, arm2)
    names = sorted(x["all"])
    assert names == sorted(y["all"]) and len(names) == 30
    return {
        s: compare_sse(np.array([x[s][n] for n in names]), np.array([y[s][n] for n in names])) for s in x
    }


def optics():
    table = load("static")
    if optional("unified"):
        table["union"] = load("unified")
    # Keep the full regional ray breakdown only where it affects interpretation.
    for g, p in table.items():
        for key, row in p["metrics"].items():
            if g not in ("angles", "covariance", "links", "links17", "joint-compare"):
                row.pop("directions", None)
            if row.get("closed") is not None:
                assert row["closed"] == 0, (g, key)
    cache = read(Q / "hold-exact-support.json")
    checks = {str(i): read(Q / "lens" / str(i) / "export.json")["tests"] for i in (91, 203, 285)}
    configs = {}
    for prefix, root, arms in [
        (
            "reader",
            "weights",
            [
                "coherent",
                "coherent17",
                "legacyQ",
                "local_joint",
                "push_joint",
                "uniform",
                "midQ",
                "colorQ",
                "unionQ",
            ],
        ),
        (
            "joint",
            "joint",
            ["spatial", "flat", "planar", "local", "offset", "tangent", "polish", "polar", "slant"],
        ),
    ]:
        for key in arms:
            path = Q / root / key / "config.json"
            if path.is_file():
                configs[prefix + "/" + key] = read(path)
    return {
        "question": "跨帧候选、后层颜色、可学习三维投影分别提供多少增量？",
        "observations": {
            "data": "B v2 training partition only",
            "train": 265,
            "development": 30,
            "sensor_wh": [512, 512],
            "main_frame": 30,
            "extra_frames": [1, 60],
            "frames_query": [1, 11, 50, 60],
            "hypotheses_per_source": 2,
            "lens": ["near f/1.4", "near f/2", "far f/1.4", "far f/2"],
            "evaluation_pupil_samples": 32,
            "angular_label_samples": 16,
        },
        "aggregation": "all 与 edge 合并 4 档 SSE。near 与 far 在 f/1.4 以隐藏且可恢复的像素计。边界采用 9×9 深度边缘扩张及主体形态梯度并集。CI 在同场配对下重采样 10000 次，种子 1220。首尾帧按场景合并。",
        "conclusions": [
            "加入候选和表面修正，远焦可恢复区两种子 +0.927、+1.312 dB。与同容量当前帧候选比较，跨帧增量约 +0.35、+0.34 dB。",
            "同条件独立训练的二维前投在远焦可恢复区接近。高斯轮廓分差为 +0.228、+0.340 dB。",
            "3975 步同步训练时，二维前投相对高斯远焦领先 0.491 dB。",
            "把候选由八份增至十六份，接近后层颜色的覆盖率由 54.67% 提高到 62.43%，远焦可恢复区重训后反而下降 0.114 dB。",
            "斜向协方差未改善结果。增加离轴深度监督减小部分几何误差，成片未随之提高。",
            "六份局部高斯无网络重放四种设置最大误差为零。仅验证目标相机周围的光圈变化。",
        ],
        "known_failures": [
            "初版亚像素二维前投 push_param 在三场针孔核对的最大 RGB 差分别为 38、10、5。push_gated 在零光圈处消除该偏移。",
            "训练中断的未完成检查点均未用于比较。",
            "暗色背景缺失或未见表面仍可能保留前景颜色。",
        ],
        "generic_role": {
            "near": "near recoverable at f1.4",
            "far": "far recoverable at f1.4",
            "backing": "decoded rear RGB at opaque foreground boundary",
            "directions": "K16 ownership projected after foreground transmission, before any photometric attribution",
            "polar": "polish + paired ray moment supervision",
            "slant": "polar with learned cross-covariances",
            "coherent": "four sources and updated two-layer GS",
            "coherent17": "second seed",
            "joint-compare": "spatial=adaptive 3DGS, planar=2D push, offset=2D push with central gate, flat=isotropic disk mean, tangent=axial extent nearly zero",
            "push_joint": "matched 2D push trained in two stages",
            "local_joint": "eight spatial alternatives from current image only",
        },
        "hyperparameters": configs,
        "candidate_availability": {
            "pixels": cache["n"],
            "thresholds_srgb_rmse": [0.02, 0.05, 0.10],
            "choices": cache["summary"],
        },
        "retrieval": read(Q / "retrieval/totals.json"),
        "scene_roundtrip": checks,
        "metrics": table,
        "artifacts": [
            "static/",
            "weights/",
            "joint/",
            "retrieval/",
            "oblique-zero-details.json",
            "lens/lens-verified.html",
            "lens/readout.html",
            "figures/visibility.png",
            "figures/plates.png",
            "analysis/B-scenes.csv",
        ],
    }


def depth_info():
    table = load("sizes")
    q = load("fixed")
    large = load("large")
    return {
        "question": "更换深度先验和目标半径控制，是否带来可迁移收益？",
        "protocol": {
            "clips": 27,
            "frames_per_clip": 11,
            "rgb_wh": [1280, 720],
            "output_wh": [1024, 576],
            "vda_internal_wh": [924, 518],
            "dp2_pad_wh": [1280, 736],
            "dp2_reduced_input_wh": [924, 518],
            "dp2_reduced_pad_wh": [928, 544],
            "da3_processing_wh": [924, 518],
            "native_K": 16,
            "request_K": "computed from nominal synthetic background target and estimated layer separation, clipped to [4,32]",
            "ATB": "W4/O2/D2, shared q,f,K per condition",
            "depth_revision": read(Q / "priors/dpL/profile.json")["model"]["revision"],
            "source": "Apple official local DP2 H+ and newly downloaded S/B/L, window 16 overlap 4, normalized inverse depth. No FoV branch here.",
            "boundary": "±4 original pixels, SSE pooled",
            "primary": "clip-equal PSNR; supports, masks and timing separated",
        },
        "cost": "同一 RTX 5090 上 sequence-00 共 11 帧，预热一次后实测 3 次。包含变换与量化，不含磁盘读入、加载模型和其他网络。不得将其外推为整机推理。",
        "decisions": [
            "固定强度的 27 段保留 VDA。给定半径时 DP2 L 片均 PSNR 提高 3.79 dB，轮廓降低 0.69 dB。",
            "B 内部留出的 H+ 全替换远焦 +0.727 dB，L 为 +0.401 dB。",
            "标尺候选限于其测试条件。同一强度档并不保证各深度模型等效散焦量一致。",
        ],
        "radius_diagnostic": condition_audit(),
        "fixed": q,
        "depth_sizes": table,
        "matched_large": large["fixed"],
        "heldout": {
            "protocol": "512×512, recompute prompt + both depth windows",
            "DP2_H_vs_VDA": comparison("only-dp", "query", "links", "coherent"),
            "DP2_L_vs_VDA": comparison("only-dpL", "query", "links", "coherent"),
        },
        "artifacts": [
            "priors/",
            "fixed/",
            "metrics/fixed/",
            "metrics/sizes/",
            "metrics/large-fixed/",
            "figures/priors.png",
            "analysis/fixed27.csv",
        ],
    }


def condition_audit():
    old = video_rows(["fixed", "sizes", "request"])
    result = {}
    names = sorted(old["vda"])
    assert len(names) == 27
    for sensor in ("vda", "dpS", "dpB", "dpL", "dp", "dp518", "da3", "mix"):
        groups = [
            (
                read(Q / "fixed" / k / (sensor + ".json")),
                read(Q / "fixed" / k / ("request-" + sensor + ".json")),
            )
            for k in names
        ]
        x = np.array([[a["radius"], b["radius"], b["request"], b["k"]] for a, b in groups])
        err = abs(x[:, :2] - x[:, 2:3])
        delta = np.array(
            [old["request-" + sensor][k]["mean"]["PSNR"] - old[sensor][k]["mean"]["PSNR"] for k in names]
        )
        result[sensor] = {
            "averaged_abs_error_px": err.mean(0).tolist(),
            "median_abs_px": np.median(err, axis=0).tolist(),
            "at_lower_setting": int((x[:, 3] == 4).sum()),
            "at_upper_setting": int((x[:, 3] == 32).sum()),
            "pearson_error_reduction_vs_psnr_increase": float(
                np.corrcoef(err[:, 0] - err[:, 1], delta)[0, 1]
            ),
        }
    return result


def video_info():
    extra = load("more")
    broad = {"camera_input": extra["input"], "matched": extra["main"], "projection": extra["all"]}
    for name in ("translation", "pan", "front", "middle"):
        group = extra[name]
        broad[name] = {
            "metrics": {
                key: {"mean": x["mean"], "pooled": x["pooled"]}
                for key, x in group["scores"]["metrics"].items()
            },
            "optical": {key: {"mean": x["mean"]} for key, x in group["pulls"]["metrics"].items()},
        }
    seeds = load("seed")
    auto = optional("automatic")
    matched = load("large")["more"]
    cam = load("camvfx")
    davis = load("davis")
    if optional("davis_auto"):
        davis["automatic"] = load("davis_auto")["automatic"]
    return {
        "question": "普通视频的连续拉焦中，运动 Query 有多少增量？哪些结果能迁移？",
        "data": {
            "flags": "开发对照。原 27、48 段均有参考，DAVIS 仅评价主体与变化。4 个用户关注片段与 DAVIS 重合，不重复计数。",
            "new": read(Q / "materials.json"),
            "old_wh": [1280, 720],
            "new_wh": [1280, 720],
            "scored_wh": [1024, 576],
            "old_count": [27, 11],
            "new_count": [48, 25],
            "new_camera": "8px separation at 720p, near through frame 5 then smooth pull to far at frame 21, physical shutter fraction .55, reference 256 scrambled Sobol samples",
            "split": "Motion supervision uses simulated shutter mixtures from training-only foregrounds/backgrounds. No proxy or evaluation clips used for weight training.",
            "real": {
                "davis": [50, 25],
                "davis_wh": [[46, 1920, 1080], [4, 1600, 900]],
                "inspection_wh": [1280, 720],
                "inspection_frames": {"swan": 50, "goat": 33, "libby": 33, "dog": 60},
            },
            "external": {
                "dataset": "CamVFX-4D",
                "cases": ["plant", "cat"],
                "views": [0, 16, 33],
                "frames": 13,
                "wh": [512, 512],
                "f_stop": 0.5,
            },
        },
        "metrics": "PSNR, SSIM, RM, LPIPS-Squeeze and FD on uncompressed RGB. Clip mean vs pooled SSE reported separately. Pull ablation edge ±8 on 720p. In the full metric suite boundary is ±4 on 720p.",
        "controls": {
            "auto": "original rack model, no new Query",
            "mv": "motion Query + 3DGS",
            "mv:push": "freeze learned representation and replace rendering with 2D push",
            "mvbilinear:push": "matched 2D trained from scratch",
            "mvequal-uniform": "reader retrained with uniform weights",
            "light": "linear-light ordered model on estimated 2–5 planes",
            "48_primary": "One foreground point from the constructed first silhouette simulates a user click. SAM and predicted depths determine controls. ATB receives the same q, focus and strength. Predicted masks are additionally available to the proposed method.",
            "automatic": "first-frame selection from unlabelled RGB, DINOv2 and relative motion",
            "legacy": "DAVIS supplied VDA/command, centre and focus prompt",
            "guided": "DAVIS supplied VDA/command with motion-guided prompt",
            "trackedQ": "motion-trained Query in the same supplied conditions",
        },
        "training_metadata": {
            k: read(Q / "moving" / k / "config.json") for k in ("motion", "equal", "bilinear")
        },
        "observations": [
            "48 段片均 PSNR 对 ATB +2.720 dB，运动 Query 本身对原版 +0.064，±8 px 轮廓片均 +0.637。",
            "多帧颜色错位会降分，普通投影和均权读取是必要的强对照。",
            "在 DAVIS 50 段上，新选点对 VDA 和 DP2 H+ 均命中 47 段。首帧落点不等于整段轮廓质量。",
            "四段原始运动 Query 的对齐边缘变化均略高于原拉焦版，不直接切换默认。",
        ],
        "rack27": load("rack"),
        "more48": broad,
        "large_prior48": matched,
        "seed": seeds,
        "real_video": davis,
        "camvfx": cam,
        "auto48": auto,
        "temporal": optional("consensus"),
        "scene_replay": read(Q / "verify/scene-test/parity.json"),
        "artifacts": [
            "real-rack/diagnostics.json",
            "real.mp4",
            "paired.mp4",
            "review/index.html",
            "review/lite.html",
            "figures/attention-regions.png",
            "figures/subject.png",
            "analysis/focus-pulls.csv",
            "analysis/motion48.csv",
            "analysis/DAVIS-50.csv",
        ],
    }


def proxy_info():
    data = load("proxy")
    m = read(Q / "materials.json")
    answers = {}
    for title in ("fvd", "vfid", "torchmetrics"):
        answers[title] = read(Q / f"proxy/author/{title}.json")["values"]
    special = {}
    for j in (54, 68, 106):
        target = read(Q / f"proxy/regional/controlled/repro_{j:03}.json")
        special[j] = {k: x["psnr"]["full"] for k, x in target["scores"].items()}
    return {
        "question": "给定精确离散视差时，多层 Query 是否优于既有对照？",
        "data": {
            "dataset": "Any-to-Bokeh / MPIB-public proxy",
            "resolution_wh": [1024, 576],
            "clips": 200,
            "frames": 5000,
            "disparity": "PNG8 levels, no per-scene rescaling. K and focus provided.",
            "color_space": "sRGB",
            "prior_contact": "4+16 clips in prior trials, previous central-frame audit on remaining 180. This is a full development comparison, not a blind test.",
            "prior_materials": m["asset_counts"],
            "asset_id_overlap": m["overlap"],
            "K": m["proxy_K"],
        },
        "configs": {
            name: read(Q / "proxy/weights" / name / "config.json")
            for name in ("ordered", "planar", "native", "even", "light", "lightPull", "lightStill")
        },
        "controls": {
            "ordered": "LayerQuery, full temporal retrieval and bounded Gaussian projection",
            "native": "same architecture retrained with observation retrieval disabled",
            "even": "retrained with uniform observation weights",
            "planar": "retrained with bilinear reverse sampling",
            "ordered:preserve": "post-hoc constraint on transmission preserving deeper colours",
        },
        "controlled": [
            "相对独立关闭邻帧的重训模型，跨帧 Query 片均提高 1.242 dB。",
            "独立训练的二维反采样 46.377 dB，在 184/200 段高于高斯。",
            "事后增加的保留后层颜色约束提升至 45.621 dB，未用于原主表。",
        ],
        "headline": "45.4593 dB，197/200 段高于历史 ATB 的 39.7116 dB。仅适用于给定离散视差的条件。另列普通二维渲染及单独重训的结果。",
        "regional": "A five-pixel-square morphological gradient on provided disparities defines the boundary. Aggregate by summed SSE. Primary full-frame quality averages the 200 clip metrics.",
        "registered_baseline": "03_实验记录/历史阶段记录/Benchmark与Baseline统一评价协议.md #Table 1. Keep ATB W8 archive separate from W4 timing.",
        "reference_metrics": answers,
        "metrics": data,
        "posthoc_examples": special,
        "artifacts": [
            "proxy/author/",
            "proxy/regional/",
            "metrics/proxy/",
            "figures/proxy.png",
            "failure.mp4",
            "analysis/proxy200.csv",
            "analysis/proxy200-controls.csv",
        ],
    }


def efficiency():
    time = {}
    for arm in ("ordered", "planar", "atb4"):
        t = read(Q / "profile" / arm / "results.json")
        assert t["mean"]["n"] == 20
        time[arm] = t
    real = {}
    for arm in ("auto", "mv", "mv-reuse", "mv-compact", "ATB-vda"):
        s = read(Q / "profile" / "motion" / (arm + ".json"))
        real[arm] = {k: v for k, v in s.items() if k != "measurements"}
        real[arm]["max_rgb8"] = max(x["max_byte"] for x in s["measurements"])
    return {
        "question": "同一张 5090，给定输入之后，需要多少时间与显存？",
        "sensors": "See depth record for isolated prior timings.",
        "protocol": "configs/efficiency-track-a.json 4×25, 1 warmup and 5 repeats per clip. ATB this round W4/O2/D2. Paired input resolution 1024×576. Core plus complete given-input timing. No replacement of previous official results. GFLOPs for rasterization unmeasured.",
        "timing25": time,
        "notes": [
            "The previous run stopped during ATB loading. All three 4x25 timings were repeated on a single RTX 5090 after restart; previous readings are in profile-before-restart.",
            "ATB motion evaluation resets the global RNG to 0 per clip, as in atb.py. Keeping only the per-chunk generator fixed gave a 1-grey-level mismatch after warmup and that run was excluded.",
            "mv-reuse retains the reciprocal direction of each RAFT pair within the original 12-frame span. 60 calls instead of 100 at 25 frames. Peak 16 pending CPU pairs, each 2x576x1024x2 float32.",
            "mv-compact uses the same reciprocal fields, skips the unused direct slot and forms the two required slots in a four-worker CPU pool. All 3 repetition outputs are verified against the same 25-frame motion reference.",
            "Cold-start times use separate OS processes and include loading, video I/O and automatic controls as applicable. Samples are not directly comparable to given-input times.",
        ],
        "motion25": {
            "settings": "take-00 1280×720 → 1024×576, 25 frames, precomputed VDA/SAM/focus. RAFT included for mv, one warm-up and three repeats",
            "arms": real,
        },
        "artifacts": ["profile/", "profile/motion/", "analysis/cost.csv"],
    }


def camera_choices():
    d = load("davis_cluster")["cluster"]
    matched = read(Q / "subject-spread/matched.json")
    return {
        "question": "真实输入能否恢复整物体而非局部，并减轻跨窗口尺度突变？",
        "status_of_trials": "多点提示和尺度保护方法为检查本批现象后增加的开发验证，未切换默认。仅在给定半径或 8px 运动拉焦时讨论相应比较。",
        "conditions": {
            "automatic": "首帧 DINOv2-S/14 语义 + VDA 预测视差 + 前七帧的相对运动，生成一个正点。",
            "cluster": "保留最高点，从半峰连通区再取至多两点，一起交给 SAM 2.1 跟踪。与总体流程共用首帧，不使用标注点。",
            "guard": "判定 25 帧多点相对单点的全段包含比例，小于 50% 或多点丢失更多帧时保留单点。DAVIS 和 48 的最终成片取自相应已运行分支。",
            "risk": "在 1280×720 按主体近焦算 |CoC|，平均时在预测掩码中向内 4px，DP2 L 超过 1px 时整个片段回退到 VDA；另一版本取预测风险较低者。所有对比共用所选前端和控制。48 段风险检查基于给定一个正点。",
            "scale": "DP2 L 原两段 16 帧窗口共计 25 帧。对第 10 至 16 帧同一像素的逆深度比取中位数，统一缩放第二窗，再按官方第 13 至 16 帧过渡。未检查长序列累计漂移。",
            "tracking_evaluation": "DAVIS 50 片×25，原始素材 1920×1080 或 1600×900，跟踪 1280×720，IoU 在 1024×576。合成 48 段×25，IoU 在 1280×720，成片在 1024×576。",
            "cluster_model_DAVIS": "原固定跟焦版，重估 VDA 和焦点，automatic 与 cluster 的差别限于提示点。",
            "cluster_model_48": "连续移焦，VDA，原拉焦版及运动 Query。单点和多点均从输入视频选取。",
        },
        "decisions": [
            "自动多点能减少只分到局部的问题，若扩张到无关部位也可能丢掉原主体。",
            "主体尺度回退在 48 段拉焦上有用，但两组 27 段不如各自最佳单一前端。",
            "take-19 先后窗口的估计不一致。take-46 第一帧就存在层次颠倒，窗口对齐没有解决这一问题。",
        ],
        "DAVIS": {"multiple": d, "IoU": load("guard-davis")},
        "motion48": {"IoU": load("guard-more"), "quality": load("multiple")},
        "scale_diagnostic": load("window"),
        "depth_fallback": read(Q / "subject-spread/stats.json"),
        "fallback_with_replayed_controls": matched,
        "artifacts": [
            "davis/metrics/",
            "guard-more.json",
            "guard-davis.json",
            "figures/multi.png",
            "figures/window.png",
            "figures/front.png",
            "subject-spread/",
            "more/",
            "analysis/automatic.csv",
            "analysis/scale.csv",
        ],
    }


def angle_info():
    return {
        "question": "光圈引起的方向变化本身是否有效？其效应是否依赖跨帧 Query？",
        "conditions": {
            "scene": "B v2 training partition, development only. 265 train, 30 withheld development scenes, 6 predefined thin-structure cases.",
            "pupil": "Antipodal K32, near/far f/1.4 and f/2. Planar fallback and premultiplied compositing unchanged.",
            "seeds": [1217, 17],
            "models": "two-stage original and measured candidate reader",
            "all_centre": 30,
            "thin_centre": 6,
            "all_end_frames": 60,
            "no_query": {"centre_frames": 30, "endpoint_frames": 12},
            "metrics": "Sum SSE over all observations of a scene, then aggregate with corresponding element counts. Percentile 95% intervals use matched-scene resampling. Deltas always native minus intervention.",
            "scope": "组别源自资产。细结构分组的关注点来自复盘，不是未见材料。端点只复核时间位置。",
        },
        "meaning": {
            "original": "Local 3DGS. Displaced cameras project each fixed 3D covariance.",
            "parallel": "Numerical audit. Recreate the axial projected covariance sigma² pp^T in a tangent plane using the current pupil sample p. Perfect arithmetic would reproduce native projection in the local camera model.",
            "perpendicular": "Rotate only the extra projected covariance by 90 degrees. Same trace for each ray.",
            "round": "Replace the axial contribution by equal variance on both axes, preserving the trace for each ray.",
            "disk_mean": "Use the theoretical mean variance of a uniform disk at a fixed aperture, identical at every sample.",
            "front_only": "Use round in the front layer only. Rear unchanged.",
            "rear_only": "Use round in the rear layer only. Front unchanged.",
            "control": "Per-sample edits change the projected covariance. They are diagnostic and not a fixed camera-independent representation.",
            "interaction": "Effect of native relative to round for the Query model minus the corresponding effect for the no-reader model in dB.",
        },
        "all_subgroups": load("surface_groups"),
        "single_time": load("orientation"),
        "transfer": load("angle-time"),
        "cross": load("orientation-query"),
        "outcome": [
            "六个细结构场景近焦轮廓上，保留三维方向比保持每条光线扩散总量的圆形对照高 0.342 和 0.370 dB。六场首尾帧同场汇总 0.387 和 0.409 dB。",
            "只更改前层时有大部分变化。无 Query 的基座也有相近的方向响应。",
            "30 场近焦轮廓合并仅高 0.029、0.041 dB，不能外推为全视频优势。",
        ],
        "artifacts": [
            "static/orientation/",
            "static/orientation-time/",
            "static/orientation-time/without/",
            "analysis/angular.csv",
            "figures/directions.png",
        ],
    }


def author_rav(decode=2):
    from route3_ff_query.stats import video_rows, video_summary

    v = video_rows(["proxy"])
    all_r = video_rows([f"rav{decode}"])
    method = "rav-d" + str(decode)
    keys = read(Path("configs/efficiency-track-a.json"))["scenes"]
    assert set(keys) == set(all_r[method])
    summary = video_summary({**v, **all_r}, select=keys, comparisons=[])
    meta = {name: read(Q / f"proxy/renders/{name}/{method}.json") for name in keys}
    rows = {
        name: {"K": meta[name]["coc"], **{a: e[name]["mean"] for a, e in {**v, **all_r}.items()}}
        for name in keys
    }
    return {
        "scope": "Refocusing Any Video, official VBR only, given q,z, nominal K, 4×25 frames; not the whole 200 or blind deblurring.",
        "partner": method,
        "metrics": summary["metrics"],
        "runs": meta,
        "per_clip": rows,
    }


def score_profile():
    root = Q.parent / "any2bokeh-mpib-public-proxy-200-20260928/clips"
    keys = read(Path("configs/efficiency-track-a.json"))["scenes"]
    items = {}
    for name in keys:
        src = root / name

        def get(folder, src=src):
            return np.stack([cv2.imread(str(src / f"{folder}/{j:05}.png"))[:, :, ::-1] for j in range(25)])

        ref = get("gt_mpib_public_srgb")
        legacy = get("pred_any2bokeh")
        scores = {}
        for method in ("ordered", "planar", "atb4", "legacy"):
            pred = (
                legacy
                if method == "legacy"
                else np.load(Q / "profile" / method / (name + ".npy"), mmap_mode="r")
            )
            err = (pred.astype("f") - ref) / 255
            scores[method] = {
                "PSNR": -10 * np.log10(np.mean(np.square(err), dtype="d")),
                "RM": float(abs(np.diff(err, axis=0)).mean(dtype="d")),
            }
            if method == "atb4":
                scores[method]["mae_vs_archive"] = float(np.mean(abs(pred.astype("f") - legacy)))
        items[name] = scores
    return {
        "cases": items,
        "averages": {
            k: {m: float(np.mean([v[k][m] for v in items.values()])) for m in scores[k]} for k in scores
        },
    }


def cold_measured():
    wall = {}
    for p in sorted((Q / "verify").glob("*/wall.json")):
        v = read(p)
        r = read(p.with_name("run.json"))
        wall[p.parent.name] = {
            **v,
            "headline": "fresh process, one sample, includes CPU encoding + I/O. Not the warm protocol.",
            **{
                k: r.get(k)
                for k in (
                    "input_seconds",
                    "elapsed",
                    "peak_allocated_gib",
                    "peak_reserved_gib",
                    "misses",
                    "auto_strategy",
                    "prior",
                    "foreground_mae_px",
                )
            },
        }
    return wall


def efficiency_all():
    return {**efficiency(), "warmup_quality": score_profile(), "raw_single_runs": cold_measured()}


def correspondence_info():
    a = load("identity")
    b = load("identity-plane")
    assert a["all"]["counts"]["visible"] == b["all"]["counts"]["visible"]
    from .stats import paired

    pairs = [
        (read(p), read(Q / "identity-plane" / p.name))
        for p in sorted((Q / "identity").glob("training-*.json"))
    ]
    assert len(pairs) == 30
    changes = {}
    for key in ["color", "two", "color_and_two"]:
        old, new = [np.array([pair[i]["availability"][key] for pair in pairs]) for i in (0, 1)]
        count = np.array([r["n"] for r, _ in pairs])
        take = np.array([r["name"][9:12] != "224" for r, _ in pairs])
        changes[key] = {
            "paired_pp": paired(100 * new / count, 100 * old / count, bootstrap=True),
            "excluding_224": {
                "n": int(count[take].sum()),
                "old_hits": int(old[take].sum()),
                "new_hits": int(new[take].sum()),
            },
            "new_minus_old": int(sum(new - old)),
            "change_224": int((new - old)[~take].sum()),
            "old_scene_median": np.median(old / count),
            "new_scene_median": np.median(new / count),
        }
    methods = ["coherent", "coherent17"]
    folder = "geometric-vote"
    rows = read(Q / "static" / folder / "scores.json")["rows"]
    render = experiment(folder)
    deltas = {}
    for k, old in zip(methods, ["links", "links17"], strict=True):
        orig = read(Q / "static" / old / "scores.json")["summary"][k]
        repeated = render["metrics"][k]
        for region, prior in orig.items():
            np.testing.assert_allclose(repeated[region], prior, atol=1e-4, rtol=1e-7)
        for left, right in [
            (":set_plane", ""),
            (":trust_two", ":set_plane"),
            (":trust_color", ":set_plane"),
            (":trust_two", ":trust_color"),
        ]:
            d = comparison(folder, k + left, folder, k + right)
            d["without_224"] = {}
            for region in ["far", "edge", "backing"]:
                u, v = [by_scene(rows, k + ending, region) for ending in [left, right]]
                test = [name for name in u if name[9:12] != "224"]
                assert len(test) == 29
                s = compare_sse(np.array([u[name] for name in test]), np.array([v[name] for name in test]))
                d["without_224"][region] = s
            deltas[f"{k}{left} minus {k}{right}"] = d
    return {
        "question": "颜色接近的观测是否来自正确的遮挡表面？改变位置假设或仅重配颜色，是否改善成片？",
        "setup": {
            "sources": [1, 11, 50, 60],
            "pixel_unit": "512×512, f030, full target-camera mask shared with retrieval diagnostics. Mask contains 402731 opaque foreground pixels covering a farther, valid surface near a boundary.",
            "geometry": "Static B, project peeled axial depth with K/c2w at half-pixel centres. Source GT centre and nearest centre to sampled UV must see the peeled object, both within 1% depth of the projected point. UV distance to target reprojection <=2 px, also report 1 and 4. Pixel may have a hit in more than one view.",
            "color": "Display RGB RMSE <0.05 relative to peeled colour. A usable slot must be valid and differ from the centre pixel. Bilinear RGB, nearest categorical label.",
            "baseline": "Same 4x2 byte-exact sensor packets; CPU replay of frozen readers for counting, CUDA rendering for the image comparison. Top colour hits differ in summed absolute counts by 5 per seed from CUDA.",
            "view_diagnostic": "Other frames and labelled poses only for evaluation and training targets. Never used for hypotheses, slot selection or inference.",
            "plane": "Fit one background homography to forward flow. Step 5 support grid, geometric and photometric quality>=0.35, far half of reliable non-subject points. RANSAC 1px. Keep local slot and switch global only for stable fits.",
            "changed_sources": sum(v > 0 for _, r in pairs for v in r["changed_global_samples_per_source"]),
            "auxiliary": "Two independently trained matched pointwise networks, 265 training scenes, seed 1220. Reweight only for RGB by (0.05 + 0.95*p); preserve query mass, fallback, depth, alpha and covariances. Compare unchanged and plane-only with geometry or colour supervision. No new proposal enters original weights.",
            "two_readers": "1217 and 17 frozen two-stage Query, auxiliary models shared. At each pixel track highest-weight source when the original reader selects a source over fallback. Also sum conditional RGB weights times the original backing blend coefficient. This is not final ray visibility.",
            "limitation": "Inspecting the current 30 held-out development scenes motivated this experiment. No test split. One surface at the pinhole does not describe all rays through the aperture.",
        },
        "original": a,
        "plane": b,
        "candidate_changes": changes,
        "train": {k: read(Q / "trust" / k / "train.json") for k in ("color", "two")},
        "reweight": load("trust"),
        "render": render,
        "effects": deltas,
        "observations": [
            "同色不能直接当作来自同一位置。四来源可见 55.30%，十二来源可见 58.48%。",
            "只替换全局采样假设，2 像素命中比例由 41.52% 升至 44.61%，增量集中于 224。",
            "位置监督提高正确候选在加权颜色中的份额，但没有提高第一名命中率。",
            "背景单应性对远焦可恢复区的提高仅 0.019 / 0.021 dB，去掉 224 后为 -0.001 / -0.003 dB。暂不替代原方案。",
        ],
        "artifacts": [
            "identity/",
            "identity-plane/",
            "trust/",
            "static/geometric-vote/",
            "figures/identity-map.png",
            "analysis/identity.csv",
            "analysis/votes.csv",
            "analysis/value-render.csv",
        ],
    }


def supplementary_flow():
    from .stats import paired, with_extra_flow

    rows = with_extra_flow(video_rows(["more", "semantic", "clustered"]))
    arms = [
        "auto-mix",
        "auto",
        "rgb-vda-rack",
        "cluster-vda-rack",
        "rgb-vda-query",
        "cluster-vda-query",
        "mv",
        "ATB-vda",
    ]
    scores = {k: [v[code]["mean"]["FD"] for code in sorted(v)] for k, v in rows.items() if k in arms}
    if not all(len(scores[k]) == 48 for k in arms):
        raise ValueError("Missing full-clip FD")
    pairs = [
        ("cluster-vda-rack", "rgb-vda-rack"),
        ("cluster-vda-query", "rgb-vda-query"),
        ("cluster-vda-query", "cluster-vda-rack"),
        ("rgb-vda-query", "rgb-vda-rack"),
        ("auto-mix", "auto"),
        ("mv", "auto"),
        ("mv", "ATB-vda"),
    ]
    return {
        "question": "48 段辅助对照的光流差是否与主表质量指标的方向一致？",
        "condition": "1280×720 in, 1024×576 out. Same RAFT-Large C_T_SKHT_V2 transforms, pairwise RGB8 reference + result, adjacent-frame flow difference, 24 pairs/clip. Lower is better.",
        "scope": "Supplemental measurements only. No change to predictions, scoring regions, PSNR or already archived FD. Full-frame MSE checked for each new condition. Give a positive foreground point for auto, auto-mix, mv and ATB-vda. rgb-vda and cluster-vda infer points from RGB.",
        "completed_arms": ["auto-mix", "rgb-vda-rack", "cluster-vda-rack"],
        "metrics": {
            k: {"n": len(v), "mean": np.mean(v), "median": np.median(v)} for k, v in scores.items()
        },
        "differences": {a + " minus " + b: paired(scores[a], scores[b], bootstrap=True) for a, b in pairs},
        "artifacts": ["extra-flow/", "analysis/motion48.csv"],
    }


def pupil_info():
    source = load("pupil")
    for name in ("all", "thin"):
        item = source[name]
        for tag in ("near", "far", "middle"):
            if "middle" == tag:
                assert "recoverable" not in item["counts"][tag]
            item["pair"][tag] = {
                key: row
                for key, row in item["pair"][tag].items()
                if any(
                    keyword in key
                    for keyword in [
                        " minus base",
                        "minus local",
                        "minus push",
                        "-round",
                        "joint-spatial minus joint-planar",
                    ]
                )
            }
    return {
        "question": "独立渲染光圈两侧时，跨帧查询和沿视线的高斯厚度分别有什么作用？",
        "protocol": {
            "partition": "B training part only, same 30 held-out scenes as optics, f030. 6 thin structure scenes. No new scene or new network training.",
            "sensor": [512, 512],
            "lens": "16 opposite-paired K16 positions. Independent Blender Cycles virtual cameras shifted physically in aperture, clipped per view in scene-linear RGB. Equal half-pupil groups by horizontal sign. Endpoint labels from original K16 only.",
            "conditions": "Near and far f/1.4 plus midpoint in reciprocal depth with f/1.0. The latter setting was absent from network training. Original nominal commands set the virtual camera only. No GT depth or poses enter prediction.",
            "scores": "All and edge in display-space PSNR. halves pools 2 independently integrated parts. individual pools separate shifted cameras. response is linear-light MSE of signed right-minus-left residual. Differential, coverage and binary order entries are raw mean squared errors. Positive paired gain = 10 log10(SSE_control/SSE_model). Paired scene bootstrap, 10000 draws. Camera outputs are not independent scene samples.",
            "scope": "Thin-structure focus follows a post-hoc finding. 16 ray test distinct from main K32 / archival K64. Visibility uses binary centre labels; camera-colour reference integrates over the pixel. Physical dual-pixel sensor effects not modeled.",
        },
        "measurements": source,
        "prior_effects": load("prior-effects"),
        "prior_protocol": "K32 full aperture. Replace the depth prior and regenerate the corresponding segmentation prompts for the same scenes. Per prior, compare the query to its original head, the equal-capacity current-frame reader, a separately trained 2D push, and the protected variant. Two seeds, no retraining on DP2. The far and near masks use observed disocclusion per pixel, not individual K16 ray scores.",
        "locations": {"original": load("ray-identity"), "plane": load("ray-identity-plane")},
        "location_protocol": "Seed 1217 only. K16 actual known, disoccluded, recoverable rays classified as background, mapped back to the nearest cell on the pinhole sensor. Both the source reprojection and cell sample must see the right object, depth error <=1%, donor XY <=2px. Test predicted rear Gaussian centre at <=2 px too. CPU ranking vs GPU exposure are separate. Weight is T times interpolated source mixture, not the probability of a correct RGB. The ideal free background bound projects each independent ray colour into [F,F+T] and is not a method output.",
        "artifact_root": "pupil/",
        "artifacts": [
            "pupil/cycles",
            "pupil/scores",
            "pupil/ray-identity",
            "pupil/ray-identity-plane",
            "analysis/pupil.csv",
            "analysis/pupil-calibration.csv",
            "analysis/prior-effects.csv",
            "analysis/ray-location.csv",
            "analysis/ray-location-plane.csv",
            "review/pupil.html",
            "lens/experiment.html",
            "lens/detail.html",
        ],
    }


def automated_info():
    ref = load("auto-shared")
    timing = read(Q / "paired-start/verified.json")
    assert len(timing) == 8 and all(
        r["frames_checked"] == 25 and r["focus_exact"] and r["track_exact"] for r in timing
    )
    return {
        "question": "完全移除首帧点后，在相同的预测控制下，Query、原拉焦和 ATB 差多少？",
        "setup": {
            "clips": 48,
            "frames_each": 25,
            "input_wh": [1280, 720],
            "output_wh": [1024, 576],
            "camera": "Near-to-far frames 5-21, nominal subject separation 8 input px, K=16. No scene-supplied target point. Recompute DINOv2-S and motion guided SAM2.1 prompts from the given video for each prior (VDA / DP2 L).",
            "comparison": "Within each front end, identical predicted guided disparity, focus curve and K. ATB W4/O2/D2, seed 0. The two project methods also consume a predicted track. VDA multi-point outputs reused. L rerendered with compact bidirectional motion and checked in direct runs.",
            "metrics": "Clip-equal means, per-clip paired deltas in dB and bootstrap CI. Region PSNR from summed SSE. Scoring masks use simulated labels only after prediction. The 48 inputs also contributed to exploratory decisions and are not a blind test.",
            "timing": "Independent raw PNG CLI startup on take-00 and take-19, one call per method, includes DINO, segmentation, prior, adapters, encoding, child processes. ATB uses additional PNG handoff. Device memory via nvidia-smi, 200 ms sample. No warm-up. Verification after timer.",
        },
        "scores": ref,
        "startup": timing,
        "effective_radius": {"initial_point": load("radius-given"), "automatic": load("radius-auto")},
        "independent_chart": load("aperture-chart"),
        "radius_protocol": "Interior texture responses on frames 3,13,23 at 1024x576. Match RGB and local contrast templates on a 0.4 px step. Reference geometry is used to score, never to set per-clip parameters. Auxiliary ATB calibration picks a single K from an independent two-plane chart, then evaluates the 48 clips with VDA and a supplied first point. The K=16 comparisons remain unchanged. This texture response is not a full optical PSF measurement.",
        "artifacts": [
            "statistics/auto-shared.json",
            "analysis/automatic-matched.csv",
            "analysis/automatic-sse.csv",
            "figures/lens-difference.png",
            "analysis/paired-cold.csv",
            "analysis/radius-given.csv",
            "analysis/radius-auto.csv",
            "analysis/ATB-calibration.csv",
            "review/automatic-match.html",
            "review/calibrated.html",
            "paired-start/",
        ],
    }


def real_matched():
    d = load("davis-matched")
    assert len(d["clips"]) == 4
    return {
        "question": "去掉给定焦点，使用相同的自动跟焦控制时，实拍主体、轮廓和背景纹理保留如何？",
        "controls": {
            "input": "Four preselected DAVIS 2016 examples, 25 frames each, native dimensions as in the DAVIS archive. All methods use the original RGB frames, with method-specific resize and 1024x576 output.",
            "depth": "VDA from 1280x720, no test mask or supplied focus. Shared 8-bit disparity and focus trajectory from the same predicted masks after the frozen automatic multiple-point fallback. K16.",
            "methods": "fixed reuses the guarded fixed-focus archive, autoRack uses the exposure layers before motion correction. autoQuery and autoPush project the same motion Query scene with GS or an inference-only 2D control. autoATB uses the W4/O2/D2 configuration and seed zero.",
            "units": "Per-clip mean. Public MP4 VEPI at 20 fps and original PNG VEPI. Temporal change uses 8-bit luma after compensation by optical flow on input. Texture relative to input from mean absolute 3x3 high-pass. True foreground mask used only for evaluation. Interior >4 px, exterior >20 px, boundary +/-4 px.",
            "scope": "No reference bokeh. No PSNR interpretation. Texture retention and residual changes are complementary diagnostics. Foreground selection was developed on these clips, no held-out claim.",
        },
        "results": d,
        "replay": load("real-lens"),
        "replay_scope": "Frame 13 of four DAVIS clips. Store the automatic scene once, verify source at radius zero and match the original output at the tracked focus. Independently re-render 17 focus steps x 3 apertures from this single NPZ file. User-controlled preview only, no extra samples or bokeh references.",
        "artifacts": [
            "lens/natural.html",
            "lens/real/",
            "davis/renders/",
            "davis/metrics/",
            "statistics/davis-matched.json",
            "review/real-matched.html",
            "analysis/davis-matched.csv",
        ],
    }


def occlusion_info():
    still = load("occlusion-B")
    motion = load("occlusion-motion")

    def compact(x, keep):
        measures = {}
        for arm in ("off", "on"):
            arm_stats = {}
            for key in keep:
                r = x["scores"][arm][key]
                v = {n: r[n] for n in ("mass", "n", "psnr", "ssim", "mae255", "sse") if n in r}
                if arm == "on":
                    v.update({n: r[n] for n in ("drop_percent", "added_percent", "gain") if n in r})
                arm_stats[key] = v
            measures[arm] = arm_stats
        return {
            "groups": measures,
            "weighted_against": {k: s.get("weighted") for k, s in x["on_minus"].items()},
        }

    b = {}
    for f in ("near", "far"):
        b[f] = {"counts": still[f]["counts"]}
        for seed in ("1217", "17"):
            d = still[f][seed]
            b[f][seed] = {
                **compact(d, d["scores"]["off"].keys()),
                "K16_symmetric_attribution": d["allocation"],
                "ray": {k: d["ray"][k] for k in ("off", "on")},
            }
    video = {
        k: {
            z: compact(
                v,
                [
                    "full",
                    "ob",
                    "weighted",
                    "unobserved",
                    "ob_disabled",
                    "above_1_of_16",
                    "hidden",
                    "above_half",
                    "quarter_to_half",
                    "at_most_quarter",
                ]
                if z == "overall"
                else ["weighted"],
            )
            for z, v in table.items()
        }
        for k, table in motion.items()
    }
    return {
        "question": "在同一高斯投影下开关 Query，哪些可见性区域受益？",
        "scope": "Diagnostic after inspection. No independent test. All scoring masks computed independently of method outputs. Use paired resampling by scene or video. No training, no reassignment of the default method.",
        "protocol": {
            "B": "Two seeds. Same trained base before and after applying the reader. K32 vs existing Cycles images at f/1.4. 30 held-out development scenes f030, 512 square. Legacy any mask checked against archive. Local reader control trained independently. Mute stops colour retrieval but retains the Query geometry update.",
            "moving": "48 clips. 1280x720 to 1024x576, frames 3/13/23 only. VDA and DP2 L, each with its own matched automatic subject. Pre-Query exposure layers re-rendered by the same filtered K32 Gaussian projection. Input/rack rendering parity checked. 3 frames are pooled per clip before paired statistics.",
            "boundary": "MPIB-style evaluation. Four-connected relative disparity jumps >3% (B also 1/5%). 9x9 max CoC and disk support following MPIB/utils.py at d77d93d. SSIM over the full image then weighted, Gaussian 11x11, sigma 1.5, reflected borders, RGB 0-1. Initial threshold and SSIM implementation are local.",
            "weight": "Exposure-weighted RGB MSE converted to PSNR. B counts known hidden recoverable rays among 16. Motion uses the same 256 lens and shutter samples as the reference. For each hit compute alpha times positive transmission gain versus the centre ray to that material point at the same shutter time, multiplied by best transparency in the four donor frames, outside-frame excluded. This is a geometric visibility proxy. Added and saved errors are positive parts relative to off.",
            "checks": "Independent MPIB mask expansion, 32 random inputs all matched. 12 motion reference renders matched bytewise. All 144 selected motion frames checked for zero pupil and outside-support exposure. Same K16 pinhole and sensor geometry. Per-ray integrated attribution uses all 8 combinations over recoverable, nonhidden known foreground and other light. Average marginal SSE reduction over all 6 orders. Diagnostic hybrids use labels, never for output.",
            "prior_art": "MPIB supplementary section 4, Tucker and Snavely CVPR 2020 disocclusion regions, src/c1_regions.py, scripts/route3_ff_optics/hidden.py and visibility_score.py, H1g second round.",
        },
        "B": b,
        "motion": video,
        "summary": "Weighted recoverable far pixels improve 1.17/1.70 dB, while the matched-capacity single-image comparison improves about 0.42 dB. Motion weighted +0.276/+0.273 dB. Harm is possible in unseen regions. No generic GS superiority is established.",
        "paths": [
            "occlusion/query.html",
            "occlusion/B/",
            "occlusion/motion/",
            "analysis/occlusion-B.csv",
            "analysis/occlusion-rays.csv",
            "analysis/occlusion-motion.csv",
            "figures/query-samples.png",
        ],
    }


def main():
    import argparse

    jobs = {
        "optics": optics,
        "angles": angle_info,
        "synthetic": lambda: {**proxy_info(), "RAV_pilot": author_rav(2)},
        "video": video_info,
        "depth": depth_info,
        "tracking": camera_choices,
        "identity": correspondence_info,
        "flow": supplementary_flow,
        "pupil": pupil_info,
        "automatic": automated_info,
        "real": real_matched,
        "occlusion": occlusion_info,
        "cost": efficiency_all,
    }
    p = argparse.ArgumentParser()
    p.add_argument("groups", nargs="+", choices=list(jobs))
    p.add_argument(
        "--write", action="store_true", help="Create a missing summary or verify against the existing file"
    )
    args = p.parse_args()
    for tag in args.groups:
        record(tag, jobs[tag](), write=args.write)


if __name__ == "__main__":
    main()
