"""Build the unified 6-tab local comparison webpage for the 2026-12-31 mechanism audit (P1/P2/P3/P4):
  Tab 1: P1 Single-layer MVS Photometric vs Two-layer Optical Refinement (DP2 L held-30)
  Tab 2: P2 Classical Cross-frame Aggregation vs ExposureQuery (+ hidden peeled background)
  Tab 3: P2 Fixed Coverage (alpha) vs Joint Coverage Revision
  Tab 4: Real Stanford Light Field (DP2 L) vs 3D Optical GT
  Tab 5: P3 Failure Case Diagnosis (with controlled GT-camera substitution)
  Tab 6: Dynamic Video Focus-Pull & Temporal Stability

Generates local cropped zooms and self-contained assets under the existing web server root
(outputs/route3-video-review-2026-12-21/web/mechanism-audit/).
"""

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np


def db(v):
    return round(float(-10.0 * np.log10(max(float(v[1]), 1e-12) / max(float(v[0]), 1e-12))), 2)


def find_crop_box(img_a: np.ndarray, img_b: np.ndarray, box_frac=0.36):
    """Find highest-difference square crop around silhouette/error region for intuitive 2.5x zoom."""
    h, w = img_a.shape[:2]
    side = int(min(h, w) * box_frac)
    diff = np.abs(img_a.astype(np.float32) - img_b.astype(np.float32)).mean(axis=2)
    # Smooth diff with box filter of size side to find peak difference window
    k = max(15, side // 2)
    sm = cv2.boxFilter(diff, -1, (k, k))
    # Avoid extreme borders
    margin = side // 2
    sub = sm[margin : h - margin, margin : w - margin]
    cy, cx = np.unravel_index(int(np.argmax(sub)), sub.shape)
    cy += margin
    cx += margin
    y0 = max(0, min(h - side, cy - side // 2))
    x0 = max(0, min(w - side, cx - side // 2))
    return x0, y0, side


def save_with_box_and_crop(src: Path, dst_full: Path, dst_crop: Path, box, draw_rect=False):
    im = cv2.imread(str(src))
    if im is None:
        raise FileNotFoundError(src)
    x0, y0, side = box
    crop = im[y0 : y0 + side, x0 : x0 + side]
    crop_up = cv2.resize(crop, (320, 320), interpolation=cv2.INTER_NEAREST if side < 140 else cv2.INTER_CUBIC)
    dst_crop.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst_crop), crop_up)
    if draw_rect:
        im = im.copy()
        cv2.rectangle(im, (x0, y0), (x0 + side, y0 + side), (40, 220, 255), 3)
    dst_full.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst_full), im)


def build_web(audit_root: Path, web_dir: Path):
    assets = web_dir / "assets"
    if assets.exists():
        shutil.rmtree(assets)
    assets.mkdir(parents=True, exist_ok=True)

    tabs = []

    # ---- TAB 1: P1 Single-layer vs Two-layer Optical Refinement (DP2 L held-30) ----
    p1_dir = audit_root / "p1_dpL_held30"
    p1_recs = {p.stem: json.loads(p.read_text()) for p in sorted((p1_dir / "scores").glob("*.json"))}
    p1_ok = [r for r in p1_recs.values() if r["ok_geo"] and (p1_dir / "images" / r["scene"]).is_dir()]
    # Pick top 5 scenes by (D_ours_gs - B1_single_bw) on near_edge
    p1_ok.sort(
        key=lambda r: db(r["arms"]["D_ours_gs"]["scores"]["gs"]["near"]["edge"]) - db(r["arms"]["B1_single_bw"]["scores"]["gs"]["near"]["edge"]),
        reverse=True,
    )
    t1_items = []
    for r in p1_ok[:5]:
        sc = r["scene"]
        s_img = p1_dir / "images" / sc
        for shot in ("near", "far"):
            im_b1 = cv2.imread(str(s_img / f"B1_single_bw_{shot}.png"))
            im_d = cv2.imread(str(s_img / f"D_ours_gs_{shot}.png"))
            box = find_crop_box(im_b1, im_d, 0.34)
            cards = []
            for label, fname, arm_k in (
                ("原图 Input (f030)", "input.png", None),
                ("A: net70 (未精修)", f"A_net70_{shot}.png", "A_net70"),
                ("B1: 单层精确射影重投影", f"B1_single_bw_{shot}.png", "B1_single_bw"),
                ("C: 双层二维前投优化", f"C_layered_2d_tent_{shot}.png", "C_layered_2d_tent"),
                ("D: Ours 双层 3DGS 精修", f"D_ours_gs_{shot}.png", "D_ours_gs"),
                ("光学真值 GT (Cycles f/1.4)", f"gt_{shot}.png", None),
            ):
                df = assets / "t1" / f"{sc}_{shot}_{fname}"
                dc = assets / "t1" / f"crop_{sc}_{shot}_{fname}"
                save_with_box_and_crop(s_img / fname, df, dc, box, draw_rect=(fname == "input.png"))
                metric = ""
                if arm_k:
                    s_m = r["arms"][arm_k]["scores"]["gs"][shot]
                    metric = f"Full {db(s_m['full']):.2f} | Edge {db(s_m['edge']):.2f}"
                    if shot == "far":
                        metric += f" | Recov {db(s_m['recoverable']):.2f}"
                cards.append({"label": label, "metric": metric, "full": f"assets/t1/{df.name}", "crop": f"assets/t1/{dc.name}"})
            d_b1_e = db(r["arms"]["D_ours_gs"]["scores"]["gs"][shot]["edge"]) - db(r["arms"]["B1_single_bw"]["scores"]["gs"][shot]["edge"])
            t1_items.append({
                "id": f"t1-{sc[9:12]}-{shot}",
                "title": f"{sc[:12]} ({'近焦' if shot=='near' else '远焦'}) | D−B1 边缘 {d_b1_e:+.2f} dB",
                "meta": f"来源: B-v2 held-30 | 视差: 官方 DP2 L | 蒙版: 盲选 SAM 2.1 (IoU {r['sam_f030_iou']:.3f}) | 相机: 同一 solve_path (doubt={r['doubt']:.3f}, 射影-近轴差 {r['paraxial_discrepancy']['mean_px']:.4f} px) | 最终渲染器统一为 GS",
                "cards": cards,
            })
    tabs.append({"id": "p1", "name": "1. 单层光度 vs 双层精修", "desc": "严格固定相同 DP2 L 深度、盲选 SAM 2.1 蒙版、初始 net70、相机解与最终 GS 渲染器，对比单层精确射影重投影 (B1) 与双层遮挡几何精修 (C/D)。", "items": t1_items})

    # ---- TAB 2: P2 Classical Aggregation vs ExposureQuery (+ Hidden Background) ----
    p2_dir = audit_root / "p2_dpL_held30"
    p2_recs = [json.loads(p.read_text()) for p in sorted((p2_dir / "scores").glob("*.json"))]
    p2_recs.sort(
        key=lambda r: db(r["arms"]["Q5_full_frozen"]["scores"]["far"]["recoverable"]) - db(r["arms"]["Q1_mono_mpv_ref"]["scores"]["far"]["recoverable"]),
        reverse=True,
    )
    t2_items = []
    for r in p2_recs[:5]:
        sc = r["scene"]
        s_img = p2_dir / "images" / sc
        im_q1 = cv2.imread(str(s_img / "Q1_mono_mpv_ref_far.png"))
        im_q5 = cv2.imread(str(s_img / "Q5_full_frozen_far.png"))
        box = find_crop_box(im_q1, im_q5, 0.36)
        cards = []
        for label, fname, arm_k in (
            ("原图 Input (f030)", "input.png", None),
            ("Q0: 单帧 ShutterPlate (远焦)", "Q0_single_far.png", "Q0_single"),
            ("Q1: 传统光流背景聚合 Flow-Agg (远焦)", "Q1_mono_mpv_ref_far.png", "Q1_mono_mpv_ref"),
            ("Q2: 全局+局部库固定聚合 (远焦)", "Q2_bank_weighted_far.png", "Q2_bank_weighted"),
            ("Q3: ExposureQuery 固定α (远焦)", "Q3_query_fixed_a_far.png", "Q3_query_fixed_a"),
            ("Q5: 完整跨帧冻结版 (远焦)", "Q5_full_frozen_far.png", "Q5_full_frozen"),
            ("隐藏背景层: Q1 固定聚合 bg", "Q1_mono_mpv_ref_bg.png", None),
            ("隐藏背景层: Q5 完整冻结版 bg", "Q5_full_frozen_bg.png", None),
            ("真实剥离背景 GT (peeled)", "gt_peeled_bg.png", None),
            ("远焦光学真值 GT (Cycles)", "gt_far.png", None),
        ):
            df = assets / "t2" / f"{sc}_{fname}"
            dc = assets / "t2" / f"crop_{sc}_{fname}"
            save_with_box_and_crop(s_img / fname, df, dc, box, draw_rect=(fname == "input.png"))
            metric = ""
            if arm_k:
                sm = r["arms"][arm_k]["scores"]["far"]
                lm = r["arms"][arm_k]["layer_metrics"]
                metric = f"Recov {db(sm['recoverable']):.2f} | Edge {db(sm['edge']):.2f} | RecBG {lm['rec_bg_psnr']}"
            cards.append({"label": label, "metric": metric, "full": f"assets/t2/{df.name}", "crop": f"assets/t2/{dc.name}"})
        t2_items.append({
            "id": f"t2-{sc[9:12]}",
            "title": f"{sc[:12]} | FarRecov: Q1={db(r['arms']['Q1_mono_mpv_ref']['scores']['far']['recoverable']):.2f} → Q3={db(r['arms']['Q3_query_fixed_a']['scores']['far']['recoverable']):.2f} → Q5={db(r['arms']['Q5_full_frozen']['scores']['far']['recoverable']):.2f} dB",
            "meta": f"来源: B-v2 held-30 | 视差: 官方 DP2 L | 全组严格共享相同 ReliefNet 0.7 + Steady 深度，仅变跨帧背景恢复机制（Q1 为传统光流背景聚合机制参考 Flow-based Background Aggregation，采用掩码引导多尺度流扩散与置信度加权）",
            "cards": cards,
        })
    tabs.append({"id": "p2", "name": "2. 跨帧背景聚合 vs Query", "desc": "严格固定相同深度与 ReliefNet 起伏，对比单帧 (Q0)、传统光流背景聚合 Flow-based Aggregation (Q1)、全局+局部库固定聚合 (Q2)、学习式观测融合固定α (Q3) 与完整冻结跨帧处理 (Q5)，并附中间隐藏背景层可视化。", "items": t2_items})

    # ---- TAB 3: P2 Fixed Alpha (Q3) vs Joint Alpha Revision (Q4) ----
    p2_alpha_sorted = sorted(
        p2_recs,
        key=lambda r: db(r["arms"]["Q4_query_joint_a"]["scores"]["far"]["recoverable"]) - db(r["arms"]["Q3_query_fixed_a"]["scores"]["far"]["recoverable"]),
        reverse=True,
    )
    t3_items = []
    for r in p2_alpha_sorted[:5]:
        sc = r["scene"]
        s_img = p2_dir / "images" / sc
        im_q3 = cv2.imread(str(s_img / "Q3_query_fixed_a_far.png"))
        im_q4 = cv2.imread(str(s_img / "Q4_query_joint_a_far.png"))
        box = find_crop_box(im_q3, im_q4, 0.34)
        cards = []
        for label, fname, arm_k, shot in (
            ("原图 Input (f030)", "input.png", None, "far"),
            ("Q3: 固定覆盖率 α (近焦)", "Q3_query_fixed_a_near.png", "Q3_query_fixed_a", "near"),
            ("Q4: 联合修正 bg+α (近焦)", "Q4_query_joint_a_near.png", "Q4_query_joint_a", "near"),
            ("近焦真值 GT", "gt_near.png", None, "near"),
            ("Q3: 固定覆盖率 α (远焦)", "Q3_query_fixed_a_far.png", "Q3_query_fixed_a", "far"),
            ("Q4: 联合修正 bg+α (远焦)", "Q4_query_joint_a_far.png", "Q4_query_joint_a", "far"),
            ("Q5: +隐层深度与边界修复 (远焦)", "Q5_full_frozen_far.png", "Q5_full_frozen", "far"),
            ("远焦真值 GT", "gt_far.png", None, "far"),
        ):
            df = assets / "t3" / f"{sc}_{fname}"
            dc = assets / "t3" / f"crop_{sc}_{fname}"
            save_with_box_and_crop(s_img / fname, df, dc, box, draw_rect=(fname == "input.png"))
            metric = ""
            if arm_k:
                sm = r["arms"][arm_k]["scores"][shot]
                lm = r["arms"][arm_k]["layer_metrics"]
                metric = f"Edge {db(sm['edge']):.2f} | α-MAE {lm['alpha_rim_mae']:.4f}"
                if shot == "far":
                    metric = f"Recov {db(sm['recoverable']):.2f} | " + metric
            cards.append({"label": label, "metric": metric, "full": f"assets/t3/{df.name}", "crop": f"assets/t3/{dc.name}"})
        gain_fr = db(r["arms"]["Q4_query_joint_a"]["scores"]["far"]["recoverable"]) - db(r["arms"]["Q3_query_fixed_a"]["scores"]["far"]["recoverable"])
        t3_items.append({
            "id": f"t3-{sc[9:12]}",
            "title": f"{sc[:12]} | 联合修正 α 独立增益 FarRecov {gain_fr:+.2f} dB",
            "meta": f"来源: B-v2 held-30 (DP2 L) | Q3 与 Q4 严格共享同一网络权重、候选库与固定 d/gs，仅切换 mode='fixed_coverage' vs 联合 α 修正",
            "cards": cards,
        })
    tabs.append({"id": "p2a", "name": "3. 固定覆盖率 vs 联合修正", "desc": "严格隔离 ExposureQuery 检索到真实背景后联合修正前景覆盖率 α 的独立价值（Q4 vs Q3：FarRecov +2.29 dB，28/30 胜；NearEdge +1.16 dB，轮廓 α-MAE 下降 12%）。", "items": t3_items})

    # ---- TAB 4: Real Stanford Light Field (DP2 L) ----
    lf_dir = audit_root / "p1_lf"
    t4_items = []
    for clip in ("bunny", "truck", "flower", "blade", "knight_left"):
        s_img = lf_dir / "lf_images" / clip
        if not s_img.is_dir():
            continue
        lf_rec = json.loads((lf_dir / "lf" / f"{clip}.json").read_text())
        mid_row = [r for r in lf_rec["rows"] if r["frame"] == 12][0]
        im_a = cv2.imread(str(s_img / "A_net70_near.png"))
        im_d = cv2.imread(str(s_img / "D_ours_gs_near.png"))
        box = find_crop_box(im_a, im_d, 0.34)
        cards = []
        for label, fname, arm_k, shot in (
            ("真实光场输入 f12", "input.png", None, "near"),
            ("A: net70 默认 (近焦)", "A_net70_near.png", "A_net70", "near"),
            ("B1: 单层精确射影 (近焦)", "B1_single_bw_near.png", "B1_single_bw", "near"),
            ("C: 双层二维前投优化 (近焦)", "C_layered_2d_tent_near.png", "C_layered_2d_tent", "near"),
            ("D: Ours 双层 3DGS 精修 (近焦)", "D_ours_gs_near.png", "D_ours_gs", "near"),
            ("真实照片积分 GT (近焦)", "gt_near.png", None, "near"),
        ):
            df = assets / "t4" / f"{clip}_{fname}"
            dc = assets / "t4" / f"crop_{clip}_{fname}"
            save_with_box_and_crop(s_img / fname, df, dc, box, draw_rect=(fname == "input.png"))
            metric = ""
            if arm_k:
                sm = mid_row["arms"][arm_k]["scores"]["gs"][shot]
                metric = f"Full {db(sm['full']):.2f} | Edge {db(sm['edge']):.2f}"
            cards.append({"label": label, "metric": metric, "full": f"assets/t4/{df.name}", "crop": f"assets/t4/{dc.name}"})
        t4_items.append({
            "id": f"t4-{clip}",
            "title": f"Stanford LF: {clip} (scene={lf_rec['scene']}, span={lf_rec['span']:.2f} px)",
            "meta": f"来源: Stanford Light Field 真实相机阵列多视角积分参考 | 视差: 官方 DP2 L | 中间帧 f12 (doubt={mid_row['doubt']:.3f}, 射影-近轴差 {mid_row['paraxial_discrepancy']['mean_px']:.4f} px)",
            "cards": cards,
        })
    tabs.append({"id": "lf", "name": "4. 真实光场与三维真值", "desc": "真实 Stanford 光场相机阵列多照片积分对照（DP2 L；13 主体中 8 个参考半径 6.4 px、5 个 12 px）。中等光圈下强单层 B1 已获得主体内部大部分深度收益，双层优化 (C/D) 在轮廓处进一步提升（9 场景聚类下 C−B1 近焦全图 +0.21、近焦边缘 +0.38 dB 均显著）。", "items": t4_items})

    # ---- TAB 5: P3 Failure Case Diagnosis ----
    p3_diag = json.loads((audit_root / "p3_diag/p3_failure_diag.json").read_text())
    p3_notes = {
        "030": "根因：相机基线系统偏低（p_est/p_true=0.644，误差 1.16 px），但 4 路求解一致（doubt=0.117 漏判）；仅换真值相机即由 NF −2.39 反转为 +3.16 dB。",
        "071": "根因：细结构孔洞背景被掩码误吞（IoU 0.659，fp=32.6%），即使换精确真值相机优化器仍被迫拉低前景深度补偿背景运动（NF −2.04 dB）。",
        "081": "根因：细结构 + 轻度基线偏低（p_ratio=0.912）；仅换真值相机即由 FR −0.82 反转为 +1.16 dB。",
        "245": "根因：弱纹理区且 net70 初始已达 49.20 dB 近上限，光度梯度弱致近焦微降（真值相机亦 −0.28 dB），远焦与可恢复区仍正向。",
        "295": "根因：复杂布局相机基线偏低（p_ratio=0.842，误差 0.85 px）；仅换真值相机 NF 由 +0.33 暴涨至 +7.03 dB（fg_mae 0.115 → 0.024）。",
    }
    t5_items = []
    for sc, info in sorted(p3_diag.items()):
        code = sc[9:12]
        s_img = audit_root / "p3_diag/images" / sc
        im_n = cv2.imread(str(s_img / "net70_near.png"))
        im_p = cv2.imread(str(s_img / "refine_predcam_near.png"))
        box = find_crop_box(im_n, im_p, 0.36)
        cards = []
        for label, fname, tag, shot in (
            ("原图 Input (f030)", "input.png", None, "near"),
            ("net70 默认 (近焦)", "net70_near.png", "net70", "near"),
            ("预测相机精修 (正式 D, 近焦)", "refine_predcam_near.png", "refine_predcam", "near"),
            ("受控真值相机精修 (诊断, 近焦)", "refine_gtcam_near.png", "refine_gtcam", "near"),
            ("光学真值 GT (近焦)", "gt_near.png", None, "near"),
            ("net70 默认 (远焦)", "net70_far.png", "net70", "far"),
            ("预测相机精修 (正式 D, 远焦)", "refine_predcam_far.png", "refine_predcam", "far"),
            ("受控真值相机精修 (诊断, 远焦)", "refine_gtcam_far.png", "refine_gtcam", "far"),
        ):
            df = assets / "t5" / f"{sc}_{fname}"
            dc = assets / "t5" / f"crop_{sc}_{fname}"
            save_with_box_and_crop(s_img / fname, df, dc, box, draw_rect=(fname == "input.png"))
            metric = ""
            if tag:
                pm = info["psnr"][tag][shot]
                dm = info["depth_mae"][tag]
                metric = f"Full {pm['full']:.2f} | Edge {pm['edge']:.2f} | fgMAE {dm['fg_mae']:.3f}"
                if shot == "far":
                    metric = f"Full {pm['full']:.2f} | Recov {pm['recoverable']:.2f}"
            cards.append({"label": label, "metric": metric, "full": f"assets/t5/{df.name}", "crop": f"assets/t5/{dc.name}"})
        t5_items.append({
            "id": f"t5-{code}",
            "title": f"{sc[:12]} ({info['category']}) | IoU={info['sam_f030_iou']:.3f}, doubt={info['doubt']:.3f}, p_ratio={info['pupil_norm_ratio_est_over_true_median']}",
            "meta": p3_notes[code],
            "cards": cards,
        })
    # Add real LF ball_fine and bracelet
    for clip, note in (
        ("ball_fine", "真实光场玻璃水晶球折射：折射虚拟像不服从朗伯单深度视差，留出视角重投影误差下降 30% 但近焦光圈平均 −0.29 dB（f06 −1.12 dB）。"),
        ("bracelet", "真实光场大视差手链：ReliefNet 因 reliable(scale)=0 主动弃权退回平板（24.06 dB），静态精修大幅提至 29.23 dB（+5.17 dB），但受固定 SPREAD=0.15 先验拉回封顶。"),
    ):
        s_img = lf_dir / "lf_images" / clip
        if s_img.is_dir():
            im_a = cv2.imread(str(s_img / "A_net70_near.png"))
            im_d = cv2.imread(str(s_img / "D_ours_gs_near.png"))
            box = find_crop_box(im_a, im_d, 0.36)
            lf_rec = json.loads((lf_dir / "lf" / f"{clip}.json").read_text())
            mid_row = [r for r in lf_rec["rows"] if r["frame"] == 12][0]
            cards = []
            for label, fname, arm_k in (
                ("真实光场输入 f12", "input.png", None),
                ("net70 默认 (近焦)", "A_net70_near.png", "A_net70"),
                ("Ours 双层精修 (近焦)", "D_ours_gs_near.png", "D_ours_gs"),
                ("真实照片积分 GT (近焦)", "gt_near.png", None),
            ):
                df = assets / "t5" / f"{clip}_{fname}"
                dc = assets / "t5" / f"crop_{clip}_{fname}"
                save_with_box_and_crop(s_img / fname, df, dc, box, draw_rect=(fname == "input.png"))
                metric = ""
                if arm_k:
                    sm = mid_row["arms"][arm_k]["scores"]["gs"]["near"]
                    metric = f"Full {db(sm['full']):.2f} | Edge {db(sm['edge']):.2f}"
                cards.append({"label": label, "metric": metric, "full": f"assets/t5/{df.name}", "crop": f"assets/t5/{dc.name}"})
            t5_items.append({"id": f"t5-{clip}", "title": f"Stanford LF 失败/边界案例: {clip}", "meta": note, "cards": cards})
    tabs.append({"id": "fail", "name": "5. 失败案例与根因诊断", "desc": "只做机理归因，不新增个例规则。通过受控真值相机替换明确区分：相机尺度偏差被低方差 doubt 漏判 (030/081/295)、细结构掩码背景误吞 (071)、弱纹理 (245)、折射非朗伯表面 (ball_fine) 与先验弃权封顶 (bracelet)。", "items": t5_items})

    # ---- TAB 6: Dynamic Video & Temporal Stability ----
    p2_dyn_path = audit_root / "p2_dynamic/p2_dynamic_summary.json"
    t6_items = []
    if p2_dyn_path.is_file():
        dyn = json.loads(p2_dyn_path.read_text())
        for cname in ("take-00", "take-02"):
            fdir = audit_root / "p2_dynamic/frames" / cname
            if not fdir.is_dir():
                continue
            im_q0 = cv2.imread(str(fdir / "Q0_single_f12.png"))
            im_q5 = cv2.imread(str(fdir / "Q5_full_frozen_f12.png"))
            box = find_crop_box(im_q0, im_q5, 0.34)
            cards = []
            cinfo = dyn["per_clip"][cname]
            for label, fname, arm_k in (
                ("动态视频原图 f12", "input_f12.png", None),
                ("Q0: 单帧拉焦 f12", "Q0_single_f12.png", "Q0_single"),
                ("Q1: 传统光流背景聚合 f12", "Q1_mono_mpv_ref_f12.png", "Q1_mono_mpv_ref"),
                ("Q3: Query 固定α f12", "Q3_query_fixed_a_f12.png", "Q3_query_fixed_a"),
                ("Q4: Query 联合α f12", "Q4_query_joint_a_f12.png", "Q4_query_joint_a"),
                ("Q5: 完整冻结版 f12", "Q5_full_frozen_f12.png", "Q5_full_frozen"),
            ):
                df = assets / "t6" / f"{cname}_{fname}"
                dc = assets / "t6" / f"crop_{cname}_{fname}"
                save_with_box_and_crop(fdir / fname, df, dc, box, draw_rect=(fname == "input_f12.png"))
                metric = ""
                if arm_k:
                    fl = cinfo["flicker"][arm_k]
                    metric = f"25f 闪烁 Rim {fl['rim']:.2f} | FG {fl['fg']:.2f}"
                cards.append({"label": label, "metric": metric, "full": f"assets/t6/{df.name}", "crop": f"assets/t6/{dc.name}"})
            t6_items.append({
                "id": f"t6-{cname}",
                "title": f"25 帧动态拉焦视频: {cname} (1024×576, DP2 L)",
                "meta": f"来源: 48 段动态拉焦开发集 | give_back 触发帧数={cinfo['give_back_frames']}/25 (像素 {cinfo['give_back_total_pixels']}) | 25 帧光流对齐轮廓闪烁对比",
                "cards": cards,
            })
    tabs.append({"id": "dyn", "name": "6. 连续视频与时间稳定性", "desc": "25 帧动态拉焦连续视频（DP2 L, 1024×576）跨帧背景恢复各组的轮廓闪烁与动态归属检查，配套真实光场 25 帧 carry 消除逐帧启停切换。", "items": t6_items})

    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>OPPO Video Bokeh — 顶会创新机制审计对照页 (2026-12-31)</title>
<style>
  :root {{ --bg:#0f1218; --card:#171c26; --fg:#e8edf5; --muted:#97a3b6; --accent:#4ea1ff; --border:#273042; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--fg); line-height:1.45; }}
  header {{ padding:16px 20px; border-bottom:1px solid var(--border); background:#131822; }}
  h1 {{ margin:0 0 6px; font-size:18px; }}
  .sub {{ color:var(--muted); font-size:13px; }}
  nav {{ display:flex; flex-wrap:wrap; gap:8px; padding:12px 20px; background:#111620; border-bottom:1px solid var(--border); position:sticky; top:0; z-index:10; }}
  nav button {{ background:var(--card); color:var(--fg); border:1px solid var(--border); padding:8px 12px; border-radius:8px; cursor:pointer; font-size:13px; }}
  nav button.active {{ background:var(--accent); color:#071324; border-color:var(--accent); font-weight:600; }}
  main {{ max-width:1440px; margin:0 auto; padding:16px; }}
  .tab-desc {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px 14px; margin-bottom:14px; font-size:13px; color:#cbd5e1; }}
  .selector {{ display:flex; flex-wrap:wrap; gap:8px; margin-bottom:14px; }}
  .selector button {{ background:#1b2230; color:var(--fg); border:1px solid var(--border); padding:6px 10px; border-radius:6px; cursor:pointer; font-size:12px; }}
  .selector button.active {{ border-color:var(--accent); color:var(--accent); font-weight:600; }}
  .item-head {{ margin-bottom:12px; }}
  .item-head h2 {{ margin:0 0 4px; font-size:16px; }}
  .item-meta {{ font-size:12px; color:var(--muted); }}
  .mode-bar {{ display:flex; gap:8px; margin:10px 0 14px; align-items:center; }}
  .mode-bar button {{ background:#1b2230; color:var(--fg); border:1px solid var(--border); padding:5px 10px; border-radius:6px; cursor:pointer; font-size:12px; }}
  .mode-bar button.active {{ background:#2b3b55; border-color:var(--accent); color:#fff; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(280px,1fr)); gap:12px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; overflow:hidden; display:flex; flex-direction:column; }}
  .card img {{ width:100%; height:auto; display:block; background:#000; }}
  .card-body {{ padding:8px 10px; }}
  .card-title {{ font-size:13px; font-weight:600; }}
  .card-metric {{ font-size:12px; color:#7dd3fc; margin-top:2px; font-family:ui-monospace,monospace; }}
  @media (max-width:600px) {{
    header, nav, main {{ padding:10px; }}
    .grid {{ grid-template-columns:1fr; }}
  }}
</style>
</head>
<body>
<header>
  <h1>OPPO Depth-Guided Video Bokeh — 论文机制审计统一对照页（冻结版本 eeced1e）</h1>
  <div class="sub">仅使用开发集与真实光场（未触碰封存独立测试集）；所有图片标注真实来源、视差协议与方法配置，禁止混用归因。</div>
</header>
<nav id="tabs"></nav>
<main>
  <div id="tab-desc" class="tab-desc"></div>
  <div id="selector" class="selector"></div>
  <div class="mode-bar">
    <span style="font-size:12px;color:var(--muted)">视图模式：</span>
    <button id="btn-crop" class="active" onclick="setView('crop')">局部 2.5× 放大</button>
    <button id="btn-full" onclick="setView('full')">整图视图</button>
  </div>
  <div id="content"></div>
</main>
<script>
const DATA = {json.dumps(tabs, ensure_ascii=False)};
let curTab = 0, curItem = 0, curView = 'crop';

function parseHash() {{
  const h = new URLSearchParams(location.hash.replace(/^#/, ''));
  const t = h.get('tab'), it = h.get('item'), v = h.get('view');
  if (t) {{ const idx = DATA.findIndex(x => x.id === t); if (idx >= 0) curTab = idx; }}
  if (it) {{ const idx = DATA[curTab].items.findIndex(x => x.id === it); if (idx >= 0) curItem = idx; }}
  if (v === 'full' || v === 'crop') curView = v;
}}

function syncHash() {{
  const tab = DATA[curTab];
  const item = tab.items[curItem];
  if (item) history.replaceState(null, '', `#tab=${{tab.id}}&item=${{item.id}}&view=${{curView}}`);
}}

function setView(v) {{
  curView = v;
  document.getElementById('btn-crop').classList.toggle('active', v === 'crop');
  document.getElementById('btn-full').classList.toggle('active', v === 'full');
  render();
}}

function render() {{
  const nav = document.getElementById('tabs');
  nav.innerHTML = '';
  DATA.forEach((t, i) => {{
    const b = document.createElement('button');
    b.textContent = t.name;
    if (i === curTab) b.className = 'active';
    b.onclick = () => {{ curTab = i; curItem = 0; render(); }};
    nav.appendChild(b);
  }});
  const tab = DATA[curTab];
  document.getElementById('tab-desc').textContent = tab.desc;
  const sel = document.getElementById('selector');
  sel.innerHTML = '';
  tab.items.forEach((it, i) => {{
    const b = document.createElement('button');
    b.textContent = it.title;
    if (i === curItem) b.className = 'active';
    b.onclick = () => {{ curItem = i; render(); }};
    sel.appendChild(b);
  }});
  const item = tab.items[curItem];
  const cont = document.getElementById('content');
  if (!item) {{ cont.innerHTML = '<p>暂无可展示项</p>'; return; }}
  let html = `<div class="item-head"><h2>${{item.title}}</h2><div class="item-meta">${{item.meta}}</div></div><div class="grid">`;
  for (const c of item.cards) {{
    const src = curView === 'crop' ? c.crop : c.full;
    html += `<div class="card"><img src="${{src}}" alt="${{c.label}}" loading="eager"><div class="card-body"><div class="card-title">${{c.label}}</div><div class="card-metric">${{c.metric || '&nbsp;'}}</div></div></div>`;
  }}
  html += '</div>';
  cont.innerHTML = html;
  syncHash();
}}

parseHash();
setView(curView);
</script>
</body>
</html>
"""
    web_dir.mkdir(parents=True, exist_ok=True)
    (web_dir / "index.html").write_text(html, encoding="utf-8")
    # Verify all image references exist
    refs = []
    for t in tabs:
        for it in t["items"]:
            for c in it["cards"]:
                refs.extend([c["full"], c["crop"]])
    missing = [r for r in refs if not (web_dir / r).is_file()]
    print(f"Built {web_dir / 'index.html'}: tabs={len(tabs)}, items={sum(len(t['items']) for t in tabs)}, img_refs={len(refs)}, missing={len(missing)}")
    if missing:
        raise RuntimeError(f"Missing {len(missing)} image refs: {missing[:5]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-root", type=Path, required=True)
    ap.add_argument("--web-dir", type=Path, required=True)
    args = ap.parse_args()
    build_web(args.audit_root, args.web_dir)
