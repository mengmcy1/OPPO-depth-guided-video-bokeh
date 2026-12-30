"""Build the formal visual comparison webpage for the 30 sealed independent 3D test scenes.

Creates outputs/route3-video-review-2026-12-21/web/sealed-test-30/ reusing the verified
responsive viewer template, with four tabs:
  1. optical   : Controlled optical f/1.4 main comparison (GT, static-refine, net70, SHARP, Dr.Bokeh, VBR)
  2. baselines : Full external baseline comparison (GT, static-refine, ATB-Video KEEP=5, ATB-Single, MagicBokeh, Dr.Bokeh)
  3. ablation  : Method ablation comparison (GT, static-refine, net70, flat, no_query, input)
  4. auto      : Fully automatic official CLI 25-frame continuous videos (Input, default net70, --static-refine)
"""

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from src.ff_video_io import dump

TEMPLATE = Path("outputs/route3-video-review-2026-12-21/web/static-refine/index.html")


def save_png(path: Path, rgb_u8: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), rgb_u8[:, :, ::-1])


def short_label(name: str):
    parts = name.split("-")
    tag = "A" if parts[0] == "test_unseen_assets" else "O"
    return f"{tag}{parts[1]}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work-root", type=Path, required=True)
    p.add_argument("--atb-video-dir", type=Path, required=True)
    p.add_argument("--record", type=Path, required=True)
    p.add_argument("--site", type=Path, required=True)
    args = p.parse_args()

    rec = json.loads(args.record.read_text())
    args.site.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(TEMPLATE, args.site / "index.html")

    names = sorted(rec["per_scene"])
    ours_frames = args.work_root / "ours/frames"
    sharp_frames = args.work_root / "sharp/frames"
    atb_sgl_frames = args.work_root / "atb/frames"
    atb_vid_frames = args.atb_video_dir / "frames"
    drb_frames = args.work_root / "drbokeh/frames"
    mb_frames = args.work_root / "magicbokeh/frames"
    vbr_frames = args.work_root / "vbr/frames"
    tb_runs = args.work_root / "track_b/runs"

    optical_items, baseline_items, ablation_items = [], [], []

    for name in names:
        info = rec["per_scene"][name]
        meta = info["meta"]
        psnr = info["psnr"]
        item_dir = args.site / "scenes" / name
        item_dir.mkdir(parents=True, exist_ok=True)

        with np.load(ours_frames / f"{name}.npz") as zo:
            save_png(item_dir / "input.png", zo["input"])
            for shot in ("near", "far"):
                save_png(item_dir / f"{shot}-gt.png", zo[f"{shot}-gt"])
                for arm in ("static_refine", "net70", "flat", "no_query"):
                    save_png(item_dir / f"{shot}-{arm}.png", zo[f"{shot}-{arm}"])

        for src_dir, key_map in (
            (sharp_frames, {"sharp": "sharp"}),
            (atb_sgl_frames, {"atb_single_fixed": "atb_single_fixed"}),
            (atb_vid_frames, {"atb_video_fixed": "atb_video_fixed"}),
            (drb_frames, {"drbokeh": "drbokeh"}),
            (mb_frames, {"magicbokeh": "magicbokeh"}),
            (vbr_frames, {"vbr": "vbr"}),
        ):
            fp = src_dir / f"{name}.npz"
            if not fp.is_file():
                continue
            with np.load(fp) as z:
                for shot in ("near", "far"):
                    for k_in, k_out in key_map.items():
                        if f"{shot}-{k_in}" in z:
                            save_png(item_dir / f"{shot}-{k_out}.png", z[f"{shot}-{k_in}"])

        def fmt(arm, shot):
            v_full = psnr.get(arm, {}).get(f"{shot}_full")
            v_rec = psnr.get(arm, {}).get(f"{shot}_recoverable")
            if v_full is None:
                return ""
            if shot == "far" and v_rec is not None:
                return f"全图 {v_full:.2f} / 可恢复 {v_rec:.2f} dB"
            return f"全图 {v_full:.2f} dB"

        sr_tag = f"精修采纳({meta['sr_accepted_kfs']}/{meta['sr_total_kfs']})" if meta["sr_used"] else "回退net70"
        note = (
            f"{name}｜分区 {meta['partition']}｜类别 {meta['category']}｜"
            f"f/1.4虚化跨度 {meta['span']:.2f}px｜标注提示盲选SAM IoU {meta['sam_f030_iou']:.3f}｜{sr_tag}"
        )

        opt_vals, base_vals, abl_vals = {}, {}, {}
        for shot in ("near", "far"):
            opt_vals[shot] = {
                "gt": "Cycles 64×1024spp 物理真值",
                "sr": fmt("static_refine", shot),
                "net70": fmt("net70", shot),
                "sharp": fmt("sharp", shot),
                "drb": fmt("drbokeh", shot),
                "vbr": fmt("vbr", shot),
            }
            base_vals[shot] = {
                "gt": "Cycles 物理真值",
                "sr": fmt("static_refine", shot),
                "atb_vid": fmt("atb_video_fixed", shot),
                "atb_sgl": fmt("atb_single_fixed", shot),
                "mb": fmt("magicbokeh", shot),
                "drb": fmt("drbokeh", shot),
            }
            abl_vals[shot] = {
                "gt": "Cycles 物理真值",
                "sr": fmt("static_refine", shot),
                "net70": fmt("net70", shot),
                "flat": fmt("flat", shot),
                "nq": fmt("no_query", shot),
                "inp": "中心针孔输入 f030",
            }

        label = f"{short_label(name)} ({'采' if meta['sr_used'] else '退'})"
        optical_items.append(dict(id=name, name=label, frames=1, note=note, values=opt_vals))
        baseline_items.append(dict(id=name, name=label, frames=1, note=note, values=base_vals))
        ablation_items.append(dict(id=name, name=label, frames=1, note=note, values=abl_vals))

    auto_items = []
    tb = rec.get("track_b")
    if tb and tb.get("per_scene"):
        tb_rows = tb["per_scene"]
        ok_names = [n for n in names if tb_rows[n]["default_run"]["exit_code"] == 0 and tb_rows[n]["static_refine_run"]["exit_code"] == 0]
        acc = [n for n in ok_names if tb_rows[n].get("static_refine_used")]
        rej = [n for n in ok_names if not tb_rows[n].get("static_refine_used")]
        chosen_auto = acc[:5] + rej[:3]
        for name in chosen_auto:
            r = tb_rows[name]
            clip_in = args.work_root / "inputs" / name / "clip"
            def_dir = tb_runs / name / "default/take-00"
            sr_dir = tb_runs / name / "static_refine/take-00"
            if not (def_dir.is_dir() and sr_dir.is_dir()):
                continue
            dst = args.site / "auto" / name
            for sub, src_dir in (("in", clip_in), ("def", def_dir), ("sr", sr_dir)):
                (dst / sub).mkdir(parents=True, exist_ok=True)
                for k_f, fp in enumerate(sorted(src_dir.glob("*.png"))):
                    shutil.copyfile(fp, dst / sub / f"{k_f:05d}.png")
            sr_s = "采纳" if r.get("static_refine_used") else f"回退(最大像素差 {r.get('sr_vs_def_max_px_diff')})"
            auto_items.append(
                dict(
                    id=name,
                    name=f"{short_label(name)} ({'采' if r.get('static_refine_used') else '退'})",
                    frames=25,
                    note=f"{name}｜Track B 全自动正式CLI（零真值零点击）｜自动linked IoU={r.get('auto_linked_f030_iou')}｜精修{sr_s}",
                    values={
                        "1x": {
                            "in": "25帧输入 f018..f042",
                            "def": f"自动默认 net70（焦点std {r.get('default_focus', {}).get('std')}）",
                            "sr": f"自动精修 --static-refine（焦点std {r.get('static_refine_focus', {}).get('std')}）",
                        }
                    },
                )
            )

    tabs = [
        dict(
            id="optical",
            name="主方法对比 (30场)",
            label="测试场景",
            optlabel="对焦",
            columns=3,
            ratio="1/1",
            start=0,
            note="第二版封存独立 30 场（A=15场未见素材, O=15场未见遮挡关系），共享 dpL 深度、标注提示盲选 SAM2 蒙版与固定 f/1.4 物理光圈。",
            opts=[dict(id="near", name="近焦 f/1.4"), dict(id="far", name="远焦 f/1.4")],
            panels=[
                dict(id="gt", name="Cycles 物理真值", path="scenes/{item}/{opt}-gt.png"),
                dict(id="sr", name="Ours static-refine", path="scenes/{item}/{opt}-static_refine.png"),
                dict(id="net70", name="Ours net70 (默认)", path="scenes/{item}/{opt}-net70.png"),
                dict(id="sharp", name="SHARP", path="scenes/{item}/{opt}-sharp.png"),
                dict(id="drb", name="Dr.Bokeh", path="scenes/{item}/{opt}-drbokeh.png"),
                dict(id="vbr", name="VBR (14帧)", path="scenes/{item}/{opt}-vbr.png"),
            ],
            items=optical_items,
        ),
        dict(
            id="baselines",
            name="扩散与经典基线 (30场)",
            label="测试场景",
            optlabel="对焦",
            columns=3,
            ratio="1/1",
            start=0,
            note="外部基线补充对照（ATB 连续视频已修正为 KEEP=5 严格对齐 f030，同时展示 ATB 单帧重复、MagicBokeh 与 Dr.Bokeh）。",
            opts=[dict(id="near", name="近焦 f/1.4"), dict(id="far", name="远焦 f/1.4")],
            panels=[
                dict(id="gt", name="Cycles 物理真值", path="scenes/{item}/{opt}-gt.png"),
                dict(id="sr", name="Ours static-refine", path="scenes/{item}/{opt}-static_refine.png"),
                dict(id="atb_vid", name="ATB 连续视频 (1.0x, f030)", path="scenes/{item}/{opt}-atb_video_fixed.png"),
                dict(id="atb_sgl", name="ATB 单帧重复 (1.0x)", path="scenes/{item}/{opt}-atb_single_fixed.png"),
                dict(id="mb", name="MagicBokeh", path="scenes/{item}/{opt}-magicbokeh.png"),
                dict(id="drb", name="Dr.Bokeh", path="scenes/{item}/{opt}-drbokeh.png"),
            ],
            items=baseline_items,
        ),
        dict(
            id="ablation",
            name="关键消融 (30场)",
            label="测试场景",
            optlabel="对焦",
            columns=3,
            ratio="1/1",
            start=0,
            note="冻结方法 eeced1e 消融：no_query 为关闭全部跨帧观测处理（Query+give_back+bank修复+Steady），flat 为关闭主体三维起伏。",
            opts=[dict(id="near", name="近焦 f/1.4"), dict(id="far", name="远焦 f/1.4")],
            panels=[
                dict(id="gt", name="Cycles 物理真值", path="scenes/{item}/{opt}-gt.png"),
                dict(id="sr", name="Ours static-refine", path="scenes/{item}/{opt}-static_refine.png"),
                dict(id="net70", name="Ours net70", path="scenes/{item}/{opt}-net70.png"),
                dict(id="flat", name="无三维起伏 (flat)", path="scenes/{item}/{opt}-flat.png"),
                dict(id="nq", name="无跨帧观测处理 (no_query)", path="scenes/{item}/{opt}-no_query.png"),
                dict(id="inp", name="输入原图 f030", path="scenes/{item}/input.png"),
            ],
            items=ablation_items,
        ),
    ]
    if auto_items:
        tabs.append(
            dict(
                id="auto",
                name="全自动正式视频 (25帧)",
                label="代表场景",
                optlabel="档位",
                columns=3,
                ratio="1/1",
                start=0,
                note="Track B：直接调用冻结正式命令 python -m route3_ff_query.infer（零真值、零点击），展示连续 25 帧自动跟踪、对焦与精修效果。",
                opts=[dict(id="1x", name="标称 1x 光圈")],
                panels=[
                    dict(id="in", name="输入原片", path="auto/{item}/in/{f}.png"),
                    dict(id="def", name="正式默认 net70", path="auto/{item}/def/{f}.png"),
                    dict(id="sr", name="正式精修 --static-refine", path="auto/{item}/sr/{f}.png"),
                ],
                items=auto_items,
            )
        )

    (args.site / "data.json").write_text(
        json.dumps(dict(title="封存独立 30 场 3D 测试正式对照（冻结版本 eeced1e · 终评纠错版）", tabs=tabs), indent=1, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Built sealed-test-30 webpage at {args.site} ({len(optical_items)} scenes, {len(tabs)} tabs)", flush=True)


if __name__ == "__main__":
    main()
