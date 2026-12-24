"""Publish synchronized real clips and labelled static scenes to the local review site."""

import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

CLIPS = {"goat": "山羊", "blackswan": "天鹅", "dog": "跑犬", "camel": "骆驼", "car-turn": "转弯汽车", "dance-twirl": "旋转舞蹈"}
SCENES = {"041": "凳子", "030": "灯泡盒", "295": "鞋与地面", "010": "玩具狮子", "020": "圆筒", "214": "花瓶", "265": "熨斗", "142": "印有实物图案的盒子（反例）", "224": "塑料筐（已退回平面）", "111": "放射细丝", "101": "极细网格（跟踪漏掉多数细线）"}


def webp(path, im, quality=93):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), im, [cv2.IMWRITE_WEBP_QUALITY, quality])


def psnr(a, b):
    return -10 * np.log10(max(np.square(a.astype("f") - b).mean() / 65025, 1e-12))


def run(args):
    out = args.site / "relief"
    out.mkdir(exist_ok=True)
    jobs = []
    with ThreadPoolExecutor(12) as pool:
        clips = []
        for k, name in CLIPS.items():
            src = args.video / k
            if not (src / "log.json").exists():
                continue
            frames = sorted(p.name for p in (src / "input").glob("*.png"))
            clips.append(dict(id=k, name=name, frames=len(frames)))
            for f in frames:
                j = Path(f).stem
                jobs.append(pool.submit(lambda a, b: webp(b, cv2.imread(str(a))), src / "input" / f, out / f"clips/{k}/input/{j}.webp"))
                for p in ("vda", "dpL"):
                    for arm, tag in (("flat", "flat"), (args.run, "relief")):
                        jobs.append(pool.submit(lambda a, b: webp(b, cv2.imread(str(a))), src / p / arm / f, out / f"clips/{k}/{p}/{tag}/{j}.webp"))
                    jobs.append(pool.submit(lambda a, b: webp(b, cv2.applyColorMap(cv2.imread(str(a), 0), cv2.COLORMAP_TWILIGHT_SHIFTED), 85), src / p / f"{args.run}-height" / f, out / f"clips/{k}/{p}/height/{j}.webp"))
        scenes = []
        for k, name in SCENES.items():
            path = next((args.root / "eval" / args.study / "frames").glob(f"training-{k}*.npz"))
            z = np.load(path)
            other = args.sharp / "eval/sharp/frames" / path.name
            s = np.load(other) if other.exists() else None
            x = np.load(args.batch / "batch" / path.stem / "x.npy", mmap_mode="r")
            y = np.load(args.batch / "batch" / path.stem / "optics.npy", mmap_mode="r")
            truth = {"near": np.array(y[:, :, :3]), "far": np.array(y[:, :, 6:9]), "middle": z["middle-target"]}
            values = {}
            for t in ("near", "middle", "far"):
                arms = {"flat": z[f"{t}-flat"], "relief": z[f"{t}-{args.run}"]}
                if s is not None:
                    arms["sharp"] = s[f"{t}-sharp"]
                sid = f"{k}-{t}"
                pics = {"input": np.array(x[:, :, :3]), "truth": truth[t], **arms}
                for a, im in pics.items():
                    jobs.append(pool.submit(webp, out / f"scenes/{sid}/{a}.webp", im[:, :, ::-1].copy(), 95))
                for a in ("flat", "relief"):
                    e = np.clip(np.abs(arms[a].astype("f") - truth[t]).max(-1) * 6, 0, 255).astype("u1")
                    jobs.append(pool.submit(webp, out / f"scenes/{sid}/{a}-error.webp", cv2.applyColorMap(e, cv2.COLORMAP_INFERNO)))
                values[t] = {a: "%.1f dB" % psnr(im, truth[t]) for a, im in arms.items()}
            scenes.append(dict(id=k, name=name, values=values))
        for j in jobs:
            j.result()
    c, s = "clips/{item}/", "scenes/{item}-{opt}/"
    tabs = [
        dict(id="pull", name="实拍拉焦", label="片段", items=clips, optlabel="深度先验", opts=[dict(id="vda", name="VDA"), dict(id="dpL", name="Depth Pro 2 L")], columns=2,
             note="第 5 到 21 帧，焦点从主体移到背景。开头焦点在主体上，两版应当完全一样。请重点看中段：主体离镜头远近不同的部位是否先后变虚，以及轮廓有没有新的细线或闪烁。实拍没有真值。",
             panels=[dict(id="input", name="输入原片", path=c + "input/{f}.webp"), dict(id="height", name="预测起伏", hint="橙近蓝远，±3 px", path=c + "{opt}/height/{f}.webp"),
                     dict(id="flat", name="现有版本", hint="主体是一个平面", path=c + "{opt}/flat/{f}.webp"), dict(id="relief", name="新版", hint="主体有起伏", path=c + "{opt}/relief/{f}.webp")]),
        dict(id="scenes", name="三维场景（有真值）", label="场景", items=scenes, optlabel="焦点", opts=[dict(id="near", name="近焦"), dict(id="middle", name="中间"), dict(id="far", name="远焦")], start=1, columns=4, ratio="1/1",
             note="留出场景，未参与训练。误差图越暗越接近真值。SHARP 是外部强基线，单图预测两层高斯，再做同样的光圈平均。",
             panels=[dict(id="input", name="输入", path=s + "input.webp"), dict(id="truth", name="光学真值", path=s + "truth.webp"), dict(id="flat", name="现有版本", path=s + "flat.webp"), dict(id="relief", name="新版", path=s + "relief.webp"),
                     dict(id="sharp", name="SHARP + 光圈平均", path=s + "sharp.webp"), dict(id="fe", name="现有版本误差 ×6", path=s + "flat-error.webp"), dict(id="re", name="新版误差 ×6", path=s + "relief-error.webp")]),
    ]
    (out / "data.json").write_text(json.dumps(dict(tabs=tabs), ensure_ascii=False))
    shutil.copy(Path(__file__).with_suffix(".html"), out / "index.html")
    print("clips", [c["id"] for c in clips], "scenes", len(scenes), "MB", round(sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("site", "root", "video", "batch", "sharp"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--run", default="soft17")
    p.add_argument("--study", default="final")
    run(p.parse_args())
