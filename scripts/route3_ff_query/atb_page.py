"""Synchronized comparison with Any-to-Bokeh: fixed focus, focus pull and labelled 3D scenes."""

import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from .davis import EXAMPLES
from .overall_real import directory
from .relief_page import psnr, webp

CLIPS = {"goat": "山羊", "dog": "跑犬", "blackswan": "天鹅", "camel": "骆驼", "car-turn": "转弯汽车", "dance-twirl": "旋转舞蹈", "libby": "栏杆后的狗", "bmx-trees": "树后骑车",
         "motocross-jump": "越野摩托", "breakdance": "街舞", "horsejump-high": "跳马", "cows": "牛"}
SCENES = {"041": "凳子", "000": "玩具大象", "295": "鞋与地面", "010": "玩具狮子", "020": "圆筒", "214": "花瓶", "285": "玩具架", "071": "栅格", "091": "细栏杆", "203": "白板边缘", "152": "人偶与绿笔", "111": "放射细丝", "142": "印有实物图案的盒子", "224": "塑料筐"}
# Drawn with a fixed seed from DAVIS clips that played no part in designing the contour network.
UNSEEN = {"planes-water": "雨中客机", "kid-football": "踢球男孩", "lady-running": "奔跑的女士", "pigs": "猪群", "dancing": "街头舞者", "boxing-fisheye": "拳击", "color-run": "彩色跑", "skate-park": "滑板场",
          "bike-packing": "打包自行车", "night-race": "夜间赛车", "rallye": "拉力赛车", "tractor-sand": "沙地拖拉机"}
OPTS = [dict(id=f"{p}-{s}", p=p, s=t, name=n) for p, s, t, n in (  # the two the user finds best come first
    ("vda", "nominal", "", "VDA · 标称强度"), ("dpL", "matched", "-matched", "Depth Pro 2 L · 强度对齐"),
    ("vda", "matched", "-matched", "VDA · 强度对齐"), ("dpL", "nominal", "", "Depth Pro 2 L · 标称强度"))]


def run(args):
    out = args.site / "atb-compare"
    out.mkdir(exist_ok=True)
    jobs = []

    def copy(a, b, quality=92):
        im = cv2.imread(str(a))
        if im is None:
            raise FileNotFoundError(a)
        webp(b, im, quality)

    with ThreadPoolExecutor(14) as pool:
        lists = {"hold": [], "pull": []}
        for lens, root in (("hold", args.hold), ("pull", args.pull)):
            for k, name in CLIPS.items():
                src = root / k
                if not (src / "log.json").exists():
                    print("missing", lens, k)
                    continue
                frames = sorted(p.name for p in (src / "input").glob("*.png"))
                lists[lens].append(dict(id=k, name=name, frames=len(frames)))
                for f in frames:
                    j = Path(f).stem + ".webp"
                    if lens == "pull":
                        jobs.append(pool.submit(copy, src / "input" / f, out / f"input/{k}/{j}"))
                    for p in ("vda", "dpL"):
                        if lens == "pull":
                            atb = args.atb / k / p / "atb"
                        else:
                            atb = args.real / "atb" / p / k if k in EXAMPLES else directory(SimpleNamespace(out=args.archive), k, p, "ATB")
                        jobs.append(pool.submit(copy, atb / f, out / f"{lens}/{k}/{p}/atb/{j}"))
                        for a in ("clean", "also", "contour"):
                            for tail in ("", "-matched"):
                                jobs.append(pool.submit(copy, src / p / (a + tail) / f, out / f"{lens}/{k}/{p}/{a}{tail}/{j}"))
        unseen = []
        for k, name in UNSEEN.items() if args.unseen else ():
            frames = sorted((args.unseen / "input" / k).glob("*.png"))
            unseen.append(dict(id=k, name=name, frames=len(frames)))
            for a in ("input", "atb", "default", "candidate", "calm"):
                pictures = frames if a == "input" else sorted((args.unseen / a / k / "take-00").glob("*.png"))
                if len(pictures) != len(frames):
                    raise ValueError((k, a, len(pictures)))
                for f, b in zip(frames, pictures):
                    jobs.append(pool.submit(copy, b, out / f"unseen/{k}/{a}/{f.stem}.webp"))
        scenes = []
        for k, name in SCENES.items():
            path = next((args.shape / "frames").glob(f"training-{k}*.npz"))
            joint = np.load(args.joint / f"training-{k}.npz")
            y, z = np.load(args.plain / "frames" / path.name), np.load(path)
            b = [np.load(q / "frames" / path.name) for q in (args.static, args.sweep) if (q / "frames" / path.name).exists()]
            if not b:
                print("no baseline", k)
                continue
            x = np.load(args.batch / "batch" / path.stem / "x.npy", mmap_mode="r")
            values = {}
            for t in ("near", "middle", "far"):
                truth = z[f"{t}-target"]
                # The strength that suits this scene best, chosen with the reference, in favour of the baseline.
                atb = max((q[n] for q in b for n in q.files if n.startswith(t + "-atb")), key=lambda im: psnr(im, truth))
                pics = {"atb": atb, "clean": y[f"{t}-repair-fill"], "also": z[f"{t}-repair-fill"], "joint": joint[t]}
                values[t] = {a: "%.1f dB" % psnr(im, truth) for a, im in pics.items()}
                errors = {a + "-error": cv2.applyColorMap(np.clip(np.abs(im.astype("f") - truth).max(-1) * 6, 0, 255).astype("u1"), cv2.COLORMAP_INFERNO)[:, :, ::-1] for a, im in pics.items()}
                for a, im in ({"input": np.array(x[:, :, :3]), "truth": truth} | pics | errors).items():
                    jobs.append(pool.submit(webp, out / f"scenes/{k}-{t}/{a}.webp", im[:, :, ::-1].copy(), 95))
            scenes.append(dict(id=k, name=name, values=values))
        for j in jobs:
            j.result()
    c, s = "{item}/{p}/", "scenes/{item}-{opt}/"
    source = dict(id="input", name="输入原片", path="input/{item}/{f}.webp")
    same = "两种方法使用相同的输入帧、主体、深度和焦点。“强度对齐”用固定倍率缩小我们的光圈，让背景虚化程度接近 Any-to-Bokeh。"
    ours = lambda lens: [dict(id="clean", name="我们 · 默认版", hint="抗错位权重", path=lens + c + "clean{s}/{f}.webp"), dict(id="also", name="我们 · 新候选", hint="清除假主体，修正遮挡、归属与亮度", path=lens + c + "also{s}/{f}.webp"),
                         dict(id="contour", name="我们 · 联合预测", hint="研究中，轮廓判断已平滑，光圈采样 64", path=lens + c + "contour{s}/{f}.webp")]  # noqa: E731
    tabs = [
        dict(id="hold", name="实拍 · 固定焦距", label="片段", items=lists["hold"], optlabel="深度与强度", opts=OPTS, columns=3,
             note="焦点始终在主体上。请重点看主体轮廓外有没有划痕、麻点和重影，主体细节有没有被改动。旋转舞蹈看第 4 到 9 帧的手臂和第 8 帧的肘窝，越野摩托看第 14 到 20 帧的轮胎边缘。“联合预测”已换成修正版，请和新候选对比：旋转舞蹈第 5 帧手臂下的墨镜黑线是否还突兀，街舞第 22 帧膝盖外的光圈，跑犬第 14 到 16 帧的尾巴，越野摩托第 16 到 20 帧的轮胎边。仍有的缺点：旋转舞蹈第 8 帧肘窝里有一小块墨镜，跳马第 3 帧（Depth Pro 2 L）白裤上有淡灰斑。" + same,
             panels=[source, dict(id="atb", name="Any-to-Bokeh", path="hold/" + c + "atb/{f}.webp"), *ours("hold/")]),
        dict(id="pull", name="实拍 · 拉焦", label="片段", items=lists["pull"], optlabel="深度与强度", opts=OPTS, columns=3,
             note="第 5 到 21 帧，焦点从主体移到背景。请重点看主体变虚时的边缘，以及背景里远近交界处有没有清晰的细线。" + same,
             panels=[source, dict(id="atb", name="Any-to-Bokeh", path="pull/" + c + "atb/{f}.webp"), *ours("pull/")]),
        *([dict(id="unseen", name="新片段 · 点一次主体", label="片段", items=unseen, optlabel="深度", opts=[dict(id="vda", name="VDA · 标称强度")], columns=3,
                note="12 段没有参与过轮廓设计的 DAVIS 片段，用固定种子抽出。主体取首帧标注的最中心一点，焦点始终在主体上，深度用 VDA，标称强度。重点看：打包自行车第 20 帧帽檐、奔跑的女士第 24 帧衣边，新候选去掉了默认版的刻痕和蓝晕。夜间赛车第 4 帧的左后视镜、滑板场第 14 帧的黑帽顶，联合预测把它们抹掉了，新候选保留完好。Any-to-Bokeh 使用相同的深度、主体和焦点。",
                panels=[dict(source, path="unseen/{item}/input/{f}.webp"), dict(id="atb", name="Any-to-Bokeh", path="unseen/{item}/atb/{f}.webp"),
                        dict(id="clean", name="我们 · 默认版", path="unseen/{item}/default/{f}.webp"), dict(id="also", name="我们 · 新候选", path="unseen/{item}/candidate/{f}.webp"),
                        dict(id="contour", name="我们 · 联合预测", path="unseen/{item}/calm/{f}.webp")])] if unseen else []),
        dict(id="scenes", name="三维场景（有真值）", label="场景", items=scenes, optlabel="焦点", opts=[dict(id="near", name="近焦"), dict(id="middle", name="中间"), dict(id="far", name="远焦")], start=2, columns=5, ratio="1/1",
             note="留出场景，未参与训练。Any-to-Bokeh 的输入是同一帧重复成的静止短视频，虚化强度逐场取最接近真值的一档。我们的三版在这里都带主体起伏。请看栅格、放射细丝和细栏杆：联合预测把细杆后面的背景恢复得更干净。误差图越暗越接近真值。",
             panels=[dict(id="truth", name="光学真值", path=s + "truth.webp"), dict(id="atb", name="Any-to-Bokeh（最优强度）", path=s + "atb.webp"), dict(id="clean", name="我们 · 默认版", path=s + "clean.webp"), dict(id="also", name="我们 · 新候选", path=s + "also.webp"), dict(id="joint", name="我们 · 联合预测", path=s + "joint.webp"),
                     dict(id="input", name="输入", path=s + "input.webp"), dict(id="ae", name="Any-to-Bokeh 误差 ×6", path=s + "atb-error.webp"), dict(id="ce", name="默认版误差 ×6", path=s + "clean-error.webp"), dict(id="ne", name="新候选误差 ×6", path=s + "also-error.webp"), dict(id="je", name="联合预测误差 ×6", path=s + "joint-error.webp")]),
    ]
    (out / "data.json").write_text(json.dumps(dict(title="与 Any-to-Bokeh 对照", tabs=tabs), ensure_ascii=False))
    shutil.copy(Path(__file__).with_name("relief_page.html"), out / "index.html")
    print({k: len(v) for k, v in lists.items()}, "scenes", len(scenes), "MB", round(sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("site", "hold", "pull", "atb", "real", "archive", "plain", "shape", "static", "sweep", "batch", "joint"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--unseen", type=Path, help="input, atb, default, candidate and calm of clips outside the design set")
    run(p.parse_args())
