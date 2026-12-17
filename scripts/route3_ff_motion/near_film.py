"""A small codec-independent view and full-speed crops from the paired motion trials."""

import base64
import itertools

import cv2
import numpy as np
import torch
from route3_ff_visuals import grid, writer

from route3_ff_motion.camera_report import R3
from route3_ff_motion.camera_review import check_mp4, url
from route3_ff_motion.near_mixed import (
    DEST,
    SHOTS,
    assets,
    associate,
    crop,
    inputs,
    projection,
)
from route3_ff_motion.rack_gallery import rgb, write_review
from route3_ff_motion.rack_probe import (
    SIZE,
    ground_truth,
    measure,
    pole_masks,
    resize,
    stats,
)
from route3_ff_motion.rack_stress import specs
from route3_ff_motion.rack_video import NEAR_WEIGHTS, THIN_WEIGHTS
from route3_ff_motion.render import restore
from route3_ff_motion.stability import read
from src.ff_near import NearLayer
from src.ff_shutter import ShutterPlate

FOLDER = DEST.parent
HTML = FOLDER / "OPPO-twin-bars.html"
MOVIE = FOLDER / "OPPO-twin-bars.mp4"

STILLS = ("pair-01-06-L", "pair-09-06-L", "pair-13-06-R", "pair-05-06-L", "pair-05-16-L", "pair-09-16-L")
GLOSSARY = {
    "auto": ["原自动版", "全段共用判断", "原来整段决定是否使用第三层。"],
    "select": ["跨帧判断", "逐根检查", "同一物体连续出现且有前方证据时，整条轨迹共用薄层修正权重。"],
    "local": ["逐帧判断", "不关联相邻帧", "同一位置有足够的深度证据才修正，观察轮廓是否突然变宽。"],
    "lookup": ["反查", "同分层对照", "复用跨帧判断的分层，光圈成像改成在每个输出位置反查。"],
}


def preview(frame, exact):
    if exact:
        return url(frame)
    ok, z = cv2.imencode(".webp", frame[:, :, ::-1], [cv2.IMWRITE_WEBP_QUALITY, 94])
    assert ok and cv2.imdecode(z, cv2.IMREAD_COLOR).shape == frame.shape
    return "data:image/webp;base64," + base64.b64encode(z).decode("ascii")


def pack(j, raw, views):
    np.testing.assert_array_equal(views["raw"], crop(raw))
    return dict(
        n=j + 1,
        context=url(cv2.resize(raw, (384, 216), interpolation=cv2.INTER_AREA), ".jpg"),
        box=[344 / 1024, 104 / 576, 336 / 1024, 368 / 576],
        images={k: preview(v, j == 5) for k, v in views.items()},
    )


def archived(code):
    grid = rgb(DEST / (code + ".png"))
    rows = [v for row in np.vsplit(grid, 3) for v in np.hsplit(row, 3)]
    return dict(
        zip(("raw", "ref", "ATB", "two", "old", "balanced", "witness", "select", "lookup"), rows, strict=True)
    )


def scene_label(code):
    _, idx, width, side = code.split("-")
    return f"{idx} · " + ("左杆在前" if side == "L" else "右杆在前") + f" · {int(width)} px"


def replay(code, networks, plate, writer):
    data = read(DEST / (code + ".json"))
    q, m, f, focus, t, plan = specs(code, folder=DEST)
    row, front, rear = assets(code)
    images = list(inputs(code))
    history = associate(images, q, m, f, networks["balanced"])
    assert history.summary() == data["decision"]["tracks"]
    with np.load(FOLDER / "inspect" / (code + ".npz")) as z:
        control = z["atb"]
    original = archived(code)
    frames = []
    checks = []
    prev = None
    for j, image in enumerate(images):
        x = resize(image)
        mask = cv2.resize(m[j].astype("uint8"), SIZE, interpolation=cv2.INTER_NEAREST_EXACT) > 0
        d = resize(q[j].astype("f") / 255)
        out, _, _ = projection(
            x, mask, d, float(f[j]), float(focus[j]), networks, plate, plan["auto"], (history, j)
        )
        raw, ref, subject = ground_truth(row, front, j, float(t[j]), behind=True, back_strip=rear)
        np.testing.assert_array_equal(raw, image)
        images_to_check = {k: out[k] for k in ("auto", "select", "local", "lookup")}
        measures, prev = measure(images_to_check, ref, pole_masks(front[2], subject), prev)
        checks.append(measures)
        views = dict(
            raw=crop(x), ref=crop(ref), ATB=control[j], **{k: crop(v) for k, v in images_to_check.items()}
        )
        if j == 5:
            for k, v in original.items():
                np.testing.assert_array_equal(v, views[k] if k in views else crop(out[k]))
        frames.append(pack(j, x, views))
        panel = grid(
            "同色双杆   " + scene_label(code) + f"    /    第 {j + 1:02d} 帧",
            ["原片", "光学参考", "ATB", "原自动版", "跨帧判断"],
            [[views[k] for k in ("raw", "ref", "ATB", "auto", "select")]],
            w=336,
            sub="焦点由主体移向远景   ·   换焦进度 "
            + f"{t[j] * 100:.0f}%"
            + "   ·   "
            + ("启用近层" if plan["auto"] else "回退到两层"),
        )
        writer.append_data(np.asarray(panel))
    score = stats(checks, list(images_to_check))
    for area in ("full", "near_edge"):
        for method, v in score[area].items():
            np.testing.assert_allclose(v, data["scores"][area][method], atol=0.0001, rtol=0)
    return frames


@torch.inference_mode()
def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if MOVIE.exists() or HTML.exists():
        raise FileExistsError(MOVIE)
    plate = restore(ShutterPlate(), R3 / "shutter/plates/fit/net.pt")
    nets = {
        "old": restore(NearLayer(), NEAR_WEIGHTS),
        "balanced": restore(NearLayer(infer_missing=True), THIN_WEIGHTS),
    }
    entries = []
    with writer(MOVIE, 5) as film:
        for code in SHOTS + STILLS:
            data = read(DEST / (code + ".json"))["decision"]
            if code in SHOTS:
                frames = replay(code, nets, plate, film)
                options = ["select", "local", "lookup"]
            else:
                x = resize(next(itertools.islice(inputs(code), 5, 6)))
                old = archived(code)
                images = {k: old[k] for k in ("raw", "ref", "ATB", "select", "lookup")}
                images["auto"] = old["old" if data["auto"] else "two"]
                frames = [pack(5, x, images)]
                options = ["select", "lookup"]
            active = data["auto"]
            note = "两根杆颜色相同。中间焦点应该只让后杆清晰。"
            if not active:
                note += "这段漏检了前杆，两个自动版本均沿用两层。"
            elif not data["tracks"]["used"]:
                note += "已启用三层，没有轨迹满足薄层修正条件。"
            else:
                note += "比较主体前方的细杆是否有一段突然变窄。"
            if code == "pair-09-16-L":
                note += "原三层的前杆更接近参考，跨帧版加重了虚化。"
            short = scene_label(code)
            entries.append(
                dict(
                    key=code,
                    title=short,
                    short=short,
                    kind="合成 · 拉焦 · " + ("11 帧" if len(frames) > 1 else "中点"),
                    note=note,
                    frames=frames,
                    left="auto",
                    modes=options,
                )
            )
            print(code, len(frames), flush=True)
    check_mp4(MOVIE, len(SHOTS) * 11, size=(1752, 494))
    write_review(
        HTML,
        entries,
        extra=GLOSSARY,
        caption="第 6 帧保留无损局部图，其他帧为网页压缩预览。杆宽和 8 px 参考半径按 720p 计，局部画面来自 576p 直接渲染。",
    )


if __name__ == "__main__":
    main()
