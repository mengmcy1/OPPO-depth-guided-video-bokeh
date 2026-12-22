"""Show the largest actual crops and unselected 46-video coverage table."""

import argparse
import json
from pathlib import Path

import cv2

from .edge_review import save_webp
from .stats import read


def publish(args):
    survey = args.root / "survey"
    all_results = read(survey / "audit.json")
    table = all_results["clips"]
    args.web.mkdir(parents=True, exist_ok=True)
    clips = {name: read(args.web / name / "index.json") for name in args.clips}
    template = Path(__file__).with_name("visibility_clips.html").read_text()
    with (args.web / "clips.html").open("x") as f:
        f.write(template.replace("__EXAMPLES__", json.dumps(clips)))
    html = [
        """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>实拍扩展 · 断边修正</title><meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="data:,"><link rel="stylesheet" href="../review/style.css">
<style>
main{max-width:1360px}section{margin:20px 0}h1{font-size:22px}h2{font-size:18px;margin:12px 0}
h3{font-size:15px;margin:8px 0}p{font-size:15px;line-height:1.55}
.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px}
.grid a{display:block;color:var(--accent);font-size:14px}img{width:100%;display:block;margin-top:4px}
table{width:100%;text-align:right;border-collapse:collapse;margin:10px auto;font-size:14px}
td,th{padding:5px;border-bottom:1px solid var(--line)}th:first-child,td:first-child{text-align:left}
details{margin:18px 0;padding:10px 0}summary{cursor:pointer}
@media(max-width:790px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}table{font-size:12px}td,th{padding:4px}}
</style><main><header><h1>实拍扩展 · 46 段</h1><nav><a href="../steps-final/index.html">山羊断边</a>
<a href="../steps-final/cards.html">合成对照</a><a href="clips.html">同步视频</a></nav></header>
<p>每段取前 25 帧，分别用 VDA 和 Depth Pro 2 L。固定跟焦，两种先验不强制达到相同的虚化半径。
按画面中变化最大的 128 × 96 窗口排序，下载链接为无损原尺寸图。差异大不代表改善。</p>
<p>改动帧只要求有一个像素改变。明显变化帧要求至少 100 个像素有通道变化超过 8 个色阶。该统计只说明影响范围。这些视频没有光学真值。</p>"""
    ]
    for p, label in (("vda", "VDA"), ("dpL", "Depth Pro 2 L")):
        stats = all_results["summary"][p]
        html.append(
            f"<h2>{label}</h2><p>46 段中 {stats['active']} 段有改动，"
            f"{stats['strong']} 段达到明显变化计数条件。共 1,150 帧，"
            f"其中 {stats['changed_frames']} 帧有改动，{stats['strong_frames']} 帧达到计数条件。</p>"
        )
        for code in stats["top"]:
            sample = table[code][p]
            if sample["peak_frame"] is None:
                continue
            import numpy as np

            with np.load(survey / "audit" / code / (p + ".npz")) as data:
                html.append(
                    f"<section><h3>{code} · 第 {sample['peak_frame']} 帧 · "
                    f'最强窗口平均差 {sample["score"]:.2f} 色阶</h3><div class="grid">'
                )
                for k, cap in [
                    ("rgb", "原片"),
                    ("base", "原版"),
                    ("candidate", "断边修正"),
                    ("delta", "绝对差 ×4"),
                ]:
                    target = args.web / f"{code}-{p}-{k}.webp"
                    save_webp(target, data[k][:, :, ::-1])
                    html.append(f'<a href="{target.name}">{cap}<img src="{target.name}" alt="{cap}"></a>')
                html.append("</div></section>")
    html.append(
        "<details><summary>逐段数据 · 改动帧数和明显变化帧数</summary><table><thead><tr>"
        "<th>片段</th><th>VDA 改动</th><th>VDA 明显</th><th>DP2 L 改动</th><th>DP2 L 明显</th>"
        "</tr></thead><tbody>"
    )
    for name, group in table.items():
        cells = "".join(f"<td>{group[p][key]}</td>" for p in ("vda", "dpL") for key in ("frames", "strong"))
        html.append(f"<tr><td>{name}</td>{cells}</tr>")
    html.append("</tbody></table></details></main></html>")
    with (args.web / "index.html").open("x") as f:
        f.write("".join(html))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--web", type=Path, required=True)
    cli.add_argument("--clips", nargs="+", required=True)
    cv2.setNumThreads(1)
    publish(cli.parse_args())
