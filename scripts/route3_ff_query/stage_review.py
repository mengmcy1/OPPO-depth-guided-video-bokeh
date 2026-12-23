"""Local review of actual archived output images and measured per-clip values."""

import argparse
import json
from pathlib import Path

import numpy as np

from .stats import read
from .surface_summary import once

CLIPS = (
    "goat",
    "horn",
    "dog",
    "blackswan",
    "dog-agility",
    "libby",
    "shooting",
    "swing",
    "gold-fish",
    "tuk-tuk",
    "stroller",
    "kite-surf",
    "lindy-hop",
    "crossing",
    "boxing-fisheye",
    "snowboard",
    "bmx-bumps",
    "rallye",
    "motorbike",
    "drift-turn",
    "rope-detail",
)
RISKS = {"rallye", "motorbike", "drift-turn", "bmx-bumps", "rope-detail"}
NAMES = ("base", "mixed", "paired", "atb")
METRICS = ("VEPI_public_mp4", "boundary_change", "core_texture", "exterior_texture")


def movies(site):
    shots = {}
    for name in CLIPS:
        meta = read(site / f"reader/{name}/frames.json")
        if len(meta["rows"]) != 25:
            raise ValueError(name)
        # Keep only the keys this entry point uses. Source pages keep
        # all columns including the unquantified difference images.
        rows = []
        for raw in meta["rows"]:
            row = [raw["raw"]]
            for p in ("vda", "dpL"):
                for tag in NAMES:
                    row.append(raw[f"{p}-{tag}"])
            rows.append(row)
        shots[name] = dict(
            rows=rows,
            index=meta["frame"] - 1,
            box=meta["box"],
            clip=meta["clip"],
            source="cases" if name in RISKS else "index",
        )
    return shots


def counts(v):
    return [v[t] for t in ("greater", "less", "tie")]


def real(data, archive, p):
    reference = data["real"]
    table = reference[p]
    extra = archive["priors"][p]["clips"]
    labels = archive["videos"]
    if [u["id"] for u in labels] != reference["order"]:
        raise ValueError("Clip order differs")
    allrows = {}
    for i, name in enumerate(reference["order"]):
        x = extra[i]
        record = {"n": labels[i]["ids"], "input": labels[i]["wh"], "set": labels[i]["set"]}
        for c, j in enumerate((0, 2)):
            field = METRICS[c]
            initial = x["base"][j]
            record[field] = [
                initial,
                *[initial + table[k][field]["delta"][i] for k in NAMES[1:3]],
                x["atb"][j],
            ]
        allrows[name] = record
    pooled = {}
    for name in ("all", "single", "multiple", "old", "new"):
        result = []
        for k in METRICS:
            mix = table["mixed"][k][name]
            plus = table["paired"][k][name]
            values = [mix["base"], mix["candidate"], plus["candidate"], mix["atb"]]
            result.append(dict(means=values, wins=counts(mix["paired"]), ci=mix["paired"]["ci95_mean"]))
            if name == "all" and k in METRICS[:2]:
                np.testing.assert_allclose(np.mean([q[k] for q in allrows.values()], 0), values, atol=3.0e-8)
        pooled[name] = result
    return dict(scores=pooled, clips=allrows)


def film(data, p):
    main = data["synthetic"][p]
    plus = main["paired"]
    old = main["atb"]
    all_scores = [
        main["mixed"]["groups"]["all"]["before"],
        main["mixed"]["groups"]["all"]["after"],
        plus["groups"]["all"]["after"],
        old,
    ]
    metrics = ("PSNR", "pooled_boundary", "visible", "SSIM", "LPIPS", "RM", "FD")
    dynamic = data["dynamic"][p]
    return dict(
        synthetic=[[d.get(k, d.get("boundary")) for k in metrics] for d in all_scores],
        dynamics=[
            [
                dynamic["mixed"][k]["all"]["before"]["clip_db"],
                dynamic["mixed"][k]["all"]["after"]["clip_db"],
                dynamic["paired"][k]["all"]["after"]["clip_db"],
            ]
            for k in ("hold", "pull")
        ],
        wins=counts(main["mixed"]["against_atb"]["PSNR"]),
        extra=main["extra"]["visible"]["pooled"],
        baseline=main["mixed"]["paired_zones"]["visible"]["pooled"],
    )


def cost(data, p):
    if "speed" not in data:
        return None
    r = data["speed"]
    times = [r["arms"][k][p] for k in NAMES[:3]]
    x = r["archived_atb"][p]
    return [
        *[[t["total_s"], t["fps"], t["allocated_gib"], t["reserved_gib"]] for t in times],
        [x["seconds"], x["fps"], x["allocated_gib"], x["reserved_gib"]],
    ]


def calibrated(record, p):
    if not record:
        return None
    main = record["results"][p]
    field = main["radii"]["exterior"]
    label = field["radius"]
    order = ("atb", "base", "base_gain", "paired", "paired_gain")
    return dict(
        n=field["n"],
        gain=record["fit"][p]["main"]["gain"],
        source=record["fit"][p]["main"]["n"],
        comparisons=[
            [
                label[t]["median"],
                label[t].get("mae"),
                *[main["groups"]["all"]["metrics"][key]["values"][t]["mean"] for key in METRICS[:2]],
            ]
            for t in order
        ],
    )


def static(info, coverage):
    studies = [
        (("both", "tent"), info, "联合监督，二维前投"),
        (("both", "single"), info, "联合监督，单帧读出"),
    ]
    if coverage:
        studies.extend(
            [
                (pair, coverage, label)
                for pair, label in [
                    (("both", "axial_zero"), "联合监督，去掉光轴厚度"),
                    (("both", "axial_disk"), "联合监督，固定平均扩散"),
                    (("ray_color", "ray_push"), "加权颜色，二维前投"),
                    (("ray_color", "ray_single"), "加权颜色，单帧读出"),
                    (("ray_color", "original"), "加权颜色对旧高斯"),
                ]
            ]
        )
    output = []
    for (m, b), r, label in studies:
        table = r["table"] if r is info else r["results"]
        key = m + "-" + b
        output.append(
            [
                label,
                [
                    [table[s]["paired"][key][zone]["pooled"] for s in ("1217", "17")]
                    for zone in ("near_edge", "far_weighted", "middle_full")
                ],
            ]
        )
    return output


def create(args):
    video = read(args.video)
    ref = read(args.archive)
    trial = read(args.calibration) if args.calibration else None
    cover = read(args.coverage) if args.coverage else None
    doc = dict(
        movies=movies(args.site),
        optics=static(read(args.optics), cover),
        rows={
            p: dict(
                real=real(video, ref, p),
                film=film(video, p),
                cost=cost(video, p),
                strength=calibrated(trial, p),
            )
            for p in ("vda", "dpL")
        },
    )
    if args.joint:
        summary = read(args.joint)
        if not (args.site / "dec24/joint.png").is_file():
            raise FileNotFoundError(
                "Export the matched joint diagnostic with angular_joint_summary --sheet first."
            )
        doc["joint"] = summary["headline"]
    data = json.dumps(doc, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    text = Path(__file__).with_suffix(".html").read_text().replace("__PAYLOAD__", data)
    dest = args.site / "dec24"
    dest.mkdir(exist_ok=True)
    once(dest / args.page, text)
    print(dest / args.page, len(text.encode()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("site", "video", "archive", "optics"):
        parser.add_argument("--" + k, type=Path, required=True)
    for k in ("coverage", "calibration", "joint"):
        parser.add_argument("--" + k, type=Path)
    parser.add_argument("--page", default="index.html", choices=("index.html", "preview.html", "check.html"))
    create(parser.parse_args())
