"""Scene-paired statistics for split-pupil colour and occlusion tests."""

import numpy as np
from route3_ff_optics.data import dump, split

from .inputs import DEST
from .pupil_capture import FRAMES, HERE
from .stats import compare_sse, db, read
from .tables import numeric, write_csv

CONTRASTS = [
    ("coherent", "base"),
    ("coherent17", "base17"),
    ("coherent", "local_joint"),
    ("coherent17", "local17"),
    ("coherent", "push_joint"),
    ("coherent17", "push17"),
    ("coherent", "coherent-round"),
    ("coherent17", "coherent17-round"),
    ("coherent", "coherent-perp"),
    ("coherent17", "coherent17-perp"),
    ("coherent", "coherent-push"),
    ("coherent17", "coherent17-push"),
    ("coherent:set_plane", "coherent"),
    ("coherent:trust_two", "coherent:set_plane"),
    ("coherent", "coherent:color"),
    ("joint-spatial", "joint-planar"),
    ("joint-polar", "coherent"),
]
NON_RGB = (
    "visible_ownership",
    "switch_pair",
    "switch_order_error",
    "response",
    "flip_response",
    "null_response",
)
MAIN = (
    "integrated_edge",
    "halves_edge",
    "individual_edge",
    "response",
    "disoccluded",
    "recoverable",
    "visible_ownership",
    "switch_pair",
)


def per_scene(items, arm, tag):
    scores = [v["results"][arm]["metrics"][tag] for v in items]
    return {key: np.array([e[key] for e in scores], dtype="d") for key in scores[0]}


def totals(values):
    d = {}
    for name, rows in values.items():
        n, err = rows.sum(0)
        if n:
            d[name] = err / n if name in NON_RGB else db(n, err)
    if d.get("null_response", 0) > 0:
        d["response_fraction"] = d["response"] / d["null_response"]
        d["reverse_fraction"] = d["flip_response"] / d["null_response"]
    return d


def section(items):
    counts = {}
    quality = {}
    pairs = {}
    for tag in ("near", "far", "middle"):
        arms = {k: per_scene(items, k, tag) for k in items[0]["results"]}
        quality[tag] = {key: totals(x) for key, x in arms.items()}
        counts[tag] = {k: int(v[:, 0].sum()) for k, v in arms["coherent"].items()}
        pairs[tag] = {}
        for a, b in CONTRASTS:
            contrast = {}
            for k in MAIN:
                if k not in arms[a]:
                    continue
                z = compare_sse(arms[a][k], arms[b][k])
                if z:
                    contrast[k] = {
                        "gain": z["pooled"],
                        "ci": z["ci95_pooled"],
                        "median": z["median"],
                        "n": z["n"],
                        "wins": z["greater"],
                        "losses": z["less"],
                    }
            pairs[tag][a + " minus " + b] = contrast
    return {"scenes": len(items), "counts": counts, "quality": quality, "pair": pairs}


def export(rows):
    data = []
    for r in rows:
        for method, item in r["results"].items():
            if item["zero"] != 0:
                raise ValueError(method)
            for focus, fields in item["metrics"].items():
                for region, (n, e) in fields.items():
                    value = (e / n if n else None) if region in NON_RGB else db(n, e)
                    data.append(
                        [
                            r["name"],
                            r["category"],
                            method,
                            focus,
                            region,
                            int(n),
                            numeric(e),
                            numeric(value),
                            "MSE" if region in NON_RGB else "PSNR_dB",
                        ]
                    )
    write_csv(
        "pupil.csv",
        ["场景", "类别", "方法", "光圈和焦点", "测量", "像素或光线数", "误差平方和", "结果", "单位"],
        data,
    )
    diagnostics = []
    captures = [read(FRAMES / k / "ready.json") for k in split()[1]]
    for r in captures:
        for trial in r["methods"]:
            q = trial["repeat"]
            diagnostics.append(
                [
                    r["name"],
                    trial["setting"],
                    r["center_mae"],
                    r["center_p99"],
                    r["center_max"],
                    trial["focus_m"],
                    trial["stop"],
                    r["spp"],
                    q["index"],
                    q["mse"],
                    q["p99"],
                    r["seconds"],
                ]
            )
    write_csv(
        "pupil-calibration.csv",
        [
            "场景",
            "设置",
            "针孔MAE",
            "针孔p99",
            "针孔最大差",
            "对焦距离m",
            "光圈值",
            "采样数",
            "噪声复核位置",
            "重复MSE",
            "重复差p99",
            "整场秒数",
        ],
        diagnostics,
    )
    c = [v["center_mae"] for v in captures]
    noise = {
        k: float(-10 * np.log10(np.mean([meta["methods"][i]["repeat"]["mse"] for meta in captures])))
        for i, k in enumerate(("near", "far", "middle"))
    }
    assert len({z["spp"] for z in captures}) == 1
    return {
        "spp": captures[0]["spp"],
        "max_mean_center": max(c),
        "max_p99_center": max(v["center_p99"] for v in captures),
        "max_delta_center": max(v["center_max"] for v in captures),
        "repeat_dB": noise,
        "total_capture_s": sum(s["seconds"] for s in captures),
    }


def run():
    data = [read(HERE / "scores" / (s + ".json")) for s in split()[1]]
    assert [r["name"] for r in data] == split()[1]
    assert len(data) == 30
    groups = {"all": data, "thin": [r for r in data if r["category"] == "thin_structure"]}
    result = {"calibration": export(data)}
    for tag, group in groups.items():
        result[tag] = section(group)
        print(tag)
        for name in ("near", "far", "middle"):
            for key in ("base", "local_joint", "push_joint", "coherent-round"):
                pair = result[tag]["pair"][name]["coherent minus " + key]
                print(
                    name,
                    key,
                    *(
                        f"{z}={pair[z]['gain']:+.3f}"
                        for z in ("halves_edge", "individual_edge", "response", "recoverable")
                        if z in pair
                    ),
                )
    path = DEST / "statistics/pupil.json"
    if path.exists():
        assert read(path) == result
    else:
        dump(path, result)


if __name__ == "__main__":
    run()
