"""Summarize common-control focus pulls. Frame-level values remain under outputs."""

import argparse
import json
from pathlib import Path

import numpy as np

from route3_ff_motion.camera_report import CODES, ROOT, paired, tidy
from route3_ff_motion.rack_atb import DEPTH, FLAT, OUT, PAN, POLE, REAL

COLUMNS = ("PSNR", "SSIM", "LPIPS", "RM", "FD")
BANDS = ("full", "edge", "interior", "background")
GROUPS = {"flat": FLAT, "tilt": DEPTH, "pan": PAN, "pole": POLE}


def read(name):
    return json.loads((OUT / name).read_text())


def mean(values):
    return float(np.mean(values))


def pool(rows):
    result, motion = np.split(np.sum(rows, axis=0), 2)
    if result[0] <= 0:
        return [None, None]
    return [
        float(10 * np.log10(result[0] / max(1.0e-12, result[1]))),
        float(255 * motion[1] / motion[0]) if motion[0] > 0 else None,
    ]


def getrow(x, key, zone):
    col = 1 + x["keys"].index(key)
    count = 1 + len(x["keys"])
    if "totals" in x:
        values = x["totals"][zone]
    else:
        values = np.sum([row["sums"][zone] for row in x["frames"]], axis=0)
    assert len(values) == 2 * count
    return np.take(values, [0, col, count, count + col])


def pooled(items, arms, zones):
    result = {}
    for zone in zones:
        full = {}
        for method in arms:
            rows = [getrow(row, method, zone) for row in items]
            full[method] = pool(rows)
        result[zone] = full
    return result


def common():
    rows = {c: read(f"quality/{c}.json") for c in CODES}
    shots = {c: rows[c]["auto"] for c in CODES}
    assert len(rows) == 27 and sorted(sum(GROUPS.values(), [])) == sorted(rows)
    for x in rows.values():
        using = "three" if x["auto"] else "two"
        assert x["zones"]["full"][using] == x["zones"]["full"]["auto"]
        assert x["totals"]["full"][0] == 11 * 1024 * 576 * 3
    order = rows[CODES[0]]["keys"]
    matrix = {k: np.array([[x["mean"][k][name] for name in COLUMNS] for x in rows.values()]) for k in order}
    diff = {}
    for k in order:
        if k == "auto":
            continue
        delta = (matrix["auto"] - matrix[k]) * [1, 1, -1, -1, -1]
        if k in ("two", "three"):
            # Identical byte frames are ties. Ignore batch-position rounding
            # in network feature scores for those copies only.
            copied = np.array([shots[c] == (k == "three") for c in CODES])
            np.testing.assert_allclose(delta[copied], 0, atol=0.00001)
            delta[copied] = 0
        diff[k] = {name: paired(col) for name, col in zip(COLUMNS, delta.T, strict=True)}
    groups = {}
    for name, codes in GROUPS.items():
        records = [rows[c] for c in codes]
        groups[name] = dict(
            n=len(codes),
            averages={k: np.mean(matrix[k][[CODES.index(c) for c in codes]], axis=0) for k in order},
            pooled=pooled(records, order, ["full", "edge"]),
        )
    phases = {
        phase: {k: np.mean([x["phases"][phase]["full"][k] for x in rows.values()], axis=0) for k in order}
        for phase in ("start", "move", "end")
    }
    return dict(
        coverage=dict(clips=len(CODES), frames=297, pan_validation=read("quality/pans-check.json")),
        methods=order,
        mean_columns=list(COLUMNS),
        means={k: v.mean(0) for k, v in matrix.items()},
        pooled=pooled(list(rows.values()), order, BANDS),
        phases_equal_clip=phases,
        paired_improvement_auto=diff,
        groups=groups,
        by_clip={
            c: dict(
                auto=shots[c],
                three_frame_support=duration(rows[c]["crossing"]),
                metrics={k: matrix[k][i] for k in order},
            )
            for i, c in enumerate(CODES)
        },
    )


def duration(counts):
    return max((min(counts[i : i + 3]) for i in range(len(counts) - 2)), default=0)


def pair_row(rows, base, alt, zone):
    pairs = np.array([v["scores"]["full"][zone][alt][0] - v["scores"]["full"][zone][base][0] for v in rows])
    return paired(pairs)


def optical():
    result = {}
    for group in ("given", "predicted", "profile", "planes"):
        main = [read(f"study/{group}/{c}.json") for c in FLAT]
        ext = (
            None
            if group == "given"
            else [read(f"{'atb' if group == 'predicted' else 'atb-' + group}/{c}.json") for c in FLAT]
        )
        keys = main[0]["keys"]
        aggregate = pooled(main, keys, BANDS)
        if ext:
            others = pooled(ext, ["ATB"], BANDS)
            for zone in BANDS:
                aggregate[zone].update(others[zone])
        phases = {}
        for mode in ("start", "move", "end"):

            def subsection(items, method, region, phase=mode):
                data = []
                for r in items:
                    entry = {**r, "frames": [f for f in r["frames"] if f["phase"] == phase]}
                    data.append(getrow(entry, method, region))
                return pool(data)

            phases[mode] = {z: {k: subsection(main, k, z) for k in keys} for z in ["full", "edge"]}
            if ext:
                for zone in ("full", "edge"):
                    phases[mode][zone]["ATB"] = subsection(ext, "ATB", zone)
        result[group] = dict(
            pooled=aggregate,
            phases=phases,
            zero_max=max(x["pinhole"] for x in main),
            plate_minus_fixed_edge=pair_row(main, "fixed", "plate", "edge"),
        )
        if ext:
            result[group]["plate_minus_atb"] = {
                zone: paired(
                    [
                        v["scores"]["full"][zone]["plate"][0] - b["scores"]["full"][zone]["ATB"][0]
                        for v, b in zip(main, ext, strict=True)
                    ]
                )
                for zone in ("full", "edge")
            }
    return result


def blocker():
    zones = ("full", "near_edge", "inside", "outside", "over_subject", "over_far")
    result = {}
    for mode in ("given", "profile"):
        base = [read(f"visibility/{mode}/{c}.json") for c in POLE]
        data = [read(f"blocker/{mode}/{c}.json") for c in POLE]
        a = pooled(data, data[0]["keys"], zones)
        vis = pooled(base, base[0]["keys"], zones)
        for zone in zones:
            np.testing.assert_allclose(a[zone]["plain"], vis[zone]["plain"], rtol=0, atol=0.0001)
        if mode == "profile":
            ext = [read(f"atb-profile/{c}.json") for c in POLE]
            summer = pooled(ext, ["ATB"], zones)
            for zone in zones:
                a[zone].update(summer[zone])
        result[mode] = dict(
            pooled=a,
            visibility=vis,
            by_clip={
                code: {
                    "psnr": {k: v[0] for k, v in row["scores"]["full"]["near_edge"].items()},
                    "ATB": ext[i]["scores"]["full"]["near_edge"]["ATB"][0] if mode == "profile" else None,
                    "rates": {
                        k: mean([r["region"][k] for r in row["frames"]])
                        for k in (
                            "positive",
                            "tracked",
                            "net_recall",
                            "threshold_recall",
                            "net_radius_abs",
                            "threshold_radius_abs",
                        )
                    },
                }
                for i, (code, row) in enumerate(zip(POLE, data, strict=True))
            },
        )
    negatives = [read(f"blocker/profile/{c}.json") for c in FLAT + DEPTH]
    result["no_pole"] = {
        "pooled": pooled(negatives, negatives[0]["keys"], BANDS),
        "effect": {z: pair_row(negatives, "plain", "net", z) for z in ("full", "edge")},
    }
    return result


def variants():
    out = {}
    for group in ("thin", "slant", "behind"):
        cases = [group + "-" + x[-2:] for x in POLE]
        data = [read("stress/" + c + ".json") for c in cases]
        out[group] = dict(
            pooled=pooled(data, data[0]["keys"], ["full", "near_edge", "over_subject", "over_far"]),
            by_clip={
                code: dict(
                    auto=x["decision"]["auto"],
                    three_frame_support=duration(x["decision"]["crossing"]),
                    edge={k: v[0] for k, v in x["scores"]["full"]["near_edge"].items()},
                    activation=mean(
                        [r["strip_activation"] for r in x["frames"] if r["strip_activation"] is not None]
                    ),
                )
                for code, x in zip(cases, data, strict=True)
            },
        )
    return out


def camera():
    sample = {}
    for code in REAL:
        raw = read(f"real/{code}.json")
        eligibility = read(f"blocker/real/{code}.json")["frames"]
        inputs = read(f"visibility/real/{code}.json")["frames"]
        from route3_ff_motion.rack_atb import path_specs
        from src.ff_rack_near import use_blocker

        _, q, anchor, m, focus, _, meta = path_specs(code, "profile")
        use, counts = use_blocker(q, m, anchor)
        assert len(eligibility) == len(inputs) == len(q)
        np.testing.assert_array_equal(focus, raw["optics"]["focus"])
        sections = {}
        phases = {
            "all": (0, len(q)),
            "near": (0, meta["first"]),
            "move": (meta["first"], meta["last"] - 1),
            "far": (meta["last"] - 1, len(q)),
        }
        for name, (start, end) in phases.items():
            fields = {}
            for method in ("plain", "threshold", "net", "net_pull", "ATB", "planes"):
                group = []
                for j in range(start, end):
                    if method in ("ATB", "planes"):
                        d = raw["per_frame"][j][method]
                    else:
                        d = eligibility[j]["hf"]["diagnostic"][method]
                    group.append(d)
                # Exclude the transition into each segment from the steady-phase mean.
                fields[method] = [
                    mean([r[k] for r in group[skip:]]) for k, skip in (("core", 0), ("far", 0), ("temporal", 1))
                ]
            sections[name] = fields
        for k, key in (("plain", "profile"), ("ATB", "ATB"), ("planes", "planes")):
            np.testing.assert_allclose(
                sections["all"][k],
                [raw["scores"]["all"][key][m] for m in ("core", "far", "temporal")],
                atol=1e-5,
                rtol=0,
            )
        penalties = {}
        for zone in ("all", "missing", "mixed"):
            n = sum(f["hf"][zone]["n"] for f in inputs)
            penalties[zone] = dict(
                n=n,
                values={
                    k: sum(f["hf"][zone][k] for f in inputs) / n if n else None
                    for k in ("plain", "near", "fill", "both", "pull")
                },
            )
        sample[code] = dict(
            n=len(q),
            start=meta["first"],
            end=meta["last"],
            auto=use,
            support=duration(counts),
            sections=sections,
            visible_high_frequency_excess=penalties,
            zero=max(f["max_replay"] for f in eligibility),
        )
    return dict(columns=["core_detail", "exterior_detail", "temporal"], clips=sample)


def deployment():
    runs = {}
    for name in (
        "from-cache",
        "flat-cache",
        "flat-direct",
        "auto-still",
        "auto-libby",
        "auto-closed",
        "rack-closed",
        "depth-only",
    ):
        x = read(name + "/run.json")
        runs[name] = dict(
            n=x["count"],
            computed_depth=x["estimated_vda"],
            used_depth=x["disparity_used"],
            mode=x.get("occluder_request"),
            effective=x.get("occluder"),
            f=x["f_number"],
            elapsed=x["total_s"],
            render_peak_reserved=x["peak_render_reserved_gib"],
        )
    assert runs["auto-libby"]["effective"] == "learned"
    assert runs["auto-still"]["effective"] is None and runs["auto-closed"]["f"] == "closed"
    assert not runs["flat-direct"]["computed_depth"]
    for a, b in (("auto-still", "from-cache"), ("flat-cache", "flat-direct")):
        assert (OUT / a / "bokeh.mp4").read_bytes() == (OUT / b / "bokeh.mp4").read_bytes()
    return runs


def timing(*, automatic=True):
    result = {}
    control = None
    for method in ["rack2", "rack3", "rackATB"] + (["rackAuto"] if automatic else []):
        folders = [f"bench-{k}/{method}" for k in ("A", "B")]
        data = [read(d + "/stats.json") for d in folders]
        if method == "rackAuto":
            for d, x in zip(folders, data, strict=True):
                assert not x["stages"]["gs"]["automatic"]["enabled"]
                assert (OUT / d / "result.mp4").read_bytes() == (
                    OUT / d.replace("rackAuto", "rack2") / "result.mp4"
                ).read_bytes()
        assert (OUT / folders[0] / "result.mp4").read_bytes() == (OUT / folders[1] / "result.mp4").read_bytes()
        for x in data:
            assert x["n"] == 25 and x["idle_mib"] == 0 and x["defer_vda"] and x["active_windows"]
            cur = x["stages"]["atb" if method == "rackATB" else "gs"]["rack"]
            if control is None:
                control = cur
            assert control == cur
        times = [x["total"] for x in data]
        result[method] = dict(
            seconds=times,
            mean_s=mean(times),
            fps=25 / mean(times),
            peak_GiB=max(x["peak_used_mib"] for x in data) / 1024,
            steps={k: mean([x["steps"][k] for x in data]) for k in data[0]["steps"]},
            repeated_mp4_equal=True,
        )
    return result


def weak_study(*, local=False):
    result = {}
    folder = "local-study" if local else "weak-study"
    for kind, codes in (
        ("original", POLE),
        ("thin", ["thin-" + c[-2:] for c in POLE]),
        ("slant", ["slant-" + c[-2:] for c in POLE]),
    ):
        rows = [read(folder + "/" + c + ".json") for c in codes]
        keys = rows[0]["keys"]
        levels = {}
        for zone in ("near_edge", "over_subject", "over_far", "elsewhere", "full"):
            values = {}
            for method in keys:
                index = 1 + keys.index(method)
                stride = 1 + len(keys)
                values[method] = pool(
                    [
                        np.take(f["error"][zone], [0, index, stride, stride + index])
                        for r in rows
                        for f in r["frames"]
                    ]
                )
            levels[zone] = values
        result[kind] = dict(
            pooled=levels,
            mean_per_frame={
                k: np.mean([f["coverage"][k] for x in rows for f in x["frames"]], 0)
                for k in rows[0]["frames"][0]["coverage"]
            },
            by_clip={
                code: {k: v[0] for k, v in x["scores"]["near_edge"].items()}
                for code, x in zip(codes, rows, strict=True)
            },
        )
    result["columns"] = ["recall", "false_positive", "radius_mae", "mean_radius"]
    if local:
        return result
    result["training"] = {
        m: {k: v for k, v in read(f"{m}/fit.json").items() if k != "history"} for m in ("free", "weak")
    }
    result["validation"] = read("weak-study/validation.json")
    return result


def fixed():
    rows = {f.stem: read(f) for f in sorted((OUT / "fixed").glob("*.json"))}
    assert len(rows) == 39 and set(CODES) <= rows.keys()
    summary = {}
    for code, row in rows.items():
        item = dict(n=row["n"], auto=row["enabled"], support=duration(row["counts"]))
        if "metrics" in row:
            if code in CODES:
                item.update(full=row["metrics"]["full"], edge=row["metrics"]["edge"])
            else:
                item["temporal"] = {k: v["temporal"] for k, v in row["metrics"].items()}
        summary[code] = item
    by_zone = {}
    arms = rows[POLE[0]]["keys"]
    for name in ("full", "near_edge", "over_subject", "over_far"):
        by_zone[name] = {}
        for j, k in enumerate(arms, 1):
            stride = 1 + len(arms)
            values = [np.take(f[name], [0, j, stride, stride + j]) for c in POLE for f in rows[c]["details"]]
            by_zone[name][k] = pool(values)
    return dict(clips=summary, post_registered=rows["libby"]["post"], pooled_four=by_zone)


def local_replay():
    row = read("layer-review/libby.json")
    return {k: mean([x[k]["temporal"] for x in row["stats"][1:]]) for k in row["keys"] if k != "raw"}


def sensor():
    from route3_ff_motion.rack_footprint import analyze

    basis = read("sensor/basis.json")
    assert all(basis[k] == analyze(k) for k in basis)
    data = [read(f"sensor/{c}.json") for c in CODES]
    keys = data[0]["keys"]
    scores = {k: np.array([[x["mean"][k][name] for name in COLUMNS] for x in data]) for k in keys}
    # The repeated baseline has identical scores in all pixel-domain regions.
    # LPIPS and flow are compared within this run to keep batch sizes fixed.
    replay = {}
    for k in ("auto", "auto_pull"):
        original = np.array([[read(f"quality/{c}.json")["mean"][k][name] for name in COLUMNS] for c in CODES])
        replay[k] = abs(original - scores[k]).max(0)
        np.testing.assert_allclose(original[:, [0, 1, 3]], scores[k][:, [0, 1, 3]], atol=0.0001, rtol=0)
    ref = {}
    for key in ("auto", "auto_pull"):
        delta = (scores["moment"] - scores[key]) * [1, 1, -1, -1, -1]
        ref[key] = {col: paired(v) for col, v in zip(COLUMNS, delta.T, strict=True)}
    return dict(
        basis=basis,
        means={k: v.mean(0) for k, v in scores.items()},
        paired_improvement_moment=ref,
        repeated_scores_max_abs_change=replay,
        pooled=pooled(data, keys, BANDS),
        by_clip={c: row["mean"]["moment"] for c, row in zip(CODES, data, strict=True)},
        real={c: read("sensor/" + c + ".json")["scores"] for c in REAL},
        hold=read("sensor/fixed-pole.json"),
    )


def assemble(*, including_sensor=True):
    output = dict(
        base="39e7131",
        date="2026-12-17",
        goal="Predict common surfaces once, then move the lens from tracked subject to background. No per-video training.",
        controls=dict(
            inputs="RGB, first-frame point, SAM2, VDA. No supplied camera. Local virtual camera axes.",
            real=["swan", "goat", "dog", "libby"],
            split="development only, no new DAVIS or independent test clips",
            synthetic=dict(
                n=27,
                frames_per_clip=11,
                shift=[2, 10],
                groups=GROUPS,
                reference="Simultaneous aperture integration at 720p, 256 positions. Synchronous shutter for moving background. Reference resized by area.",
                requested_endpoint_radius_px720=8,
                requested_endpoint_radius_px576=6.4,
            ),
            main=dict(
                samples=32,
                pupil="split",
                lens=1.4,
                output=[1024, 576],
                filter="per surface, scale 1.35",
                rendering="color normalized by raster weight, then alpha compositing at shared lens positions",
                shutter="outputs/route3-ff-motion-2026-12-17/shutter/plates/fit/net.pt",
                near="outputs/route3-ff-stability-2026-12-17/near/net.pt",
                automatic="long edge 320; fill <=0.25; two-sided fill >=0.75; disparity advantage >1 reference pixel over both sides and anchor; 8 directions and distances 2/4/8/16; connected area >=4*pi for 3 consecutive frames; whole clip",
                atb=dict(window=4, overlap=2, decode=2, strength=16, fitted_slope=1.2487796264658388),
            ),
            metrics=dict(
                mean_columns=COLUMNS,
                lower=["LPIPS", "RM", "FD"],
                area_columns=["PSNR_dB", "RM_x255"],
                averaging="mean over videos, pooled separately with pixel counts; ties for identical copies",
                regions="subject boundary <=8 px, interior >12 px, exterior >24 px at 720p",
                paired="positive is better for named method. CI is descriptive resampling of 27 clips, 10000 draws seed 171226; assets reused",
                real="no reference video. Flow compensated change relative to source, includes camera command.",
                registered_post="warped crop by original centreline, abs adjacent differences of added gray residual, levels 0-255; mean,p95",
            ),
            timing="RTX 5090, 25 PNG 1280x720 to H.264 1024x576, process launch, load, SAM2 and VDA included, input decode and first build excluded. Two orders. nvidia-smi device maximum.",
        ),
        common=common(),
        optical=optical(),
        occlusion=blocker(),
        additional=variants(),
        real=camera(),
        hold=fixed(),
        weak=weak_study(),
        local=weak_study(local=True),
        libby_rack_temporal=local_replay(),
        deployment=deployment(),
        timing=timing(automatic=including_sensor),
        implementation_checks=dict(
            tests=90,
            script="python -m unittest discover -s tests -p 'test_ff*.py'",
            footage="58 frames closed aperture, RGB exact before codec",
            gallery="19 stills on 9 pages, full installation-free decode at desktop/mobile widths",
            cost="rackAuto measured separately after the reversed rack2/rack3/rackATB runs. Trigger off for the 25-frame input. Byte-identical to rack2.",
        ),
        sources=[
            "https://proceedings.iclr.cc/paper_files/paper/2026/hash/a0dca56ad0aceeb4eab4d35630e9a0ed-Abstract-Conference.html",
            "https://arxiv.org/abs/2308.08843",
            "https://openaccess.thecvf.com/content_CVPR_2020/papers/Niklaus_Softmax_Splatting_for_Video_Frame_Interpolation_CVPR_2020_paper.pdf",
            "https://openaccess.thecvf.com/content_CVPR_2020/papers/Shih_3D_Photography_Using_Context-Aware_Layered_Depth_Inpainting_CVPR_2020_paper.pdf",
            "https://arxiv.org/abs/2403.11056",
        ],
        findings=[
            "像素面积方差匹配使合成时序误差降低，但四段实拍的轮廓变化量都略升。保留原核。",
            "保持 A 默认和 local32 固定跟焦。按需开放连续拉焦，主体前出现独立近物时可选 auto。实拍第 27 帧未解决。",
            "指定光学强度下，学习近层帮助前置杆。未指定强度时效果不稳定。未证明逐帧局部高斯优于同分层反查。",
            "放开近层覆盖与半径限制有助于细杆，也会误判背景。连通区域扩展只作诊断。",
            "前景曝光与覆盖为网络估计，几何由视差和虚拟镜头构建。未恢复公制轨迹或全片三维地图。",
        ],
        artifacts=dict(
            root=str(OUT.relative_to(ROOT)),
            summary="汇总.md",
            review=[
                "review/index.html",
                "review/OPPO-focus-pull.mp4",
                "layer-review/OPPO-focus-layers.html",
                "layer-review/OPPO-post-rack.mp4",
            ],
            heads="OPPO-focus-pull-heads.zip",
            details=[
                "study",
                "quality",
                "real",
                "visibility",
                "blocker",
                "stress",
                "weak-study",
                "local-study",
                "fixed",
                "sensor",
                "bench-A",
                "bench-B",
            ],
        ),
    )
    if including_sensor:
        output["sensor"] = sensor()
    return tidy(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="Create the small experiment record once")
    args = parser.parse_args()
    summary = assemble()
    for rel in [
        summary["artifacts"]["summary"],
        summary["artifacts"]["heads"],
        *summary["artifacts"]["review"],
    ]:
        assert (OUT / rel).is_file(), rel
    blob = (json.dumps(summary, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode()
    print("Bytes", len(blob), "metrics", summary["common"]["means"])
    if len(blob) > 300000 or any(str(x).encode() in blob for x in [ROOT, Path.home()]):
        raise ValueError("Check size and machine-specific paths")
    if args.record:
        path = ROOT / "03_实验记录" / "records" / (OUT.name + ".json")
        with path.open("xb") as f:
            f.write(blob)


if __name__ == "__main__":
    main()
