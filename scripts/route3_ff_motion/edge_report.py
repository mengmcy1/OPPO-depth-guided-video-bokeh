"""Cross-check the independent measurement passes and publish small aggregates."""

import csv
import json

import numpy as np
from route3_ff_atb import ROOT

from route3_ff_motion.camera_report import CODES, FOUR

NAME = "route3-ff-full-review-2026-12-17"
HOME = ROOT / "outputs" / NAME
ARMS = {
    "ATB": "ATB",
    "original": "轻量高斯",
    "single": "修正前",
    "first": "石边一版",
    "steps": "石边二版",
    "plate": "背景预滤波",
    "both": "两项同时开启",
}
IMAGE = ("PSNR", "SSIM", "LPIPS", "RM", "FD")
ZONES = ("full", "boundary4", "edge", "inside", "outside", "interior", "background")


def read(name):
    return json.loads((HOME / name).read_text())


def mean(items):
    return {key: float(np.mean([x[key] for x in items])) for key in items[0]}


def paired(data, arm, baseline):
    rng = np.random.default_rng(171226)
    ids = rng.integers(0, len(data), size=(10000, len(data)))
    result = {}
    for key in IMAGE + ("boundary4", "edge"):
        diff = np.array([x[arm][key] - x[baseline][key] for x in data.values()])
        higher = key not in ("LPIPS", "FD", "RM")
        sign = diff if higher else -diff
        eps = 1e-4 if key in ("PSNR", "boundary4", "edge") else 1e-7
        wins, losses = int((sign > eps).sum()), int((sign < -eps).sum())
        result[key] = dict(
            mean=float(diff.mean()),
            median=float(np.median(diff)),
            wins_losses_ties=[wins, losses, len(diff) - wins - losses],
            worst=list(data)[int(sign.argmin())],
            worst_delta=float(diff[sign.argmin()]),
            interval=np.percentile(diff[ids].mean(1), [2.5, 97.5]).tolist(),
        )
    return result


def synthetic():
    fv = {**read("fvd-11.json")["values"], **read("fvd-11-earlier.json")["values"]}
    result = {}
    totals = {arm: {k: np.zeros(4) for k in ZONES} for arm in ARMS}
    costs = {arm: [] for arm in ("single", "steps", "plate", "both")}
    for code in CODES:
        result[code] = {}
        for group, metrics in (("quality", "measured"), ("earlier", "earlier-scores")):
            r = read(f"{group}/{code}.json")
            q = read(f"{metrics}/{code}.json")
            if group == "quality":
                assert max(q["max_abs_vs_archive"].values()) < 1e-5
                for k in costs:
                    costs[k].extend([a[k] for a in r["seconds"][1:]])
            assert r["frames"] == 11
            for i, (arm, v) in enumerate(r["metrics"]["full"].items(), 1):
                data = q["values"][arm]
                np.testing.assert_allclose(data["PSNR"], v[0], rtol=0, atol=1.0e-4)
                result[code][arm] = dict(
                    data, boundary4=r["metrics"]["boundary4"][arm][0], edge=r["metrics"]["edge"][arm][0]
                )
                for k in ZONES:
                    s, t = np.split(np.asarray(r["totals"][k]), 2)
                    totals[arm][k] += np.array([s[0], s[i], t[0], t[i]])
    summary = {}
    for arm in ARMS:
        s = mean([data[arm] for data in result.values()])
        d = dict(
            means=s,
            FVD11=fv[arm],
            pooled={},
            FD_without_tilt10=mean([data[arm] for code, data in result.items() if code != "tilt-10"])["FD"],
        )
        for k, (pixels, sse, count, motion) in totals[arm].items():
            d["pooled"][k] = dict(
                PSNR=float(10 * np.log10(pixels / sse)), adjacent_255=float(255 * motion / count)
            )
        if arm in costs:
            d["median_frame_seconds"] = float(np.median(costs[arm]))
        summary[arm] = d
    diffs = {k: paired(result, k, "single") for k in ("first", "steps", "plate", "both")}
    diffs.update(steps_vs_first=paired(result, "steps", "first"), steps_vs_ATB=paired(result, "steps", "ATB"))
    return dict(count=27, frames=297, summary=summary, versus_single=diffs, per_clip=result)


def real():
    result = {}
    for code in FOUR:
        r = read(f"real/{code}-temporal.json")
        v = read(f"real/{code}-vepi.json")
        result[code] = {
            k: dict(d, VEPI25=v[k]["VEPI_public_mp4"], VEPI25png=v[k]["VEPI_png"])
            for k, d in r["summary"].items()
        }
        assert all(v[k]["unmodified_author_entrance_equal"] for k in v)
    return dict(
        count=4,
        frames=176,
        VEPI_frames=100,
        per_clip=result,
        means={k: mean([r[k] for r in result.values()]) for k in ("single", "steps", "plate", "both", "ATB")},
    )


def times():
    out = {}
    for arm in ("single", "steps", "plate", "both", "ATB"):
        records = []
        for i in (1, 2):
            folder = f"speed/{i}-{arm}"
            if not (HOME / folder / "ATB/stats.json").exists() and arm == "ATB" and i == 1:
                folder += "-restart"
            d = read(f"{folder}/{'ATB' if arm == 'ATB' else 'split32'}/stats.json")
            assert d["idle_mib"] == 0 and d["n"] == 25 and d["active_windows"]
            assert d["edge_arm"] == (None if arm == "ATB" else arm)
            stages = d["stages"]
            last = "gs" if arm != "ATB" else "atb"
            core = stages[last]
            records.append(
                dict(
                    total_s=d["total"],
                    fps=d["fps"],
                    board_GiB=d["peak_used_mib"] / 1024,
                    process_RSS_GiB=max(s["worker_peak_rss_mib"] for s in stages.values()) / 1024,
                    reserved_GiB=core["reserved"],
                    core_s=core.get("core_s", core.get("inference_s")),
                    track_s=d["steps"]["track"],
                    depth_s=d["steps"]["depth"],
                    lens_stage_s=d["steps"][last],
                )
            )
        out[arm] = dict(runs=records, mean=mean(records))
    return out


def aggregate():
    goat = read("goat/guarded.json")
    control = read("cards-guarded/scores.json")
    p = {**read("params-gs.json"), **read("params-vda.json")}
    p["active_local"] = sum(x for k, x in p.items() if k != "angular")
    p["new_parameters"] = 0
    corrections = {}
    for code in ("dog", "swan", "goat"):
        x = read(f"checks/{code}.json")
        stats = {}
        for zone in ("track", "inside", "frame"):
            a = np.array([it["measure"]["steps"][zone] for it in x["records"]])
            stats[zone] = dict(
                pixels=int(a[:, 0].sum()),
                changed=int(a[:, 1].sum()),
                over2=int(a[:, 2].sum()),
                max=int(a[:, 3].max()),
            )
        corrections[code] = dict(
            source=read(f"{code}/render.json"),
            closed=x["closed"],
            steps=stats,
            sampling=read(f"{code}/plate.json")["summary"]["regions"],
        )
    trials = {}
    for arm in ("points", "consensus", "compact", "conflict", "linked", "supported", "contour", "guarded"):
        z = read(f"goat/{arm}.json")["summary"]
        trials[arm] = {k: v["all"]["count"] for k, v in z.items() if k in ("hard", "mixed")}
    times_data = times()
    return dict(
        run=NAME,
        base="732faf8",
        protocol=dict(
            synthetic="27 development clips, 11 RGB8 frames each, 576p, common VDA and focal control, K=16. Each clip equally weighted. The model also sees the track.",
            pooled="RGB sums of squared error. boundary4 and edge use 720p +/-4 and +/-8 pixels respectively. Masks weighted by area at 576p.",
            paired="Raw arm minus baseline. Wins use metric direction, tolerance 1e-4 dB or 1e-7. 10000 per-clip resamples, seed 171226. Descriptive only.",
            video="FVD VideoMAEv2 on 27 short clips. 5 complete 2-frame tokens along time. Distribution diagnostic, not the old 200-clip, 25-frame score.",
            real="MP4 VEPI: first 25 per clip, 576p. Native temporal uses 176 frames, original flow and human subject outline. No real bokeh reference.",
            step="Outside tracked subject, inspect compact colour overrides and residual 8-connected islands. Correct mixed coverage and exchange energy only across unresolved 1px transitions.",
            plate="Filter shutter background radiance per depth before 32 pupil samples. Numerical reference changes this lens sum to 256 samples. Pinholes unchanged.",
            goat="33 frames, 720p. Y >= 300, from 2 to 8px beyond -3px CoC contour, outside dilated subject. Luma excess over 5x5 median. Proxy only. Outer strips split at x=360 and 730. Temporal RMS order: positive excess above 10, absolute texture response, raw luma.",
            whole="Independent 90-frame reprocessing of the same source after rule selection. S32 denotes pre-correction single and single denotes corrected here only.",
            time="RTX 5090. 25 decoded 720p frames to 576p output. Two passes per arm, reverse order. Includes tracking, VDA, fresh workers, render, encoding. Board peak sampled; RSS peak of largest worker. Core excludes calibration and encoding; different model input boundaries.",
            versions=ARMS,
        ),
        parameters=p,
        synthetic=synthetic(),
        real=real(),
        timings=times_data,
        masks={k: read(f"masks/{k}.json") for k in ("sequence-05", "tilt-02")},
        still_cards=dict(n=control["count"], result=control["summary"]),
        stone=dict(
            peak_candidates=sum(t["promoted_peaks"] for t in goat["frames"]),
            counts=goat["summary"],
            temporal=read("goat/temporal-all.json")["summary"],
            alternatives=trials,
            whole=read("whole/analysis.json")["summary"],
        ),
        verification=corrections,
        decision="Optional --guard-steps and --filter-plate. Leave defaults unchanged. Local improvements, minor tradeoffs, lower synthetic contour PSNR where tracking misses the subject. Running dog remains a visual limitation.",
        root=f"outputs/{NAME}",
        artifacts=[
            "汇总.md",
            "movies",
            "whole",
            "edges-b",
            "real",
            "quality",
            "measured",
            "speed",
            "masks",
            "cards-guarded",
            "每段指标.csv",
            "指标对比.html",
        ],
    )


def publish():
    result = aggregate()
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=1) + "\n"
    if len(payload.encode()) > 300000:
        raise ValueError("Move clip details to outputs")
    with (HOME / "每段指标.csv").open("x", encoding="utf-8-sig", newline="") as fp:
        data = result["synthetic"]["per_clip"]
        columns = (*IMAGE, "boundary4", "edge")
        writer = csv.writer(fp)
        writer.writerow(
            ["片段", "版本", "PSNR↑", "SSIM↑", "LPIPS↓", "RM↓", "FD↓", "轮廓±4 PSNR↑", "轮廓±8 PSNR↑"]
        )
        for code, measure in data.items():
            for k, label in ARMS.items():
                writer.writerow([code, label, *[measure[k][m] for m in columns]])
    path = ROOT / "03_实验记录/records" / (NAME + ".json")
    with path.open("x") as f:
        f.write(payload)
    print(path.stat().st_size)


if __name__ == "__main__":
    publish()
