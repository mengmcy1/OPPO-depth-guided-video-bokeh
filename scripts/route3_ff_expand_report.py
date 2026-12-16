"""Paired statistics for the controlled expansion. No independent-test data."""

import json

import cv2
import numpy as np
from route3_ff_expand import (
    ARCHIVE,
    ROOT,
    RUN,
    SCENES,
    STRENGTHS,
    read,
    schedule,
    write,
)

METHODS = ("atb", "linear", "srgb", "split")
PAIRS = (("srgb", "atb"), ("split", "atb"), ("split", "srgb"))


def cases(video):
    plan = schedule()
    assert read(RUN / "plan.json") == plan
    rows = []
    for t in plan:
        if video and not t["video"]:
            continue
        name = t["name"]
        file = "clip-scores.json" if video else "check.json"
        ref = read(RUN / name / file)
        candidate = read(RUN / "edges" / ("clips" if video else "all") / name / file)
        row = dict(t, scores={**ref["scores"], **candidate["scores"]})
        if video:
            for m in (ref, candidate):
                assert len(m["frames"]) == 25 and len(m["temporal"]) == 24
        else:
            areas = {}
            for k, a in ref["areas"].items():
                n, sse = candidate["areas"][k]
                assert n == a[0]
                areas[k] = [*a, sse]
            row["areas"] = areas
        rows.append(row)
    assert len(rows) == (16 if video else 196)
    return rows


def paired(a, b, increase=True, bootstrap=False):
    delta = a - b
    good = delta if increase else -delta
    result = {
        "mean": float(delta.mean()),
        "median": float(np.median(delta)),
        "wins": int((good > 0).sum()),
        "losses": int((good < 0).sum()),
        "ties": int((good == 0).sum()),
    }
    if bootstrap:
        means = np.random.default_rng(7).choice(delta, (10000, len(delta))).mean(1)
        result["interval"] = np.quantile(means, [0.025, 0.975]).tolist()
    return result


def aggregate(rows, full=False):
    out = {"n": len(rows), "mean": {}, "paired": {}}
    for name in rows[0]["scores"]["atb"]:
        vals = {k: np.array([row["scores"][k][name] for row in rows]) for k in METHODS}
        out["mean"][name] = [float(v.mean()) for v in vals.values()]
        out["paired"][name] = {
            a + "-" + b: paired(vals[a], vals[b], name in ("PSNR", "SSIM"), full and name == "PSNR")
            for a, b in PAIRS
        }
        if name == "PSNR":
            out["pooled"] = [float(-10 * np.log10(np.mean(10 ** (-x / 10)))) for x in vals.values()]
    if "areas" in rows[0]:
        by_region = {}
        for k in rows[0]["areas"]:
            n, *errors = np.sum([p["areas"][k] for p in rows], 0)
            by_region[k] = {
                "pixels": int(n),
                "sse": errors,
                "psnr": (-10 * np.log10(np.asarray(errors) / (3 * n))).tolist(),
            }
        out["region"] = by_region
        np.testing.assert_allclose(out["pooled"], by_region["full"]["psnr"], atol=1.0e-5)
    return out


def characterize(rows):
    return {
        "all": aggregate(rows, True),
        "strength": {str(k): aggregate([r for r in rows if r["strength"] == k]) for k in STRENGTHS},
        "no_pilot_source": aggregate([r for r in rows if not (r["fg_overlap"] or r["bg_overlap"])]),
    }


def controls():
    ablation = read(RUN / "edges/control/scores.json")
    assert len(ablation) == 20
    output = {}
    for subset in (True, False):
        t = [r for r in ablation if r["pilot"] == subset]
        results = {}
        for key in ("PSNR", "edge"):
            soft, hard = [np.array([v[k][key] for v in t]) for k in ("fraction", "hard")]
            results[key] = {
                "soft": float(soft.mean()),
                "hard": float(hard.mean()),
                "paired": paired(soft, hard),
            }
        output["pilot" if subset else "middle16"] = results
    output["reference_replay_max"] = max(r["replay"]["max"] for r in ablation if r["pilot"])
    return output


def border():
    b = read(RUN / "edges/border/scores.json")
    assert len(b) == 17 and b[0]["name"] == "repro_197"

    def compare(rs):
        a, c = [np.array([v[k]["psnr"] for v in rs]) for k in ("pad", "base")]
        return {"n": len(rs), "base": float(c.mean()), "pad": float(a.mean()), "difference": paired(a, c)}

    return {
        "worst_separate": compare(b[:1]),
        "fixed": compare(b[1:]),
        "by_strength": {str(k): compare([v for v in b[1:] if v["K"] == k]) for k in STRENGTHS},
    }


def speed():
    path = ROOT / "outputs/route3-ff-alpha-2026-12-16/cost"
    original = {k: read(path / (k + ".json")) for k in ["track", "vda", "da3", "geometry", "atb"]}
    results = {}
    for key in ("reference", "small", "grid", "atb"):
        measured = original["atb"] if key == "atb" else read(RUN / "speed" / key / "timing.json")
        prior = ["track", "vda"] + ([] if key == "atb" else ["da3", "geometry"])
        results[key] = {k: measured[k] for k in ["ready_s", "core_s", "allocated", "reserved", "elapsed_s"]}
        results[key].update(
            {
                "staged_s": sum(original[k]["elapsed_s"] for k in prior) + measured["elapsed_s"],
                "peak_allocated": max([original[k]["allocated"] for k in prior] + [measured["allocated"]]),
                "peak_reserved": max([original[k]["reserved"] for k in prior] + [measured["reserved"]]),
            }
        )
        for k in ("difference", "components", "steady_frame_s", "calls", "fallbacks"):
            if k in measured:
                results[key][k] = measured[k]
    return results


def check_cli():
    old = ROOT / "outputs/route3-ff-pupil-2026-12-16/libby"
    new = ROOT / "outputs/route3-ff-pupil-fast-2026-12-17/libby"
    record = read(new / "render.json")
    cap = cv2.VideoCapture(str(new / "bokeh.mp4"))
    count = 0
    while True:
        ok, image = cap.read()
        if not ok:
            break
        assert image.shape == (720, 1280, 3)
        count += 1
    cap.release()
    assert count == len(record["frames"]) == 33
    errors = []
    zero = []
    for i, row in enumerate(record["frames"], 1):
        if "zero_psnr" not in row:
            continue
        zero.append(row["zero_psnr"])
        a, b = [cv2.imread(str(p / f"{i:03}.png")).astype("f") for p in [old, new]]
        errors.append(float(abs(a - b).max()))
    assert len(zero) == 4 and min(zero) > 60
    return {
        "folder": str(new.relative_to(ROOT)),
        "decoded": count,
        "zero_checks": len(zero),
        "zero_min": min(zero),
        "preview_max": max(errors),
        **{k: record[k] for k in ["seconds", "fast_calls", "fallbacks", "peak_gib"]},
    }


def main():
    single = cases(False)
    full = cases(True)
    meta = read(RUN / "render.json")
    assert meta["jobs"] == 580 and not meta["failures"]
    assert not read(RUN / "priors.json")["errors"]
    assert len(list(RUN.glob("repro_*/zero.json"))) == 16
    assert max(read(f)["max"] for f in RUN.glob("repro_*/zero.json")) == 0
    assert len(list(RUN.glob("edges/*/repro_*/*-split.png"))) == 584  # includes 4 pilot frames
    for arm in ["linear", "srgb"]:
        assert len(list(RUN.glob(f"repro_*/{arm}/*.png"))) == 580
    for f in ("all", "clips"):
        s = read(RUN / "edges" / f / "stats.json")
        assert s["calls"] // 6 + s.get("reused", 0) == (196 if f == "all" else 384)
    data = {
        "run": RUN.name,
        "base": "9807920",
        "dates": "2026-12-16 / 2026-12-17 CST",
        "methods": METHODS,
        "pilot": list(SCENES),
        "proxy": str(ARCHIVE.relative_to(ROOT)),
        "conditions": "Legacy MPIB-public project proxy, W8/D8 ATB PNG archive. Same 1024x576 RGB, disparity PNG8, focus and K; 11-frame DA3 windows, frozen A, v3 step-2400, 96 pupil samples. No independent test. No training.",
        "design": "Exclude pilot clips. Frame 13 per remaining clip. First 4 remaining clips per K in original order also evaluated over 25 frames. Frames shared. Split added after regional analysis of this development sample. No GT planes or alpha at inference.",
        "scoring": "Mean of clip PSNR from per-clip pooled RGB8 MSE. Region PSNR uses pooled SSE. SSIM torchmetrics, LPIPS Squeeze 0.1, RAFT-Large FD (ATB archived), 24 frame-difference residuals RM. Intervals resample clips 10k times with seed 7. Not independent by source. No FVD.",
        "support": "5x5 disparity range >0. Mixed if largest visible layer contribution including background <0.95. Sharp if absolute given CoC <=1 pixel.",
        "single": characterize(single),
        "video": characterize(full),
        "ablation": controls(),
        "border": border(),
        "reach_methods": ["atb", "srgb", "split"],
        "reach": read(RUN / "reach.json"),
        "atb_fd_replay": read(RUN / "edges/clips" / full[0]["name"] / "clip-scores.json")["atb_FD_check"],
        "real": read(RUN / "edges/real-summary.json"),
        "real_protocol": "22 existing linear-light 720p crops. HQ unchanged. Learned means old final mix. Trial uses colour separation on depth steps. Colour/network narrow controls require abs(track distance)<=4, abs(near CoC)<=0.501, far CoC<-1. Optical flow residual in 2px rim, mean luma change in exterior 3-8px. No GT.",
        "check_720p": check_cli(),
        "grid_test": read(RUN / "speed/grid-compare.json"),
        "speed": speed(),
        "speed_scope": "RTX 5090, blackswan 25, 720p RGB input to 576p. Legacy ATB W4/D4 speed, W8/D8 quality. Repeat original and optional foreground CUDA kernel with/without GPU subdivision on HQ-96 in separate idle-GPU processes. Ready stage assumes cached geometry. Staged times add prior same-device stage runs. CUDA compilation excluded. Torch peak GiB.",
        "checks": {
            "closed_pairs": 16,
            "dual_pilot_pairs": 4,
            "dual_max": max(r["max"] for r in read(RUN / "dual-check.json")),
            "fast_max": max(r["max"] for r in read(RUN / "accelerator-256.json")),
        },
        "diagnostics": "Hard = clamp edited Gaussians to opacity 0/0.999 at estimated coverage 0.5. Border repeats outermost samples for K+2 px. Reach splits by distance from the 5x5 boundary (within or beyond K). Real trial and synthetic split differ in input, colour space, tracking and silhouette.",
        "decision": "Retain real baseline and linear-light default. Keep projected fractional coverage and fast forward raster as experimental. Recheck defocused mixed edges, motion and occlusions before any deployment.",
        "outputs": str(RUN.relative_to(ROOT)),
        "index": [
            "汇总.md",
            "plan.json",
            "per-clip.json",
            "edges/review.html",
            "edges/real-summary.json",
            "edges/control/scores.json",
            "speed/",
            "panels/",
        ],
    }
    for record in ("single", "video"):
        print(record, data[record]["all"]["mean"], data[record]["all"]["paired"]["PSNR"])
    print("timing", data["speed"])
    write(RUN / "per-clip.json", {"single": single, "video": full})
    file = ROOT / "03_实验记录/records" / (RUN.name + ".json")
    assert len(json.dumps(data, indent=2, ensure_ascii=False).encode()) <= 300000
    write(file, data)


if __name__ == "__main__":
    main()
