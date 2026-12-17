"""Small video-level and aggregate record of the fixed-focus aperture study."""

import argparse
import json

import numpy as np

from route3_ff_motion.camera_report import CODES, FOUR, METRICS, ROOT, tidy
from route3_ff_motion.input_aperture_equal import DEST, PRIOR_VARIANCE, REQUEST, SETS
from route3_ff_motion.rack_atb import POLE
from route3_ff_motion.rack_report import pooled

NAME = DEST.name
STAGE = ROOT / "03_实验记录/records" / (NAME + ".json")
REGIONS = ("full", "edge", "near_edge", "over_subject", "over_far")
LEVELS = {"00": 0.0, "50": 0.50, "85": 0.85}
OPTIONS = ("rgb", "guided", "aug", "boundary")


def load(name):
    return json.loads((DEST / (name + ".json")).read_text())


def clips(codes, groups):
    table = {}
    for name in codes:
        row = {}
        for group in groups:
            d = load(f"{group}/{name}")
            for k, v in d["estimates"].items():
                assert k not in row and len(v["per_frame"]) == min(11, d["count"])
                row[k] = [v["ratio"], v["remaining"]]
        table[name] = row
    return table


def deltas(v):
    x = np.asarray(v)
    eps = 0.0001
    return dict(
        n=len(x),
        mean=x.mean(),
        median=np.median(x),
        wins=(x > eps).sum(),
        ties=(abs(x) <= eps).sum(),
        losses=(x < -eps).sum(),
        min=x.min(),
        max=x.max(),
    )


def metrics(codes):
    values = {k: load("quality/" + k) for k in codes}
    replay = {k: load("paired/" + k) for k in codes}
    one = {k: load("single/" + k) for k in codes}
    for key, original in values.items():
        original["single32"] = one[key]["quality"]
        original["dual32"] = replay[key]["quality"]
    keys = list(values[codes[0]])
    matrix = {k: np.array([[v[k][col] for col in METRICS] for v in values.values()]) for k in keys}
    return dict(
        n=len(codes),
        single_wall_s=np.median([a["median_s"] for a in one.values()]),
        median_wall_seconds=np.median([a["times_median"] for a in replay.values()], 0),
        psnr_change_dual_vs_aug=deltas(matrix["dual32"][:, 0] - matrix["aug"][:, 0]),
        means={k: np.mean(v, 0) for k, v in matrix.items()},
        psnr_delta_vs_S32={k: deltas(v[:, 0] - matrix["S32"][:, 0]) for k, v in matrix.items()},
        by_clip={k: {a: matrix[a][j] for a in keys} for j, k in enumerate(codes)},
    )


def sections(rows, reference):
    keys = next(iter(rows.values()))["keys"]
    assert all(row["keys"] == keys for row in rows.values())
    for row in rows.values():
        assert int(row["totals"]["full"][0]) == 11 * 3 * 1024 * 576
    summary = {}
    for name in (*LEVELS, "all"):
        subset = [row for key, row in rows.items() if key.startswith("input" + name) or name == "all"]
        assert len(subset) == (12 if name == "all" else 4)
        summary[name] = dict(
            pooled=pooled(subset, keys, REGIONS),
            delta={
                area: {
                    method: deltas(
                        [x["metrics"][area][method][0] - x["metrics"][area][reference][0] for x in subset]
                    )
                    for method in keys
                }
                for area in ("near_edge", "full")
            },
        )
    return dict(
        reference=reference,
        groups=summary,
        per_clip={
            name: {area: r["metrics"][area] for area in ("near_edge", "full")} for name, r in rows.items()
        },
    )


def diagnostics():
    stress = {}
    for group in ("base-stress", "robust-stress"):
        for perturb, record in load(group).items():
            for k, info in record.items():
                assert len(info["predicted"]) == 364
                stress.setdefault(perturb, {})[k] = dict(
                    zip(("zero", "half", "strong", "no_bar"), info["modes"], strict=True)
                )
    train = {}
    for k in OPTIONS[:3]:
        row = load(k + "/train")
        train[k] = {a: b for a, b in row.items() if a != "loss"}
    return dict(train=train, perturbations=stress)


def standard():
    d = metrics(CODES)
    d["sensitivity_exclude_sequence_10"] = metrics([k for k in CODES if k != "sequence-10"])["means"]
    d["sensitivity_exclude_tilt_10"] = metrics([k for k in CODES if k != "tilt-10"])["means"]
    d["estimated"] = clips(CODES, ("observed", "augmented", "boundary"))
    d["four_bars_original"] = {}
    for level, prefix in zip(LEVELS, ["sequence", "pre50", "pre85"], strict=True):
        names = [prefix + "-" + s[-2:] for s in POLE]
        rows = [load("scored/" + c) for c in names]
        d["four_bars_original"][level] = dict(
            pooled=pooled(rows, rows[0]["keys"], REGIONS), estimated=clips(names, ("observed",))
        )
    return d


def matched():
    scores = {name: load(f"equal/{name}-metrics") for name in SETS}
    common = sections(scores, "S32")
    common["estimated"] = clips(SETS, ("equal",))
    common["conditions"] = {
        key: {k: v[k] for k in ("gate", "scale", "atb_strength")} for key, v in scores.items()
    }
    assert all(
        abs(v["scale"]["applied_px"] - REQUEST) < 1e-5 and not v["scale"]["limited"] for v in scores.values()
    )
    common["quality"] = metrics(SETS)
    for level in LEVELS:
        subset = [k for k in SETS if k.startswith("input" + level)]
        common["groups"][level]["quality_means"] = metrics(subset)["means"]
    return common


def entry():
    summary = {}
    for k in (
        "ratio-0",
        "ratio-1",
        "calibrated",
        "mp4",
        "libby",
        "both",
        "edge-0",
        "edge-1",
        "edge-mp4",
        "single",
        "single-mp4",
    ):
        v = load("entry/" + k)
        v["input_aperture"].pop("per_frame", None)
        v["input_aperture"].pop("indices", None)
        if k.startswith("ratio-") or k in ("edge-0", "edge-1"):
            assert v["equal_reference"]
        summary[k] = v
    d = load("codec")
    assert set(d) == set(SETS)
    np.testing.assert_allclose(
        d["input85-07"]["ratios"]["h264_h264"], summary["mp4"]["input_aperture"]["ratio"], atol=1e-6
    )
    return dict(
        checks=summary, codec=d, real_estimates=clips([*FOUR, "dog-agility"], ("observed", "augmented"))
    )


def cost(rows):
    return {
        k: float(np.median([x["seconds_median"][k] for x in rows.values()]))
        for k in next(iter(rows.values()))["seconds_median"]
    }


def sample_budget(edge):
    rows = {k: load("budget/" + k) for k in SETS}
    delta = {}
    for tag in (*LEVELS, "all"):
        subset = [key for key in SETS if key.startswith("input" + tag) or tag == "all"]
        delta[tag] = {}
        for area in ("near_edge", "full"):
            delta[tag][area] = dict(
                total32=deltas(
                    [
                        rows[k]["metrics"][area]["dual16"][0] - edge[k]["metrics"][area]["comp"][0]
                        for k in subset
                    ]
                ),
                total64=deltas(
                    [
                        edge[k]["metrics"][area]["dual"][0] - rows[k]["metrics"][area]["comp64"][0]
                        for k in subset
                    ]
                ),
            )
    return dict(scores=sections(rows, "comp16"), matched=delta, median_frame_s=cost(rows))


def narrow():
    names = ["moving-" + p[-2:] for p in POLE]
    rows = {k: load(f"moving/{k}-scores") for k in names}
    keys = next(iter(rows.values()))["keys"]
    assert all(r["keys"] == keys and r["totals"]["full"][0] == 11 * 3 * 1024 * 576 for r in rows.values())
    return dict(
        n=4,
        ratio=0.65,
        speed=6,
        width=6,
        exposure=0.55,
        samples=256,
        per_clip={k: {a: r["metrics"][a] for a in ("full", "near_edge")} for k, r in rows.items()},
        controls={k: dict(scale=r["scale"], atb_strength=r["atb_strength"]) for k, r in rows.items()},
        estimated=clips(names, ("moving",)),
        pooled=pooled(list(rows.values()), keys, REGIONS),
        median_frame_s=cost(rows),
        comparisons={
            area: {
                a + "_vs_" + b: deltas(
                    [r["metrics"][area][a][0] - r["metrics"][area][b][0] for r in rows.values()]
                )
                for a, b in (
                    ("dual16", "comp32"),
                    ("dual32", "comp64"),
                    ("dual32", "comp32"),
                    ("dual32", "misplaced"),
                    ("dual32", "mix"),
                )
            }
            for area in ("near_edge", "full")
        },
    )


def primary():
    moving = ["moving-" + k[-2:] for k in POLE]
    rows = {k: load("integer/" + k) for k in SETS + moving}
    methods = rows[SETS[0]]["keys"]
    result = {}
    for group in ["00", "50", "85", "all", "moving"]:
        names = (
            moving
            if group == "moving"
            else [k for k in SETS if group == "all" or k.startswith("input" + group)]
        )
        items = [rows[n] for n in names]
        table = {k: np.array([[r["quality"][k][m] for m in METRICS] for r in items]) for k in methods}
        compare = {}
        for suffix in ["", "_comp", "_edge"]:
            left = "S32" + suffix
            right = "ATB" + suffix
            compare[left + "_minus_" + right] = {
                area: deltas([r["metrics"][area][left][0] - r["metrics"][area][right][0] for r in items])
                for area in ("near_edge", "full")
            }
        result[group] = dict(
            n=len(items),
            pooled=pooled(items, methods, REGIONS),
            mean={k: v.mean(0) for k, v in table.items()},
            psnr=compare,
        )
    per_clip = {
        name: dict(
            **r["settings"],
            quality={k: [r["quality"][k][m] for m in METRICS] for k in methods},
            near_edge=r["metrics"]["near_edge"],
        )
        for name, r in rows.items()
    }
    return dict(
        method="Common integer K rounded from 16*gain, clipped to [4,32]. Re-estimate input fraction from RGB and predicted controls at that K. Both methods also run with the same rounded reduced K. Same u and edge weights on both pairs.",
        atb_commit="f7a16959dd219080fb8eec0d32bb9602d8970c22",
        groups=result,
        per_clip=per_clip,
    )


def fast_motion():
    rows = {k: load("single/moving-" + k[-2:]) for k in POLE}
    return dict(
        median_s=np.median([v["median_s"] for v in rows.values()]),
        by_clip={
            "moving-" + k[-2:]: {a: v["metrics"][a]["single"] for a in ("full", "near_edge")}
            for k, v in rows.items()
        },
        pooled=pooled(list(rows.values()), ["single"], REGIONS),
    )


def record():
    transfer = {k: load("transfer/" + k) for k in SETS}
    edge = {k: load("edges/" + k) for k in SETS}
    return tidy(
        dict(
            name=NAME,
            base="054124f",
            device="RTX 5090",
            protocol=dict(
                purpose="Optional input aperture compensation in fixed-focus local-camera rendering.",
                split="Existing A-train/A-dev with distinct assets. 717 training subjects, 91 dev. No independent test.",
                exposures=dict(
                    training=4302,
                    development=364,
                    levels=[0, 0.5, 0.85, 0.5],
                    last_without_post=True,
                    patch=112,
                ),
                clips="Existing development sources. Original 27 and four bars x three levels, 11 frames each. Reused scenes.",
                requested_720p=REQUEST,
                input_shape=[1280, 720],
                scoring_shape=[1024, 576],
                levels=LEVELS,
                baseline="ATB W4/O2 D2, seed 0. Shared q and f. K16 original and K=16*gain in common-radius set.",
                camera="local32. Estimated signed defocus, tracked subject. No extrinsic pose, no metric depth.",
                ratio="sqrt(median over observations of median over patches of E[r^2]). One value per shot.",
                radius="orig * sqrt(1-used). Conservative variance approximation for one focus, not deconvolution.",
                estimator_columns=["estimated_radius_fraction", "remaining_radius_fraction"],
                quality_columns=METRICS,
                median_wall_seconds_columns=["full32", "comp32", "dual32_including_blend"],
                timing="median of clip medians, skip first frame, 576p, renderer only, sequential same process",
                quality_description="Clip averages. RM in [0,1] intensity units. FD from RAFT-Large. LPIPS squeeze.",
                pooled_columns=["PSNR_dB", "mean_abs_temporal_residual_255"],
                pooled="Total squared RGB error over all valid weighted pixels.",
                tie_tolerance_db=0.0001,
                constant_variance=PRIOR_VARIANCE,
                models=dict(
                    rgb="colour",
                    guided="plus subject mask and nominal signed CoC",
                    aug="guided with JPEG, motion and resampling augmentation",
                    boundary="aug with silhouette occupancy weights",
                    mix="input/full mix in linear light using aug variance",
                    given="using source ratio from simulator only for diagnostics",
                    dual32="32 full + 32 compensated samples. Use local relative variation of predicted signed CoC to blend mix into aug.",
                    dual16="16 full + 16 compensated, same rule as dual32.",
                    misplaced="same weight map translated horizontally by half the image width, cyclic.",
                ),
                flags=[
                    "--preset local32",
                    "--background-radius 8",
                    "--input-aperture-ratio auto",
                    "--near-response angular",
                    "--aperture-edges dual",
                    "--aperture-edges single",
                ],
                gate_columns=["full", "near_edge"],
                input_codec_factors="First RGB, second tracking + VDA + lens. Two-order mean marginal changes.",
            ),
            calibration=diagnostics(),
            primary_integer=primary(),
            ordinary=standard(),
            common=matched(),
            pupil=dict(plane=load("pupil"), videos=sections(transfer, "est_variance")),
            discontinuity=dict(videos=sections(edge, "comp"), gate={k: v["gate"] for k, v in edge.items()}),
            one_pass=dict(
                scores=sections({k: load("localized/" + k) for k in SETS}, "global"),
                times=cost({k: load("localized/" + k) for k in SETS}),
            ),
            sampling=sample_budget(edge),
            moving=narrow(),
            strength={
                k: load("strength/" + k) for k in ("libby-16", "libby-32", "swan-16", "goat-16", "dog-16")
            },
            single_moving=fast_motion(),
            entry=entry(),
            outputs=[
                str((DEST / s).relative_to(ROOT))
                for s in (
                    "汇总.md",
                    "OPPO-input-aperture.html",
                    "OPPO-source-libby.html",
                    "OPPO-source-libby.png",
                    "OPPO-source-libby.mp4",
                    "OPPO-source-moving.png",
                    "OPPO-integer-comparison.html",
                    "OPPO-input-strength.html",
                    "OPPO-post-strong.mp4",
                    "OPPO-aperture-edge.html",
                    "OPPO-aperture-still.png",
                    "aug/net.pt",
                    "quality",
                    "equal",
                    "transfer",
                    "edges",
                    "budget",
                    "moving",
                    "paired",
                    "localized",
                    "integer",
                    "single",
                    "strength",
                    "entry",
                    "codec.json",
                )
            ],
            verification=dict(
                tests=116,
                real_post_source_frames=33,
                real_post_registered_crops=8,
                simultaneous_switches_integer=96,
                lossless_crops_integer=192,
                simultaneous_switches_continuous=192,
                real_native_single_identical=True,
                no_external_test=True,
            ),
            conclusions=[
                "Use primary_integer for the matched external comparisons. Fractional K materially understates ATB on this set.",
                "Leave additional defocus and rack focus defaults unchanged. Fixed total defocus is optional.",
                "Average improvement at 8 px is concentrated in strongly pre-blurred inputs. Foreground post edges can regress.",
                "Dual blending recovers aggregate edge quality. Moving narrow bar improves on 3 of 4 clips. ATB reduces the temporal residual more at moving bar edges.",
                "Compensated dual PSNR gain on the original 27 clips nearly vanishes when sequence-10 is removed.",
                "Pupil redistribution helps the 50% set but regresses on the 85% set. Preserve the original distribution.",
                "Video compression, resampling and motion influence the estimate. No absolute calibration on real footage.",
                "Smaller changes on the real post coincide with a weaker added aperture. No verified removal of flicker.",
            ],
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    result = record()
    raw = json.dumps(result, allow_nan=False, separators=(",", ":"), ensure_ascii=False)
    data = (raw + "\n").encode()
    print("bytes", len(data))
    assert len(data) <= 300000 and str(ROOT) not in raw
    for key in ("ordinary", "common"):
        r = result[key] if key == "ordinary" else result[key]["quality"]
        print(key, r["means"])
    print("edge", result["discontinuity"]["videos"]["groups"]["all"]["pooled"]["near_edge"])
    if args.record:
        assert all((ROOT / loc).exists() for loc in result["outputs"])
        with STAGE.open("xb") as fp:
            fp.write(data)


if __name__ == "__main__":
    main()
