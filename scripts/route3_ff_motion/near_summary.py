"""Pool the two depth orders, measure timing at a local switch, and audit controls."""

import numpy as np

from route3_ff_motion.near_mixed import IDS
from route3_ff_motion.near_report import POLE, REAL, SETS, read
from route3_ff_motion.rack_report import pool, pooled

MIXED_ZONES = ("near_edge", "over_subject", "over_far", "back_edge", "back_exposed", "back_hidden", "full")


def dual():
    outputs = {code: read(f"mixed/{code}.json") for code in IDS}
    gates = {code: read(f"mixed/{code}-gate.json") for code in IDS}
    detail = {}
    for code, data in outputs.items():
        gate = gates[code]
        assert gate["table"]["pred"]["counts"] == data["decision"]["crossing"]
        assert gate["table"]["pred"]["active"] == data["decision"]["auto"]
        auto = data["decision"]["auto"]
        for a, b in (("select", "tracked"), ("auto", "old"), ("local", "thin")):
            for band in MIXED_ZONES:
                np.testing.assert_allclose(
                    data["scores"][band][a], data["scores"][band][b if auto else "two"], rtol=0, atol=1e-12
                )
        info = {}
        for k in ("pred", "correct_mask", "correct_depth", "both"):
            info[k] = [gate["table"][k][name] for name in ("active", "peak_on_bar", "bar_trigger")]
        detail[code] = dict(
            auto=auto,
            n=data["n"],
            tracks=data["decision"]["tracks"],
            checks=info,
            support=[gate[k] for k in ("iou", "swallowed", "ahead")],
            scores={name: data["scores"][name] for name in ("near_edge", "back_exposed", "full")},
        )
    total = {}
    for name, selected in (
        ("all", IDS),
        ("width6", [i for i in IDS if "-06-" in i]),
        ("width16", [i for i in IDS if "-16-" in i]),
    ):
        rows = [outputs[i] for i in selected]
        arms = rows[0]["keys"]
        active = sum(int(x["decision"]["auto"]) for x in rows)
        values = pooled(rows, arms, MIXED_ZONES)
        delta = {}
        for key in ("auto", "local", "ATB", "lookup"):
            delta[key] = {}
            for area in ("full", "near_edge", "back_exposed"):
                diff = np.array(
                    [np.subtract(v["scores"][area]["select"], v["scores"][area][key]) for v in rows]
                ) * np.array([1, -1])
                delta[key][area] = dict(
                    average=diff.mean(0),
                    median=np.median(diff, 0),
                    wins=(diff > 1e-7).sum(0),
                    losses=(diff < -1e-7).sum(0),
                )
        counts = {}
        for which in ("front", "rear"):
            region = [f["coverage"][which] for row in rows for f in row["frames"]]
            counts[which] = {"n": sum(r["n"] for r in region)}
            for key in ("old", "balanced", "witness", "thin", "tracked"):
                counts[which][key] = sum(r[key] for r in region) / counts[which]["n"]
        total[name] = dict(
            clips=len(rows),
            detected=active,
            applied=sum(int(x["tracks"]["used"] > 0) for i, x in detail.items() if i in selected),
            pooled=values,
            paired_improvement_select=delta,
            forced_activation=counts,
            identity_max=max(f["pinhole"] for row in rows for f in row["frames"]),
        )
    return dict(
        sources=[1, 5, 9, 13],
        n=176,
        positions=[560, 720],
        slope=0.04,
        widths=[6, 16],
        radii_at_subject=[8.0, -4.0, -8.0],
        shift=[2, 10],
        method="f/1.4, 32 positions vs correlated 256-position reference. 16 paired variants of 4 unoccluded motion-development scenes. ATB same controls. 576p.",
        area_columns=["PSNR", "RM_x255"],
        gate_columns=["active", "peak_consecutive_three_on_real_bar", "trigger_at_bar"],
        support_columns=["mask_iou", "front_inside_track_when_crossing", "disparity_lead_gt_1_when_crossing"],
        scores=total,
        by_clip=detail,
    )


def row4(data, method, region):
    slot = 1 + data["keys"].index(method)
    d = 1 + len(data["keys"])
    return np.array([np.take(frame["error"][region], [0, slot, d, d + slot]) for frame in data["frames"]])


def one_order():
    groups = {}
    for prefix in SETS:
        codes = [prefix + "-" + x[-2:] for x in POLE]
        details = {}
        totals = []
        for code in codes:
            base = read(f"local/{code}.json")
            meta = read(f"trajectory/{code}-track.json")
            new = read(f"trajectory/{code}.json") if not meta["unchanged"] else base
            tag = "tracked" if not meta["unchanged"] else "old"
            states = {}
            out = {}
            for method, data, label in (("old", base, "old"), ("thin", base, "thin"), ("tracked", new, tag)):
                out[method] = {zone: row4(data, label, zone) for zone in ("near_edge", "elsewhere", "full")}
                states[method] = abs(out[method]["near_edge"][:, 1] - out["old"]["near_edge"][:, 1]) > 1.0e-7
            switches = states["thin"][1:] != states["thin"][:-1]
            transitions = {}
            for method, rows in out.items():
                q = rows["near_edge"][1:][switches]
                transitions[method] = [float(v[3] * 255 / v[2]) for v in q]
            details[code] = dict(
                n=meta["n"],
                chains=meta["tracks"],
                applied=meta["used"],
                changed_frames={k: int(x.sum()) for k, x in states.items()},
                switches={k: int((x[1:] != x[:-1]).sum()) for k, x in states.items()},
                at_switch_mean={k: float(np.mean(y)) if y else None for k, y in transitions.items()},
                scores={k: {b: pool(a) for b, a in v.items()} for k, v in out.items()},
            )
            totals.append(out)
        groups[prefix] = dict(
            by_clip=details,
            pooled={
                zone: {k: pool(np.concatenate([v[k][zone] for v in totals], 0)) for k in totals[0]}
                for zone in totals[0]["old"]
            },
        )
    genuine = {}
    for code in REAL:
        row = read(f"local/{code}.json")
        meta = read(f"trajectory/{code}-track.json")
        prior = row["metrics"]["old"]
        candidate = prior if meta["unchanged"] else read(f"trajectory/{code}.json")["metrics"]["tracked"]
        genuine[code] = dict(
            auto=row["automatic"],
            chains=meta["tracks"],
            active=meta["used"],
            old=prior["temporal"],
            tracked=candidate["temporal"],
        )
    return dict(
        regions=groups,
        real=genuine,
        temporal="Changes and switches are counted from nonzero differences in affected near-edge frame SSE (>1e-7), not component identities. At-switch mean uses local changes only. Real results force the near path even if disabled by auto.",
    )


def photometric():
    from route3_ff_motion.near_static import CASES, CODES
    from route3_ff_motion.near_static import REAL as actual

    sets = {
        "mixed": IDS,
        "unobstructed": [name for name in CODES if name not in POLE],
        "front": POLE + [name for name in CASES if not name.startswith("behind")],
        "rear": [name for name in CASES if name.startswith("behind")],
        "real": actual,
    }
    result = {}
    for group, codes in sets.items():
        rows = {c: read(f"evidence/{c}.json") for c in codes}
        result[group] = dict(
            clips=len(codes),
            active=sum(int(v["active"]) for v in rows.values()),
            true_regions=sum(int(v.get("front", 0) >= 13) for v in rows.values()) if group != "real" else None,
            rear_activations=sum(int(v.get("rear", 0) >= 13) for v in rows.values())
            if group != "real"
            else None,
            outside=sum(int(v["off"] >= 13) for v in rows.values()) if group != "real" else None,
            by_clip=rows,
        )
    return result
