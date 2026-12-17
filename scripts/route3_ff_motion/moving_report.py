"""Compact 6 px/step controlled-motion experiment record."""

import argparse
import json

import numpy as np

from route3_ff_motion.camera_report import ROOT, tidy
from route3_ff_motion.moving_source import CODES, DEST
from route3_ff_motion.near_mixed import IDS
from route3_ff_motion.rack_atb import POLE, REAL
from route3_ff_motion.rack_report import getrow, pool
from route3_ff_motion.rack_stress import CASES


def read(name):
    return json.loads((DEST / name).read_text())


def quality():
    rows = {c: read(c + ".json") for c in CODES}
    # Original lookup was an unconditional same-three-layer diagnostic.
    # Use the two-plane lookup on any automatically rejected clip.
    matched = {c: x if x["decision"]["auto"] else read(c + "-matched.json") for c, x in rows.items()}
    methods = ("ATB", "two", "auto", "tracked", "motion", "lookup", "balanced", "aligned", "independent_time")
    zones = ("full", "near_edge", "over_subject", "over_far", "elsewhere")
    summary = {
        z: {
            m: pool([getrow(matched[c] if m == "lookup" else x, m, z) for c, x in rows.items()])
            for m in methods
        }
        for z in zones
    }
    clips = {}
    for code, x in rows.items():
        local = matched[code]
        stats = {}
        for z in zones:
            stats[z] = {k: (local if k == "lookup" else x)["scores"][z][k] for k in methods}
        counts = {
            m: np.mean([r["occupancy"][m] for r in x["frames"]], axis=0)
            for m in ("old", "balanced", "fixed", "aligned")
        }
        clips[code] = dict(
            auto=x["decision"]["auto"],
            tracks=x["tracks"],
            seconds=x["seconds"],
            n=len(x["frames"]),
            velocity=x["velocity"],
            occupancy=counts,
            metrics=stats,
            pinhole_error=max(r["pinhole"] for r in x["frames"]),
            coordinates=max(r["coordinates"] for r in x["frames"]),
        )
        if not x["decision"]["auto"] or not x["tracks"]["aligned"]["used"]:
            for z in zones:
                np.testing.assert_allclose(stats[z]["motion"], stats[z]["tracked"], rtol=0, atol=1e-8)
    return dict(pooled=summary, by_clip=clips)


def transfer():
    out = {}
    groups = {"real": REAL, "original": POLE, "modified": CASES, "mixed": IDS}
    for group, codes in groups.items():
        ids = {}
        for c in codes:
            x = read("transfer/" + c + ".json")
            values = dict(auto=x["auto"], n_changed=len(x["changes"]), tracks=x["tracks"])
            if "scores" in x:
                values["scores"] = x["scores"]
            if "real" in x:
                values["real"] = x["real"]
            ids[c] = values
        out[group] = dict(
            clips=len(ids), different=sum(int(v["n_changed"] > 0) for v in ids.values()), by_clip=ids
        )
    return out


def entry():
    data = read("entry/entry.json")
    for label, item in data.items():
        run = read(f"entry/{label}/run.json")
        for key in ("translated_links", "translated_links_used"):
            item[key] = run["rack_focus"].get(key)
        item["directory_bytes"] = item.pop("bytes")
    for label in ("moving-07", "moving-11", "video"):
        assert data[label]["translated_links_used"] == 10
    for label in ("swan", "libby", "moving-03"):
        assert data[label]["same_mp4"]
    return data


def assemble():
    return tidy(
        dict(
            base="ce1c2a8",
            date="2026-12-17",
            config=dict(
                purpose="Assess non-overlap of narrow moving foregrounds without re-fitting the near predictor.",
                motion="Opposite the subject, horizontal speed 6 px/frame and width 6 at 1280x720. Same four development foregrounds as the static thin test. 11 frames each, exposure 0.55 frames.",
                inputs="Regenerate SAM2 and VDA. Same 8 px relative lens, frames 2 to 10, shared byte disparities, per-frame focus, ATB frozen W4 overlap2 decoder2 strength 16 with calibrated slope 1.24878, 1024x576 scores.",
                render="32 correlated lens samples per surface. Fixed uses mask overlap >0.5. Aligned retains those links first, completes mutually unique centroid-shifted IoU>0.5 pairs up to 16 cells at long side 320. Same area minimum pi*4 and clip-wide decision. Translation is applied to association masks only.",
                reference="256 aperture positions paired over 19 shutter times at 720p. Padded strip with full shared time foreground/background interaction. Compare with 512 positions and 57 times on one frame.",
                units=["PSNR dB pooled by SSE", "MAE of adjacent-frame errors times 255"],
                roles=dict(
                    ATB="external",
                    auto="prior auto",
                    tracked="prior tracked",
                    motion="optional moving",
                    lookup="matched control using inverse sampling",
                    balanced="forced unconstrained near head trained with background weights",
                    aligned="forced aligned three planes",
                    independent_time="truth diagnostic only: separate mean near and subject over shutter",
                ),
                occupancy="Threshold 0.5 inside true near opacity>0.75 and outside near opacity<0.01. Measured before the global gate.",
                shift="Digital shift of frozen fields by +5 px per frame at 576p; no re-render label leakage. Transfer is checked on per-component weights, not on motion ground truth for real scenes.",
            ),
            verification=read("reference.json"),
            quality=quality(),
            transfer=transfer(),
            native_720p=entry(),
            tests="100 passed, unittest discovery test_ff*.py on RTX 5090",
            findings=[
                "四段移动前杆的杆边 PSNR 从 23.99 提高到 26.25 dB，07、11 受益，03、15 回退。",
                "触发的两段在相同分层下，反查的杆边 PSNR 略高。新收益主要来自跨帧关联。",
                "直接放开近层在杆边得分更高，但损害杆外和全图。",
                "原 36 段逐区域权重不变。实拍隔栏仍未修复。保留原有默认，moving 仅供主动启用。",
            ],
            references=["https://arxiv.org/abs/1602.00763", "https://arxiv.org/abs/2110.06864"],
            artifacts=dict(
                root=str(DEST.relative_to(ROOT)),
                report="汇总.md",
                review="OPPO-moving-posts.html",
                film="OPPO-moving-posts.mp4",
                native="native-look.png",
            ),
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    d = assemble()
    print(d["quality"]["pooled"])
    print("transfer", [(k, x["different"]) for k, x in d["transfer"].items()])
    if args.record:
        blob = (json.dumps(d, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode()
        assert len(blob) < 300000 and str(ROOT).encode() not in blob
        for k in ("report", "review", "film", "native"):
            assert (DEST / d["artifacts"][k]).is_file()
        with (ROOT / "03_实验记录" / "records" / (DEST.name + ".json")).open("xb") as f:
            f.write(blob)
        print("bytes", len(blob))


if __name__ == "__main__":
    main()
