"""Re-evaluate frozen Route3 A and HR with explicit estimated-pose conditions."""
import argparse
from collections import defaultdict
from time import monotonic

import numpy as np
import torch

import route3_v2data_prior_metrics as metrics
from route3_ovg_subpixel import ROOT, TRAIN_FRAMES, save_json, save_npz
from route3_v2data_A_video import head
from route3_v2data_B_inputs import cameras
from route3_v2data_da3_pose_audit import OUT as AUDIT
from route3_v2data_da3_pose_correction import set_scale
from route3_v2data_prior_ablation import OUT as ABLATION, adapted, cache_dir, load_da3, neighbor_ids, read
from route3_v2data_thin_depth_eval import optics
from route3_v2data_thin_depth_report import joined_pairs
from route3_v2data_thin_match_eval import eval_labels, load_arm, match_summary, quant
from route3_v2data_thin_match_train import PAIR, THRESHOLDS, frozen, setup
from src.ovg_net import project, rays
from src.ovg_thin_match import search_mask

OUT = ROOT / "outputs/route3-v2data-pose-condition-2026-12-13"
ARMS = ("E0", "E1", "E2")
FOUR_REGIONS = ("near_in_focus", "far_recoverable", "boundary_2px", "full_image")
THIN_FOCUS = {"004", "005"}
COMBINATIONS = ("rod_peak_gap_flat", "both_flat", "both_peak", "rod_flat_gap_peak")


def dev_jobs():
    jobs = [job for job in metrics.jobs() if job[0] == "development"]
    if len(jobs) != 45 or len({job[1] for job in jobs}) != 15:
        raise ValueError("Expected 15 development scenes × 3 target frames")
    return jobs


def inputs_for(x, item, blind):
    provided = adapted(x, item, "R5", ABLATION)
    estimated = adapted(x, item, "R6", ABLATION)
    return {"E0": provided, "E1": estimated, "E2": set_scale(estimated, blind)}


def reprojection_maps(unit, item, K, ref, valid, rods, multiplier, device):
    """Compare relative projections of the same metric target-camera point."""
    tier, scene, index = item
    _, gt_full = cameras(unit)
    gt = gt_full[np.asarray(TRAIN_FRAMES) - 1]
    estimate = load_da3(cache_dir(ABLATION, tier, scene) / "estimated.npz")
    if sorted(estimate["indices"].tolist()) != list(range(len(TRAIN_FRAMES))):
        raise ValueError(f"Incomplete estimated-pose archive for {scene}")
    estimated = estimate["pose"][np.argsort(estimate["indices"])]
    local = neighbor_ids(tier, scene, index)
    near = sorted((i for i in range(len(TRAIN_FRAMES)) if i != index),
                  key=lambda i: (abs(TRAIN_FRAMES[i] - TRAIN_FRAMES[index]), i))[:4]
    ids = list(dict.fromkeys((*local, *near)))
    z = torch.as_tensor(np.where(valid, ref["gt"], 0), device=device, dtype=K.dtype)
    xyz = rays(K[None], z.shape, K.dtype, device)[0] * z[..., None]
    truth = torch.as_tensor(gt, device=device, dtype=K.dtype)
    gt_maps = {j: project(xyz, truth[index], truth[j], K, z.shape)[:2] for j in ids}
    result = dict(rod=rods, local_ids=np.asarray(local), nearest_ids=np.asarray(near), neighbor_ids=np.asarray(ids),
                  neighbor_frames=np.asarray([TRAIN_FRAMES[j] for j in ids]), gt_valid=valid)
    for arm, scale in (("E1", 1.), ("E2", multiplier)):
        poses = torch.as_tensor(estimated, device=device, dtype=K.dtype).clone()
        poses[:, :3, 3] *= scale
        errors, comparable = [], []
        for j in ids:
            grid, visible, _ = project(xyz, poses[index], poses[j], K, z.shape)
            ref_grid, ref_visible = gt_maps[j]
            delta = (grid - ref_grid) * K.new_tensor((z.shape[1] / 2, z.shape[0] / 2))
            error = torch.linalg.vector_norm(delta, dim=-1).cpu().numpy()
            good = (ref_visible & visible).cpu().numpy() & valid & np.isfinite(error)
            errors.append(np.where(good, error, np.nan))
            comparable.append(ref_visible.cpu().numpy() & valid)
        result[arm] = np.stack(errors)
        result["gt_in_view"] = np.stack(comparable)
    return result


def matching(hr, inputs, pred, item, window):
    labels = eval_labels(item)
    pp = labels["pairs"]
    mask, _, _ = search_mask(inputs, pred, THRESHOLDS)
    selected = (labels["rod"] | labels["gap"]) & labels["reliable"]
    use = mask.flatten() & torch.as_tensor(selected.ravel(), device=mask.device)
    indices = torch.nonzero(use, as_tuple=True)[0]
    if not len(indices):
        raise ValueError("No reliable routed rod or gap pixels")
    _, info = hr(inputs, pred, mask, window, "HR", indices=indices, diagnostics=True)
    summary, arrays = match_summary(info, labels, pp, np.empty(0, np.int64), mask[0].cpu().numpy())
    position = np.full(selected.size, -1, np.int32)
    position[arrays["indices"]] = np.arange(len(arrays["indices"]))
    lookup = position[pp]
    both_routed = (lookup >= 0).all(1)
    joint_valid = both_routed.copy()
    joint_valid[both_routed] = arrays["has"][lookup[both_routed]].all(1)
    category = np.full(len(pp), -1, np.int8)
    rod, gap = arrays["raw_flat"][lookup[joint_valid]].T
    # Categories are listed in the requested order: P/F, F/F, P/P, F/P.
    category[joint_valid] = np.select([~rod & gap, rod & gap, ~rod & ~gap], [0, 1, 2], default=3)
    for zone, code in (("rod", 0), ("gap", 1)):
        good = (arrays["zone"] == code) & arrays["has"]
        summary[zone]["raw_peak_correct"] = int((good & arrays["raw_correct"]).sum())
    return summary, pp, category, arrays


@torch.inference_mode()
def evaluate_step0(only=()):
    setup(12)
    net = frozen()
    tear = head()
    hr = load_arm("HR", 10000)
    from route3_v2data_thin_match_train import OUT as MATCH_OUT
    window = read(MATCH_OUT / "window.json")["selected"]
    blind = read(AUDIT / "blind-scales.json")
    began = monotonic()
    for job in dev_jobs():
        _, scene, frame, unit, _, _ = job
        tag = scene.split("-")[1]
        if only and tag not in only:
            continue
        folder = OUT / "step0" / scene / f"f{frame:03d}"
        if (folder / "report.json").is_file():
            continue
        try:
            item, x, k, ref, valid, zones, cases, skips = metrics.area_data(job, PAIR)
            K = x["K"].new_tensor(k)
            multiplier = blind[scene]["multiplier"]
            inputs = inputs_for(x, item, multiplier)
            maps = reprojection_maps(unit, item, K, ref, valid, zones["rod"], multiplier, x["rgb"].device)
            reports, pictures, matches, categories = {}, {}, {}, {}
            shared_g_fills = {}
            for arm in ARMS:
                current = inputs[arm]
                pred = net(current, protect_residual=True, render_heads=False, return_features=True)
                rows, pics, zero, failed = optics(pred, tear, unit, frame, x, K, ref, zones, cases,
                                                   panel=tag in THIN_FOCUS, fill_cache=shared_g_fills)
                reports[arm] = dict(optical=rows, zero=zero, skips=failed)
                pictures.update({f"{arm}/{key}": value for key, value in pics.items()})
                if tag in THIN_FOCUS:
                    score, pairs, category, arrays = matching(hr, current, pred, item, window)
                    matches[arm] = score
                    categories[arm] = category
                    save_npz(folder / f"{arm}-matching.npz", pairs=pairs, categories=category, **arrays)
                del pred
            if categories:
                same = np.logical_and.reduce([v >= 0 for v in categories.values()])
                for arm, cat in categories.items():
                    matches[arm]["pairs"] = dict(total=len(cat), both_valid=int((cat >= 0).sum()),
                         common_all_arms=int(same.sum()),
                         counts={key: int((cat == i).sum()) for i, key in enumerate(COMBINATIONS)},
                         common_counts={key: int(((cat == i) & same).sum()) for i, key in enumerate(COMBINATIONS)})
            save_npz(folder / "reprojection.npz", **maps)
            if pictures:
                save_npz(folder / "pictures.npz", **pictures)
            save_json(folder / "report.json", dict(scene=scene, frame=frame, arms=reports,
                        hr=matches, support_skips=skips, multiplier=multiplier))
            print("POSE_STEP0", scene, frame, {a:len(v["optical"]) for a,v in reports.items()},
                  round(monotonic()-began,1), flush=True)
        except (OSError, RuntimeError, ValueError, KeyError) as error:
            save_json(folder / "skipped.json", dict(scene=scene, frame=frame, reason=repr(error)))
            print("POSE_STEP0_SKIP", scene, frame, repr(error), flush=True)
        finally:
            torch.cuda.empty_cache()
    if not list((OUT / "step0").glob("*/f*/report.json")):
        raise RuntimeError("No viable step 0 frames")


def optical_table(rows_by_arm, comparisons):
    """Thin-match PSNR pooling and scene weighting on paired optical supports."""
    by_setting = defaultdict(lambda: defaultdict(dict))
    for arm, frames in rows_by_arm.items():
        for scene, rows in frames.items():
            for row in rows:
                cell = row["mode"], row["stop"], row["focus_index"]
                case = scene, row["case"], row["mode"]
                for region in FOUR_REGIONS:
                    if region in row["scores"]:
                        by_setting[(*cell, region)][arm][case] = row["scores"][region]
    tables = {}
    for (mode, stop, focus, region), data in sorted(by_setting.items()):
        rows = {}
        for new, base in comparisons:
            if new in data and base in data:
                rows[f"{new}-{base}"] = joined_pairs(data[new], data[base])
        tables[f"{mode}/f{stop:g}/focus{focus}/{region}"] = rows
    return tables


def step0_summary():
    rows = [read(p) for p in sorted((OUT / "step0").glob("*/f*/report.json"))]
    by_arm = {arm: defaultdict(list) for arm in ARMS}
    projection = defaultdict(list)
    for row in rows:
        projection[row["scene"]].append(row["frame"])
        for arm in ARMS:
            by_arm[arm][row["scene"]].extend(row["arms"][arm]["optical"])
    audit = read(AUDIT / "audit.json")["scenes"]
    scenes = {}
    for scene, frames in projection.items():
        result = {arm: defaultdict(list) for arm in ("E1", "E2")}
        denominators = defaultdict(int)
        common = {arm: defaultdict(list) for arm in result}
        for frame in frames:
            with np.load(OUT/"step0"/scene/f"f{frame:03d}"/"reprojection.npz") as d:
                lookup = {int(j): i for i,j in enumerate(d["neighbor_ids"])}
                for setname, key in (("local2", "local_ids"), ("nearest4", "nearest_ids")):
                    ids = [lookup[int(j)] for j in d[key]]
                    for zone, mask in (("all", d["gt_valid"]), ("rod", d["rod"])):
                        region = f"{setname}/{zone}"
                        denominators[region] += int(d["gt_in_view"][ids][:,mask].sum())
                        error = {arm: d[arm][ids][:,mask].ravel() for arm in result}
                        shared = np.isfinite(error["E1"]) & np.isfinite(error["E2"])
                        for arm in result:
                            result[arm][region].append(error[arm])
                            common[arm][region].append(error[arm][shared])
        info = audit[scene]
        scenes[scene] = dict(blind_multiplier=info["blind"]["multiplier"],
             sim3_camera_center_rmse_m=info["sim3_camera_center_rmse_m"],
             old_over_depth_gauge_sim3=info["old_over_depth_gauge_sim3"],
             E1_over_depth_gauge_sim3=1/info["sim3_in_da3_depth_units"],
             E2_over_depth_gauge_sim3=info["blind"]["multiplier"]/info["sim3_in_da3_depth_units"],
             reprojection={arm:{r:dict(**quant(np.concatenate(v)), gt_in_view=denominators[r])
                                for r,v in details.items()} for arm,details in result.items()},
             reprojection_common={arm:{r:quant(np.concatenate(v)) for r,v in values.items()}
                                  for arm,values in common.items()})
    flags = {s:{k:v["p50"] for k,v in d["reprojection"]["E1"].items()
                if v["p50"] is not None and v["p50"] > 2} for s,d in scenes.items()}
    flags = {s:v for s,v in flags.items() if v}
    hr = {}
    for scene in sorted(projection):
        group = [r["hr"] for r in rows if r["scene"] == scene and r["hr"]]
        if not group:
            continue
        hr[scene] = {}
        for arm in ARMS:
            scores = [r[arm] for r in group]
            zones = {}
            for z in ("rod", "gap"):
                c = {k:sum(r[z][k] for r in scores)
                     for k in ("sampled","entered","valid","raw_flat","raw_peak_correct")}
                n = c["valid"]
                zones[z] = dict(**c, raw_flat_rate=c["raw_flat"]/n if n else None,
                                raw_peak_hit_rate=c["raw_peak_correct"]/n if n else None)
            hr[scene][arm] = dict(zones, pair_counts={field:sum(r["pairs"][field] for r in scores)
                                                    for field in ("total","both_valid","common_all_arms")},
                combinations={field:{k:sum(r["pairs"][field][k] for r in scores) for k in COMBINATIONS}
                              for field in ("counts","common_counts")})
    skips = [read(p) for p in (OUT/"step0").glob("*/f*/skipped.json")]
    for row in rows:
        skips.extend(dict(scene=row["scene"],frame=row["frame"],**e) for e in row["support_skips"])
        for arm,val in row["arms"].items():
            skips.extend(dict(scene=row["scene"],frame=row["frame"],arm=arm,**e) for e in val["skips"])
    old_folder=OUT.with_name("route3-v2data-thin-match-2026-12-09")/"eval"
    historical={}
    for arm,pose in (("E0","provided"),("E2","estimated")):
        archived = defaultdict(list)
        for path in (old_folder/pose).glob("*/f*/report.json"):
            previous=read(path)
            archived[previous["scene"]].extend(previous["arms"]["A"]["optical"])
        compare=optical_table({arm:by_arm[arm],"archive":archived},((arm,"archive"),))
        max_delta=max((abs(v[f"{arm}-archive"]["delta_db"]) for v in compare.values()
                       if v[f"{arm}-archive"]["delta_db"] is not None),default=None)
        historical[arm]=dict(pose=pose, max_abs_pooled_delta_db=max_delta,
                             cases={k:v[f"{arm}-archive"]["common_cases"] for k,v in compare.items()})
        if max_delta is None or max_delta>.02:
            raise ValueError(f"Thin-match A reproduction mismatch {arm}: {max_delta}")
    old_record=read(ROOT/"03_实验记录/records/route3-v2data-da3-pose-correction-2026-12-01.json")
    archived_conditions=dict(
        source="03_实验记录/records/route3-v2data-da3-pose-correction-2026-12-01.json",
        archived_A=dict(input="R5 provided cameras and DA3 depth",scores=old_record["optics"]["A"]),
        archived_A_blind=dict(input="R6 estimated cameras and depth, blind translation multiplier",
                             scores=old_record["optics"]["A_blind"]),
        source_entrypoints=["scripts/route3_v2data_da3_scale_diagnostic.py:ARCHIVES",
                            "scripts/route3_v2data_stage1_da3_farhyp_eval.py:adapted",
                            "scripts/route3_v2data_da3_pose_correction.py:CORRECTED"],
        F2="v1",render="fixed visible surfels")
    result = dict(scored_frames=len(rows), proposed_estimated="E1", scenes=scenes,
                  historical_replay=historical, archived_conditions=archived_conditions,
                  E1_projection_flags_over_2px=flags, hr=hr, skips=skips,
                  optical=optical_table(by_arm,(("E1","E0"),("E2","E0"),("E2","E1"))))
    save_json(OUT/"step0-summary.json",result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("step0", "summary0"))
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    if args.action == "step0":
        evaluate_step0(args.only)
    else:
        step0_summary()
