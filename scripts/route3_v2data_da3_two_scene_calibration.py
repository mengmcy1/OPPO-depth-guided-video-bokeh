"""Audit why the archived calibration differs in dev004 and dev005."""
import cv2
import numpy as np

from route3_v2data_B_batch import write_json
from route3_v2data_B_inputs import cameras, supervision
from route3_v2data_da3_pose_audit import OUT as PREVIOUS, TRAIN_FRAMES, dev_units, observed_sequence
from route3_v2data_da3_scale_supplement import scene_slug
from route3_v2data_da3_translation import calibrate_intrinsics, tracks
from route3_v2data_prior_ablation import read


SCENES = {"004", "005"}


def quantiles(data):
    if not len(data):
        return dict(p10=None,p50=None,p95=None)
    values = np.quantile(data,(.10,.50,.95))
    return dict(zip(("p10","p50","p95"),map(float,values),strict=True))


def project(points, depth, K, source, target):
    origins = (np.column_stack([points,np.ones(len(points))]) @ np.linalg.inv(K).T)*depth[:,None]
    local = (origins @ source[:3,:3].T + source[:3,3] - target[:3,3]) @ target[:3,:3]
    pixels = local @ K.T
    return pixels[:,:2]/np.maximum(pixels[:,2:3],1e-8), local[:,2]


def scene_audit(unit, previous):
    K, poses = cameras(unit)
    estimate, rgb, da3_K = observed_sequence(unit)
    gt = poses[np.array(TRAIN_FRAMES)-1].astype(np.float64)
    pred = estimate["pose"].astype(np.float64)
    K = K.astype(np.float64)
    gt_depth = [supervision(unit,f,("depth_axial_m","center_visible")) for f in TRAIN_FRAMES]
    gauge = previous["raw_da3_depth"]["scene_scale"]
    sim3 = previous["sim3_metric_scale"]
    oracle_pose = gt.copy()
    oracle_pose[:,:3,3] /= sim3
    baseline = np.linalg.norm(np.diff(gt[:,:3,3],axis=0),axis=-1)
    baseline_est = np.linalg.norm(np.diff(pred[:,:3,3],axis=0),axis=-1)
    sets = {label:[] for label in ("all","oracle_clean_tracks","oracle_source_depth","oracle_pose","oracle_depth_and_pose")}
    confidences, prior_errors, gt_steps, pose_steps = [], [], [], []
    per_edge = []
    for i,(im,other) in enumerate(zip(rgb[:-1],rgb[1:],strict=True)):
        j = i+1
        start,end = tracks(im,other)
        py,px = np.rint(start[:,::-1]).astype(int).T
        qy,qx = np.rint(end[:,::-1]).astype(int).T
        depth = estimate["depth"][i,py,px].astype(np.float64)
        conf = estimate["confidence"][i,py,px].astype(np.float64)
        enter = np.isfinite(depth) & (depth > 0) & (conf > 0)
        h,w = im.shape[:2]
        z_true = gt_depth[i]["depth_axial_m"][py,px].astype(np.float64)
        valid_source = gt_depth[i]["center_visible"][py,px] & np.isfinite(z_true) & (z_true > 0)
        p,q = start+.5,end+.5
        landing,z = project(p,z_true,K,gt[i],gt[j])
        inside = valid_source & (z>0) & ((landing >= 0) & (landing < [w,h])).all(axis=1)
        xy = np.clip(np.floor(landing[inside]),0,[w-1,h-1]).astype(int)
        xx,yy = xy.T
        z_hit = gt_depth[j]["depth_axial_m"][yy,xx]
        supported = gt_depth[j]["center_visible"][yy,xx] & np.isfinite(z_hit) & (z_hit > 0)
        visible = np.zeros(len(start),bool)
        occluded = np.zeros(len(start),bool)
        verified = np.zeros(len(start),bool)
        visible[inside] = supported & (np.abs(z[inside]/np.maximum(z_hit,1e-9)-1) <= .03)
        occluded[inside] = supported & (z[inside] > 1.03*z_hit)
        verified[inside] = supported
        track_error = np.linalg.norm(landing-q,axis=1)
        clean = enter & visible & (track_error <= 2)
        pairs_both = enter & (estimate["depth"][j,qy,qx] > 0) & (estimate["confidence"][j,qy,qx] > 0)
        for key, mask, src in (("all",enter,depth),("oracle_clean_tracks",clean,depth),
                               ("oracle_source_depth",clean,z_true*gauge),("oracle_pose",clean,depth),
                               ("oracle_depth_and_pose",clean,z_true*gauge)):
            sets[key].append((i,p[mask],q[mask],src[mask]))
        trusted = enter & valid_source
        confidences.append(conf[enter])
        prior_errors.append(depth[trusted]/(gauge*z_true[trusted])-1)
        rotation_only = gt[j].copy()
        rotation_only[:3,3] = gt[i,:3,3]
        rotate,_ = project(p,z_true,K,gt[i],rotation_only)
        parallax = np.linalg.norm((landing-rotate)[clean],axis=1)
        gt_steps.append(parallax)
        gt_ratio = baseline_est[i]/baseline[i]
        pose_steps.append(gt_ratio*sim3)
        per_edge.append(dict(from_frame=TRAIN_FRAMES[i],to_frame=TRAIN_FRAMES[j],rgb_tracks=len(start),
                             old_tracks=int(enter.sum()),both_da3_valid=int(pairs_both.sum()),
                             gt_support=int((enter & verified).sum()),gt_occluded=int((enter & occluded).sum()),
                             gt_visible=int((enter & visible).sum()),gt_clean=int(clean.sum()),
                             visible_mismatch=int((enter & visible & (track_error > 2)).sum()),
                             source_confidence=quantiles(conf[enter]),real_baseline_m=float(baseline[i]),
                             sim3_aligned_baseline_ratio=float(gt_ratio*sim3),
                             gt_translation_parallax_px=quantiles(parallax)))
    true_K = np.broadcast_to(K,da3_K.shape)
    replay = {key:calibrate_intrinsics(pairs,oracle_pose if key in ("oracle_pose","oracle_depth_and_pose") else pred,true_K)
              for key,pairs in sets.items()}
    replay["da3_intrinsics"] = calibrate_intrinsics(sets["all"],pred,da3_K)
    archived = previous["archived_sensor"]
    if not np.isclose(replay["all"]["used_scale"],archived["used_scale"],rtol=1e-6):
        raise ValueError(f"Old fit could not be replayed in {unit.name}")
    counts = {key:sum(row[key] for row in per_edge) for key in (
        "rgb_tracks","old_tracks","both_da3_valid","gt_support","gt_occluded","gt_visible","gt_clean","visible_mismatch")}
    conf = np.concatenate(confidences)
    error = np.concatenate(prior_errors)
    return dict(counts=counts,paired_frames=per_edge,track_source_confidence=quantiles(conf),
                track_confidence_below_point_one=float(np.mean(conf<.1)),
                track_confidence_at_least_point_six=float(np.mean(conf>=.6)),
                track_aligned_da3_source_abs_relative_error=quantiles(np.abs(error)),
                prior_depth_p95_over_p10=float(np.quantile(estimate["depth"][estimate["depth"]>0],.95)/
                                              np.quantile(estimate["depth"][estimate["depth"]>0],.1)),
                gt_baseline_m=quantiles(baseline),sim3_baseline_ratio=quantiles(pose_steps),
                gt_parallax_px=quantiles(np.concatenate(gt_steps)),
                sim3_metric_scale=sim3,da3_depth_gauge=gauge,oracle_sim3_in_da3_gauge=sim3*gauge,
                original_used_over_oracle_gauge=previous["old_over_depth_gauge_sim3"],
                blind_scale=previous["blind"]["multiplier"],replayed_fits=replay)


def audit_two(out):
    cv2.setNumThreads(1)
    out.mkdir(parents=True, exist_ok=True)
    past = read(PREVIOUS/"audit.json")["scenes"]
    data = {unit.name:scene_audit(unit,past[unit.name]) for unit in dev_units() if scene_slug(unit.name) in SCENES}
    write_json(out/"calibration-audit.json",data)
    return data
