"""Use RGB tracks and DA3 depths to qualify a translation scale for R6b."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
from scipy.optimize import minimize_scalar
import torch

from route3_ovg_1b_dl3dv import color_and_depth_mask
from route3_v2data_B_inputs import to_srgb8
from route3_v2data_prior_ablation import (
    AblationData, cache_dir, da3_observation, load_da3, neighbor_ids, observation, read,
)
from route3_v2data_prior_da3 import development, load_views
from route3_v2data_B_batch import write_json
from route3_v2data_stage1_da3_farhyp import ABLATION


def tracks(source, target):
    a = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
    b = cv2.cvtColor(target, cv2.COLOR_RGB2GRAY)
    points = cv2.goodFeaturesToTrack(a, 600, .01, 5., blockSize=7)
    if points is None:
        return np.empty((0,2)), np.empty((0,2))
    options = dict(winSize=(21,21),maxLevel=3)
    next_points, ok, _ = cv2.calcOpticalFlowPyrLK(a,b,points,None,**options)
    if next_points is None:
        return np.empty((0,2)), np.empty((0,2))
    back, backward_ok, _ = cv2.calcOpticalFlowPyrLK(b,a,next_points,None,**options)
    if back is None:
        return np.empty((0,2)), np.empty((0,2))
    points, next_points, back = (v[:,0] for v in (points,next_points,back))
    valid = (ok[:,0]>0) & (backward_ok[:,0]>0) & (np.linalg.norm(back-points,axis=1) <= 1.)
    limits = np.array([b.shape[1],b.shape[0]])
    valid &= np.isfinite(next_points).all(axis=1) & ((next_points >= 0) & (next_points < limits-1)).all(axis=1)
    return points[valid], next_points[valid]


def track_pairs(images, observation):
    gray_pairs = []
    for i in range(len(images)-1):
        p, q = tracks(images[i],images[i+1])
        ix,iy = np.rint(p).astype(np.int64).T
        depth = observation["depth"][i,iy,ix].astype(np.float64)
        confidence = observation["confidence"][i,iy,ix]
        match = (depth > 0) & np.isfinite(depth) & (confidence > 0)
        gray_pairs.append((i,p[match]+.5,q[match]+.5,depth[match]))
    return gray_pairs


def project_tracks(pairs, pose, K):
    groups = []
    for i,p,q,depth in pairs:
        origin = np.column_stack((p,np.ones(len(p)))) @ np.linalg.inv(K[i]).T * depth[:,None]
        local = origin @ pose[i,:3,:3].T @ pose[i+1,:3,:3]
        move = (pose[i,:3,3] - pose[i+1,:3,3]) @ pose[i+1,:3,:3]
        groups.append((local @ K[i+1].T, move @ K[i+1].T, q))
    return groups


def reprojection(groups, scale):
    result = []
    for points,move,q in groups:
        projected = points + scale*move
        valid = projected[:,2] > 1e-5
        uv = projected[:,:2]/np.maximum(projected[:,2:3],1e-5)
        e = np.where(valid, np.linalg.norm(uv-q,axis=-1), 1000.)
        result.append(np.minimum(e,1000.))
    return np.concatenate(result) if result else np.empty(0)


def calibrate_intrinsics(pairs, pose, K):
    groups = project_tracks(pairs,pose,K)
    fit, held = groups[::2], groups[1::2]
    training_count, held_count = (sum(len(x[0]) for x in part) for part in (fit,held))
    info = dict(fit_tracks=training_count, held_tracks=held_count, fit_pairs=len(fit), held_pairs=len(held))
    if training_count < 32 or held_count < 32:
        return dict(**info, used_scale=1., fitted_scale=None, held_median_before=None, held_median_fitted=None,
                    held_median_used=None, accepted=False, reason="insufficient independent tracks")

    def objective(scale):
        e = reprojection(fit,scale)
        return float(np.mean(2*(np.sqrt(1.+e**2)-1.)))

    result = minimize_scalar(objective,method="bounded",bounds=(.25,4.),options={"xatol":1e-4})
    scale = float(result.x)
    error1 = float(np.median(reprojection(held,1.)))
    error_s = float(np.median(reprojection(held,scale)))
    accepted = bool(result.success and error1-error_s >= max(.1,.05*error1))
    return dict(**info, used_scale=scale if accepted else 1., fitted_scale=scale,
                held_median_before=error1, held_median_fitted=error_s,
                held_median_used=error_s if accepted else error1, accepted=accepted,
                reason=None if accepted else "held-out improvement below registered threshold")


def destination(output, tier, key):
    name = key if tier=="B" else Path(key).parent.name
    return output/"translation"/tier/(name+".json")


def calibrate_window(task):
    output,tier,key = task
    file = destination(output,tier,key)
    if file.is_file():
        return tier,bool(read(file)["sensor"]["accepted"])
    entry = cache_dir(ABLATION,tier,key)
    cache = load_da3(entry/"estimated.npz")
    ids,images,K,_ = load_views(tier,key)
    if not np.array_equal(ids,cache["indices"]):
        raise ValueError(f"Estimated poses do not match observed frame IDs for {file.stem}")
    h,w = images[0].shape[:2]
    da_h,da_w = read(entry/"estimated.json")["native_shape"]
    predicted = cache["predicted_K"].astype(np.float64).copy()
    predicted[:,:2] *= np.array([w/da_w,h/da_h])[None,:,None]
    correspondences = track_pairs(images,cache)
    pose = cache["pose"].astype(np.float64)
    # Inputs above are RGB, DA3 depth/poses, and the two choices of intrinsics.
    # The source camera world poses returned by load_views are discarded.
    sensor = calibrate_intrinsics(correspondences,pose,K)
    native = calibrate_intrinsics(correspondences,pose,predicted)
    used_for_predicted = reprojection(project_tracks(correspondences,pose,predicted)[1::2],sensor["used_scale"])
    if used_for_predicted.size:
        native["held_median_at_sensor_scale"] = float(np.median(used_for_predicted))
    file.parent.mkdir(parents=True, exist_ok=True)
    write_json(file,dict(frame_indices=ids,sensor=sensor,predicted_intrinsics=native))
    return tier,sensor["accepted"]


def calibrate(output, workers=8):
    started=monotonic()
    planned = read(ABLATION/"training-windows.json")["usable"]
    planned = [(output,tier,key) for tier,key in [*planned,*development()]]
    counts, accepted = Counter(),Counter()
    with ProcessPoolExecutor(max_workers=workers,initializer=cv2.setNumThreads,initargs=(1,)) as pool:
        for i,(tier,applied) in enumerate(pool.map(calibrate_window,planned,chunksize=4),1):
            counts[tier]+=1
            accepted[tier]+=int(applied)
            if i%100==0:
                print("R6B_TRACKS",i,len(planned),dict(accepted),flush=True)
    write_json(output/"translation-summary.json",dict(windows=dict(counts),accepted=dict(accepted),seconds=monotonic()-started))


@lru_cache(maxsize=256)
def selected_scale(output,tier,key):
    return read(destination(output,tier,key))["sensor"]["used_scale"]


@lru_cache(maxsize=256)
def static_r(key,index,scale):
    cache=load_da3(cache_dir(ABLATION,"R",key)/"estimated.npz")
    rows=[]
    for i in [index,*neighbor_ids("R",key,index)]:
        row=da3_observation(observation("R",key,i),cache,i,"estimated")
        row["pose"]=row["pose"].copy()
        row["pose"][:3,3] *= scale
        rows.append(row)
    base,*neighbors = rows
    source=to_srgb8(base["rgb"])
    depth=base["depth"][1]
    static=np.zeros_like(depth,dtype=bool)
    for other in neighbors:
        static |= color_and_depth_mask(source,to_srgb8(other["rgb"]),depth,other["depth"][1],
                                      base["K"],other["K"],base["pose"],other["pose"])
    return static & (depth>0)


def rescaled_input(x,item,output):
    tier,key,index=item
    scale=selected_scale(output,tier,key)
    if scale==1.:
        return x
    x=dict(x)
    for k in ("pose","neighbor_pose"):
        x[k]=x[k].clone()
        x[k][...,:3,3] *= scale
    if tier=="R":
        x["motion"] = torch.as_tensor(~static_r(key,index,scale)[None],device=x["motion"].device)
    return x


class TranslationData(AblationData):
    def __init__(self,root,arm,selected,output):
        super().__init__(root,arm,selected)
        self.translation_output=output

    def load(self,item,device):
        x,*labels=super().load(item,device)
        return (rescaled_input(x,item,self.translation_output),*labels)
