"""Second DA3 pass from the registered first-pass cameras and observations."""
import argparse
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import cv2
import numpy as np
import torch

from route3_ovg_subpixel import ROOT, TRAIN_FRAMES, save_json, save_npz
from route3_v2data_B_inputs import library_unit_paths
from route3_v2data_da3_pose_audit import camera_intrinsics
from route3_v2data_prior_ablation import OUT as ABLATION, cache_dir, load_da3, read
from route3_v2data_prior_da3 import load_views

OUT=ROOT/"outputs/route3-v2data-da3-conditioning-2026-12-14"
WEIGHTS=ROOT/"models/DA3NESTED-GIANT-LARGE-1.1"
BRANCHES=("E6","E6s")
RESOLUTION=504


class CameraCapture:
    """Observe the public API before alignment and capture its actual scale."""
    def __init__(self,api):
        self.api=api
        self.values={}

    def inference(self,*args,**kwargs):
        from depth_anything_3 import api as module

        values={}
        old_align=self.api._align_to_input_extrinsics_intrinsics
        old_fit=module.align_poses_umeyama

        def capture(extrinsics,intrinsics,prediction,*a,**k):
            if values:
                raise ValueError("Multiple DA3 alignment boundaries")
            for key in ("depth","conf","intrinsics","extrinsics"):
                raw=getattr(prediction,key)
                if raw is None:
                    raise ValueError(f"DA3 pre-alignment {key} missing")
                values["pre_"+key]=np.asarray(raw).copy()
            values["condition_K_native"]=intrinsics.numpy().copy()
            values["condition_w2c_native"]=extrinsics.numpy().copy()
            return old_align(extrinsics,intrinsics,prediction,*a,**k)

        def alignment(*args,**kwargs):
            result=old_fit(*args,**kwargs)
            values["align_camera_scale"]=float(result[2])
            return result

        with patch.object(self.api,"_align_to_input_extrinsics_intrinsics",capture), \
                patch.object(module,"align_poses_umeyama",alignment):
            result=self.api.inference(*args,**kwargs)
        scale=values["align_camera_scale"]
        if not np.isfinite(scale) or scale<=0:
            raise ValueError("Invalid API DA3 alignment scale")
        for key in ("depth","conf","intrinsics","extrinsics"):
            values["final_"+key]=np.asarray(getattr(result,key)).copy()
        if not np.allclose(values["final_depth"],values["pre_depth"]/scale,atol=1e-5,rtol=1e-6,equal_nan=True):
            raise ValueError("DA3 API scale replay mismatch")
        if not np.allclose(values["final_extrinsics"],values["condition_w2c_native"][...,:3,:],atol=1e-5):
            raise ValueError("DA3 final extrinsics do not round-trip to the conditioned cameras")
        if not np.array_equal(values["final_intrinsics"],values["condition_K_native"]):
            raise ValueError("DA3 final intrinsics differ from API preprocessed conditioning intrinsics")
        self.values=values
        return result


def resized_depth(depth,conf,shape):
    h,w=shape
    z=np.stack([cv2.resize(v,(w,h),interpolation=cv2.INTER_LINEAR) for v in depth]).astype(np.float32)
    q=np.stack([cv2.resize(v,(w,h),interpolation=cv2.INTER_LINEAR) for v in conf]).astype(np.float32)
    valid=np.isfinite(z)&(z>=.05)&(z<=200.)&np.isfinite(q)&(q>1.)
    normalized=np.where(valid,1-1/q.clip(min=1),0.)
    return z, normalized, valid


def run_scene(api,unit):
    ids,images,K_sensor,_=load_views("B",unit.name)
    source=cache_dir(ABLATION,"B",unit.name)
    first=load_da3(source/"estimated.npz")
    meta=read(source/"estimated.json")
    if list(first["indices"])!=ids or len(ids)!=13:
        raise ValueError(f"Historical DA3 window order mismatch {unit.name}")
    shape=images[0].shape[:2]
    K_first=camera_intrinsics(meta,first,shape).astype(np.float32)
    pose=first["pose"].astype(np.float32)
    w2c=np.linalg.inv(pose).astype(np.float32)
    for arm,condition in (("E6",K_first),("E6s",K_sensor)):
        dest=OUT/"second-pass"/unit.name/arm
        if (dest/"receipt.json").is_file():
            continue
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        began=monotonic()
        tap=CameraCapture(api)
        result=tap.inference(images,extrinsics=w2c.copy(),intrinsics=condition.copy(),
                             process_res=min(RESOLUTION,max(shape)),align_to_input_ext_scale=True)
        torch.cuda.synchronize()
        inference=monotonic()-began
        peak=dict(allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                  reserved_gib=torch.cuda.max_memory_reserved()/2**30)
        values=tap.values
        pre,_,pre_valid=resized_depth(values["pre_depth"],values["pre_conf"],shape)
        depth,q,valid=resized_depth(result.depth,result.conf,shape)
        if not valid.reshape(len(ids),-1).any(1).all():
            raise ValueError(f"Second-pass invalid view support {unit.name}/{arm}")
        save_npz(dest/"capture.npz",**values,source_pose_c2w=pose,
                 sensor_K=K_sensor,first_K_input=K_first,condition_K_input=condition,
                 indices=np.asarray(ids),frame_ids=np.asarray(TRAIN_FRAMES))
        save_npz(dest/"downstream.npz",indices=np.asarray(ids),pose=pose,predicted_K=K_first,
                 depth=np.where(valid,depth,0).astype(np.float16),confidence=q.astype(np.float16),
                 valid=valid,pre_depth=pre,pre_valid=pre_valid,aligned_depth=depth)
        save_json(dest/"receipt.json",dict(scene=unit.name,arm=arm,frame_ids=TRAIN_FRAMES,model=WEIGHTS.name,
                  source_first_pass=str((source/"estimated.npz").relative_to(ROOT)), native_shape=list(result.depth.shape[1:]),
                  input_shape=list(shape),align_to_input_ext_scale=True,camera_alignment_scale=values["align_camera_scale"],
                  depth_post_over_pre=1/values["align_camera_scale"],inference_seconds=inference,peak=peak,
                  wall_seconds=monotonic()-began,first_pass_archived_seconds=meta.get("seconds"),
                  validity=float(valid.mean()),input_condition_K="DA3 first-pass" if arm=="E6" else "sensor",
                  first_fx_ratio=(K_first[:,0,0]/K_sensor[:,0,0]).tolist(),
                  pre_fx_ratio=(values["pre_intrinsics"][:,0,0]*(shape[1]/result.depth.shape[2])/K_sensor[:,0,0]).tolist(),
                  api_final_fx_ratio=(values["final_intrinsics"][:,0,0]*(shape[1]/result.depth.shape[2])/K_sensor[:,0,0]).tolist()))
        print("DA3_CONDITION",arm,unit.name,round(inference,2),round(peak["reserved_gib"],2),flush=True)


def main(only=()):
    from depth_anything_3.api import DepthAnything3
    import subprocess

    subprocess.run(["nvidia-smi","--query-gpu=memory.free,utilization.gpu","--format=csv"],check=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(22*2**30/torch.cuda.get_device_properties(0).total_memory,0)
    start=monotonic()
    model=DepthAnything3.from_pretrained(str(WEIGHTS)).cuda().eval().requires_grad_(False)
    torch.cuda.synchronize()
    model_load=monotonic()-start
    for unit in library_unit_paths("dev"):
        if only and unit.name.split("-")[1] not in only:
            continue
        try:
            run_scene(model,unit)
        except (ValueError,RuntimeError,OSError,KeyError) as error:
            if "mismatch" in str(error) or "round-trip" in str(error):
                raise
            save_json(OUT/"second-pass"/unit.name/"skipped.json",dict(scene=unit.name,reason=str(error)))
            print("DA3_CONDITION_SKIP",unit.name,repr(error),flush=True)
        torch.cuda.empty_cache()
    records=list((OUT/"second-pass").glob("*/*/receipt.json"))
    if not records:
        raise RuntimeError("DA3 conditioning produced no scene-angle records")
    save_json(OUT/"second-pass-receipt.json",dict(branches=list(BRANCHES),scene_pairs=len(records),
                                                model_load_seconds=model_load,wall_seconds=monotonic()-start))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only",nargs="*")
    main(parser.parse_args().only)
