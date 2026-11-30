"""Render f030 and no-F2 controls with the sealed B310 cameras and methods."""
import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from route3_ffgs_unfilled import evaluate_images
from route3_v2data_bokeh_dev15 import CAMFIX, arrays, configure_gpu, render_frozen, write
from route3_v2data_existing_B310 import MAIN, OPTIONAL, OUT, REGIONS, packets, read
from route3_v2data_ffgs import (
    arrays_for, center_render, cloud_dir, cloud_subset, disp, sharp_cloud, sharp_model, save_cloud,
)
from route3_v2data_stage1_evaluate import p2_focus
from route3_v2data_stage2_eval import f2_for
from route3_v2data_B_inputs import FORMAL_DATA, observed_rgb
from src.aperture_renderer import aperture_disk


FFGS=("SHARP","Flash3D","InfiniSplat-v2-provided","AnySplat")
SINGLE={"SHARP","Flash3D"}
PREDICTED={"Flash3D","AnySplat"}
REUSED=CAMFIX.parent/"route3-v2data-ffgs-baselines-2026-11-30"


def cloud_parts(output,method,scene,frame,partition):
    new=cloud_dir(output,method,scene,frame)
    if partition=="training":
        return new
    return cloud_dir(CAMFIX if method in PREDICTED else REUSED,method,scene,frame)


def render_scene(output,method,scene,frame,meta,net=None):
    path=output/"predictions"/method/scene/f"f{frame:03d}"
    if path.with_suffix(".json").is_file():
        return read(path.with_suffix(".json"))
    entered=monotonic()
    role=meta["partition"]
    unit=FORMAL_DATA/"units"/role/scene
    folder=cloud_parts(output,method,scene,frame,role)
    original=None
    if role=="development":
        original=read(CAMFIX/"evaluation"/method/scene/f"f{frame:03d}"/"report.json")
    with np.load(output/"inputs"/scene/f"f{frame:03d}.npz") as p:
        sensor=torch.as_tensor(p["K"],device="cuda",dtype=torch.float32)
    if method=="SHARP" and not (folder/"cloud.pt").is_file():
        if net is None or role=="development":
            raise FileNotFoundError("Missing reusable SHARP native export")
        cloud,timing=sharp_cloud(net,observed_rgb(unit,frame),sensor.cpu().numpy())
        save_cloud(folder,cloud,timing)
        torch.cuda.empty_cache()
    elif (folder/"cloud.pt").is_file():
        cloud=arrays_for(folder/"cloud.pt")
        timing=read(folder/"inference.json")
    elif (folder/"failure.json").is_file():
        raise ValueError(read(folder/"failure.json")["error"])
    else:
        raise FileNotFoundError(f"Export not available for {method}/{scene}")
    K=sensor.new_tensor(read(folder/"camera.json")["K"]) if method in PREDICTED else sensor
    _,centers,visibility=center_render(cloud,K)
    depth=np.where(visibility.cpu().numpy()>=.1,centers.cpu().numpy(),0.)
    if method in SINGLE:
        cloud=cloud_subset(cloud,cloud.source_frames==0)
        if len(cloud.means)==0:
            raise ValueError(f"The native visible layer is empty for {method}/{scene}")
    options=None
    if role=="development" and method in SINGLE:
        rgb=observed_rgb(unit,frame)
        options=dict(K=sensor[None],rgb=torch.as_tensor(rgb.transpose(2,0,1)[None],device="cuda"))
    saved=[]
    failures=[]
    pictures={}
    support=output/"optical-support"/scene/f"f{frame:03d}.npz"
    anchor={(r["case"],r["focus_mode"]):r for r in (original or {}).get("rows",[])
        if r.get("fstop")==1.4 and r.get("appearance")=="as-is" and r.get("geometry")=="native" and "case" in r}
    with np.load(support) as data:
        for case in meta["cases"]:
            cid=case["id"]
            subject=data[cid+"/subject"]
            for mode in ("P","G"):
                try:
                    old=anchor.get((cid,mode))
                    focus=old["focus_m"] if old is not None else (
                        p2_focus(depth,subject) if mode=="P" else case["gt_focus"])
                    if focus is None:
                        raise ValueError("No positive own depth for the shared focal subject")
                    rays=aperture_disk(64,.05/(2*1.4),device=K.device,dtype=K.dtype)
                    fill=f2_for(unit,None,frame,options,focus,rays) if options is not None else None
                    images,holes=evaluate_images(cloud,K,focus,rays,fill,neutral_only=method in SINGLE)
                    kind="neutral" if method in SINGLE else "no_F2"
                    rowkey=f"{cid}/{mode}"
                    pictures[rowkey]=images[kind]
                    result=dict(case=cid,mode=mode,fstop=1.4,focus_index=case["focus_index"],focus_m=focus,
                                gt_focus_m=case["gt_focus"],protocol=mode,holes=holes)
                    if old is not None:
                        result["camfix_full_F2"]=old["metrics"]
                    if fill is not None:
                        pictures[rowkey+"/F2"]=images["with_F2"]
                    saved.append(result)
                except (ValueError, KeyError, OSError, RuntimeError, FloatingPointError) as error:
                    failures.append(dict(case=cid,mode=mode,reason=str(error)))
                    torch.cuda.empty_cache()
    arrays(path.with_suffix(".npz"),**pictures)
    data=dict(rows=saved,failures=failures,source=timing,seconds=monotonic()-entered)
    write(path.with_suffix(".json"),data)
    print("B310_RENDERED",method,scene,len(saved),len(failures),round(data["seconds"],2),flush=True)
    return data


@torch.inference_mode()
def run(output,method,pilot_only):
    plan=read(output/"plan.json")
    pilot=plan["pilot"] if pilot_only else ()
    begin=monotonic()
    if method not in FFGS:
        render_frozen(output,method,"native",packet_source=packets(output,pilot,training_only=True),
                optical_support=output/"optical-support",memory_gib=20,inventory_tag="-pilot" if pilot_only else "")
    else:
        configure_gpu(16)
        model=sharp_model() if method=="SHARP" else None
        fails=[]
        n=0
        for scene,frame,_,meta in packets(output,pilot):
            try:
                answer=render_scene(output,method,scene,frame,meta,model)
                n+=len(answer["rows"])
                if answer["failures"]:
                    fails.extend(dict(scene=scene,**r) for r in answer["failures"])
            except (ValueError,KeyError,RuntimeError,OSError,FloatingPointError) as error:
                fails.append(dict(scene=scene,reason=str(error)))
                print("B310_SCENE_SKIP",method,scene,str(error),flush=True)
                torch.cuda.empty_cache()
        write(output/"inventory"/f"{method}{'-pilot' if pilot_only else ''}.json",
              dict(completed=n,failures=fails,wall_seconds=monotonic()-begin))
    print("B310_METHOD_WALL",method,round(monotonic()-begin,2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method",choices=(*MAIN,*OPTIONAL))
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("--pilot-only",action="store_true")
    a=parser.parse_args()
    run(a.output,a.method,a.pilot_only)
