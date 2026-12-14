"""Continuous aperture, crossed visible geometry, and physical K16 color bounds."""
import argparse
from time import monotonic

import numpy as np
import torch

from route3_ovg_subpixel import save_json,save_npz
from route3_v2data_A_video import cloud
from route3_v2data_B_inputs import cameras,supervision
from route3_v2data_da3_conditioning_eval import PAIR
from route3_v2data_f2_versions import resolve
from route3_v2data_hidden_h1g import (
    ARMS,OUT,SCALES,TARGET,activation,archived_image,array,background_layer,bg_samples,camera,cpu,
    f2_for,foreground_samples,gated_raw,half_report,job_list,offsets,original,previous_case,
    read,read_zero,s2_layer,setup,to_display,weight_transmission,
)
from route3_v2data_module2_labels import CACHE as GT_TEAR
from route3_v2data_stage1_evaluate import p2_focus
from src.c1_bokehme import region_sse

CROSS=("1-pred-pred","2-GT-GT","3-pred-GT","4-GT-pred")


def gates_for_scan(rays,K):
    b=activation(rays,K)
    return dict(min=float(b.min()),max=float(b.max()),mean=float(b.mean()))


@torch.inference_mode()
def scan():
    setup(17)
    tau=read_zero()
    started=monotonic()
    for _,scene,_,unit,_,cases in job_list():
        for arm in ARMS:
            try:
                resolve(unit,TARGET,version="v2")
                data,K,x,visible=camera(scene,arm)
                _,points=original(scene,arm)
                fused=background_layer(points,K)
                zero=read(OUT/"zero"/scene/f"{arm}.json")
                for c in cases:
                    case=c["id"]
                    dest=OUT/"scan"/scene/arm/f"{case}.json"
                    if dest.is_file():
                        continue
                    old=read(previous_case(scene,arm,case)/"report.json")
                    focus=old["focus"]
                    stop=c["fstop"]
                    truth,areas,_=archived_image(scene,arm,case)
                    entries=[]
                    for factor in SCALES:
                        ray=offsets(K,stop,factor)
                        if factor==0.:
                            entries.append(dict(scale=0.,mean_abs_rgb_diff=0.,max_abs_rgb_diff=zero["max_abs_diff"],
                                                PSNR_H1g_vs_H0=120.,aperture_gate=gates_for_scan(ray,K)))
                            continue
                        if factor==1.:
                            archive=array(previous_case(scene,arm,case)/"rays.npz")
                            V,T,F,H,A=(K.new_tensor(archive[k]) for k in ("V","T","F","H","alpha_H"))
                            del archive
                        else:
                            F=f2_for(unit,None,TARGET,x,focus,ray,version="v2")
                            V,T=foreground_samples(visible,K,focus,ray)
                            H,A=bg_samples(fused,V,T,K,focus,ray)
                        baseline=to_display(V+T[...,None]*F)
                        gated,_,_=gated_raw(V,T,F,H,A,ray,K,tau[scene,arm])
                        img=to_display(gated)
                        delta=abs(img-baseline)
                        entries.append(dict(scale=factor,mean_abs_rgb_diff=float(delta.mean()),
                                             max_abs_rgb_diff=float(delta.max()),
                                             PSNR_H1g_vs_H0=region_sse(img,baseline,areas["full_image"])["psnr"],
                                             aperture_gate=gates_for_scan(ray,K)))
                        del V,T,F,H,A,gated
                    save_json(dest,dict(scene=scene,arm=arm,case=case,stop=stop,focus=focus,rows=entries))
                    print("H1G_SCAN",scene,arm,case,round(monotonic()-started,2),flush=True)
                del visible,fused
            except (OSError,RuntimeError,ValueError,KeyError) as error:
                if "invariant" in str(error) or "mismatch" in str(error):
                    raise
                save_json(OUT/"scan"/scene/arm/"skipped.json",dict(scene=scene,arm=arm,reason=str(error)))
                print("H1G_SCAN_SKIP",scene,arm,repr(error),flush=True)
            torch.cuda.empty_cache()


def axial_GT(unit,K,pose):
    truth=supervision(unit,TARGET,("depth_axial_m","center_visible","camera_c2w","K"))
    if not (np.allclose(truth["K"],cpu(K),atol=1e-5) and np.allclose(truth["camera_c2w"],pose,atol=1e-5)):
        raise ValueError(f"E0 versus GT visible geometry coordinates mismatch: {unit.name}")
    z=truth["depth_axial_m"]
    valid=truth["center_visible"]&np.isfinite(z)&(z>0)
    return np.where(valid,z,1e4).astype(np.float32),int(valid.sum()),int((~valid).sum())


def effects(table_scores,masks,versions):
    result={}
    for name in versions:
        result[name]={}
        for region in masks:
            a,b,c,d=[table_scores[k][name][region]["sse"] for k in CROSS]
            n=int(masks[region].sum())
            sse=dict(depth_pred_links=a-d,depth_GT_links=c-b,links_pred_depth=a-c,links_GT_depth=d-b,
                     interaction=a-c-d+b)
            result[name][region]=dict(pixels=n,SSE=sse,MSE={k:v/(3*n) if n else None for k,v in sse.items()})
    return result


@torch.inference_mode()
def cross():
    setup(18)
    tau=read_zero()
    began=monotonic()
    for _,scene,_,unit,_,cases in job_list():
        dest=OUT/"cross"/scene
        try:
            data,K,x,base=camera(scene,"E0")
            depth,gt_valid,gt_fallback=axial_GT(unit,K,data["pose"])
            # Unknown GT connections are treated as breaks, as in g-tear.
            label=array(GT_TEAR/scene/"f030.npz")["status"]
            tear=label!=0
            rgb=x["rgb"][0].permute(1,2,0)
            predictors=(data["depth"],depth,data["depth"],depth)
            fields=(data["tear"],tear,tear,data["tear"])
            visibles={a:(base if a==CROSS[0] else cloud(rgb,K.new_tensor(z),K,b))
                      for a,z,b in zip(CROSS,predictors,fields,strict=True)}
            support=PAIR/"optical-support"/scene/"f030.npz"
            with np.load(support) as f:
                subjects={c["id"]:f[c["id"]+"/subject"] for c in cases}
            for c in cases:
                case=c["id"]
                stage=dest/case
                if (stage/"report.json").is_file():
                    continue
                label_case=read(previous_case(scene,"E0",case)/"report.json")
                parent=array(OUT/"formal"/scene/"E0"/case/"A3-points.npz")
                A3=background_layer(parent,K)
                S2,status=s2_layer(scene,c,K)
                backgrounds={"H1g-A3":A3}
                if "reason" not in status:
                    backgrounds["S2"]=S2
                ray=offsets(K,c["fstop"])
                truth,masks,_=archived_image(scene,"E0",case)
                focal=c["focus_m"]
                reference_fill=f2_for(unit,None,TARGET,x,focal,ray,version="v2")
                fixed_background={a:bg_samples(layer,reference_fill,reference_fill[...,0],K,focal,ray) for a,layer in backgrounds.items()}
                fill_by_focus={focal:reference_fill}
                samples_by_focus={focal:fixed_background}
                scores={};images={};focuses={}
                for arm,z in zip(CROSS,predictors,strict=True):
                    vis=visibles[arm]
                    own=p2_focus(z,subjects[case])
                    focuses[arm]=dict(fixed=focal,P=own)
                    scores[arm]={}
                    for mode,focus in (("fixed",focal),("P",own)):
                        if focus is None:
                            raise ValueError(f"No P focus for visible crossing {scene}/{arm}/{case}")
                        V,T=foreground_samples(vis,K,focus,ray)
                        if focus not in fill_by_focus:
                            F=f2_for(unit,None,TARGET,x,focus,ray,version="v2")
                            fill_by_focus[focus]=F
                            samples_by_focus[focus]={a:bg_samples(layer,V,T,K,focus,ray) for a,layer in backgrounds.items()}
                        F=fill_by_focus[focus]
                        images[f"{mode}/{arm}/H0"]=to_display(V+T[...,None]*F)
                        scores[arm][mode]=dict(H0=half_report(images[f"{mode}/{arm}/H0"],truth,masks))
                        for key in backgrounds:
                            H,A=samples_by_focus[focus][key]
                            raw,_,_=gated_raw(V,T,F,H,A,ray,K,tau[scene,"E0"])
                            im=to_display(raw)
                            images[f"{mode}/{arm}/{key}"]=im
                            scores[arm][mode][key]=half_report(im,truth,masks)
                        del V,T,F
                response=effects({a:v["fixed"] for a,v in scores.items()},masks,("H0",*backgrounds))
                save_npz(stage/"images.npz",**images,truth=truth,**{f"mask/{key}":v for key,v in masks.items()})
                save_json(stage/"report.json",dict(scene=scene,case=case,stop=c["fstop"],focus_index=c["focus_index"],
                         region=label_case["region"],scores=scores,focuses=focuses,effects=response,GT_valid=gt_valid,
                         GT_depth_10km_fallback=gt_fallback,S2=status,fixed_candidate_points=len(parent["depth"]),
                         tau=tau[scene,"E0"]))
                print("H1G_CROSS",scene,case,round(monotonic()-began,2),flush=True)
            del visibles,base
        except (OSError,RuntimeError,KeyError,ValueError) as e:
            if "mismatch" in str(e):
                raise
            save_json(dest/"skipped.json",dict(scene=scene,reason=str(e)))
            print("H1G_CROSS_SKIP",scene,repr(e),flush=True)
        torch.cuda.empty_cache()


def grounded_groups(types,window):
    return dict(reveal_inside=(types==1)&(window==1),blocked=types==3,
                outside_only=(types==1)&(window==2),
                unknown=(types==4)|((types==1)&(window==3))|(types==2),
                ordinary_background=types==5)


@torch.inference_mode()
def bounds():
    setup(16)
    tau=read_zero()
    start=monotonic()
    for _,scene,_,unit,_,cases in job_list():
        for arm in ARMS:
            folder=OUT/"bounds"/scene/arm
            try:
                data,K,x,visible=camera(scene,arm)
                _,merged=original(scene,arm)
                candidate=background_layer(merged,K)
                for c in cases:
                    if c["fstop"]!=1.4:
                        continue
                    case=c["id"]
                    save=folder/case
                    if (save/"report.json").is_file():
                        continue
                    original_case=previous_case(scene,arm,case)
                    label=array(original_case/"K16-groups.npz")
                    meta=read(original_case/"K16-audit.json")
                    if meta["physical_focus_m"]!=c["focus_m"]:
                        raise ValueError(f"K16 focus mismatch {scene}/{case}")
                    with np.load(unit/"labels"/meta["label"]) as raw_label:
                        ray_offsets=K.new_tensor(raw_label["aperture_xy"])
                    sensor,poses=cameras(unit)
                    if not np.allclose(sensor,cpu(K),atol=1e-5) or (arm=="E0" and not np.allclose(poses[TARGET-1],data["pose"],atol=1e-5)):
                        raise ValueError(f"Matched label camera mismatch: {scene}/{arm}")
                    focus=meta["physical_focus_m"]
                    F=f2_for(unit,None,TARGET,x,focus,ray_offsets,version="v2")
                    V,T=foreground_samples(visible,K,focus,ray_offsets)
                    _,A=bg_samples(candidate,V,T,K,focus,ray_offsets)
                    G=weight_transmission(T,A,ray_offsets,K,tau[scene,arm])*A
                    baseline=V+T[...,None]*F
                    h0=to_display(baseline)
                    truth,masks,_=archived_image(scene,arm,case)
                    refs=dict(H0=half_report(h0,truth,masks))
                    images={"H0":h0}
                    groups=grounded_groups(label["types"],label["window"])
                    counts={}
                    legal={}
                    invalid_F=((F<0)|(F>1)).any(-1)
                    for g,group in groups.items():
                        mask=torch.as_tensor(group,device=K.device)
                        counts[g]=int(mask.sum())
                        # Other rays remain exactly H0, including where a candidate is present.
                        for kind,available in (("wide",T),("fixed_H1g_coverage",G)):
                            freedom=torch.where(mask,available,0.)[...,None]
                            lo=to_display(baseline-freedom*F)
                            hi=to_display(baseline+freedom*(1-F))
                            im=np.clip(truth,lo,hi)
                            name=f"{g}/{kind}"
                            images[name]=im
                            refs[name]=half_report(im,truth,masks)
                            allowed=~cpu((invalid_F&(freedom[...,0]>0)).any(0))
                            legal[name]={area:dict(pixels=int((m&allowed).sum()),
                                                   out_of_range=int((m&~allowed).sum()),
                                                   H0_SSE=region_sse(h0,truth,m&allowed)["sse"],
                                                   bound_SSE=region_sse(im,truth,m&allowed)["sse"])
                                         for area,m in masks.items()}
                    unknown_no_obs=int((label["types"]==2).sum())
                    assert sum(counts.values())==16*512*512
                    save.mkdir(parents=True,exist_ok=True)
                    save_npz(save/"images.npz",**images,truth=truth,**{f"mask/{key}":v for key,v in masks.items()})
                    save_json(save/"report.json",dict(scene=scene,arm=arm,case=case,region=read(original_case/"report.json")["region"],
                        focus=focus,scores=refs,legal=legal,ray_counts=counts,known_no_observation_in_unknown=unknown_no_obs,
                        gauge=("E0 given sensor pose and physical focal plane" if arm=="E0" else
                          "E1 model native scale rendered at recorded numeric K16 offsets/focus. Sensor-index diagnostic, physical gauge unverified"),
                        reference="Cycles integrated image on fixed masks, same K16 replay for H0 and all bounds"))
                    print("H1G_BOUNDS",scene,arm,case,round(monotonic()-start,2),flush=True)
                del visible,candidate
            except (OSError,RuntimeError,KeyError,ValueError) as e:
                if "mismatch" in str(e):
                    raise
                save_json(folder/"skipped.json",dict(scene=scene,arm=arm,reason=str(e)))
                print("H1G_BOUNDS_SKIP",scene,arm,repr(e),flush=True)
            torch.cuda.empty_cache()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("scan","cross","bounds"))
    {"scan":scan,"cross":cross,"bounds":bounds}[parser.parse_args().stage]()
