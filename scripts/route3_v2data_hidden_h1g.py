"""Frozen H1g optical evaluation, using the first-round observation and ray caches."""
import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from route3_ovg_subpixel import save_json,save_npz
from route3_v2data_da3_conditioning_eval import PAIR, dev_jobs
from route3_v2data_f2_versions import resolve
from route3_v2data_hidden_h1 import (
    ROOT,W,TARGET,SOURCE_FRAMES,background_layer,cloud,cpu,foreground_samples,
    layer_samples,q,read,s2_layer,shuffled_points,to_display,
)
from route3_v2data_stage2_eval import f2_for
from route3_v2data_thin_match_train import setup
from route3_upper_bound_evaluate import display
from src.aperture_renderer import aperture_disk
from src.c1_bokehme import region_sse

FIRST=Path("/root/autodl-tmp/route3-hidden-h1-20261215/outputs/route3-v2data-hidden-h1-2026-12-15")
OUT=ROOT/"outputs/route3-v2data-hidden-h1g-2026-12-15"
SCENES=("002","004","005")
ARMS=("E0","E1")
SCALES=(0.,.001,.005,.01,.05,.1,.25,.5,1.)
GATED=("H1g","H1g-A1","H1g-A2","H1g-A3","H1g-A3-shuffle","S2")


def array(path):
    with np.load(path) as a:
        return {key:a[key] for key in a.files}


def job_list():
    return [j for j in dev_jobs() if j[2]==TARGET and j[1].split("-")[1] in SCENES]


def geom(scene,arm,frame=TARGET):
    return array(FIRST/"geometry"/scene/arm/f"f{frame:03d}.npz")


def camera(scene,arm,depth=None,tear=None):
    data=geom(scene,arm)
    K=torch.as_tensor(data["K"],device="cuda")
    rgb=K.new_tensor(data["rgb"])
    x=dict(K=K[None],rgb=rgb.permute(2,0,1).contiguous()[None])
    z=data["depth"] if depth is None else depth
    flags=data["tear"] if tear is None else tear
    return data,K,x,cloud(rgb,K.new_tensor(z),K,flags)


def offsets(K,stop,scale=1.):
    return aperture_disk(64,.05/(2*stop),device=K.device,dtype=K.dtype)*scale


def activation(offset,K):
    u0=torch.cat([offsets(K,N).norm(dim=-1) for N in (1.4,2.)]).min()
    x=(offset.norm(dim=-1)/u0).clamp(0,1)
    return x.square()*(3-2*x)


def weight_transmission(T,alpha,ray_offsets,K,tau):
    # alpha > 0 selects rays with at least one qualified candidate splat.
    # Compute the product T*g directly to preserve the exact zero limit.
    b=activation(ray_offsets,K)
    return (T-tau).clamp_min(0)/(1-tau)*(alpha>0)*b[:,None,None]


def gated_raw(V,T,F,H,alpha,ray_offsets,K,tau):
    tg=weight_transmission(T,alpha,ray_offsets,K,tau)
    return (V+T[...,None]*F)+tg[...,None]*(H-alpha[...,None]*F),tg*alpha,tg


def half_report(image,truth,masks):
    return {name:region_sse(image,truth,mask) for name,mask in masks.items()}


def archived_image(scene,arm,identity):
    v=array(FIRST/"evaluate"/scene/arm/identity/"images.npz")
    masks={k.split("/",1)[1]:a for k,a in v.items() if k.startswith("mask/")}
    return v["truth"],masks,v["H0"]


def require_support(unit,scene,case,mask):
    p=PAIR/"optical-support"/scene/"f030.npz"
    with np.load(p) as old:
        if not np.array_equal(old[case+"/support"],mask):
            raise ValueError(f"Frozen evaluation support mismatch for {unit.name}/{case}")


def original(scene,arm):
    path=FIRST/"candidates"/scene/arm/"points.npz"
    with np.load(path) as d:
        def group(code):
            prefix=f"{code}/"
            return {key[len(prefix):]:d[key] for key in d.files if key.startswith(prefix)}
        return [group(f) for f in SOURCE_FRAMES],group("fused")


def source_pure_layer(parent,K):
    layer=background_layer(parent,K)
    if layer is None:
        return None
    from dataclasses import replace
    n=len(layer.means)//len(parent["depth"])
    evidence=K.new_tensor(parent["purity"]).repeat_interleave(n)[:,None]
    return replace(layer,colors=torch.cat((layer.colors,evidence),dim=1))


def bg_samples(layer,V,T,K,focus,rays,*,purity=False):
    H,a=layer_samples(layer,K,focus,rays,V,T)
    if purity:
        return H[...,:3],a,H[...,3] if H.shape[-1]==4 else torch.zeros_like(T)
    return H,a


@torch.inference_mode()
def stage_zero():
    setup(16)
    started=monotonic()
    for _,scene,frame,unit,_,cases in job_list():
        for arm in ARMS:
            saved=OUT/"zero"/scene/f"{arm}.json"
            if saved.is_file():
                check=read(saved)
                if check["max_abs_diff"]!=0 or not check["formal_b_is_one"]:
                    raise ValueError("H1g zero-aperture invariant failed")
                continue
            resolve(unit,TARGET,version="v2")
            _,K,x,visible=camera(scene,arm)
            _,fused=original(scene,arm)
            H1=background_layer(fused,K)
            identity=next(c["id"] for c in cases if c["focus_index"]==0 and c["fstop"]==1.4)
            previous=read(FIRST/"evaluate"/scene/arm/identity/"report.json")
            focus=previous["focus"]
            ray=K.new_zeros((1,2))
            F=f2_for(unit,None,TARGET,x,focus,ray,version="v2")
            V,T=foreground_samples(visible,K,focus,ray)
            opaque=T<=.01
            if not opaque.any():
                raise ValueError(f"H1g zero-aperture opaque support empty: {scene}/{arm}")
            tau=float(np.quantile(cpu(T[opaque]),.99))
            formal=all(bool((activation(offsets(K,s),K)==1).all()) for s in (1.4,2.))
            H,alpha=bg_samples(H1,V,T,K,focus,ray)
            C0=V+T[...,None]*F
            result,w,_=gated_raw(V,T,F,H,alpha,ray,K,tau)
            base,gated=to_display(C0),to_display(result)
            diff=float(np.max(abs(gated-base)))
            if diff!=0 or not formal or torch.count_nonzero(w):
                raise ValueError(f"H1g zero-aperture invariant failed: {scene}/{arm}, pixel difference {diff}, formal b {formal}")
            inp=display(cpu(x["rgb"][0].permute(1,2,0)))
            support=np.ones((W,W),bool)
            save_json(saved,dict(scene=scene,arm=arm,tau=tau,opaque_pixels=int(opaque.sum()),formal_b_is_one=formal,
                                 u0=float(torch.cat([offsets(K,s).norm(dim=-1) for s in (1.4,2.)]).min()),
                                 raw_bitwise_equal=bool(torch.equal(C0,result)),max_abs_diff=diff,
                                 scores=dict(visible=region_sse(to_display(V),inp,support),H0=region_sse(base,inp,support),
                                             H1g=region_sse(gated,inp,support)),
                                 elapsed_seconds=monotonic()-started))
            print("H1G_ZERO",scene,arm,tau,diff,round(monotonic()-started,2),flush=True)
    if len(list((OUT/"zero").glob("*/*.json")))!=6:
        raise ValueError("H1g zero-aperture gate has incomplete scope")


def previous_case(scene,arm,case):
    return FIRST/"evaluate"/scene/arm/case


def formal_case(dest,scene,arm,oldcase,K,tau,truth,masks,base,parents):
    from route3_v2data_hidden_h1g_candidates import qualified_case
    c=oldcase["case"];focus=oldcase["focus"];stop=oldcase["stop"]
    ray=offsets(K,stop)
    d=array(previous_case(scene,arm,c)/"rays.npz")
    V,T,F,H,alpha=(K.new_tensor(d[key]) for key in ("V","T","F","H","alpha_H"))
    r0=V+T[...,None]*F
    if not np.array_equal(to_display(r0),base):
        raise ValueError(f"H1g archive H0 image mismatch {scene}/{arm}/{c}")
    del d
    choices,diagnostics=qualified_case(scene,arm,oldcase,masks[oldcase["region"]],parents)
    images={"H0":base}
    weight_maps={};purity_maps={};diag={}
    for name,points in choices.items():
        # H1g uses the same frozen footprint and RGB as round one; a fourth
        # channel separately transports the purity annotation.
        layer=source_pure_layer(points,K)
        rgb,a,p=bg_samples(layer,V,T,K,focus,ray,purity=True)
        if name=="H1g" and (not torch.equal(rgb,H) or not torch.equal(a,alpha)):
            if not (torch.allclose(rgb,H,rtol=0,atol=1e-6) and torch.allclose(a,alpha,rtol=0,atol=1e-6)):
                raise ValueError(f"H1g candidate cloud replay mismatch {scene}/{arm}/{c}")
        raw,w,tg=gated_raw(V,T,F,rgb,a,ray,K,tau)
        images[name]=to_display(raw)
        numerator=(tg*p).sum(0)
        weight=w.sum(0)
        purity=torch.where(weight>0,numerator/weight.clamp_min(1e-12),torch.zeros_like(weight))
        purity_maps[name]=cpu(purity)
        weight_maps[name]=cpu(w.mean(0))
        diag[name]={area:dict(weight=q(cpu(w[:,mask])),weighted_purity=float(numerator[mask].sum()/weight[mask].sum())
                              if float(weight[mask].sum())>0 else None,
                              weight_sum=float(weight[mask].sum()),weighted_pure_sum=float(numerator[mask].sum()))
                    for area,mask in masks.items()}
    cdef=dict(id=c,fstop=stop)
    optional,status=s2_layer(scene,cdef,K)
    if "reason" not in status:
        rgb,a=bg_samples(optional,V,T,K,focus,ray)
        raw,w,_=gated_raw(V,T,F,rgb,a,ray,K,tau)
        images["S2"]=to_display(raw)
        weight_maps["S2"]=cpu(w.mean(0))
    scores={k:half_report(im,truth,masks) for k,im in images.items()}
    save_npz(dest/"images.npz",**images,truth=truth,
             **{f"mask/{k}":v for k,v in masks.items()},**{f"weight/{k}":v for k,v in weight_maps.items()},
             **{f"purity/{k}":v for k,v in purity_maps.items()})
    save_npz(dest/"A3-points.npz",**choices["H1g-A3"])
    save_json(dest/"report.json",dict(scene=scene,arm=arm,case=c,focus=focus,stop=stop,
        focus_index=oldcase["focus_index"],region=oldcase["region"],tau=tau,scores=scores,weights=diag,
        candidates=diagnostics,S2=status))


@torch.inference_mode()
def stage_formal():
    from route3_v2data_hidden_h1g_candidates import prepare_qualification
    setup(17)
    started=monotonic()
    stops=read_zero()
    for _,scene,frame,unit,_,cases in job_list():
        for arm in ARMS:
            p=OUT/"formal"/scene/arm
            try:
                data=geom(scene,arm)
                K=torch.as_tensor(data["K"],device="cuda")
                parents=prepare_qualification(unit,scene,arm)
                for c in cases:
                    d=p/c["id"]
                    if (d/"report.json").is_file():
                        continue
                    old=read(previous_case(scene,arm,c["id"])/"report.json")
                    truth,masks,h0=archived_image(scene,arm,c["id"])
                    require_support(unit,scene,c["id"],masks[old["region"]])
                    formal_case(d,scene,arm,old,K,stops[scene,arm],truth,masks,h0,parents)
                    print("H1G_FORMAL",scene,arm,c["id"],round(monotonic()-started,2),flush=True)
            except (OSError,RuntimeError,ValueError,KeyError) as error:
                if "mismatch" in str(error) or "invariant" in str(error):
                    raise
                save_json(p/"skipped.json",dict(scene=scene,arm=arm,reason=str(error)))
                print("H1G_FORMAL_SKIP",scene,arm,repr(error),flush=True)
            torch.cuda.empty_cache()


def read_zero():
    values={}
    for p in (OUT/"zero").glob("*/*.json"):
        v=read(p)
        if v["max_abs_diff"]!=0 or not v["formal_b_is_one"]:
            raise ValueError("H1g zero-aperture invariant failed")
        values[v["scene"],v["arm"]]=v["tau"]
    if len(values)!=6:
        raise ValueError("H1g zero-aperture gate must pass first")
    return values


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("zero","formal"))
    {"zero":stage_zero,"formal":stage_formal}[p.parse_args().action]()
