"""Registered H0 and after-visible H1 color compositing on the four diagnostic scenes."""
import argparse
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
import torch

import route3_v2data_prior_metrics as metrics
from route3_b2_oracle_3d import sparse_pixel_layer
from route3_ovg_1c import aligned_input
from route3_ovg_data import input_record
from route3_ovg_subpixel import save_json, save_npz
from route3_upper_bound_evaluate import display
from route3_v2data_A_video import cloud, head
from route3_v2data_da3_conditioning_eval import ABLATION, OUT as DA3_ARCHIVE, PAIR, ROOT, TRAIN_FRAMES, dev_jobs, read
from route3_v2data_e1_scale import OUT as SCALE_ARCHIVE
from route3_v2data_f2_versions import resolve
from route3_v2data_prior_ablation import adapted, neighbor_ids
from route3_v2data_stage1_evaluate import p2_focus
from route3_v2data_stage2_eval import f2_for
from route3_v2data_thin_match_train import frozen, setup
from src.aperture_renderer import aperture_disk
from src.c1_bokehme import region_sse
from src.ovg_optics import raster
from src.ovg_tear_head import tear_features

OUT=ROOT/"outputs/route3-v2data-hidden-h1-2026-12-15"
S2=ROOT/"outputs/route3-v2data-hidden-color-purity-2026-11-26-01/source-witnesses"
ARCHIVES={"E0":(DA3_ARCHIVE,"E0"),"E1":(DA3_ARCHIVE,"E1"),"E1-M":(SCALE_ARCHIVE,"S-post")}
SCENES=("002","004","005","010")
ARMS=tuple(ARCHIVES)
W=512
TARGET=30
SOURCE_FRAMES=tuple(f for f in TRAIN_FRAMES if f!=TARGET)
SEED=20261215
RATIO=1.03
WEIGHT_THRESHOLD=1e-3
FOOTPRINT=read(ROOT/"03_实验记录/records/route3-dual-layer-criteria-L2-2026-11-11.json")["profile"]


def cpu(x):
    return x.detach().cpu().numpy()


def archive_frame(scene,arm):
    folder,name=ARCHIVES[arm]
    frame=folder/"evaluate"/scene/"f030"
    return frame,name,read(frame/"report.json")["arms"][name]


def source_input(scene,frame,arm):
    """Read only observation data for front-depthed H1 content."""
    index=TRAIN_FRAMES.index(frame)
    item=("B",scene,index)
    current=aligned_input(scene,frame)
    other=[aligned_input(scene,TRAIN_FRAMES[i]) for i in neighbor_ids("B",scene,index)]
    inputs={k:torch.as_tensor(v[None].copy(),device="cuda") for k,v in input_record(current,other).items()}
    return adapted(inputs,item,"R5" if arm=="E0" else "R6",ABLATION)


def depth_tear(model,tear,scene,frame,arm):
    file=OUT/"geometry"/scene/arm/f"f{frame:03d}.npz"
    if file.is_file():
        with np.load(file) as a:
            return {k:a[k] for k in a.files}
    inputs=source_input(scene,frame,arm)
    pred=model(inputs,protect_residual=True,render_heads=False,return_features=True)
    z=pred["depth1"][0]
    features=tear_features(pred["features"],inputs["rgb"],z[None].reciprocal()).half().float()
    fields=dict(depth=cpu(z),tear=cpu((tear(features).sigmoid()[0]>.5)),
                rgb=cpu(inputs["rgb"][0].permute(1,2,0)),K=cpu(inputs["K"][0]),pose=cpu(inputs["pose"][0]))
    if frame==TARGET:
        path=DA3_ARCHIVE/"evaluate"/scene/"f030/strength-inputs.npz"
        with np.load(path) as saved:
            if not np.allclose(fields["depth"],saved[arm+"/A"],rtol=1e-6,atol=2e-6):
                raise ValueError(f"Frozen A geometry mismatch {scene}/{arm}")
    save_npz(file,**fields)
    return fields


def edge_mask(tear):
    mask=np.zeros(tear.shape[1:],bool)
    for plane,(dy,dx) in zip(tear,((0,1),(1,0),(1,1),(1,-1)),strict=True):
        y=slice(0,W-dy);x=slice(max(0,-dx),W-max(dx,0))
        Y=slice(dy,W);X=slice(max(0,dx),W-max(-dx,0))
        mask[y,x]|=plane[y,x]
        mask[Y,X]|=plane[y,x]
    return mask


def q(values):
    v=np.asarray(values).reshape(-1)
    return dict(n=len(v),p10=None,p50=None,p90=None,p95=None) if not len(v) else dict(
        n=len(v),**dict(zip(("p10","p50","p90","p95"),np.quantile(v,[.1,.5,.9,.95]).tolist(),strict=True)))


def points_world(source,xy,z):
    ray=xy@np.linalg.inv(source["K"]).T
    pose=source["pose"]
    return (ray*z[:,None])@pose[:3,:3].T+pose[:3,3]


def project(world,target):
    pose=target["pose"]
    camera=(world-pose[:3,3])@pose[:3,:3]
    depth=camera[:,2]
    uv=camera@target["K"].T
    return uv[:,:2]/np.maximum(depth[:,None],1e-8),depth


def candidates(source,target,frame):
    y,x=np.indices((W,W))
    valid=np.isfinite(source["depth"])&(source["depth"]>0)
    boundary=cv2.dilate(edge_mask(source["tear"]).astype(np.uint8),np.ones((3,3),np.uint8))>0
    ids=np.flatnonzero(valid&~boundary)
    pixel=np.stack((x.ravel()[ids]+.5,y.ravel()[ids]+.5,np.ones(len(ids))),axis=-1).astype(np.float32)
    world=points_world(source,pixel,source["depth"].ravel()[ids])
    uv,z=project(world,target)
    inside=np.isfinite(z)&(z>0)&np.isfinite(uv).all(-1)&((uv>=0)&(uv<W)).all(-1)
    pick=np.flatnonzero(inside)
    indexes=np.floor(uv[pick]).astype(np.int32)
    target_ids=indexes[:,1]*W+indexes[:,0]
    target_depth=target["depth"].ravel()[target_ids]
    known=np.isfinite(target_depth)&(target_depth>0)
    rear=known&(z[pick]>RATIO*target_depth)
    coplanar=known&(abs(z[pick]-target_depth)<=.01*target_depth)
    src_colors=source["rgb"].reshape(-1,3)
    target_colors=target["rgb"].reshape(-1,3)
    same_color=np.abs(src_colors[ids[pick[coplanar]]]-target_colors[target_ids[coplanar]]).mean(-1)
    unbuffered=np.flatnonzero(rear)
    order=unbuffered[np.lexsort((ids[pick[unbuffered]],z[pick[unbuffered]],target_ids[unbuffered]))]
    target_sorted=target_ids[order]
    unique=order[np.r_[True,target_sorted[1:]!=target_sorted[:-1]]] if len(order) else order
    selected=pick[unique]
    center=indexes[unique].astype(np.float32)+.5
    residual=np.linalg.norm(uv[selected]-center,axis=-1)
    center_xyz=np.column_stack((center,np.ones(len(center),np.float32)))
    restored=points_world(target,center_xyz,z[selected])
    roundtrip,_=project(restored,source)
    back_residual=np.linalg.norm(roundtrip-pixel[selected,:2],axis=-1)
    cloud=dict(pixel=target_ids[unique],source_pixel=ids[selected],uv=center,projected_uv=uv[selected],
               depth=z[selected],colors_linear=src_colors[ids[selected]])
    report=dict(source_frame=frame,pixels=W*W,valid=int(valid.sum()),excluded_tear=int((valid&boundary).sum()),
                inside=int(inside.sum()),behind=int(rear.sum()),z_buffered=len(unique),
                projection_residual_px=q(residual),reverse_pixel_residual_px=q(back_residual),
                near_depth_color_l1=q(same_color))
    return cloud,report


def fuse(sources):
    shape=(len(sources),W*W)
    z=np.full(shape,np.inf,np.float32)
    rgb=np.full((*shape,3),np.nan,np.float32)
    for j,points in enumerate(sources):
        z[j,points["pixel"]]=points["depth"]
        rgb[j,points["pixel"]]=points["colors_linear"]
    valid=np.isfinite(z)
    pixels=np.flatnonzero(valid.any(0))
    zs=z[:,pixels]
    top=valid[:,pixels]&(zs<=RATIO*zs.min(0))
    depths=np.where(top,zs,np.nan)
    colors=np.where(top[...,None],rgb[:,pixels],np.nan)
    y,x=np.divmod(pixels,W)
    result=dict(pixel=pixels,uv=np.stack((x+.5,y+.5),axis=-1).astype(np.float32),
                depth=np.nanmedian(depths,axis=0),colors_linear=np.nanmedian(colors,axis=0),
                n_sources=top.sum(0),source_mask=(top.astype(np.uint16)*(1<<np.arange(len(sources),dtype=np.uint16)[:,None])).sum(0),
                depth_span=np.nanmax(depths,axis=0)-np.nanmin(depths,axis=0),
                color_span=(np.nanmax(colors,axis=0)-np.nanmin(colors,axis=0)).mean(-1),
                any_source_count=valid[:,pixels].sum(0))
    return result


def binned_counts(target,sources,merged):
    z=target["depth"]
    depth_edges=np.quantile(z[np.isfinite(z)&(z>0)],[.25,.5,.75])
    depth_bin=np.searchsorted(depth_edges,z.ravel(),side="right")
    edge=edge_mask(target["tear"])
    dt=cv2.distanceTransform((~edge).astype(np.uint8),cv2.DIST_L2,3).ravel()
    distance_bin=np.searchsorted([.5,1.5,3.5],dt,side="right")
    result=[]
    for d in range(4):
        for e in range(4):
            mask=(depth_bin==d)&(distance_bin==e)
            result.append(dict(depth_quartile=d,tear_distance_band=e,pixels=int(mask.sum()),
                               candidates_by_source=[int(mask[p["pixel"]].sum()) for p in sources],
                               covered=int(mask[merged["pixel"]].sum())))
    return dict(depth_quartile_edges=depth_edges.tolist(),tear_distance_edges_px=[.5,1.5,3.5],counts=result)


def prepare(scene,arm,model,tear):
    root=OUT/"candidates"/scene/arm
    target=depth_tear(model,tear,scene,TARGET,arm)
    ticket=root/"report.json"
    if ticket.is_file():
        with np.load(root/"points.npz") as a:
            data={k:a[k] for k in a.files}
        def unprefix(prefix):
            return {k.split("/",1)[1]:v for k,v in data.items() if k.startswith(prefix+"/")}
        return target,[unprefix(str(f)) for f in SOURCE_FRAMES],unprefix("fused"),read(ticket)
    sources=[];reports=[]
    for frame in SOURCE_FRAMES:
        source=depth_tear(model,tear,scene,frame,arm)
        cloud,report=candidates(source,target,frame)
        sources.append(cloud)
        reports.append(report)
    merged=fuse(sources)
    report=dict(scene=scene,arm=arm,seconds=None,sources=reports,candidate_coverage=len(merged["pixel"])/W**2,
                points=len(merged["pixel"]),n_sources=q(merged["n_sources"]),depth_span=q(merged["depth_span"]),
                color_span=q(merged["color_span"]),bins=binned_counts(target,sources,merged),
                projection_residual_px=q(np.concatenate([np.linalg.norm(x["projected_uv"]-x["uv"],axis=-1) for x in sources])))
    values={f"{name}/{key}":v for name,p in zip((*SOURCE_FRAMES,"fused"),(*sources,merged),strict=True) for key,v in p.items()}
    save_npz(root/"points.npz",**values)
    save_json(ticket,report)
    return target,sources,merged,report


def scale_scene(scene,scale):
    return None if scene is None else replace(scene,means=scene.means*scale,scales=scene.scales*scale)


def reuse_selection(target,sources,merged,scale,scene):
    # Select once, then test all retained point indexes and layer membership
    # from the distances in the rescaled gauge, without a second retrieval.
    world_z=np.full((len(sources),W*W),np.inf,np.float64)
    recovered=np.zeros((len(sources),W*W),bool)
    for j,p in enumerate(sources):
        ids=p["pixel"]
        scaled=p["depth"].astype(np.float64)*scale
        rear=scaled>RATIO*scale*target["depth"].ravel()[ids].astype(np.float64)
        if not rear.all():
            raise ValueError(f"Scaled H1 retained-point threshold mismatch in {scene}")
        world_z[j,ids]=scaled
        recovered[j,ids]=True
    ids=np.flatnonzero(recovered.any(0))
    bit=(recovered[:,ids]&(world_z[:,ids]<=RATIO*world_z[:,ids].min(0))).astype(np.uint16)
    packed=(bit*(1<<np.arange(len(sources),dtype=np.uint16)[:,None])).sum(0)
    if not (np.array_equal(ids,merged["pixel"]) and np.array_equal(packed,merged["source_mask"])):
        raise ValueError(f"Scaled H1 merged membership mismatch in {scene}")
    return dict(scale=scale,identical=True,source_candidates=int(recovered.sum()),fused_points=len(ids))


def background_layer(points,K):
    if not len(points["depth"]):
        return None
    selected=np.ones(len(points["depth"]),bool)
    return sparse_pixel_layer(points,selected,K,torch.eye(4,device=K.device),FOOTPRINT,str(K.device))


def s2_layer(scene,case,K):
    path=S2/scene/f"{case['id']}.npz"
    if not path.is_file():
        return None,dict(reason="Exact registered S2@0.90 witness cache missing")
    with np.load(path) as a:
        good=a["S2@0.90/keep"]
        v=dict(uv=a["uv"][good],depth=a["depth"][good],colors_linear=a["S2@0.90/rgb"][good])
    return background_layer(v,K),dict(points=int(good.sum()),eligible=len(good),source=str(path.relative_to(ROOT)),
                                    gauge="archived GT target-camera axes and metres; no E1/F2 fitting")


def to_display(rays):
    return display(cpu(sum(part.clamp(0,1).sum(0) for part in rays.split(4))/len(rays)))


def foreground_samples(visible,K,focus,offsets):
    V,cover=raster(visible,K,focus,offsets,W,W,return_alpha=True)
    return V,1-cover


def layer_samples(layer,K,focus,offsets,V,T):
    if layer is None:
        return torch.zeros_like(V),torch.zeros_like(T)
    return raster(layer,K,focus,offsets,W,W,return_alpha=True)


def composite(V,T,F,H=None,alpha=None):
    r=F if H is None else H+(1-alpha[...,None])*F
    return to_display(V+T[...,None]*r)


def verify_h0(image,truth,masks,old,focal,path,name,case):
    expected={r["case"]:r for r in old["optical"] if r["mode"]=="P"}[case]
    if abs(focal-expected["对焦距离"])>2e-5:
        raise ValueError(f"H0 archived focus mismatch {name}/{case}")
    deltas={}
    for area,mask in masks.items():
        a,b=region_sse(image,truth,mask),expected["scores"][area]
        if a["pixels"]!=b["pixels"] or a["pixels"]!=int(mask.sum()):
            raise ValueError(f"H0 archived mask-count mismatch {name}/{case}/{area}")
        if a["psnr"] is None:
            continue
        delta=abs(a["psnr"]-b["psnr"])
        ds=abs(a["sse"]-b["sse"])
        if delta>2e-4 or ds>max(1e-9,abs(b["sse"])*4.606e-5):
            raise ValueError(f"H0 archived score mismatch {name}/{case}/{area}: {delta} dB, {ds} SSE")
        deltas[area]=dict(pixels=a["pixels"],abs_psnr_diff=delta,abs_sse_diff=ds)
    result=dict(focus=focal,focus_delta=abs(focal-expected["对焦距离"]),scores=deltas,
                support_source="Frozen optical support bundle from PAIR; all pixel totals compared")
    if (path/"pictures.npz").is_file():
        with np.load(path/"pictures.npz") as a:
            key=f"{name}/{case}/P"
            if key in a:
                max_diff=float(np.max(np.abs(image-a[key])))
                if max_diff>2e-5:
                    raise ValueError(f"H0 archived image mismatch {name}/{case}: {max_diff}")
                result.update(image_bitwise=bool(np.array_equal(image,a[key])),max_pixel_diff=max_diff)
    return result


def score_images(images,truth,masks):
    scores={key:{area:region_sse(im,truth,mask) for area,mask in masks.items()} for key,im in images.items()}
    return scores


def oracle(images,keys,truth):
    values=np.stack([images[k] for k in keys])
    err=np.square(values.astype(np.float64)-truth).sum(-1)
    labels=err.argmin(0)
    y,x=np.indices(labels.shape)
    return values[labels,y,x],labels


def mass_stats(alpha,w,mask):
    a=cpu(alpha[:,mask]);b=cpu(w[:,mask])
    return dict(rays=a.size,alpha=q(a),w_H=q(b),alpha_active_fraction=float((a>WEIGHT_THRESHOLD).mean()) if a.size else None,
                weight_active_fraction=float((b>WEIGHT_THRESHOLD).mean()) if b.size else None,
                alpha_on_active=q(a[a>WEIGHT_THRESHOLD]),weight_on_active=q(b[b>WEIGHT_THRESHOLD]))


def index_fraction(labels,keys,masks):
    return {area:{k:dict(pixels=int(((labels==i)&mask).sum()),fraction=int(((labels==i)&mask).sum())/mask.sum()
                          if mask.any() else None) for i,k in enumerate(keys)} for area,mask in masks.items()}


def export_rays(path,V,T,F,H,alpha,w):
    # Lossless, uncompressed archive avoids changing ray values or rerasterizing.
    temporary=path.with_suffix(".part.npz")
    np.savez(temporary,V=cpu(V),T=cpu(T),F=cpu(F),H=cpu(H),alpha_H=cpu(alpha),w_H=cpu(w))
    temporary.replace(path)


def score_case(out,case,subject,truth,region,support,unit,K,x,visible,focus,source_layers,fused,shuffled,rows,old_info,merged):
    focal=case["id"]
    aperture=case["fstop"]
    offsets=aperture_disk(64,.05/(2*aperture),device=K.device,dtype=K.dtype)
    F=f2_for(unit,None,TARGET,x,focus,offsets,version="v2")
    V,T=foreground_samples(visible,K,focus,offsets)
    base=composite(V,T,F)
    masks={"full_image":np.ones((W,W),bool),"boundary_2px":rows["edge2"],region:support}
    h0=verify_h0(base,truth,masks,old_info[2],focus,*old_info[:2],focal)
    H,alpha=layer_samples(fused,K,focus,offsets,V,T)
    weight=T*alpha
    images={"H0":base,"H1":composite(V,T,F,H,alpha)}
    hshuffle,ashuffle=layer_samples(shuffled,K,focus,offsets,V,T)
    if not torch.equal(alpha,ashuffle):
        raise ValueError(f"H1 shuffle coverage mismatch {unit.name}/{focal}")
    images["H1-shuffle"]=composite(V,T,F,hshuffle,ashuffle)
    del hshuffle,ashuffle
    s2,status=s2_layer(unit.name,case,K)
    if "reason" not in status:
        hs,a_s=layer_samples(s2,K,focus,offsets,V,T)
        images["H1-S2"]=composite(V,T,F,hs,a_s)
        del hs,a_s
    sources=[]
    for frame,layer in zip(SOURCE_FRAMES,source_layers,strict=True):
        rgb,a=layer_samples(layer,K,focus,offsets,V,T)
        key=f"H1[f{frame:03d}]"
        images[key]=composite(V,T,F,rgb,a)
        sources.append(key)
    del rgb,a
    lower,upper=to_display(V),to_display(V+T[...,None])
    images["wide"]=np.clip(truth,lower,upper)
    keys=["H0",*sources]
    images["oracle13"],selected13=oracle(images,keys,truth)
    images["oracle14"],selected14=oracle(images,[*keys,"H1"],truth)
    legal=~cpu(((F<0)|(F>1)).any(dim=(0,3)))
    kernel=np.ones((3,3),np.uint8)
    pure=((cv2.dilate(truth,kernel)-cv2.erode(truth,kernel)).max(-1)<=1/255)
    diffs={}
    for area,mask in masks.items():
        good=mask&legal
        new=region_sse(images["wide"],truth,good)
        base_score=region_sse(base,truth,good)
        diffs[area]=dict(legal_pixels=int(good.sum()),illegal_pixels=int((mask&~legal).sum()),
                         legal_residual_sse=new["sse"],legal_H0_sse=base_score["sse"],
                         legal_residual_fraction=new["sse"]/base_score["sse"] if base_score["sse"]>0 else None)
    coverage={}
    occupied=np.zeros(W**2,bool)
    occupied[merged["pixel"]]=True
    occupied=occupied.reshape(W,W)
    select={**masks,"pure":masks[region]&pure,"textured":masks[region]&~pure}
    for name,mask in masks.items():
        coverage[name]=dict(projected_candidates=int((mask&occupied).sum()),pixels=int(mask.sum()),
                            **mass_stats(alpha,weight,mask))
    out.mkdir(parents=True,exist_ok=True)
    export_rays(out/"rays.npz",V,T,F,H,alpha,weight)
    score=score_images(images,truth,select)
    result=dict(case=focal,focus=focus,ground_truth_focus=case["focus_m"],stop=aperture,focus_index=case["focus_index"],
                region=region,H0_validation=h0,S2=status,coverage=coverage,scores=score,
                selected13=index_fraction(selected13,keys,masks),selected14=index_fraction(selected14,[*keys,"H1"],masks),
                wide_limit=diffs,shade_shuffle_seed=SEED,
                F2_outside_unit_interval_rays=int(cpu(((F<0)|(F>1)).any(-1)).sum()))
    save_npz(out/"images.npz",**images,truth=truth,lower=lower,upper=upper,T_mean=cpu(T.mean(0)),
             weight_mean=cpu(weight.mean(0)),alpha_mean=cpu(alpha.mean(0)),selected13=selected13,selected14=selected14,
             pure=pure,**{f"mask/{k}":v for k,v in masks.items()})
    return result


def zero_test(unit,K,x,visible,focus,fused,shuffled,old,cases):
    offsets=K.new_zeros((1,2))
    F=f2_for(unit,None,TARGET,x,focus,offsets,version="v2")
    V,T=foreground_samples(visible,K,focus,offsets)
    inp=display(cpu(x["rgb"][0].permute(1,2,0)))
    mask=np.ones((W,W),bool)
    rows={a:region_sse(v,inp,mask) for a,v in (("visible",to_display(V)),("H0",composite(V,T,F)))}
    for key,layer in (("H1",fused),("H1-shuffle",shuffled)):
        h,a=layer_samples(layer,K,focus,offsets,V,T)
        rows[key]=region_sse(composite(V,T,F,h,a),inp,mask)
    for case,*_ in cases:
        if case["fstop"]!=1.4:
            continue
        layer,status=s2_layer(unit.name,case,K)
        if "reason" not in status:
            h,a=layer_samples(layer,K,focus,offsets,V,T)
            rows[f"H1-S2/{case['id']}"]=region_sse(composite(V,T,F,h,a),inp,mask)
    for a,b in (("visible","visible"),("H0","combined")):
        if abs(rows[a]["psnr"]-old["zero"][b]["psnr"])>2e-4:
            raise ValueError(f"H0 zero-aperture mismatch {unit.name}/{a}")
    return rows


def shuffled_points(merged):
    order=np.random.default_rng(SEED).permutation(len(merged["pixel"]))
    return dict(merged,colors_linear=merged["colors_linear"][order])


@torch.inference_mode()
def evaluate(only=(),pilot=False):
    setup(18)
    cv2.setNumThreads(2)
    net=frozen()
    tear=head().requires_grad_(False)
    started=monotonic()
    for job in dev_jobs():
        _,scene,frame,unit,_,_=job
        tag=scene.split("-")[1]
        if frame!=TARGET or tag not in SCENES or (only and tag not in only):
            continue
        destination=OUT/"evaluate"/scene
        try:
            t=monotonic()
            seeds={a:prepare(scene,a,net,tear) for a in ("E0","E1")}
            m=read(SCALE_ARCHIVE/"scales"/f"{scene}.json")["gt"]["scale"]
            if m is None or m<=0:
                raise ValueError(f"Missing registered E1-M scale in {scene}")
            check=reuse_selection(*seeds["E1"][:3],m,scene)
            save_json(destination/"scale-reuse.json",check)
            support_path=PAIR/"optical-support"/scene/"f030.npz"
            if not support_path.is_file():
                raise FileNotFoundError(f"Missing frozen optical support cache: {support_path}")
            item,x,sensor,ref,valid,zones,cases,skips=metrics.area_data(job,PAIR)
            registered=resolve(unit,TARGET,version="v2")
            save_json(destination/"scene.json",dict(scene=scene,case_skips=skips,F2=str(registered.relative_to(ROOT)),
                                                    candidate_prep_seconds=monotonic()-t,scale_reuse=check))
            k=x["K"][0]
            if not np.array_equal(cpu(k),sensor):
                raise ValueError(f"Sensor intrinsics mismatch {scene}")
            for arm in (("E0",) if pilot else ARMS):
                base="E1" if arm=="E1-M" else arm
                scale=m if arm=="E1-M" else 1.
                selected=[c for c in cases if (not pilot or (c[0]["fstop"]==1.4 and c[0]["focus_index"]==1))]
                needed=[row for row in selected if not (destination/arm/row[0]["id"]/"report.json").is_file()]
                if not needed and pilot:
                    continue
                old=archive_frame(scene,arm)
                z,sources,merged,candidate_report=seeds[base]
                h0=scale_scene(cloud(x["rgb"][0].permute(1,2,0),k.new_tensor(z["depth"]),k,z["tear"]),scale)
                source_layers=[scale_scene(background_layer(p,k),scale) for p in sources] if needed else []
                fused=scale_scene(background_layer(merged,k),scale)
                shuffled=scale_scene(background_layer(shuffled_points(merged),k),scale)
                rows={r["case"]:r for r in old[2]["optical"] if r["mode"]=="P"}
                zpath=destination/arm/"zero.json"
                if not zpath.is_file() or not any(key.startswith("H1-S2/") for key in read(zpath)):
                    focal=rows[selected[0][0]["id"]]["对焦距离"]
                    save_json(zpath,zero_test(unit,k,x,h0,focal,fused,shuffled,old[2],cases))
                for row in needed:
                    c,subject,truth,support,region,_=row
                    focal=p2_focus(z["depth"],subject)*scale
                    began=monotonic()
                    dest=destination/arm/c["id"]
                    result=score_case(dest,c,subject,truth,region,support,unit,k,x,h0,focal,source_layers,
                                      fused,shuffled,ref,old,merged)
                    result["seconds"]=monotonic()-began
                    save_json(dest/"report.json",result)
                    print("H1_CASE",tag,arm,c["id"],round(result["seconds"],2),round(monotonic()-started,2),flush=True)
                if not pilot:
                    from route3_v2data_hidden_h1_rays import audit_ray_case
                    for row in selected:
                        c,_,truth,_,_,_=row
                        if c["fstop"]!=1.4:
                            continue
                        dest=destination/arm/c["id"]
                        if not (dest/"K16-audit.json").is_file():
                            audit_ray_case(dest,unit,c,k,ref,valid,zones,z["pose"],arm,h0,fused,x)
                del h0,source_layers,fused,shuffled
        except (RuntimeError,OSError,ValueError,KeyError) as error:
            if "mismatch" in str(error).lower():
                raise
            save_json(destination/"skipped.json",dict(scene=scene,reason=str(error)))
            print("H1_SKIP",scene,str(error),flush=True)
        torch.cuda.empty_cache()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only",nargs="*")
    parser.add_argument("--pilot",action="store_true")
    opts=parser.parse_args()
    evaluate(opts.only,opts.pilot)
