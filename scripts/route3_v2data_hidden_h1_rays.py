"""Interpret the registered K16 labels without new tracing."""
import cv2
import numpy as np
import torch

from route3_ovg_subpixel import save_json,save_npz
from route3_v2data_B_inputs import cameras,supervision
from route3_v2data_stage2_eval import f2_for
from src.c1_bokehme import region_sse
from route3_v2data_hidden_h1 import (
    SOURCE_FRAMES,TARGET,WEIGHT_THRESHOLD,cpu,foreground_samples,layer_samples,q,read,
)

TYPES={"reveal_observed":1,"reveal_unobserved":2,"should_block":3,"mixed_or_unknown":4,"ordinary_background":5}
WINDOW={"confirmed_inside":1,"confirmed_outside_only":2,"unknown":3}
MIXED_RULE="Valid subpixel front-mode alpha strictly between zero and one"


def mixed_pixels(unit):
    data=supervision(unit,TARGET,("alpha","valid_alpha","center_visible"))
    a=data["alpha"]
    return data["valid_alpha"]&(a>0)&(a<1),data["center_visible"]


def structural_regions(ref,zones):
    rod=zones["rod"]
    inner=cv2.erode(rod.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
    edge=cv2.dilate(rod.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)&~inner
    gap=zones["gap"]&~edge&~inner
    rest=~(inner|edge|gap)
    general=ref["edge2"]&rest
    return dict(rod_interior=inner,rod_edge=edge,gap=gap,general_edge=general,other=rest&~general)


def classify(unit,case,K,ref,valid,zones):
    idx=case["focus_index"]
    source=unit/"labels"/f"f030-focus{idx}-K16.npz"
    report=read(unit/"labels/scene-supervision.json")
    entry=next(r for r in report["rows"] if r["frame"]==TARGET)["K16"][idx]
    k,poses=cameras(unit)
    if abs(entry["focus_m"]-case["focus_m"])>1e-8 or entry["fstop"]!=1.4:
        raise ValueError(f"K16 reference capture mismatch {unit.name}/{case['id']}")
    with np.load(unit/"labels/scene-geometry.npz") as meta:
        witnesses=meta["input_frames"]
    with np.load(source) as d:
        if (not np.allclose(d["K"],k,atol=1e-5) or not np.allclose(d["camera_c2w"],poses[TARGET-1],atol=1e-5)
                or not np.allclose(d["K"],cpu(K),atol=1e-5)):
            raise ValueError(f"K16 camera coordinate mismatch {unit.name}/{case['id']}")
        offsets=d["aperture_xy"]
        expected=torch.as_tensor(offsets,dtype=K.dtype,device=K.device)
        from src.aperture_renderer import aperture_disk
        if not torch.allclose(expected,aperture_disk(16,.05/(2*1.4),device=K.device,dtype=K.dtype),atol=1e-7):
            raise ValueError(f"K16 aperture coordinate mismatch {unit.name}/{case['id']}")
        foreground=np.isin(d["object_id"],ref["foreground"])
        hidden=d["hidden"];recover=d["recoverable"]
        first=d["first_visible_other_frame"]
        seen_count=d["other_input_visible_count"]
        known=d["known"]&~d["dynamic_occlusion"]
    if not np.array_equal(recover,hidden&(seen_count>0)) or not (np.isin(first[recover],witnesses)).all():
        raise ValueError(f"K16 witness label mismatch {unit.name}/{case['id']}")
    whole=np.asarray(witnesses)
    observed=whole[np.isin(whole,SOURCE_FRAMES)]
    other=whole[(whole!=TARGET)&(~np.isin(whole,SOURCE_FRAMES))]
    window=np.zeros(hidden.shape,np.uint8)
    first_in=np.isin(first,observed)
    remaining_inside=len(observed)-np.searchsorted(np.sort(observed),first,side="left")
    remaining_outside=len(other)-np.searchsorted(np.sort(other),first,side="left")
    inside=recover&(first_in|(seen_count>remaining_outside))
    outside=recover&~inside&(~first_in)&((seen_count==1)|(remaining_inside==0))
    window[inside]=1
    window[outside]=2
    window[recover&~inside&~outside]=3
    mixed,center_visible=mixed_pixels(unit)
    clean=known&center_visible[None]&~mixed[None]
    types=np.full(hidden.shape,TYPES["mixed_or_unknown"],np.uint8)
    types[clean&hidden&recover]=TYPES["reveal_observed"]
    types[clean&hidden&~recover]=TYPES["reveal_unobserved"]
    types[clean&~hidden&foreground]=TYPES["should_block"]
    types[clean&~hidden&~foreground]=TYPES["ordinary_background"]
    regions=structural_regions(ref,zones)
    return expected,types,window,regions,dict(label=source.name,physical_focus_m=entry["focus_m"],
      label_witnesses=list(map(int,witnesses)),label_focus_case=idx,offsets_px_reference=WORLD_OFFSETS_LABEL,
      evidence="First witness plus total count and possible later input indexes. Unproved in-window visibility remains unknown.",
      mixed_rule=MIXED_RULE,mixed_center_pixels=int(mixed.sum()))


WORLD_OFFSETS_LABEL="label aperture_xy in sensor-camera metres"


def summaries(alpha,w,key):
    a=alpha[key];v=w[key]
    return dict(rays=int(key.sum()),alpha=q(a),w_H=q(v),
                alpha_hits=int((a>WEIGHT_THRESHOLD).sum()),contributing=int((v>WEIGHT_THRESHOLD).sum()),
                weight_sum=float(v.sum(dtype=np.float64)),active_weight=q(v[v>WEIGHT_THRESHOLD]))


def pixel_scores(images,truth,mask):
    rows={key:region_sse(value,truth,mask) for key,value in images.items()}
    return dict(pixels=int(mask.sum()),scores=rows,incremental_SSE=rows["H1"]["sse"]-rows["H0"]["sse"])


def score_groups(dest,types,window,regions,meta,alpha=None,w=None):
    with np.load(dest/"images.npz") as d:
        truth=d["truth"]
        images={a:d[a] for a in ("H0","H1","H1-shuffle","H1-S2","oracle14","wide") if a in d}
        mask=d["mask/full_image"]
        main=d[f"mask/{'near_in_focus' if meta['label_focus_case']==0 else 'far_recoverable'}"]
    meta.update(K64_P_focus_m=read(dest/"report.json")["focus"],ray_counts={k:int((types==v).sum()) for k,v in TYPES.items()},
                window_counts={k:int((window==v).sum()) for k,v in WINDOW.items()})
    meta["pixel_regions"]={}
    for group,values in (("occlusion",TYPES),("window",WINDOW)):
        labels=types if group=="occlusion" else window
        meta["pixel_regions"][group]={k:dict(full=pixel_scores(images,truth,mask&(labels==n).any(0)),
            primary=pixel_scores(images,truth,main&(labels==n).any(0))) for k,n in values.items()}
    block=types==TYPES["should_block"]
    meta["block_pixel_regions"]={k:pixel_scores(images,truth,block.any(0)&pixels)
                                  for k,pixels in regions.items()}
    if alpha is not None:
        meta["ray_groups"]={k:summaries(alpha,w,types==v) for k,v in TYPES.items()}
        meta["window_groups"]={k:summaries(alpha,w,window==v) for k,v in WINDOW.items()}
        meta["block_ray_regions"]={k:summaries(alpha,w,block&pixels[None]) for k,pixels in regions.items()}
    save_json(dest/"K16-audit.json",meta)


def audit_ray_case(dest,unit,case,K,ref,valid,zones,target_pose,arm,visible,fused,x):
    offsets,types,window,regions,meta=classify(unit,case,K,ref,valid,zones)
    meta.update(arm=arm,case=case["id"])
    if arm=="E1":
        meta["ray_status"]="Native E1 gauge has no verified correspondence to physical K16 camera displacement"
        save_npz(dest/"K16-groups.npz",types=types,window=window)
        score_groups(dest,types,window,regions,meta)
    else:
        if arm=="E0":
            _, poses=cameras(unit)
            if not np.allclose(target_pose,poses[TARGET-1],atol=1e-5):
                raise ValueError(f"E0 same-ray target-pose mismatch {unit.name}")
        focus=meta["physical_focus_m"]
        V,T=foreground_samples(visible,K,focus,offsets)
        _,alpha=layer_samples(fused,K,focus,offsets,V,T)
        a,w=cpu(alpha),cpu(T*alpha)
        meta["ray_status"]=("E0 identical sensor K, displacement and recorded physical focus" if arm=="E0" else
                             "E1-M scaled geometry under physical sensor-coordinate K16 rays, diagnostic")
        save_npz(dest/"K16-groups.npz",types=types,window=window,alpha_H=a,w_H=w,offsets=cpu(offsets))
        score_groups(dest,types,window,regions,meta,a,w)


def repair_mixed_groups(dest,unit,ref,zones,meta):
    """Use existing weights to refine drafts that used binary center foreground alpha."""
    if meta.get("mixed_rule")==MIXED_RULE:
        return meta
    path=dest/"K16-groups.npz"
    with np.load(path) as data:
        values={k:data[k] for k in data.files}
    mixed,_=mixed_pixels(unit)
    values["types"][:,mixed]=TYPES["mixed_or_unknown"]
    save_npz(path,**values)
    meta.update(mixed_rule=MIXED_RULE,mixed_center_pixels=int(mixed.sum()))
    score_groups(dest,values["types"],values["window"],structural_regions(ref,zones),meta,
                 values.get("alpha_H"),values.get("w_H"))
    return meta
