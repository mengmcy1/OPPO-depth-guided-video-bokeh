"""Post-z-buffer qualification and frozen geometric-purity diagnostics for H1g."""
import argparse
import csv
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.ndimage import distance_transform_edt

from route3_ovg_subpixel import save_json,save_npz
from route3_v2data_B_inputs import supervision
from route3_v2data_hidden_h1 import (
    RATIO,candidates,edge_mask,fuse,points_world,project,q,shuffled_points,
)
from route3_v2data_hidden_h1g import ARMS,OUT,SOURCE_FRAMES,TARGET,W,array,geom,job_list,original,previous_case,read

AUDIT=Path("/mnt/data/h1g-a3-audit.csv")
N=W*W


def gt_frame(unit,frame):
    d=supervision(unit,frame,("depth_axial_m","center_visible","object_id","camera_c2w","K"))
    return dict(depth=d["depth_axial_m"],valid=d["center_visible"],oid=d["object_id"],
                K=d["K"],pose=d["camera_c2w"])


def source_xy(points):
    y,x=np.divmod(points["source_pixel"],W)
    return np.column_stack((x+.5,y+.5,np.ones(len(x)))).astype(np.float32)


def agreement(points,source,others):
    """A3a uses only observed-drive predictions and their own camera gauge."""
    y,x=np.divmod(points["source_pixel"],W)
    world=points_world(source,source_xy(points),source["depth"][y,x])
    matches=np.zeros(len(world),bool)
    for other in others:
        remaining=np.flatnonzero(~matches)
        if not len(remaining):
            break
        uv,z=project(world[remaining],other)
        good=(z>0)&np.isfinite(z)&np.isfinite(uv).all(-1)&((uv>=0)&(uv<W)).all(-1)
        keep=remaining[good]
        xy=uv[good].astype(np.int32)
        depth=other["depth"][xy[:,1],xy[:,0]]
        accepted=np.isfinite(depth)&(depth>0)&(np.abs(z[good]-depth)<=.03*depth)
        matches[keep[accepted]]=True
    return matches


def proxy(points,source_truth,target_truth):
    """Diagnose cached source observations with the physical camera and axial GT."""
    ys,xs=np.divmod(points["source_pixel"],W)
    depth=source_truth["depth"][ys,xs]
    known_src=source_truth["valid"][ys,xs]&np.isfinite(depth)&(depth>0)
    uv,z=project(points_world(source_truth,source_xy(points),depth),target_truth)
    inside=np.isfinite(uv).all(-1)&np.isfinite(z)&(z>0)&((uv>=0)&(uv<W)).all(-1)
    original_residual=np.linalg.norm(uv-points["projected_uv"],axis=-1)
    quantized_residual=np.linalg.norm(uv-points["uv"],axis=-1)
    index=np.floor(np.where(inside[:,None],uv,0)).astype(np.int32)
    yt,xt=index[:,1],index[:,0]
    yp,xp=np.divmod(points["pixel"],W)
    projected_depth=target_truth["depth"][yt,xt]
    predicted_cell_depth=target_truth["depth"][yp,xp]
    support=known_src&inside
    valid_projected=support&target_truth["valid"][yt,xt]&np.isfinite(projected_depth)&(projected_depth>0)
    valid_cell=support&target_truth["valid"][yp,xp]&np.isfinite(predicted_cell_depth)&(predicted_cell_depth>0)
    same=(source_truth["oid"][ys,xs]==target_truth["oid"][yt,xt])
    return dict(known=valid_projected,qualified=valid_projected&(original_residual<=2)&(z>RATIO*projected_depth),
                same_surface=valid_projected&same&(abs(z-projected_depth)<=.01*projected_depth),
                gt_residual_px=original_residual,
                cell_known=valid_cell,cell_qualified=valid_cell&(original_residual<=2)&(z>RATIO*predicted_cell_depth),
                centered_qualified=valid_projected&(quantized_residual<=2)&(z>RATIO*projected_depth))


def save_pool(path,items):
    save_npz(path,**{f"{f}/{k}":v for f,p in zip(SOURCE_FRAMES,items,strict=True) for k,v in p.items()})


def read_pool(path):
    values=array(path)
    return [{k.split("/",1)[1]:v for k,v in values.items() if k.startswith(f"{f}/")} for f in SOURCE_FRAMES]


def prepare_qualification(unit,scene,arm):
    dest=OUT/"qualification"/scene/arm
    path=dest/"pool.npz"
    truth_path=dest/"A1-pool.npz"
    target=geom(scene,arm)
    if path.is_file() and (arm!="E0" or truth_path.is_file()):
        return dict(target=target,pool=read_pool(path),A1=read_pool(truth_path) if arm=="E0" else None)
    base,_=original(scene,arm)
    other=[geom(scene,arm,f) for f in SOURCE_FRAMES]
    # Input-only multiview selection is evaluated before reading diagnostic GT.
    agrees=[agreement(points,other[i],(v for j,v in enumerate(other) if j!=i)) for i,points in enumerate(base)]
    target_truth=gt_frame(unit,TARGET)
    labeled=[];diagnostic=[]
    for points,source,match,frame in zip(base,other,agrees,SOURCE_FRAMES,strict=True):
        truth=gt_frame(unit,frame)
        labeled.append(dict(points,agree=match,**proxy(points,truth,target_truth)))
        if arm=="E0":
            substitute=dict(source,depth=np.where(truth["valid"],truth["depth"],0))
            control,_=candidates(substitute,target,frame)
            diagnostic.append(dict(control,**proxy(control,truth,target_truth)))
    save_pool(path,labeled)
    if arm=="E0":
        save_pool(truth_path,diagnostic)
    return dict(target=target,pool=labeled,A1=diagnostic if arm=="E0" else None)


def subset(points,mask):
    return {k:v[mask] for k,v in points.items()}


def membership(pool,merged):
    covered=np.zeros(N,bool)
    covered[merged["pixel"]]=True
    code=np.zeros(N,np.uint16)
    code[merged["pixel"]]=merged["source_mask"]
    return [covered[p["pixel"]]&((code[p["pixel"]]&(1<<j))!=0) for j,p in enumerate(pool)]


def member_codes(pool,mask,only_qualified=False,area=None):
    result=[]
    for j,(p,keep) in enumerate(zip(pool,mask,strict=True)):
        if only_qualified:
            keep=keep&p["qualified"]
        if area is not None:
            keep=keep&area.ravel()[p["pixel"]]
        result.append((j*N+p["source_pixel"][keep].astype(np.int64))*N+p["pixel"][keep])
    return np.concatenate(result)


def change_codes(before,after):
    retain=len(np.intersect1d(before,after))
    return dict(retained=retain,removed=len(before)-retain,added=len(after)-retain,
                before=len(before),after=len(after))


def proxy_stats(pool,members,support,qual_key="qualified",known_key="known"):
    valid=positive=same=total=0
    for p,mask in zip(pool,members,strict=True):
        slot=mask&support.ravel()[p["pixel"]]
        total+=int(slot.sum())
        valid+=int((slot&p[known_key]).sum())
        positive+=int((slot&p[qual_key]).sum())
        same+=int((slot&p["same_surface"]).sum())
    return dict(members=total,known=valid,unknown=total-valid,qualified=positive,same_surface=same,
                purity=positive/valid if valid else None,same_surface_fraction=same/valid if valid else None)


def count_per_pixel(pool,members,quant):
    count=np.zeros(N,np.float32)
    for p,sel in zip(pool,members,strict=True):
        count[p["pixel"][sel&p[quant]]]+=1
    return count


def layer_ratio(merged,pool,masks):
    valid=count_per_pixel(pool,masks,"qualified")
    return valid[merged["pixel"]]/merged["n_sources"]


def probability(pool,support,distance):
    total=by_a=by_b=by_ab=0
    for p in pool:
        s=support.ravel()[p["pixel"]]
        a=p["agree"];b=distance[p["pixel"]]
        total+=int(s.sum())
        by_a+=int((s&a).sum())
        by_b+=int((s&b).sum())
        by_ab+=int((s&a&b).sum())
    return dict(total=total,pass_a=by_a,pass_b=by_b,pass_both=by_ab,
                rate_a=by_a/total if total else None,rate_b=by_b/total if total else None,
                rate_both=by_ab/total if total else None)


def focal_filter(target,case):
    z=target["depth"]
    valid=np.isfinite(z)&(z>0)
    radius=target["K"][0,0]*(.05/(2*case["stop"]))*np.abs(1/z[valid]-1/case["focus"])
    max_px=float(np.max(radius,initial=0))
    tear=edge_mask(target["tear"])
    distance=distance_transform_edt(~tear).ravel() if tear.any() else np.full(N,np.inf)
    return distance<=max_px,max_px,distance


def csv_check(scene,arm,case):
    if not AUDIT.is_file():
        return None
    name="dev"+scene.split("-")[1]
    area="近焦焦内" if case["focus_index"]==0 else "远焦可恢复区"
    with AUDIT.open(encoding="utf-8-sig") as file:
        row=next((r for r in csv.DictReader(file) if r["场景"]==name and r["几何"]==arm
                     and r["评分区"]==area and float(r["f值"])==case["stop"]),None)
    return row


def qualified_case(scene,arm,case,support,parent):
    root=parent["pool"]
    all_mask=np.ones((W,W),bool)
    b,max_radius,distance=focal_filter(parent["target"],case)
    selections={"H1g":root,
                "H1g-A2":[subset(p,p["qualified"]) for p in root],
                "H1g-A3":[subset(p,p["agree"]&b[p["pixel"]]) for p in root]}
    if parent["A1"] is not None:
        selections["H1g-A1"]=parent["A1"]
    result={};diagnostics={}
    base_merged=fuse(root)
    before=membership(root,base_merged)
    for name,pool in selections.items():
        merged=base_merged if name=="H1g" else fuse(pool)
        active=membership(pool,merged)
        merged["purity"]=layer_ratio(merged,pool,active).astype(np.float32)
        result[name]=merged
        diagnostics[name]={}
        for label,roi in (("full",all_mask),("primary",support)):
            area_pixels=int(roi.sum())
            fused_count=int(roi.ravel()[merged["pixel"]].sum())
            variants=[[np.ones(len(p["pixel"]),bool) for p in pool],active]
            geomq,mem=(proxy_stats(pool,group,roi) for group in variants)
            delta_all=change_codes(member_codes(root,before,area=roi),member_codes(pool,active,area=roi))
            delta_q=change_codes(member_codes(root,before,True,roi),member_codes(pool,active,True,roi))
            diagnostics[name][label]=dict(pool=geomq,fused_members=mem,member_deltas_all=delta_all,
                member_deltas_qualified=delta_q,pixels=area_pixels,fused_points=fused_count,
                coverage=fused_count/area_pixels if area_pixels else None,
                fused_point_purity_unweighted=q(merged["purity"][roi.ravel()[merged["pixel"]]]))
    result["H1g-A3-shuffle"]=shuffled_points(result["H1g-A3"])
    diagnostics["A3a_b"]=dict(max_defocus_radius_px=max_radius,
         primary_max_distance_to_tear_px=float(np.max(distance[support.ravel()],initial=0)) if np.isfinite(distance).all() else None,
         full=probability(root,all_mask,b),primary=probability(root,support,b))
    comparison=csv_check(scene,arm,case)
    if comparison:
        actual=diagnostics["H1g-A3"]["primary"]["fused_members"]["purity"]
        archived=float(comparison["筛选再融合纯度_%"])/100
        basep=diagnostics["H1g"]["primary"]["fused_members"]["purity"]
        diagnostics["offline"]=dict(
            reference_member_count=int(comparison["筛选再融合可判成员数"]),
            reference_original_count=int(comparison["H1可判成员数"]),
            original_purity=float(comparison["H1纯度_%"])/100,
            A3_purity=archived,original_difference=basep-float(comparison["H1纯度_%"])/100 if basep is not None else None,
            A3_difference=actual-archived if actual is not None else None,
            a3_pool_keep_r=float(comparison["单来源池多视角通过_%"])/100,
            max_radius_px=float(comparison["全图最大弥散半径_px"]))
    return result,diagnostics


def _audit():
    began=monotonic()
    for _,scene,frame,unit,_,cases in job_list():
        for arm in ARMS:
            p=prepare_qualification(unit,scene,arm)
            for c in cases:
                cid=c["id"]
                old=read(previous_case(scene,arm,cid)/"report.json")
                with np.load(previous_case(scene,arm,cid)/"images.npz") as a:
                    mask=a["mask/"+old["region"]]
                _,d=qualified_case(scene,arm,old,mask,p)
                d["alternative_truth_definitions"]={}
                for label,key,known in (("predicted_target_cell","cell_qualified","cell_known"),
                                        ("cell_centred_residual","centered_qualified","known")):
                    tmp=[dict(v,qualified=v[key],known=v[known]) for v in p["pool"]]
                    b,_,_=focal_filter(p["target"],old)
                    filtered=[subset(v,v["agree"]&b[v["pixel"]]) for v in tmp]
                    d["alternative_truth_definitions"][label]=[
                        proxy_stats(tmp,membership(tmp,fuse(tmp)),mask)["purity"],
                        proxy_stats(filtered,membership(filtered,fuse(filtered)),mask)["purity"]]
                save_json(OUT/"audit"/scene/arm/f"{cid}.json",d)
                print("H1G_AUDIT",scene,arm,cid,d.get("offline",{}),round(monotonic()-began,2),flush=True)


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.parse_args()
    _audit()
