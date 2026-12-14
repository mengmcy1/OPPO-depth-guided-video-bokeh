"""Freeze E1, then compare output, input and Depth Pro 2 scale corrections."""
import argparse
from collections import Counter
from dataclasses import replace
from time import monotonic

import numpy as np
import torch

import route3_v2data_prior_metrics as metrics
from route3_ovg_subpixel import save_json, save_npz
from route3_v2data_A_video import cloud, head
from route3_v2data_B_inputs import library_unit_paths, supervision
from route3_v2data_da3_conditioning_eval import (ABLATION, BCD, OUT as ARCHIVE, PAIR, PANELS, ROOT,
    TRAIN_FRAMES, case_foci, dev_jobs, first_pass, quant, read, replace_prior, scalar_coc)
from route3_v2data_f2_versions import MANIFEST, resolve
from route3_v2data_prior_ablation import DA3_SLOT, adapted
from route3_v2data_stage1_evaluate import p2_focus
from route3_v2data_thin_depth_eval import optics
from route3_v2data_thin_match_train import setup, frozen
from src.ovg_net import project, rays
from src.ovg_tear_head import tear_features

OUT = ROOT / "outputs/route3-v2data-e1-scale-2026-12-14"
BASE = ("E0","E1","X1")
NEW = ("S-post","S-in","S-DP")
ARMS = (*BASE,*NEW)
DP = OUT/"DepthPro2"
REGISTRY = read(MANIFEST)["frames"]


def positive(array):
    return np.isfinite(array) & (array > 0)


def samples_scale(z,denominator,masks):
    parts=[a[m]/b[m] for a,b,m in zip(z,denominator,masks,strict=True)]
    flat=np.concatenate(parts)
    result=quant(flat)
    result["scale"]=result["p50"] if result["n"] and np.isfinite(result["p50"]) and result["p50"]>0 else None
    result["invalid_fraction"]=1-len(flat)/masks.size
    result["per_frame"]=[dict(frame=f,valid_fraction=len(v)/mask.size,
                             sample_fraction=len(v)/len(flat) if len(flat) else None,**quant(v))
                         for f,v,mask in zip(TRAIN_FRAMES,parts,masks,strict=True)]
    if result["scale"] is None:
        result["reason"]="No finite positive scene scale"
    return result


def blind_dp_scale(scene,z1,valid1):
    """Only the input observation, its confidence and metric DP enter this fit."""
    p=DP/scene/"native.npz"
    if not p.is_file():
        return dict(scale=None,reason="No complete native Depth Pro 2 window")
    with np.load(p) as d:
        if list(d["frames"])!=list(TRAIN_FRAMES) or d["depth"].shape!=z1.shape:
            raise ValueError(f"Depth Pro 2 observation window mismatch in {scene}")
        z=d["depth"]
        result=samples_scale(z,z1,valid1 & positive(z))
        result["sensor_fx_px"]=d["sensor_fx"].tolist()
    return result


def scales():
    prior_strength=read(ARCHIVE/"summary.json")["aperture"]["fits"]
    archived_dp=ROOT/"outputs/route3-v2data-thin-depth-2026-12-08/external/DepthPro2"
    for unit in library_unit_paths("dev"):
        scene=unit.name
        file=OUT/"scales"/f"{scene}.json"
        if file.is_file():
            continue
        try:
            one=first_pass(scene,"estimated")
            if list(one["indices"])!=list(range(len(TRAIN_FRAMES))):
                raise ValueError(f"E1 13-frame cache mismatch in {scene}")
            z1=one["depth"].astype(np.float32)
            v1=positive(z1)&(one["confidence"]>0)
            # The development input is static by construction, matching input_record.motion=0.
            dp=blind_dp_scale(scene,z1,v1)
            save_json(OUT/"scales-input-only"/f"{scene}.json",dp)
            dp_native=DP/scene/"native.npz"
            dp_old=archived_dp/scene/"native.npz"
            if dp_native.is_file() and dp_old.is_file():
                with np.load(dp_native) as new,np.load(dp_old) as old:
                    ids=[list(new["frames"]).index(f) for f in old["frames"]]
                    a,b=new["depth"][ids],old["depth"]
                    common=positive(a)&positive(b)
                    dp["archived_three_frame_check"]=dict(
                        same_validity=bool(np.array_equal(positive(a),positive(b))),
                        max_abs=float(np.max(abs(a[common]-b[common]))) if common.any() else None,
                        bitwise_equal=bool(np.array_equal(a,b)))
            truth=[supervision(unit,f,("depth_axial_m","center_visible","valid")) for f in TRAIN_FRAMES]
            zg=np.stack([r["depth_axial_m"] for r in truth])
            vg=np.stack([r["center_visible"]&r["valid"] for r in truth])&positive(zg)
            gt=samples_scale(zg,z1,vg&v1)
            zero=first_pass(scene,"provided")
            z0=zero["depth"].astype(np.float32)
            common=vg&v1&positive(z0)&(zero["confidence"]>0)
            x=read(ARCHIVE/"depth-swap"/f"{scene}.json")
            k=prior_strength[scene]["E1"]["k"]
            g=gt["scale"]
            d=dp["scale"]
            direction=None
            if g and k:
                signs=np.sign([np.log(k),-np.log(g)])
                direction="unit" if 0 in signs else ("same" if signs[0]==signs[1] else "opposite")
            save_json(file,dict(gt=gt,dp=dp,s_X=x["scale"],s_X_pixels=x["valid_pixels"],
                      shared=dict(pixels=int(common.sum()),GT_E1=quant(zg[common]/z1[common]),
                                  GT_E0=quant(zg[common]/z0[common])),
                      dp_over_gt=d/g if g and d else None,abs_log_dp_over_gt=abs(np.log(d/g)) if g and d else None,
                      k=k,inverse_s_gt=1/g if g else None,log_k_times_s_gt=np.log(k*g) if g and k else None,
                      direction=direction))
            print("E1_SCALE",scene,g,d,direction,flush=True)
        except (OSError,RuntimeError,ValueError,KeyError) as error:
            if "mismatch" in str(error):
                raise
            save_json(OUT/"scales"/f"{scene}.skipped.json",dict(scene=scene,reason=str(error)))


def scale_input(inputs,scale):
    result=dict(inputs)
    for key in ("prior_depth","neighbor_depth"):
        original=inputs[key]
        valid=torch.isfinite(original)&(original>0)
        if key=="prior_depth":
            valid &= inputs["prior_conf"]>0
        else:
            valid &= inputs["neighbor_conf"]>0
        result[key]=torch.where(valid,original*scale,original)
    for key in ("pose","neighbor_pose"):
        result[key]=inputs[key].clone()
        result[key][...,:3,3]*=scale
    return result


def check_projection(src,dest):
    z=src["prior_depth"][0,DA3_SLOT]
    keep=(torch.isfinite(z)&(z>0)&(src["prior_conf"][0,DA3_SLOT]>0))[::8,::8]
    ray=rays(src["K"],z.shape,z.dtype,z.device)[0,::8,::8][keep]
    def coords(x,i):
        zp=x["prior_depth"][0,DA3_SLOT,::8,::8][keep]
        return project(ray*zp[:,None],x["pose"][0],x["neighbor_pose"][0,i],x["neighbor_K"][0,i],z.shape)
    values=[]
    for i in range(src["neighbor_pose"].shape[1]):
        p,valid,z0=coords(src,i)
        q,new_valid,z1=coords(dest,i)
        used=valid&new_valid&(z0>0)&(z1>0)
        height,width=z.shape
        delta=(p[used]-q[used])*p.new_tensor([width/2,height/2])
        value=float(delta.abs().max()) if delta.numel() else None
        if value is not None and value>2e-3:
            raise ValueError(f"Input projection mismatch: {value} pixels")
        values.append(dict(neighbor=i,shared=int(used.sum()),max_coordinate_error_px=value))
    return values


def field(tear,p,x):
    return (tear(tear_features(p["features"],x["rgb"],p["depth1"].reciprocal()).half().float()).sigmoid()[0]>.5).cpu().numpy()


def numpy(tensor):
    return tensor.detach().cpu().numpy()


def observed(inputs):
    z=numpy(inputs["prior_depth"][0,DA3_SLOT])
    return z,positive(z)&(numpy(inputs["prior_conf"][0,DA3_SLOT])>0)


def f2_info(unit,frame):
    path=resolve(unit,frame,version="v2")
    row=REGISTRY[f"{unit.name}/f{frame:03d}"]
    fits={tuple(v["v2_mapping"]) for v in row["basis"]}
    if len(fits)!=1:
        raise ValueError(f"F2 v2 registered mapping mismatch for {unit.name}/{frame}")
    mapping=next(iter(fits))
    policy="native_return" if mapping==(1.,0.) else "accepted_affine"
    with np.load(path/"background.npz") as a:
        depth=a["background_depth"]
    return dict(v2_mapping=list(mapping),policy=policy,status=row["status"],source=row["source"],
                registered_input=read(path/"manifest.json")["input"]),depth


def clip_counts(prior,prior_valid,depth):
    inv=np.reciprocal(depth)
    return dict(valid_prior=int(prior_valid.sum()),prior_missing=int((~prior_valid).sum()),
                prior_depth_below_point05=int((prior_valid&(prior<.05)).sum()),
                evidence_inverse_above_5=int((prior_valid&(prior<.2)).sum()),
                output_at_inverse_bounds=int(((inv<=.005000001)|(inv>=19.999999)).sum()))


def same_focus(cases,z,stored,arm):
    for case,subject,*_ in cases:
        key=case["id"]
        p=p2_focus(z,subject)
        if p is None or key not in stored or abs(p-stored[key])>2e-5:
            raise ValueError(f"{arm} archive P2 focus mismatch: {key}, {p}, {stored.get(key)}")


def bokeh_archive(scene,frame,source,foci):
    name="estimated-one" if source=="E1" else "provided"
    path=BCD/name/scene/f"f{frame:03d}/report.json"
    if not path.is_file():
        return None
    old=read(path)["results"].get("BokehMe@A")
    if not old:
        return None
    shared=case_foci(old["optical"])
    if shared.keys()!=foci.keys() or any(abs(shared[k]-foci[k])>2e-5 for k in shared):
        raise ValueError(f"BokehMe archive focus mismatch: {scene}/{frame}/{source}")
    return old


def coc_vectors(pre,pre_valid,z,foci,K,case,subject,support,truth,valid):
    base=case["id"]
    stop=case["fstop"]
    gt=scalar_coc(truth,case["focus_m"],K,stop)
    stage_focus=p2_focus(np.where(pre_valid,pre,0),subject)
    total=support&valid&positive(z)
    common=total&pre_valid
    missing=total&~pre_valid
    final=scalar_coc(z,foci[base],K,stop)
    rows={f"{base}/all/truth":gt[total],f"{base}/all/A_actual_focus":final[total],
          f"{base}/missing/truth":gt[missing],f"{base}/missing/A_actual_focus":final[missing]}
    if stage_focus is not None:
        s0=scalar_coc(pre,stage_focus,K,stop)
        s1=scalar_coc(z,stage_focus,K,stop)
        rows.update({f"{base}/prior/{k}":v[common] for k,v in
                     (("truth",gt),("DA3",s0),("A_fixed_focus",s1),("A_actual_focus",final))})
    pic=np.where(total,final-gt,np.nan).astype(np.float32)
    return rows,pic,dict(total=int(total.sum()),prior=int(common.sum()),missing=int(missing.sum()),
                         DA3_focus=stage_focus,A_focus=foci[base],Cycles_focus=case["focus_m"])


def edge_domain(mask):
    h,w=mask.shape
    out=np.zeros((4,h,w),bool)
    for i,(dy,dx) in enumerate(((0,1),(1,0),(1,1),(1,-1))):
        y=slice(0,h-dy);x=slice(max(0,-dx),w-max(dx,0))
        Y=slice(dy,h);X=slice(max(0,dx),w-max(-dx,0))
        out[i,y,x]=mask[y,x]&mask[Y,X]
    return out


def direct_response(zpost,zin,zbase,sector,pre_valid,T0,Ti,cases,foci,K,ref,f2_depth):
    arrays={};counts={}
    log_ratio=np.log(zin/zpost)
    for label,region in sector.items():
        counts[label]={}
        for status,part in (("all",region),("present",region&pre_valid),("missing",region&~pre_valid)):
            key=f"{label}/{status}"
            edges=edge_domain(part)
            counts[label][status]=dict(edges=int(edges.sum()),flips=int(((T0!=Ti)&edges).sum()))
            arrays[key+"/log_response"]=log_ratio[part]
            shared=part&positive(f2_depth)
            for arm,z in (("E1",zbase),("S-post",zpost),("S-in",zin)):
                arrays[key+f"/{arm}/front_minus_F2_inv"]=(1/z[shared]-1/f2_depth[shared])
    ratios={}
    for case,_,_,support,_,_ in cases:
        key=case["id"]
        stop=case["fstop"]
        anchor=foci["S-post"][key]
        truth=scalar_coc(ref["gt"],case["focus_m"],K,stop)
        post=scalar_coc(zpost,anchor,K,stop)
        fixed=scalar_coc(zin,anchor,K,stop)
        current=scalar_coc(zin,foci["S-in"][key],K,stop)
        ratios[key]=dict(P_in_over_scaled_E1=foci["S-in"][key]/anchor,scaled_P=anchor,P_in=foci["S-in"][key],
                         roi_pixels=int((support&sector["all"]).sum()))
        for status,mask in (("all",sector["all"]),("present",sector["all"]&pre_valid),
                            ("missing",sector["all"]&~pre_valid)):
            valid=mask&support
            arrays.update({f"{key}/{status}/{tag}":v[valid] for tag,v in
                           (("truth",truth),("S-post",post),("S-in_fixed",fixed),("S-in_P",current),
                            ("geometry_increment",fixed-post),("focus_increment",current-fixed))})
    return dict(edge_counts=counts,focus_ratios=ratios),arrays


@torch.inference_mode()
def evaluate(only=()):
    setup(12)
    model=frozen()
    tear=head().requires_grad_(False)
    start=monotonic()
    projection_checked=False
    for job in dev_jobs():
        _,scene,frame,unit,_,_=job
        if only and scene.split("-")[1] not in only:
            continue
        dest=OUT/"evaluate"/scene/f"f{frame:03d}"
        if (dest/"report.json").is_file():
            continue
        try:
            info=read(OUT/"scales"/f"{scene}.json")
            s_gt=info["gt"]["scale"]
            s_dp=info["dp"]["scale"]
            item,x,sensor,ref,valid,zones,cases,skips=metrics.area_data(job,PAIR)
            f2,f2_depth=f2_info(unit,frame)
            old=ARCHIVE/"evaluate"/scene/f"f{frame:03d}"
            archive=read(old/"report.json")["arms"]
            panel=frame==30 and scene.split("-")[1] in PANELS
            optics_rows={a:{k:archive[a][k] for k in ("optical","zero","skips")} for a in BASE}
            foci={a:case_foci(v["optical"]) for a,v in optics_rows.items()}
            for a in ("E0","E1"):
                bk=bokeh_archive(scene,frame,a,foci[a])
                if bk:
                    optics_rows["BokehMe@"+a]=bk

            paired=adapted(x,item,"R6",ABLATION)
            given=adapted(x,item,"R5",ABLATION)
            swapped=replace_prior(given,item,first_pass(scene,"estimated"),info["s_X"])
            k=x["K"][0]
            one=model(paired,protect_residual=True,render_heads=False,return_features=True)
            with np.load(old/"strength-inputs.npz") as replay:
                if not np.allclose(numpy(one["depth1"][0]),replay["E1/A"],rtol=1e-6,atol=2e-6):
                    raise ValueError(f"Frozen E1 A depth mismatch {scene}/{frame}")
                z0=replay["E0/A"]
            z1=numpy(one["depth1"][0])
            zx=numpy(model(swapped,protect_residual=True,render_heads=False)["depth1"][0])
            for a,z in (("E0",z0),("E1",z1),("X1",zx)):
                same_focus(cases,z,foci[a],a)
            depths=dict(E0=z0,E1=z1,X1=zx)
            priors={a:observed(v) for a,v in (("E0",given),("E1",paired),("X1",swapped))}
            T0=field(tear,one,x)
            clocks={};pictures={};coc={};signed={};provenance={};fill_cache={}
            T_in=None
            if panel:
                with np.load(old/"pictures.npz") as img:
                    pictures.update({key:img[key] for key in img.files if key.split("/")[0] in BASE})
            for arm,scale in (("S-post",s_gt),("S-in",s_gt),("S-DP",s_dp)):
                if scale is None:
                    skips.append(dict(arm=arm,reason="Missing positive scene scale"))
                    continue
                t=monotonic()
                out=dict(one)
                previous=None
                if arm=="S-post":
                    e1=cloud(x["rgb"][0].permute(1,2,0),one["depth1"][0],k,T0)
                    previous=replace(e1,means=e1.means*scale,scales=e1.scales*scale)
                    del e1
                    out["depth1"]=one["depth1"]*scale
                    fixed={name:value*scale for name,value in foci["E1"].items()}
                    dep,confidence=priors["E1"]
                    priors[arm]=(dep*scale,confidence)
                    tear_mask=T0
                else:
                    scaled=scale_input(paired,scale)
                    if not projection_checked and arm=="S-in" and scale!=1:
                        save_json(OUT/"projection-check.json",dict(scene=scene,frame=frame,scale=scale,
                                                                  neighbors=check_projection(paired,scaled)))
                        projection_checked=True
                    out=model(scaled,protect_residual=True,render_heads=False,return_features=True)
                    priors[arm]=observed(scaled)
                    fixed=None
                    tear_mask=field(tear,out,x)
                    if arm=="S-in":
                        T_in=tear_mask
                    previous=cloud(x["rgb"][0].permute(1,2,0),out["depth1"][0],k,tear_mask)
                depths[arm]=numpy(out["depth1"][0])
                optical,pics,zero,errors=optics(out,tear,unit,frame,x,k,ref,zones,cases,panel=panel,fill_cache=fill_cache,
                                               visible_scene=previous,focus_distances=fixed,score_intrinsics=sensor)
                optics_rows[arm]=dict(optical=optical,zero=zero,skips=errors)
                foci[arm]=case_foci(optical)
                pictures.update({f"{arm}/{name}":v for name,v in pics.items()})
                clocks[arm]=monotonic()-t
                del previous,out
            for a,z in depths.items():
                pre,pre_valid=priors[a]
                provenance[a]=dict(clipping=clip_counts(pre,pre_valid,z),cases={})
                for case,subject,_,support,_,_ in cases:
                    key=case["id"]
                    if key not in foci[a]:
                        continue
                    vectors,error,meta=coc_vectors(pre,pre_valid,z,foci[a],sensor,case,subject,support,ref["gt"],valid)
                    coc.update({f"{a}/{name}":v for name,v in vectors.items()})
                    provenance[a]["cases"][key]=meta
                    if panel:
                        signed[f"{a}/{key}"]=error
            # CoC transforms with depth and focus, before comparison to truth.
            parity=[]
            if s_gt is not None:
                for case,_,_,support,_,_ in cases:
                    key=case["id"]
                    c0=scalar_coc(z1,foci["E1"][key],sensor,case["fstop"])
                    c1=scalar_coc(depths["S-post"],foci["S-post"][key],sensor,case["fstop"])
                    err=float(np.max(np.abs(c1-c0/s_gt)))
                    if err>2e-4:
                        raise ValueError(f"S-post CoC formula mismatch {scene}/{frame}/{key}: {err}")
                    parity.append(err)
            direct={}
            if T_in is not None:
                areas={"all":valid, "rod":zones["rod"], "gap":zones["gap"]}
                for stop in (1.4,2.0):
                    for case,_,_,support,_,_ in cases:
                        if case["focus_index"]==1 and case["fstop"]==stop:
                            areas[f"far-f{stop:g}"]=valid&support
                direct,values=direct_response(depths["S-post"],depths["S-in"],z1,areas,priors["E1"][1],T0,T_in,
                                              cases,foci,sensor,ref,f2_depth)
                save_npz(dest/"geometry-response.npz",**values)
            save_npz(dest/"coc.npz",**coc)
            if pictures:
                save_npz(dest/"pictures.npz",**pictures)
                save_npz(dest/"signed-errors.npz",**signed)
            save_json(dest/"report.json",dict(scene=scene,frame=frame,arms=optics_rows,f2=f2,coc=provenance,
                        direct=direct,coc_post_parity_px=max(parity,default=None),skips=skips,seconds=clocks))
            print("E1_SCALE_EVAL",scene,frame,{a:len(r["optical"]) for a,r in optics_rows.items()},
                  round(monotonic()-start,2),flush=True)
        except (OSError,RuntimeError,ValueError,KeyError) as error:
            if "mismatch" in str(error):
                raise
            save_json(dest/"skipped.json",dict(scene=scene,frame=frame,reason=str(error)))
            print("E1_SCALE_SKIP",scene,frame,repr(error),flush=True)
        finally:
            torch.cuda.empty_cache()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("scales","evaluate"))
    parser.add_argument("--only",nargs="*")
    args=parser.parse_args()
    if args.action=="scales":
        scales()
    else:
        evaluate(args.only)
