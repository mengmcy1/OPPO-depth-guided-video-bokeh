"""Pair frozen A optics, DA3 depth swaps and a held-frame aperture diagnosis."""
import argparse
from collections import defaultdict
import logging
from time import monotonic

import numpy as np
import torch

import route3_v2data_prior_metrics as metrics
from route3_ovg_data import input_record
from route3_ovg_subpixel import save_json, save_npz
from route3_v2data_A_video import head
from route3_v2data_da3_conditioning_cache import ABLATION, BRANCHES, OUT, ROOT, TRAIN_FRAMES, cache_dir, load_da3, read
from route3_v2data_f2_versions import resolve
from route3_v2data_pose_condition import OUT as POSE_OUT, PAIR, dev_jobs, optics, quant
from route3_v2data_pose_condition_extra import estimate_for, estimated_with_K
from route3_v2data_prior_ablation import DA3_SLOT, adapted, da3_observation, neighbor_ids, observation
from route3_v2data_stage1_evaluate import p2_focus
from route3_v2data_thin_match_train import frozen, setup

ARMS=("E0","E1","E4b","E6","E6s","X1","X2")
ARCHIVED=ARMS[:3]
FITTED=("E0","E1","E6")
PANELS={"002","004","005"}
BCD=ROOT.parent/"route3-thin-surface-20261213/outputs/route3-v2data-thin-surface-2026-12-13/eval"


def first_pass(scene,mode):
    return load_da3(cache_dir(ABLATION,"B",scene)/f"{mode}.npz")


def scene_scale(scene):
    x,y=(first_pass(scene,kind) for kind in ("provided","estimated"))
    if not np.array_equal(x["indices"],y["indices"]) or list(x["indices"])!=list(range(13)):
        raise ValueError(f"Depth-swap window mismatch in {scene}")
    a,b=x["depth"].astype(np.float32),y["depth"].astype(np.float32)
    # Historical formal B release is static by construction. The A loader sets
    # its motion mask to zero for every target and neighbour.
    valid=(a>0)&np.isfinite(a)&(b>0)&np.isfinite(b)&(x["confidence"]>0)&(y["confidence"]>0)
    samples=[a[i][ok]/b[i][ok] for i,ok in enumerate(valid)]
    joined=np.concatenate(samples)
    if not len(joined):
        raise ValueError(f"No static shared valid first-pass points for {scene}")
    result=dict(scale=float(np.median(joined)),valid_pixels=len(joined),static_source="Formal B input_record motion=0",
                ratios=quant(joined),frames=[dict(frame=f,**quant(v)) for f,v in zip(TRAIN_FRAMES,samples,strict=True)])
    save_json(OUT/"depth-swap"/f"{scene}.json",result)
    return result["scale"]


def replace_prior(inputs,item,data,factor):
    tier,scene,index=item
    ids=[index,*neighbor_ids(tier,scene,index)]
    gathered=[]
    for idx in ids:
        native=observation(tier,scene,idx)
        new=da3_observation(native,data,idx,"provided")
        new["depth"][DA3_SLOT]*=factor
        gathered.append(new)
    update=input_record(gathered[0],gathered[1:])
    fields=("prior_depth","prior_conf","neighbor_depth","neighbor_conf")
    return dict(inputs,**{k:torch.as_tensor(update[k][None],device=inputs[k].device,dtype=inputs[k].dtype) for k in fields})


def conditions(x,item,shape,scale):
    _,scene,index=item
    e0=adapted(x,item,"R5",ABLATION)
    e1=adapted(x,item,"R6",ABLATION)
    _,estimated_K=estimate_for(scene,shape)
    da3_K=e1["K"].new_tensor(estimated_K[index])
    e4b=estimated_with_K(e1,item,estimated_K)
    result={"E0":(e0,x["K"][0]),"E1":(e1,x["K"][0]),"E4b":(e4b,da3_K),
            "X1":(replace_prior(e0,item,first_pass(scene,"estimated"),scale),x["K"][0]),
            "X2":(replace_prior(e1,item,first_pass(scene,"provided"),1/scale),x["K"][0])}
    for arm,seed,k in (("E6",e4b,da3_K),("E6s",e1,x["K"][0])):
        path=OUT/"second-pass"/scene/arm/"downstream.npz"
        if path.is_file():
            result[arm]=(replace_prior(seed,item,load_da3(path),1.),k)
    return result


def archived_case(scene,frame,arm):
    source=POSE_OUT/("pose-calibration/frames" if arm=="E4b" else "step0")/scene/f"f{frame:03d}"
    d=read(source/"report.json")
    return d["arms"][arm],source/"pictures.npz"


def e0_e1_depths(scene,frame,arm):
    folder=BCD/("provided" if arm=="E0" else "estimated-one")/scene/f"f{frame:03d}"
    if not (folder/"geometry.npz").is_file():
        return None
    with np.load(folder/"geometry.npz") as a:
        return 1/a["A/inverse"].astype(np.float32)


def scalar_coc(z,focus,K,stop):
    # Invalid pixels have no evaluable radius. Separate mask bookkeeping
    # keeps the same support at every stage.
    inverse=np.divide(1,z,out=np.full_like(z,np.nan,dtype=np.float32),where=np.isfinite(z)&(z>0))
    return (float(K[0,0])*.05/(2*stop)*(inverse-1/focus)).astype(np.float32)


def case_foci(rows):
    return {r["case"]:r["对焦距离"] for r in rows if r["mode"]=="P"}


def check_archive(current,old):
    rhs={(r["case"],r["mode"]):r for r in old}
    for r in current:
        b=rhs[r["case"],r["mode"]]
        if abs(r["对焦距离"]-b["对焦距离"])>2e-5:
            raise ValueError("Archived subject focus mismatch")
        for k,v in r["scores"].items():
            if k not in b["scores"]:
                continue
            q=b["scores"][k]
            if v["pixels"]!=q["pixels"] or (v["pixels"] and abs(v["psnr"]-q["psnr"])>2e-4):
                raise ValueError(f"Archived optical replay mismatch for {r['case']} / {k}")


def stage_cocs(raw,valid,A,actual_K,sensor,ref,gt_valid,cases,foci):
    maps={}
    values={}
    provenance={}
    for case,subject,_,support,region,gt_focus in cases:
        key=case["id"]
        depth_focus=p2_focus(np.where(valid,raw,0),subject)
        actual=foci.get(key)
        scored=support & gt_valid
        support_count=int(scored.sum())
        prior_missing=int((scored&~valid).sum())
        common=scored & valid & np.isfinite(A) & (A>0)
        provenance[key]=dict(region=region,stop=case["fstop"],focus_index=case["focus_index"],
                             raw_focus=depth_focus,A_focus=actual,GT_focus=gt_focus,support=support_count,
                             missing=prior_missing,valid=int(common.sum()))
        if actual is None or depth_focus is None or not common.any():
            continue
        stop=case["fstop"]
        truth=scalar_coc(ref["gt"],gt_focus,sensor,stop)
        c0=scalar_coc(raw,depth_focus,actual_K,stop)
        c1=scalar_coc(A,depth_focus,actual_K,stop)
        c2=scalar_coc(A,actual,actual_K,stop)
        for tag,v in (("truth",truth),("DA3",c0),("A_fixed_focus",c1),("A_actual_focus",c2)):
            values[f"{key}/{tag}"]=v[common]
        values[f"{key}/depth_increment"]=(c1-c0)[common]
        values[f"{key}/focus_increment"]=(c2-c1)[common]
        maps[key]=np.where(common,c2-truth,np.nan).astype(np.float32)
    return provenance,values,maps


def da3_alignment_values(scene,arm,index,K,sensor,ref,valid,cases):
    d=load_da3(OUT/"second-pass"/scene/arm/"downstream.npz")
    pre,post=d["pre_depth"][index],d["aligned_depth"][index]
    shared=valid & d["pre_valid"][index] & d["valid"][index]
    out={"pre_log_depth_ratio":np.log(pre[shared]/ref["gt"][shared]),
         "post_log_depth_ratio":np.log(post[shared]/ref["gt"][shared])}
    for case,subject,_,support,_,gt_focus in cases:
        mask=shared & support
        if not mask.any():
            continue
        fpre=p2_focus(np.where(shared,pre,0),subject)
        fpost=p2_focus(np.where(shared,post,0),subject)
        if fpre is None or fpost is None:
            continue
        stop=case["fstop"];key=case["id"]
        gt=scalar_coc(ref["gt"],gt_focus,sensor,stop)[mask]
        out[f"{key}/truth"]=gt
        out[f"{key}/pre"]=scalar_coc(pre,fpre,K,stop)[mask]
        out[f"{key}/post"]=scalar_coc(post,fpost,K,stop)[mask]
    return out


@torch.inference_mode()
def evaluate(only=()):
    setup(12)
    net=frozen()
    tear=head().requires_grad_(False)
    scales={}
    started=monotonic()
    for job in dev_jobs():
        _,scene,frame,unit,_,_=job
        tag=scene.split("-")[1]
        if only and tag not in only:
            continue
        dest=OUT/"evaluate"/scene/f"f{frame:03d}"
        if (dest/"report.json").is_file():
            continue
        try:
            item,x,sensor,ref,valid,zones,cases,skip=metrics.area_data(job,PAIR)
            if scene not in scales:
                scales[scene]=scene_scale(scene)
            arms=conditions(x,item,ref["gt"].shape,scales[scene])
            # Resolve once explicitly for the frame, and the rendering helper
            # uses the same registered F2 v2 entry for every focal setting.
            background=resolve(unit,frame,version="v2")
            panel=frame==30 and tag in PANELS
            scores={};pictures={};signed_maps={};maps={};vectors={};aligned={};missing=[]
            clocks={}
            shared_fills={}
            for arm in ARMS:
                if arm not in arms:
                    missing.append(dict(arm=arm,reason="Second-pass cache unavailable"))
                    continue
                inputs,K=arms[arm]
                render_K=K.cpu().numpy()
                obs=dict(x,K=K[None])
                cache=shared_fills.setdefault(tuple(render_K.ravel()),{})
                prior=inputs["prior_depth"][0,DA3_SLOT].cpu().numpy()
                available=(inputs["prior_conf"][0,DA3_SLOT]>0).cpu().numpy() & np.isfinite(prior)&(prior>0)
                started_arm=monotonic()
                pred=None
                if arm in ARCHIVED:
                    old,archive=archived_case(scene,frame,arm)
                    z=e0_e1_depths(scene,frame,arm) if arm in ("E0","E1") else None
                    complete_panel=False
                    if panel and archive.is_file():
                        with np.load(archive) as images:
                            desired={f"{c['id']}/{k}" for c,_,_,_,_,_ in cases if c["fstop"]==1.4 for k in ("P","truth")}
                            partial={k:images[k] for k in desired if k in images}
                            pictures.update({f"{arm}/{k}":v for k,v in partial.items()})
                            complete_panel=desired<=partial.keys()
                    if z is None or (panel and not complete_panel):
                        pred=net(inputs,protect_residual=True,render_heads=False,return_features=True)
                        z=pred["depth1"][0].cpu().numpy()
                    if panel and not complete_panel:
                        vals,pics,_,errors=optics(pred,tear,unit,frame,obs,K,ref,zones,
                                                   [row for row in cases if row[0]["fstop"]==1.4],
                                                   modes=("P",),panel=True,score_intrinsics=sensor)
                        check_archive(vals,old["optical"])
                        pictures.update({f"{arm}/{k}":v for k,v in pics.items()})
                        missing.extend(dict(arm=arm,**v) for v in errors)
                    reported=case_foci(old["optical"])
                    for c,subject,_,_,_,_ in cases:
                        got=p2_focus(z,subject)
                        if c["id"] in reported and (got is None or abs(got-reported[c["id"]])>2e-5):
                            raise ValueError(f"Cached A focus mismatch {arm}/{scene}/f{frame:03d}")
                    result=old
                else:
                    pred=net(inputs,protect_residual=True,render_heads=False,return_features=True)
                    z=pred["depth1"][0].cpu().numpy()
                    vals,pics,zero,errors=optics(pred,tear,unit,frame,obs,K,ref,zones,cases,
                                                 panel=panel,fill_cache=cache,score_intrinsics=sensor)
                    result=dict(optical=vals,zero=zero,skips=errors)
                    pictures.update({f"{arm}/{k}":v for k,v in pics.items()})
                clocks[arm]=monotonic()-started_arm
                foci=case_foci(result["optical"])
                diagnostics,vec,pic=stage_cocs(prior,available,z,render_K,sensor,ref,valid,cases,foci)
                vectors.update({f"{arm}/{k}":v for k,v in vec.items()})
                if panel:
                    signed_maps.update({f"{arm}/{k}":v for k,v in pic.items()})
                if arm in BRANCHES:
                    aligned.update({f"{arm}/{k}":v for k,v in da3_alignment_values(scene,arm,item[2],render_K,sensor,ref,valid,cases).items()})
                if arm in FITTED:
                    maps.update({f"{arm}/A":z,f"{arm}/valid":available,
                                 f"{arm}/fx":np.asarray(float(K[0,0]))})
                scores[arm]=dict(**result,coc=diagnostics,
                                 renderer_fx=float(K[0,0]),fx_ratio=float(K[0,0])/float(sensor[0,0]))
                del pred
            save_npz(dest/"coc.npz",**vectors)
            if aligned:
                save_npz(dest/"DA3-alignment.npz",**aligned)
            if maps:
                save_npz(dest/"strength-inputs.npz",**maps)
            if pictures:
                save_npz(dest/"pictures.npz",**pictures)
            if signed_maps:
                save_npz(dest/"signed-errors.npz",**signed_maps)
            save_json(dest/"report.json",dict(scene=scene,frame=frame,F2=str(background.relative_to(ROOT)),
                      arms=scores,skips=skip+missing,seconds=clocks))
            print("DA3_CONDITION_EVAL",scene,frame,{a:len(v["optical"]) for a,v in scores.items()},
                  round(monotonic()-started,1),flush=True)
        except (OSError,RuntimeError,ValueError,KeyError) as e:
            if "mismatch" in str(e):
                raise
            save_json(dest/"skipped.json",dict(scene=scene,frame=frame,reason=repr(e)))
            print("DA3_CONDITION_EVAL_SKIP",scene,frame,repr(e),flush=True)
        finally:
            torch.cuda.empty_cache()
    if not list((OUT/"evaluate").glob("*/f*/report.json")):
        raise RuntimeError("No DA3 conditioning evaluation frame")


def frame_inputs(scene,frame):
    dest=OUT/"evaluate"/scene/f"f{frame:03d}"
    report=read(dest/"report.json")
    with np.load(dest/"strength-inputs.npz") as data:
        return report,{k:data[k] for k in data.files}


def common_valid(arrays,valid):
    mask=valid.copy()
    for arm in FITTED:
        z=arrays[f"{arm}/A"]
        mask &= arrays[f"{arm}/valid"] & np.isfinite(z) & (z>0)
    return mask


def fit_strength(scene,jobs):
    sums={a:dict(dot=0.,squared=0.,sampled=0,rows=[]) for a in FITTED}
    for job in jobs:
        frame=job[2]
        if frame not in (1,60):
            continue
        report,arrays=frame_inputs(scene,frame)
        _,_,sensor,ref,valid,_,cases,_=metrics.area_data(job,PAIR)
        overlap=common_valid(arrays,valid)
        foci={a:case_foci(report["arms"][a]["optical"]) for a in FITTED}
        for case,_,_,support,_,_ in cases:
            key=case["id"]
            stop=case["fstop"]
            if any(key not in f for f in foci.values()):
                continue
            mask=overlap&support
            count=int(mask.sum())
            if not count:
                continue
            truth=scalar_coc(ref["gt"],case["focus_m"],sensor,stop)[mask].astype(np.float64)
            for arm in FITTED:
                z=arrays[f"{arm}/A"]
                fx=float(arrays[f"{arm}/fx"])
                pred=scalar_coc(z,foci[arm][key],np.diag([fx,fx,1.]),stop)[mask].astype(np.float64)
                y=sums[arm]
                dot=float(np.dot(pred,truth))
                squared=float(np.dot(pred,pred))
                y["dot"]+=dot
                y["squared"]+=squared
                y["sampled"]+=count
                y["rows"].append(dict(case=key,count=count,dot=dot,squared=squared))
    for arm,y in sums.items():
        if y["squared"]<=1e-12:
            y.update(k=None,reason="Shared squared CoC denominator is at most 1e-12 px²")
        else:
            candidate=max(0.,y["dot"]/y["squared"])
            if not np.isfinite(candidate) or candidate<=0.:
                y.update(k=None,constrained_solution=candidate if np.isfinite(candidate) else None,
                         reason="The constrained fit did not produce a positive finite optical radius")
            else:
                y.update(k=candidate,reason=None)
    return sums


@torch.inference_mode()
def aperture(only=()):
    setup(10)
    net=frozen()
    tear=head().requires_grad_(False)
    scenes=defaultdict(list)
    for job in dev_jobs():
        scenes[job[1]].append(job)
    started=monotonic()
    logger=logging.getLogger("da3-strength")
    for scene,jobs in scenes.items():
        tag=scene.split("-")[1]
        if only and tag not in only:
            continue
        dest=OUT/"strength"/scene
        if (dest/"report.json").is_file():
            continue
        try:
            fitted=fit_strength(scene,jobs)
            job=next(j for j in jobs if j[2]==30)
            _,_,frame,unit,_,_=job
            report,arrays=frame_inputs(scene,frame)
            item,x,k,ref,valid,zones,cases,skip=metrics.area_data(job,PAIR)
            overlap=common_valid(arrays,valid)
            scale=read(OUT/"depth-swap"/f"{scene}.json")["scale"]
            arms=conditions(x,item,ref["gt"].shape,scale)
            rows={};pictures={};coc={}
            for arm in FITTED:
                gain=fitted[arm]["k"]
                if gain is None:
                    continue
                inputs,K=arms[arm]
                prior=report["arms"][arm]["optical"]
                focus=case_foci(prior)
                pred=net(inputs,protect_residual=True,render_heads=False,return_features=True)
                z=pred["depth1"][0].cpu().numpy()
                if not np.allclose(z,arrays[f"{arm}/A"],rtol=1e-6,atol=2e-6):
                    raise ValueError(f"Frozen A strength replay mismatch {arm}/{scene}")
                obs=dict(x,K=K[None])
                start=monotonic()
                scores,pics,zero,failed=optics(pred,tear,unit,frame,obs,K,ref,zones,cases,modes=("P",),
                                               panel=tag in PANELS,score_intrinsics=k,aperture_scale=gain)
                for row in scores:
                    match=next(v for v in prior if v["case"]==row["case"] and v["mode"]=="P")
                    if abs(row["对焦距离"]-match["对焦距离"])>2e-5 or any(
                        match["scores"][m]["pixels"]!=row["scores"][m]["pixels"] for m in match["scores"]):
                        raise ValueError(f"Aperture fitting focal/support mismatch {arm}/{scene}")
                rows[arm]=dict(optical=scores,zero=zero,skips=failed,seconds=monotonic()-start)
                pictures.update({f"{arm}/{key}":im for key,im in pics.items()})
                for case,_,_,support,_,_ in cases:
                    key=case["id"]
                    if key not in focus:
                        continue
                    mask=overlap&support
                    c=scalar_coc(z,focus[key],K.cpu().numpy(),case["fstop"])[mask]
                    gt=scalar_coc(ref["gt"],case["focus_m"],k,case["fstop"])[mask]
                    coc.update({f"{arm}/{key}/before":c,f"{arm}/{key}/after":gain*c,f"{arm}/{key}/truth":gt})
                del pred
            if pictures:
                save_npz(dest/"pictures.npz",**pictures)
            if coc:
                save_npz(dest/"held-CoC.npz",**coc)
            save_json(dest/"report.json",dict(scene=scene,fit_frames=[1,60],holdout_frame=30,fits=fitted,arms=rows,skips=skip))
            logger.info("DA3_STRENGTH %s %s %.1f",scene,{a:v["k"] for a,v in fitted.items()},monotonic()-started)
        except (OSError,RuntimeError,ValueError,KeyError) as e:
            if "mismatch" in str(e):
                raise
            save_json(dest/"skipped.json",dict(scene=scene,reason=repr(e)))
            logger.warning("DA3_STRENGTH_SKIP %s %r",scene,e)
        torch.cuda.empty_cache()
    save_json(OUT/"strength-receipt.json",dict(wall_seconds=monotonic()-started,
                                               peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                                               peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("evaluate","aperture"))
    parser.add_argument("--only",nargs="*")
    args=parser.parse_args()
    if args.action=="aperture":
        logging.basicConfig(level=logging.INFO,format="%(asctime)s %(message)s",
                            handlers=[logging.FileHandler(OUT/"strength.log"),logging.StreamHandler()])
    {"evaluate":evaluate,"aperture":aperture}[args.action](args.only)
