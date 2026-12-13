"""Rebuild F2 from the selected estimated cameras and cross both pose inputs."""
import argparse
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
import torch

import route3_v2data_prior_metrics as metrics
from route3_ovg_1b_optical_data import f2_lama_lookup, render_f2
from route3_ovg_1c import fit
from route3_ovg_r2_priors import MODEL, support_map
from route3_ovg_subpixel import save_json, save_npz
from route3_v2data_A_video import head
from route3_v2data_B_f2 import build_frame
from route3_v2data_B_inputs import calculate_depths, cameras, observation, observed_rgb, to_srgb8
from route3_v2data_f2_versions import checked_entry, entry_at, resolve
from route3_v2data_optics import _read_f2, read_f2
from route3_v2data_pose_condition import (ABLATION, AUDIT, OUT, PAIR, ROOT, THIN_FOCUS, TRAIN_FRAMES,
                                         cache_dir, dev_jobs, inputs_for, load_da3,
                                         optical_table, optics, quant, read)
from route3_v2data_thin_match_train import frozen, setup
from route3_upper_bound_evaluate import display
from src.aperture_renderer import GaussianScene, aperture_disk
from src.ovg_optics import raster

CACHE = OUT / "F2-estimated"
TARGETS=(1,30,60)
MIN_GAUGE_SUPPORT=2000
GAUGE_MAX_RATIO=1.1


def selected_condition():
    return read(OUT/"step0-summary.json")["proposed_estimated"]


def device_wait(required_gib, training_reserve_gib=1.5):
    """Reserve a GPU margin while the higher-priority thin-structure run is active."""
    import os
    import re
    import subprocess
    import time

    mib_per_gib=1024
    device=os.environ.get("CUDA_VISIBLE_DEVICES","0").split(",")[0]
    while True:
        free=int(subprocess.check_output(
            ["nvidia-smi","-i",device,"--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True).strip())
        rows=subprocess.check_output(
            ["nvidia-smi","-i",device,"--query-compute-apps=pid,used_memory","--format=csv,noheader,nounits"],text=True)
        trainers=[]
        for row in rows.splitlines():
            values=[v.strip() for v in row.split(",")]
            if len(values)!=2 or not all(v.isdigit() for v in values):
                continue
            pid,used=map(int,values)
            if pid==os.getpid():
                free+=used
                continue
            try:
                command=(Path("/proc")/str(pid)/"cmdline").read_bytes().decode(errors="replace").replace("\x00"," ")
            except OSError:
                continue
            if re.search(r"thin[^ ]*(train|follow)",command,re.I):
                trainers.append(pid)
        reserve=training_reserve_gib if trainers else .5
        if free>=(required_gib+reserve)*mib_per_gib:
            if trainers:
                time.sleep(2)
            return
        torch.cuda.empty_cache()
        print("POSE_WAIT_GPU",free,round(required_gib+reserve,1),trainers,flush=True)
        time.sleep(20)


def predicted_trajectory(unit, chosen):
    archive=load_da3(cache_dir(ABLATION,"B",unit.name)/"estimated.npz")
    ids=archive["indices"]
    if sorted(ids.tolist())!=list(range(len(TRAIN_FRAMES))):
        raise ValueError(f"Missing indices in {unit.name} estimated cameras")
    poses=archive["pose"][np.argsort(ids)].astype(np.float32).copy()
    factor=1. if chosen=="E1" else read(AUDIT/"blind-scales.json")[unit.name]["multiplier"]
    poses[:,:3,3]*=factor
    if not np.isfinite(poses).all() or not np.allclose(poses[:,3],(0,0,0,1)):
        raise ValueError(f"Invalid estimated camera coordinates for {unit.name}")
    return poses,factor


def priors():
    from route3_depthsplat_depth import network
    setup(12)
    cv2.setNumThreads(1)
    chosen=selected_condition()
    device_wait(8)
    net,_=network(ROOT.parent/"depthsplat-r13-20261117", ROOT.parent/"dinov2-depthsplat-r13",
                  ROOT/"models/DepthSplat"/MODEL)
    net=net.cuda().eval()
    units={job[1]:job[3] for job in dev_jobs()}
    begun=monotonic()
    for name,unit in units.items():
        folder=OUT/"estimated-priors"/name
        if all((folder/f"f{f:03d}.json").is_file() for f in TARGETS):
            continue
        device_wait(8)
        try:
            K,_=cameras(unit)
            poses,factor=predicted_trajectory(unit,chosen)
            matrices=np.repeat(K[None],len(poses),axis=0)
            photos=np.stack([to_srgb8(observed_rgb(unit,frame)) for frame in TRAIN_FRAMES])
            depth=calculate_depths(net,photos,matrices,poses)
            gauge=read(AUDIT/"audit.json")["scenes"][name]
            scale_fit=1/gauge["sim3_metric_scale"]*factor
            for frame in TARGETS:
                p=folder/f"f{frame:03d}.npz"
                if p.with_suffix(".json").is_file():
                    continue
                i=TRAIN_FRAMES.index(frame)
                support=support_map(depth,matrices,poses,i)
                valid=np.isfinite(depth[i])&(depth[i]>=.05)&(depth[i]<=200)&(support>=2)
                q=np.where(valid,np.minimum(support/7.,1.),0.)
                # Native SHARP and sensor RGB/intrinsics are independent of poses.
                original=observation(unit,frame,aligned=False)
                new=np.stack([original["depth"][0],np.where(valid,depth[i],0),np.zeros_like(depth[i])]).astype(np.float32)
                confidence=np.stack([original["confidence"][0],q,np.zeros_like(q)]).astype(np.float32)
                spec=read(unit/"scene-spec.json")
                mapped,alignment=fit(unit.name,frame,dict(depth=new,confidence=confidence),
                                      scene_seed=int(spec["seed"]),guard_affine=True)
                old=original["depth"][1]
                comparable=(q>=.6)&(original["confidence"][1]>=.6)&(old>0)&np.isfinite(old)
                ratios=new[1,comparable]/old[comparable]
                rate=quant(ratios)
                check=rate["n"]>=MIN_GAUGE_SUPPORT and 1/GAUGE_MAX_RATIO<=rate["p50"]<=GAUGE_MAX_RATIO
                axes=bool(np.allclose(poses[i,:3,:3].T @ poses[i,:3,:3],np.eye(3),atol=1e-4) and
                          np.linalg.det(poses[i,:3,:3])>0)
                # Both F2 clouds originate from the same sensor rays in their target camera frame.
                # Cross mixing also needs consistent global axial units as estimated by pose baseline
                # and by independently supported DepthSplat depths in the common target image.
                gauge_ok=bool(check and axes and 1/GAUGE_MAX_RATIO<=scale_fit<=GAUGE_MAX_RATIO)
                save_npz(p,depth=new.astype(np.float16),confidence=confidence.astype(np.float16),
                         aligned_sharp=mapped.astype(np.float16),K=K,pose=poses[i],support=support)
                save_json(p.with_suffix(".json"),dict(scene=name,frame=frame,selected=chosen,multiplier=factor,
                          camera_basis="target-local OpenCV sensor rays and same K",rotation_valid=axes,
                          estimated_over_given_depth=rate, estimated_over_given_translation_sim3=scale_fit,
                          P2_safe=gauge_ok,align=alignment))
            print("POSE_F2_PRIORS",name,round(monotonic()-begun,1),flush=True)
        except (OSError,RuntimeError,ValueError,KeyError) as e:
            save_json(folder/"skipped.json",dict(scene=name,reason=repr(e)))
            print("POSE_F2_PRIOR_SKIP",name,repr(e),flush=True)
        torch.cuda.empty_cache()
    if not list((OUT/"estimated-priors").glob("*/f*.json")):
        raise RuntimeError("No reconstructed DepthSplat prior")


def reconstruct():
    setup(12)
    begun=monotonic()
    chosen=selected_condition()
    for _,scene,frame,unit,_,_ in dev_jobs():
        dest=entry_at(CACHE,scene,frame)
        pose_receipt=dest/"pose-receipt.json"
        if pose_receipt.is_file():
            if read(pose_receipt)["selected"]!=chosen:
                raise ValueError("Cached F2 pose condition mismatch")
            continue
        device_wait(10.9,training_reserve_gib=1.)
        path=OUT/"estimated-priors"/scene/f"f{frame:03d}.npz"
        try:
            report=read(path.with_suffix(".json"))
            if report["selected"]!=chosen:
                raise ValueError("Estimated F2 prior condition mismatch")
            with np.load(path) as a:
                depth=a["depth"].astype(np.float32)
                depth[0]=a["aligned_sharp"]
                x=dict(depth=depth,confidence=a["confidence"].astype(np.float32),
                       K=a["K"],pose=a["pose"],rgb=observed_rgb(unit,frame))
            prior=resolve(unit,frame,version="v2")
            cases=read(prior/"manifest.json")["focus_aperture_cases"]
            receipt=build_frame(unit,frame,cases,CACHE,observed=x,alignment=report["align"],profile=True,
                                gpu_cap_gib=10.9)
            save_json(pose_receipt,dict(selected=chosen,multiplier=report["multiplier"],
                                      prior=str(path.relative_to(OUT)), guarded_affine=report["align"],
                                      camera="Estimated OpenCV relative poses, original sensor K",
                                      focus_aperture_cases=cases))
            print("POSE_F2_READY",scene,frame,round(monotonic()-begun,1),
                  round(receipt["seconds"],1),flush=True)
        except (OSError,RuntimeError,ValueError,KeyError) as e:
            if "condition mismatch" in str(e):
                raise
            save_json(OUT/"F2-skips"/scene/f"f{frame:03d}.json",dict(scene=scene,frame=frame,reason=repr(e)))
            print("POSE_F2_BUILD_SKIP",scene,frame,repr(e),flush=True)
    if not list(CACHE.glob("*/f*/manifest.json")):
        raise RuntimeError("No estimated F2 cache rebuilt")


class F2Source:
    def __init__(self, unit, frame, K, estimated, panels):
        if estimated:
            entry=checked_entry(entry_at(CACHE,unit.name,frame),unit,frame)
            if read(entry/"pose-receipt.json")["selected"]!=selected_condition():
                raise ValueError("Cached F2 pose condition mismatch")
            fields,cloud=_read_f2(entry,unit)
        else:
            entry=resolve(unit,frame,version="v2")
            fields,cloud=read_f2(entry,unit,version="v2")
        self.depth=fields["background_depth"]
        self.lama=fields["fill_rgb_linear"]
        self.unit=unit
        self.frame=frame
        self.K=K
        self.size=(512,512)
        self.scene=GaussianScene(**{k:v.to(K.device) for k,v in cloud.items()})
        raw=np.load(entry/"source.npz") if (entry/"source.npz").is_file() else None
        try:
            self.mask=raw["fill_mask"] if raw is not None and "fill_mask" in raw else None
        finally:
            if raw is not None:
                raw.close()
        self.panels=panels
        self.profiles={}

    def sample(self,focus,rays,receiver):
        if receiver is None:
            return render_f2(self.scene,self.depth,self.lama,self.K,focus,rays,self.size)
        key=(float(focus),float(rays.square().sum(1).max()),len(rays))
        if key in self.profiles:
            v=self.profiles[key]
            return render_f2(self.scene,self.depth,self.lama,self.K,focus,rays,self.size) if receiver=="rgb" else v
        fill=f2_lama_lookup(self.depth,self.lama,self.K,focus,rays,self.size)
        # Channel 4 tags the back SHARP layer while preserving the canonical RGB
        # composition. LaMa has zero weight in this tag channel.
        color=self.scene.colors
        marker=(self.scene.source_frames>0).to(color.dtype)[:,None]
        tagged=replace(self.scene,colors=torch.cat((color,marker),dim=1))
        parts=[];alpha_sum=0;hit_sum=0;back_sum=0;back_hits=0;rgb_sum=0
        for xy,bg in zip(rays.split(4),fill.split(4),strict=True):
            extended=torch.cat((bg,torch.zeros_like(bg[...,:1])),dim=-1)
            rg,alpha=raster(tagged,self.K,focus,xy,*self.size,extended,return_alpha=True)
            alpha_sum+=alpha.sum(0);hit_sum+=(alpha>=.5).sum(0)
            back_sum+=rg[...,3].sum(0);back_hits+=(rg[...,3]>.001).sum(0)
            if self.panels:
                rgb_sum+=rg[...,:3].sum(0)
            if receiver=="rgb":
                parts.append(rg[...,:3].contiguous())
        n=len(rays)
        profile=dict(rays=n,alpha=(alpha_sum/n).cpu().numpy(),hit=hit_sum.cpu().numpy(),
                     back=(back_sum/n).cpu().numpy(),back_hits=back_hits.cpu().numpy())
        if self.panels:
            profile["f2_rgb"]=display((rgb_sum/n).cpu().numpy())
        self.profiles[key]=profile
        return torch.cat(parts) if receiver=="rgb" else profile

    def render(self,focus,rays):
        if len(rays)==1:
            return self.sample(focus,rays,None)
        return self.sample(focus,rays,"rgb")

    def coverage(self,rows,cases,images,arm):
        lookup={c["id"]:(support,subject) for c,subject,_,support,region,_ in cases if region=="far_recoverable"}
        stats=[]
        for row in rows:
            if row["case"] not in lookup:
                continue
            mask,_=lookup[row["case"]]
            n=int(mask.sum())
            if not n:
                continue
            focus=row["对焦距离"]
            offsets=aperture_disk(64,.05/(2*row["stop"]),device=self.K.device,dtype=self.K.dtype)
            profile=self.sample(focus,offsets,"coverage")
            support=n*profile["rays"]
            figure=row["case"]+"/"+row["mode"]
            stats.append(dict(case=row["case"],mode=row["mode"],stop=row["stop"],pixels=n,rays=support,
                              alpha_sum=float(profile["alpha"][mask].sum(dtype=np.float64))*profile["rays"],
                              alpha_ge_half_rays=int(profile["hit"][mask].sum()),
                              back_weight_sum=float(profile["back"][mask].sum(dtype=np.float64))*profile["rays"],
                              back_effective_rays=int(profile["back_hits"][mask].sum()),
                              lama_mask_pixels=int(self.mask[mask].sum()) if self.mask is not None else None))
            if self.panels and row["stop"]==1.4:
                images[f"{arm}/F2/{figure}"]=profile["f2_rgb"]
                images[f"{arm}/alpha/{figure}"]=profile["alpha"]
                images[f"{arm}/back/{figure}"]=profile["back"]
        return stats


def cross_arm_decision():
    rows=[read(p) for p in sorted((OUT/"estimated-priors").glob("*/f*.json"))]
    p2=bool(len(rows)==45 and all(row["P2_safe"] for row in rows))
    result=dict(render_P2=p2, checked_frames=len(rows),
                criterion="OpenCV target camera and identical sensor K by construction, at least 2000 shared high-support DepthSplat pixels, both the axial-depth median ratio and the Sim3 baseline-ratio in [1/1.1,1.1] across all frames.",
                limits=[1/GAUGE_MAX_RATIO,GAUGE_MAX_RATIO], minimum_shared=MIN_GAUGE_SUPPORT,
                unsafe=[dict(scene=r["scene"],frame=r["frame"],**{k:r[k] for k in (
                            "rotation_valid","estimated_over_given_depth","estimated_over_given_translation_sim3")}) for r in rows if not r["P2_safe"]])
    save_json(OUT/"step1-coordinate-check.json",result)
    return result


@torch.inference_mode()
def evaluate():
    setup(14)
    begun=monotonic()
    chosen=selected_condition()
    check=cross_arm_decision()
    include=check["render_P2"]
    net=frozen()
    tear=head()
    blind=read(AUDIT/"blind-scales.json")
    for job in dev_jobs():
        _,scene,frame,unit,_,_=job
        dest=OUT/"step1"/scene/f"f{frame:03d}"
        if (dest/"report.json").is_file():
            continue
        device_wait(5.5)
        try:
            item,x,k,ref,_,zones,cases,skips=metrics.area_data(job,PAIR)
            original=OUT/"step0"/scene/f"f{frame:03d}"
            baseline=read(original/"report.json")
            images={}
            panels=scene.split("-")[1] in THIN_FOCUS and frame==30
            if panels:
                with np.load(original/"pictures.npz") as d:
                    selected={"E0":"P0",chosen:"P1"}
                    for key in d.files:
                        arm,_,label=key.partition("/")
                        if arm in selected:
                            images[selected[arm]+"/"+label]=d[key]
            K=x["K"].new_tensor(k)
            originals=F2Source(unit,frame,K,False,panels)
            computed=F2Source(unit,frame,K,True,panels)
            parity=OUT/"F2-tagged-replay.json"
            if not parity.is_file():
                focus=next(r[5] for r in cases if r[4]=="far_recoverable")
                offsets=aperture_disk(2,.05/2.8,device=K.device,dtype=K.dtype)
                deltas={}
                for name,reader in (("given",originals),("estimated",computed)):
                    canonical=reader.sample(focus,offsets,None)
                    tagged=reader.render(focus,offsets)
                    deltas[name]=float((canonical-tagged).abs().max())
                if max(deltas.values())>5e-6:
                    raise ValueError(f"F2 tagged RGB replay mismatch: {deltas}")
                save_json(parity,dict(scene=scene,frame=frame,maximum_absolute_rgb=deltas))
            inputs=inputs_for(x,item,blind[scene]["multiplier"])
            rows={a:baseline["arms"][b] for a,b in (("P0","E0"),("P1",chosen))}
            for arm,which in (("P3",chosen),("P2","E0")):
                if arm=="P2" and not include:
                    continue
                pred=net(inputs[which],protect_residual=True,render_heads=False,return_features=True)
                vals,pics,zero,failed=optics(pred,tear,unit,frame,x,K,ref,zones,cases,panel=panels,
                                             background_at=computed.render)
                rows[arm]=dict(optical=vals,zero=zero,skips=failed)
                images.update({f"{arm}/{k}":v for k,v in pics.items()})
                del pred
            for arm,r in rows.items():
                source=originals if arm in {"P0","P1"} else computed
                r["coverage"]=source.coverage(r["optical"],cases,images,arm)
            if images:
                save_npz(dest/"pictures.npz",**images)
            save_json(dest/"report.json",dict(scene=scene,frame=frame,arms=rows,support_skips=skips))
            print("POSE_STEP1",scene,frame,{a:len(r["optical"]) for a,r in rows.items()},
                  round(monotonic()-begun,1),flush=True)
        except (OSError,RuntimeError,ValueError,KeyError) as e:
            if "mismatch" in str(e):
                raise
            save_json(dest/"skipped.json",dict(scene=scene,frame=frame,reason=repr(e)))
            print("POSE_STEP1_SKIP",scene,frame,repr(e),flush=True)
        finally:
            torch.cuda.empty_cache()


def coverage_summary(frames):
    result={}
    for arm in ("P0","P1","P2","P3"):
        grouped=defaultdict(list)
        for row in frames:
            for coverage in row["arms"].get(arm,{}).get("coverage",[]):
                key=f"{coverage['mode']}/f{coverage['stop']:g}"
                grouped["all",key].append(coverage)
                grouped[row["scene"],key].append(coverage)
        if not grouped:
            continue
        result[arm]={}
        for (scene,key),values in grouped.items():
            rays=sum(v["rays"] for v in values)
            pixels=sum(v["pixels"] for v in values)
            lama=[v for v in values if v["lama_mask_pixels"] is not None]
            pooled=dict(rays=rays,pixels=pixels,mean_A_color_alpha=sum(v["alpha_sum"] for v in values)/rays,
                        A_color_ray_coverage=sum(v["alpha_ge_half_rays"] for v in values)/rays,
                        mean_back_layer_weight=sum(v["back_weight_sum"] for v in values)/rays,
                        back_layer_ray_coverage=sum(v["back_effective_rays"] for v in values)/rays,
                        LaMa_mask_fraction=sum(v["lama_mask_pixels"] for v in lama)/sum(v["pixels"] for v in lama) if lama else None,
                        LaMa_mask_pixels_audited=sum(v["pixels"] for v in lama))
            result[arm].setdefault(scene,{})[key]=pooled
    return result


def coverage_changes(frames):
    result={}
    features=("alpha_sum","alpha_ge_half_rays","back_weight_sum","back_effective_rays")
    for new,base in (("P3","P1"),("P3","P0"),("P2","P0")):
        buckets=defaultdict(list)
        for r in frames:
            x=r["arms"].get(new,{}).get("coverage",[])
            y={(p["case"],p["mode"]):p for p in r["arms"].get(base,{}).get("coverage",[])}
            for a in x:
                b=y.get((a["case"],a["mode"]))
                if b is None:
                    continue
                if a["rays"]!=b["rays"] or a["pixels"]!=b["pixels"]:
                    raise ValueError(f"F2 coverage denominator mismatch: {r['scene']} {a['case']}")
                cell=f"{a['mode']}/f{a['stop']:g}"
                buckets["all",cell].append((a,b))
                buckets[r["scene"],cell].append((a,b))
        if not buckets:
            continue
        group={}
        for (scope,cell),pairs in buckets.items():
            count=sum(a["rays"] for a,b in pairs)
            metrics={key:sum(a[key]-b[key] for a,b in pairs)/count for key in features}
            group.setdefault(scope,{})[cell]=dict(rays=count,cases=len(pairs),delta=metrics)
        result[f"{new}-{base}"]=group
    return result


def summarize():
    rows=[read(p) for p in sorted((OUT/"step1").glob("*/f*/report.json"))]
    if not rows:
        raise RuntimeError("No viable step 1 frames")
    byarm=defaultdict(lambda:defaultdict(list))
    skips=[]
    for row in rows:
        skips.extend(dict(scene=row["scene"],frame=row["frame"],**e) for e in row["support_skips"])
        for arm,r in row["arms"].items():
            byarm[arm][row["scene"]].extend(r["optical"])
            skips.extend(dict(scene=row["scene"],frame=row["frame"],arm=arm,**e) for e in r["skips"])
    for pattern in ("step1/*/f*/skipped.json","F2-skips/*/*.json","estimated-priors/*/skipped.json"):
        skips.extend(read(p) for p in OUT.glob(pattern))
    shared_focus=[]
    for r in rows:
        base={(v["case"],v["mode"]):v["对焦距离"] for v in r["arms"]["P1"]["optical"]}
        shared_focus.extend(abs(v["对焦距离"]-base[v["case"],v["mode"]])
                            for v in r["arms"]["P3"]["optical"] if (v["case"],v["mode"]) in base)
    max_focus_difference=max(shared_focus,default=None)
    if max_focus_difference is None or max_focus_difference>1e-6:
        raise ValueError(f"P1/P3 focus mismatch: {max_focus_difference}")
    rebuilt=defaultdict(lambda:dict(frames=0,affine_accepted=0))
    for p in CACHE.glob("*/f*/pose-receipt.json"):
        r=read(p)
        scene=rebuilt[p.parent.parent.name]
        scene["frames"]+=1
        scene["affine_accepted"]+=int(r["guarded_affine"]["accepted"])
    result=dict(scored_frames=len(rows),estimated=selected_condition(),coordinate_check=read(OUT/"step1-coordinate-check.json"),
                built_F2=sum(r["frames"] for r in rebuilt.values()),rebuild_by_scene=dict(rebuilt),
                P1_P3_max_focus_difference_m=max_focus_difference,
                renderer_RGB_replay=read(OUT/"F2-tagged-replay.json"),
                optical=optical_table(byarm,(("P1","P0"),("P2","P0"),("P3","P0"),("P3","P1"),("P3","P2"))),
                coverage=coverage_summary(rows),coverage_changes=coverage_changes(rows),skips=skips)
    save_json(OUT/"step1-summary.json",result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("priors","reconstruct","evaluate","summary"))
    a=p.parse_args()
    {"priors":priors,"reconstruct":reconstruct,"evaluate":evaluate,"summary":summarize}[a.action]()
