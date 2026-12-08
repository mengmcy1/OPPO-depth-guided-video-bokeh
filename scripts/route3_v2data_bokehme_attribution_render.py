"""Render the preregistered BokehMe attribution arms on the identical cases."""
import argparse
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
import torch

import route3_v2data_E0_rerender as replay
import route3_v2data_E0_v4_optics as optics
import route3_v2data_stage1_visualize as gallery
from route3_ovg_1b_optical_data import render_f2
from route3_v2data_bokeh_dev15 import OUR, arrays, configure_gpu, output_frame, packets, read, write
from route3_v2data_bokehme_attribution import (
    ARCHIVE, BASELINE, FOUR, OUT, bokeh_rgb, cached_case, reference_labels,
)
from route3_v2data_bokehme_cards import adapter, bokeh, color_difference, delta_layers
from route3_v2data_B_inputs import library_unit_paths
from route3_v2data_E0_evaluate import EInputs
from route3_v2data_module2_labels import CACHE as TEAR_LABELS
from route3_v2data_optics import f2_entry, read_f2
from route3_v2data_stage2_eval import f2_for, oracle_hidden, peeled_truth
from route3_v2data_stage2_train import STAGE1
from src.aperture_renderer import GaussianScene, aperture_disk
from src.c1_bokehme import region_sse
from src.layered_aperture import pixel_layer
from src.ovg_optics import raster


def nearest_map(depth, mask):
    if not mask.any():
        return depth
    idx=distance_transform_edt(~mask,return_distances=False,return_indices=True)
    return depth[idx[0],idx[1]]


def area_setup(unit,frame,ref,src,depth,K):
    labels=unit/"labels"
    with np.load(labels/f"f{frame:03d}-pinhole.npz") as a:
        alpha=a["alpha"].astype(np.float32)
        known=a["valid_alpha"]
    with np.load(labels/f"f{frame:03d}-colors.npz") as colors:
        fg=colors["foreground_rgb"].astype(np.float32)
        bg=colors["complementary_background_rgb"].astype(np.float32)
        known=known & colors["compositing_valid"] & colors["foreground_valid"] & colors["background_valid"]
        known &= ~colors["saturated_boundary_invalid"]
    depth_np=depth.cpu().numpy()
    eligible=ref["valid"] & np.isfinite(depth_np) & (depth_np>0)
    foreground=np.isin(ref["object_id"],ref["foreground"])
    pure=eligible&(alpha>=.999)
    front=nearest_map(depth_np,pure&foreground)
    back=nearest_map(depth_np,pure&~foreground)
    neighborhood=np.ones((7,7),np.uint8)
    contour=(cv2.dilate(foreground.astype(np.uint8),neighborhood)>0) & (cv2.dilate((~foreground).astype(np.uint8),neighborhood)>0)
    mixed=eligible & known & (alpha>0) & (alpha<1)
    supported=mixed & contour
    mask=supported & (back>front)
    metadata=dict(good_gt_mixture_pixels=int(mixed.sum()),contour_mixture_pixels=int(supported.sum()),
                  different_ordered_v2_sides=int(mask.sum()))
    raw=alpha[...,None]*fg+(1-alpha[...,None])*bg
    # Give both GT colors the same additive offset from the measured pinhole.
    # Their contrast remains F-B and the exact area sum is the measured RGB.
    offset=src.cpu().numpy()-raw
    front_rgb,back_rgb=fg+offset,bg+offset
    mask &= (front_rgb>=0).all(-1)&(front_rgb<=1).all(-1)&(back_rgb>=0).all(-1)&(back_rgb<=1).all(-1)
    split_pixels=int(mask.sum())
    if not split_pixels:
        return None,dict(pixels=0,**metadata)
    residual=alpha[...,None]*(1-alpha[...,None])*(fg-bg)
    pair=delta_layers(K.new_tensor(residual),K.new_tensor(front),K.new_tensor(back),
                      torch.as_tensor(mask,device=K.device),K)
    err=np.abs(offset[mask]).mean(-1)
    return pair,dict(pixels=split_pixels,**metadata,raw_gt_mix_error_p50=float(np.median(err)),raw_gt_mix_error_p95=float(np.quantile(err,.95)))


def replaced_f2(unit,frame,K,focus,rays,peeled,ref):
    g,rgb,valid=peeled
    extra=valid & ref["valid"] & (g["object_id"]!=ref["object_id"]) & (g["depth_axial_m"]>ref["gt"]+1e-4)
    fields,params=read_f2(f2_entry(unit,frame,STAGE1/"development-F2"),unit, version="v1")
    fill=fields["fill_rgb_linear"].copy()
    hw=fill.shape[:2]
    extra=cv2.resize(extra.astype(np.uint8),hw[::-1],interpolation=cv2.INTER_NEAREST).astype(bool)
    truth=cv2.resize(rgb,hw[::-1],interpolation=cv2.INTER_AREA)
    fill[extra]=truth[extra]
    cloud=GaussianScene(**{k:v.to(K.device) for k,v in params.items()})
    return render_f2(cloud,fields["background_depth"],fill,K,focus,rays,(512,512)),int(extra.sum())


def area_rgb(layer,scene,K,focus,rays,fill):
    sums=[]
    for r,b in zip(rays.split(4),fill.split(4),strict=True):
        base=raster(scene,K,focus,r,512,512,b)
        added=color_difference(layer,K,focus,r)
        sums.append((base+added).clamp(0,1).sum(0))
    return gallery.display((sum(sums)/len(rays)).cpu().numpy())


def query_set(views,memory,frame,z,K,cases):
    bands={case["id"]:optics.base.optical_band(z.cpu().numpy(),K,case["gt_focus"],case["fstop"]) for case in cases}
    return (optics.base.FrameQueries(views,optics.base.pack_frame(views,frame,z.cpu().numpy(),list(bands.values()),memory)),bands)


def pupil(K,stop,scale=1.):
    return aperture_disk(64,scale*.05/(2*stop),device=K.device,dtype=K.dtype)


def regression(output,scene,frame,case):
    key=case["id"]
    if frame==30 and scene.split("-")[1] in FOUR and key=="f030-focus1-N1.4":
        with np.load(ARCHIVE/scene/"f030.npz") as a:
            return a["P/F2"].astype(np.float32)
    return None


@torch.inference_mode()
def render_frame(output,scene,frame,unit,cases,prepared):
    model,tear,net,inputs,controller,support,views,memory=prepared
    destination=output/"frames"/scene/f"f{frame:03d}"
    if destination.with_suffix(".json").is_file():
        return
    x,_=optics.base.sample(("B",scene,optics.base.ovg.TRAIN_FRAMES.index(frame)))
    K=x["K"][0]
    K_np=K.cpu().numpy()
    rgb=x["rgb"][0].permute(1,2,0)
    rgb_display=gallery.display(rgb.cpu().numpy())
    ref=reference_labels(unit,frame)
    clean,depth,_=optics.build_visible(model,tear,inputs.native(scene,frame),x)
    depth_np=depth.cpu().numpy()
    gt_np=np.where(ref["valid"]&(ref["gt"]>0),ref["gt"],1e4).astype(np.float32)
    gt=K.new_tensor(gt_np)
    absolute=pixel_layer(rgb,gt,K,torch.eye(4,device=K.device))
    peeled=peeled_truth(unit,scene,frame)
    store,bands=query_set(views,memory,frame,gt,K,cases)
    label_file=TEAR_LABELS/scene/f"f{frame:03d}.npz"
    surface=None
    if label_file.is_file():
        with np.load(label_file) as a:
            labels=a["status"]!=0
        surface,_=replay.make_visible(rgb,depth,K,labels.astype(np.int8))
    color,area_meta=area_setup(unit,frame,ref,rgb,depth,K) if support["area"] else (None,dict(pixels=0))
    figures,rows,skips={},[],[]
    center=K.new_zeros(1,2)
    anchor=raster(clean,K,1.4,center,512,512)[0]
    baseline_zero=gallery.display(anchor.cpu().numpy())
    mask_full=np.ones((512,512),bool)
    area_zero=baseline_zero if color is None else gallery.display((anchor+color_difference(color,K,1.4,center)[0]).cpu().numpy())
    image_f2=output_frame(BASELINE,OUR,scene,frame).with_suffix(".npz")
    with np.load(image_f2) as archived:
        for case in cases:
            case_start=monotonic()
            key=case["id"]
            decision=support["alignment"]
            own,gt_focus,stop=case["our_focus"],case["gt_focus"],case["fstop"]
            rays=pupil(K,stop)
            images={}
            zero={"F2":region_sse(baseline_zero,rgb_display,mask_full)}
            def run(label,call):
                try:
                    result=call()
                    if result.shape!=(512,512,3) or not np.isfinite(result).all():
                        raise ValueError("Invalid linear/display transport image")
                    images[label]=result
                except (ValueError, KeyError, RuntimeError, OSError, FloatingPointError, AssertionError) as error:
                    skips.append(dict(case=key,arm=label,reason=str(error)))
                    torch.cuda.empty_cache()
            try:
                fill=f2_for(unit,None,frame,x,own,rays, version="v1")
                cached=regression(output,scene,frame,case)
                run("F2", lambda:optics.render(clean,None,K,own,rays,fill)[0] if cached is None else cached)
                run("Query",lambda:archived[f"{key}/P"])
                run("BokehMe",lambda:bokeh_rgb(scene,frame,key))
                if support["area"]:
                    run("edge_a",lambda:area_rgb(color,clean,K,own,rays,fill) if color is not None else images["F2"])
                    zero["edge_a"]=region_sse(area_zero,rgb_display,mask_full)
                if surface is not None:
                    run("edge_c",lambda:optics.render(surface,None,K,own,rays,fill)[0])
                    surface_zero=raster(surface,K,own,center,512,512)[0]
                    zero["edge_c"]=region_sse(gallery.display(surface_zero.cpu().numpy()),rgb_display,mask_full)
                else:
                    skips.append(dict(case=key,arm="edge_c",reason="GT midpoint tear labels missing"))
                for arm in ("edge_b","edge_d"):
                    # At zero aperture the radius and fill are rendered independently below.
                    if arm=="edge_b" and decision!="Route3_add_factor":
                        zero[arm]=zero["F2"]
                if decision=="Route3_add_factor":
                    scaled=pupil(K,stop,own/(own-.05))
                    run("edge_b",lambda:optics.render(clean,None,K,own,scaled,f2_for(unit,None,frame,x,own,scaled, version="v1"))[0])
                    zero["edge_b"]=zero["F2"]
                elif decision=="BokehMe_remove_factor":
                    run("bokeh_aligned",lambda:bokeh(controller,rgb_display,depth_np,K_np,own,stop,aligned=True))
                d_fill,d_support=replaced_f2(unit,frame,K,own,rays,peeled,ref)
                run("edge_d",lambda:optics.render(clean,None,K,own,rays,d_fill)[0])
                f0=f2_for(unit,None,frame,x,own,center, version="v1")
                d0,_=replaced_f2(unit,frame,K,own,center,peeled,ref)
                zero["F2"]=region_sse(gallery.display(raster(clean,K,own,center,512,512,f0)[0].cpu().numpy()),rgb_display,mask_full)
                if color is not None:
                    zero["edge_a"]=region_sse(area_rgb(color,clean,K,own,center,f0),rgb_display,mask_full)
                elif support["area"]:
                    zero["edge_a"]=zero["F2"]
                if surface is not None:
                    zc=raster(surface,K,own,center,512,512,f0)[0]
                    zero["edge_c"]=region_sse(gallery.display(zc.cpu().numpy()),rgb_display,mask_full)
                if decision=="Route3_add_factor":
                    zero["edge_b"]=zero["F2"]
                zd=raster(clean,K,own,center,512,512,d0)[0]
                zero["edge_d"]=region_sse(gallery.display(zd.cpu().numpy()),rgb_display,mask_full)
                del fill,d_fill,f0,d0
                gt_fill=f2_for(unit,None,frame,x,gt_focus,rays, version="v1")
                run("GT_BokehMe",lambda:bokeh(controller,rgb_display,gt_np,K_np,gt_focus,stop))
                run("GT_F2",lambda:optics.render(absolute,None,K,gt_focus,rays,gt_fill)[0])
                hidden,placement=oracle_hidden(peeled,ref,gt,K,gt_focus,stop)
                run("GT_peeled",lambda:optics.render(absolute,hidden,K,gt_focus,rays,gt_fill)[0])
                used = store.active("native",gt_focus,stop)
                query=optics.base.hidden_cloud(net,store,dict(frame=frame,input="native",
                    case=dict(case,focus_m=gt_focus)),K,gt,bands[key],indices=used,placement_depth=gt)
                run("GT_Query",lambda:optics.render(absolute,query,K,gt_focus,rays,gt_fill)[0])
                if support["native"]:
                    run("GT_BokehMe_512",lambda:bokeh(controller,rgb_display,gt_np,K_np,gt_focus,stop,native=True))
                    run("bokeh_native_512",lambda:bokeh(controller,rgb_display,depth_np,K_np,own,stop,native=True))
                if decision=="BokehMe_remove_factor":
                    run("GT_BokehMe_aligned",lambda:bokeh(controller,rgb_display,gt_np,K_np,gt_focus,stop,aligned=True))
                elif decision=="Route3_add_factor":
                    scale=gt_focus/(gt_focus-.05)
                    aligned=pupil(K,stop,scale)
                    run("GT_Route3_aligned",lambda:optics.render(absolute,None,K,gt_focus,aligned,
                                                                  f2_for(unit,None,frame,x,gt_focus,aligned, version="v1"))[0])
                rows.append(dict(case=key,focus_index=case["focus_index"],fstop=stop,P_m=own,G_m=gt_focus,
                    available=list(images),F2_source="E-Query fp16 archive" if cached is not None else "new fixed-v2 render",
                    query_source="camfix-matched baseline prediction cache",GT_pairs=["P","G"],GT_rendered_once=True,
                    real_query_centers=len(used),peeled_placement=placement,zero=zero,area=area_meta,
                    clean_fill_replaced_pixels=d_support,wall_seconds=monotonic()-case_start))
                del hidden,query,gt_fill
            except (ValueError, KeyError, RuntimeError, OSError, FloatingPointError, AssertionError) as error:
                skips.append(dict(case=key,arm="frame-case",reason=str(error),retained=list(images)))
                torch.cuda.empty_cache()
            for label,value in images.items():
                figures[f"{key}/{label}"]=value
    arrays(destination.with_suffix(".npz"),**figures)
    write(destination.with_suffix(".json"),dict(scene=scene,frame=frame,rows=rows,skips=skips))
    print("ATTRIBUTION_FRAME",scene,frame,"cases",len(rows),"skips",len(skips),"peak_GiB",
          torch.cuda.max_memory_reserved()/2**30,flush=True)


def run(output,only):
    configure_gpu(8)
    started=monotonic()
    q=read(output/"cards/qualification.json")
    support=dict(alignment=q["projection_alignment"],native=q["native512_supported"],area=all(a["passed"] for a in q["zero_area"]))
    controller=adapter()
    net=optics.query_net()
    model,tear,geometry_sha=optics.checkpoint("v2",4000,stitch=True)
    inputs=EInputs(optics.v3.MODE)
    units={p.name:p for p in library_unit_paths("dev")}
    scene_prev=None
    review=[]
    cv2.setNumThreads(1)
    for scene,frame,_,meta in packets(BASELINE):
        if only and f"{scene.split('-')[1]}/{frame}" not in only:
            continue
        try:
            unit=units[scene]
            if scene!=scene_prev:
                views,memory=optics.base.gallery.scene_views(dict(unit=unit))
                scene_prev=scene
            render_frame(output,scene,frame,unit,meta["cases"],(model,tear,net,inputs,controller,support,views,memory))
        except (ValueError, KeyError, RuntimeError, OSError, FloatingPointError, AssertionError) as error:
            review.append(dict(scene=scene,frame=frame,reason=str(error)))
            print("ATTRIBUTION_SKIP_FRAME",scene,frame,str(error),flush=True)
            torch.cuda.empty_cache()
    write(output/("render-qualification.json" if only else "render.json"),
          dict(geometry_sha256=geometry_sha,arms=support,skips=review,wall_seconds=monotonic()-started,
               peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))


@torch.inference_mode()
def area_only(output,only):
    configure_gpu(8)
    start=monotonic()
    q=read(output/"cards/qualification.json")
    if not q["zero_area"] or not all(a["passed"] for a in q["zero_area"]):
        raise ValueError("The area-transport pinhole card must pass before development rendering")
    model,tear,geometry_sha=optics.checkpoint("v2",4000,stitch=True)
    inputs=EInputs(optics.v3.MODE)
    units={p.name:p for p in library_unit_paths("dev")}
    failures=[]
    for scene,frame,_,meta in packets(BASELINE):
        if only and f"{scene.split('-')[1]}/{frame}" not in only:
            continue
        dest=output/"area-frames"/scene/f"f{frame:03d}"
        if dest.with_suffix(".json").is_file():
            continue
        try:
            unit=units[scene]
            x,_=optics.base.sample(("B",scene,optics.base.ovg.TRAIN_FRAMES.index(frame)))
            K=x["K"][0]
            rgb=x["rgb"][0].permute(1,2,0)
            clean,depth,_=optics.build_visible(model,tear,inputs.native(scene,frame),x)
            src=reference_labels(unit,frame)
            correction,stats=area_setup(unit,frame,src,rgb,depth,K)
            pictures={}
            center=K.new_zeros(1,2)
            if correction is not None:
                for case in meta["cases"]:
                    rays=pupil(K,case["fstop"])
                    own=case["our_focus"]
                    fill=f2_for(unit,None,frame,x,own,rays, version="v1")
                    pictures[case["id"]]=area_rgb(correction,clean,K,own,rays,fill)
            f0=f2_for(unit,None,frame,x,1.4,center, version="v1")
            origin=gallery.display(raster(clean,K,1.4,center,512,512,f0)[0].cpu().numpy())
            alternate=area_rgb(correction,clean,K,1.4,center,f0) if correction is not None else origin
            pinhole=gallery.display(rgb.cpu().numpy())
            mask=np.ones((512,512),bool)
            zero=dict(F2=region_sse(origin,pinhole,mask),edge_a=region_sse(alternate,pinhole,mask))
            arrays(dest.with_suffix(".npz"),**pictures)
            write(dest.with_suffix(".json"),dict(area=stats,zero=zero))
            print("ATTRIBUTION_AREA",scene,frame,stats,flush=True)
        except (ValueError, KeyError, OSError, RuntimeError, FloatingPointError, AssertionError) as error:
            failures.append(dict(scene=scene,frame=frame,reason=str(error)))
            print("ATTRIBUTION_AREA_SKIP",scene,frame,str(error),flush=True)
            torch.cuda.empty_cache()
    write(output/"area-render.json",dict(geometry_sha256=geometry_sha,failures=failures,
        peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,wall_seconds=monotonic()-start))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("--only",nargs="*",default=[])
    parser.add_argument("--area-only",action="store_true")
    args=parser.parse_args()
    (area_only if args.area_only else run)(args.output,args.only)
