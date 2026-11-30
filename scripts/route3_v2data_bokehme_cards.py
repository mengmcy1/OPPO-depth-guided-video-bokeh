"""Qualify aperture control and pinhole preservation on matched optical cards."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from route3_ovg_1b_cards import camera_rays
from route3_ovg_r2_cards import cast
from route3_v2data_bokehme_attribution import OUT
from route3_v2data_bokeh_dev15 import ROOT, arrays, central_square, configure_gpu, model_canvas, q8, read, write
from route3_v2data_ffgs import aperture_disk
from src.baselines.bokehme import predict, setup
from src.c1_bokehme import region_sse
from src.layered_aperture import pixel_layer
from src.ovg_optics import raster
from src.synthetic.common import srgb_to_linear
import route3_v2data_stage1_visualize as gallery


def plan(output):
    archive=ROOT/"outputs/route3-ovg-1b-2026-11-18-01/P1/card-audit/spec.json"
    straight=read(archive)
    narrow=next(p for p in sorted((ROOT/"outputs/route3-ovg-1a-r2-2026-11-18-01/C/windows").glob("*/manifest.json"))
                if read(p).get("family")=="narrow")
    thin=read(narrow)
    colors=[p["color"] for p in straight["planes"]]
    specs=[dict(name="straight",source=str(archive.relative_to(ROOT)),origin=[0.,0.,0.],
                rectangles=[p["rectangle"] for p in straight["planes"]],colors=colors),
           dict(name="thin",source=str(narrow.relative_to(ROOT)),origin=np.asarray(thin["rows"][3]["c2w"])[:3,3].tolist(),
                rectangles=thin["rectangles"],colors=colors,source_frame=3)]
    for spec in specs:
        z_front,z_back=(spec["rectangles"][i][0]-spec["origin"][2] for i in (0,-1))
        spec["size"]=512
        fx=512*50/36
        spec["K"]=[[fx,0,256.],[0,fx,256.],[0,0,1.]]
        spec["cases"]=[dict(id="pinhole",focus=z_front,fstop=0.)]+[
           dict(id=f"{name}-N{stop:g}",focus=focus,fstop=stop)
           for name,focus in (("near",z_front),("far",z_back)) for stop in (1.4,2.)]
    write(output/"cards/plan.json",dict(cards=specs,reference="Cycles, emission, 256 samples, BOX 1.0, linear EXR",
        width="Linear RGB; measure right-hand edge of first card, central visible y band, 10–90% crossing",
        serious_width_difference="max(0.5 px, 0.10 * Cycles width)",
        zero_gate="Card full-image zero-aperture PSNR must not drop by more than 0.01 dB; save RGB differences"))


def linear_exr(path):
    value=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
    if value is None or value.shape!=(512,512,3):
        raise ValueError(f"Missing or incorrect Cycles card frame {path}")
    return value[...,::-1].copy()


def card_depth(spec):
    K=np.asarray(spec["K"],np.float32)
    rectangles=np.asarray(spec["rectangles"],np.float32)
    origin=np.asarray(spec["origin"],np.float32)
    center=camera_rays(K,512,512,.5,.5)
    z,center_id,*_=cast(center,origin,rectangles,[])
    return K,z,center_id


def adapter():
    config=read(ROOT/"configs/bokehme-track-a-frozen.json")
    return setup(ROOT.parent/"BokehMe",ROOT/"models/BokehMe",config)[:3]


def bokeh(model, rgb_display, z, K, focus, stop, *, native=False, aligned=False):
    pipeline,args,nets=model
    slope=float(K[0,0])*.05/(2*stop)
    if not aligned:
        slope *= focus/(focus-.05)
    inverse=np.divide(1.,z,out=np.zeros_like(z,dtype=np.float32),where=z>0)
    if native:
        image=q8(rgb_display).astype(np.float32)/255
        disparity=inverse
    else:
        image=q8(model_canvas(rgb_display)).astype(np.float32)/255
        disparity=model_canvas(inverse)
        slope *= 576/512
    controls=np.ascontiguousarray((disparity-1/focus)*slope/args.defocus_scale,dtype=np.float32)
    rgb,_=predict(pipeline,args,nets,np.ascontiguousarray(image),controls)
    rgb=q8(rgb).astype(np.float32)/255
    return rgb if native else central_square(rgb)


def width(spec,image):
    k=np.asarray(spec["K"])
    coords=np.asarray(spec["rectangles"],np.float64)
    origin=np.asarray(spec["origin"])
    zz=coords[0,0]-origin[2]
    x=k[0,0]*(coords[0,2]-origin[0])/zz+k[0,2]
    width_px=k[0,0]*(coords[0,2]-coords[0,1])/zz
    y0,y1=np.sort(k[1,1]*(coords[0,3:5]-origin[1])/zz+k[1,2])
    mid=.5*(max(0,y0)+min(y1,512))
    top,bottom=max(0,int(mid-7)),min(512,int(mid+8))
    # Use declared pure colors on the two sides of the right edge.
    xx=int(np.clip(np.ceil(x+1),0,511))
    _,_,labels=card_depth(spec)
    visible=labels[int(mid),xx]
    if visible<1 or visible==1:
        raise ValueError("The registered right edge has no adjacent background card")
    front,back=np.asarray(spec["colors"])[[0,int(visible)-1]]
    component=int(np.argmax(np.abs(back-front)))
    if abs(back[component]-front[component])<.15:
        raise ValueError("Card transition contrast is too low")
    line=(image[top:bottom,:,component].mean(0)-front[component])/(back[component]-front[component])
    span=max(12,int(np.ceil(min(width_px*.65,32.))))
    coords=np.arange(max(0,int(x)-span),min(511,int(x)+span))
    levels=[]
    for v in (.1,.9):
        candidates=coords[(line[coords]<v)&(line[coords+1]>=v)]
        value=candidates+.5+(v-line[candidates])/(line[candidates+1]-line[candidates])
        if not value.size:
            return dict(width_px=None,edge_x=float(x),physical_rod_width_px=float(width_px),
                        reason="Profile has no 10% or 90% crossing within the declared right-edge interval")
        levels.append(float(value[np.argmin(abs(value-x))]))
    return dict(width_px=levels[1]-levels[0],edge_x=float(x),physical_rod_width_px=float(width_px),
                component=component,interval_px=span,vertical_band=[top,bottom])


def delta_layers(delta, z_fg, z_bg, support, K):
    ident=torch.eye(4,device=K.device,dtype=K.dtype)
    plus=pixel_layer(delta,z_fg,K,ident,valid=support)
    minus=pixel_layer(delta,z_bg,K,ident,valid=support)
    return plus,minus


def color_difference(layers,K,focus,rays):
    if layers is None:
        return 0.
    front,back=layers
    positive=raster(front,K,focus,rays,512,512)
    negative=raster(back,K,focus,rays,512,512)
    return positive-negative


@torch.inference_mode()
def qualify(output):
    configure_gpu(8)
    controller=adapter()
    plans=read(output/"cards/plan.json")["cards"]
    rows,zeros,native_failure=[],[],[]
    for spec in plans:
        output_card=output/"cards"/spec["name"]
        target=linear_exr(output_card/"pinhole.exr")
        K_np,z,ids=card_depth(spec)
        intr=torch.as_tensor(K_np,device="cuda")
        depth=intr.new_tensor(z)
        color=intr.new_tensor(target)
        body=pixel_layer(color,depth,intr,torch.eye(4,device="cuda"))
        fields={case["id"]:linear_exr(output_card/(case["id"]+".exr")) for case in spec["cases"]}
        for case in spec["cases"]:
            if not case["fstop"]:
                continue
            name,focus,stop=case["id"],case["focus"],case["fstop"]
            aperture=.05/(2*stop)
            rays=aperture_disk(64,aperture,device=intr.device,dtype=intr.dtype)
            ours=sum(raster(body,intr,focus,r,512,512).sum(0) for r in rays.split(4))/len(rays)
            alternative= bokeh(controller,gallery.display(target),z,K_np,focus,stop)
            images=dict(Cycles=fields[name],Route3=ours.cpu().numpy(),BokehMe=srgb_to_linear(alternative))
            try:
                native=bokeh(controller,gallery.display(target),z,K_np,focus,stop,native=True)
                images["BokehMe_native512"]=srgb_to_linear(native)
            except (ValueError,RuntimeError,AssertionError) as error:
                native_failure.append(dict(card=spec["name"],case=name,reason=str(error)))
            measures={method:width(spec,value) for method,value in images.items()}
            rows.append(dict(card=spec["name"],case=name,focus_m=focus,stop=stop,measures=measures))
            arrays(output_card/f"{name}-rendered.npz",**images)
        if spec["name"]=="straight":
            # Area-averaged foreground coverage for this geometric edge.
            K=K_np
            rect=np.asarray(spec["rectangles"],np.float32)
            org=np.asarray(spec["origin"],np.float32)
            coverage=np.zeros((512,512),np.float32)
            for sy in (.125,.375,.625,.875):
                for sx in (.125,.375,.625,.875):
                    _,sid,*_=cast(camera_rays(K,512,512,sx,sy),org,rect,[])
                    coverage+=(sid==1)/16.
            mixed=(coverage>0)&(coverage<1)
            # Use the interior interval where the adjacent card is the middle plane.
            mixed &= (np.arange(512)[None] > 255)
            a=intr.new_tensor(coverage)[...,None]
            f,b=intr.new_tensor(np.asarray(spec["colors"])[[0,1]])
            delta=a*(1-a)*(f-b)
            fg_depth=depth.new_full(depth.shape,float(rect[0,0]))
            bg_depth=depth.new_full(depth.shape,float(rect[1,0]))
            clouds=delta_layers(delta,fg_depth,bg_depth,torch.as_tensor(mixed,device="cuda"),intr) if mixed.any() else None
            center=intr.new_zeros(1,2)
            out=raster(body,intr,case["focus"],center,512,512)[0]
            shift=color_difference(clouds,intr,case["focus"],center)
            mod=out+(shift[0] if clouds is not None else shift)
            baseline=gallery.display(out.cpu().numpy())
            replaced=gallery.display(mod.cpu().numpy())
            target_display=gallery.display(target)
            mask=np.ones((512,512),bool)
            orig=region_sse(baseline,target_display,mask)
            alt=region_sse(replaced,target_display,mask)
            diff=alt["psnr"]-orig["psnr"]
            zeros.append(dict(card="straight",pixels=int(mixed.sum()),base=orig,replaced=alt,difference_db=diff,
                              max_abs_rgb=float(np.abs(baseline-replaced).max()),passed=bool(mixed.any() and diff>=-.01)))
            arrays(output_card/"zero-area-audit.npz",baseline=baseline,replaced=replaced,truth=target_display,mixed=mixed)
    # Establish the radius normalization on the cards before looking at development scores.
    eligible=[r for r in rows if r["case"].startswith("far") and all(
        r["measures"][k]["width_px"] is not None for k in ("Cycles","Route3","BokehMe"))]
    if len(eligible)<2:
        raise ValueError("Too few informative defocused card edges to qualify a radius direction")
    differences=[]
    for row in eligible:
        vals={k:v["width_px"] for k,v in row["measures"].items()}
        truth=vals["Cycles"]
        tolerance=max(.5,.1*truth)
        differences.append(dict(card=row["card"],case=row["case"],tolerance=tolerance,
            route3=abs(vals["Route3"]-truth),bokeh=abs(vals["BokehMe"]-truth)))
    significant=any(max(a["route3"],a["bokeh"])>a["tolerance"] for a in differences)
    preferred="Route3_add_factor" if sum(x["route3"] for x in differences)>sum(x["bokeh"] for x in differences) else "BokehMe_remove_factor"
    apply=preferred if significant else "unchanged"
    native_ok=not native_failure and all("BokehMe_native512" in r["measures"] for r in rows)
    write(output/"cards/qualification.json",dict(rows=rows,projection_alignment=apply,significant=significant,
        differences=differences,native512_supported=native_ok,native512_failures=native_failure,zero_area=zeros,
        peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30))
    print("BOKEH_CARDS_QUALIFIED",apply,native_ok,zeros,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("plan","qualify"))
    parser.add_argument("--output",type=Path,default=OUT)
    args=parser.parse_args()
    (plan if args.action=="plan" else qualify)(args.output)
