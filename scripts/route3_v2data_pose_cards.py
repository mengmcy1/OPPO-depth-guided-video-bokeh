"""Change one property at a time on the two archived Route3 optics cards."""
from dataclasses import replace
from pathlib import Path
from time import monotonic

import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from route3_ovg_subpixel import save_json, save_npz
from route3_v2data_bokehme_cards import card_depth, linear_exr, width
from route3_v2data_pose_condition import OUT, ROOT, read
from route3_v2data_thin_match_train import setup
from src.aperture_renderer import aperture_disk, linear_to_srgb
from src.c1_bokehme import region_sse
from src.layered_aperture import merge_layers, pixel_layer
from src.ovg_optics import raster

ARCHIVE = ROOT.parent / "route3-bokehme-attribution-20261201/outputs/route3-v2data-bokehme-attribution-2026-12-01"
FACTORS = {
    "visible": (64, .14, .999, False),
    "hidden": (64, .14, .999, True),
    "K256": (256, .14, .999, False),
    "sigma007": (64, .07, .999, False),
    "opacity1": (64, .14, 1., False),
}


def exact_hidden(spec, K):
    """Analytic occluded rectangle portions sampled at the 5×5 surfel centers."""
    size = spec["size"]
    coords = (torch.arange(size*5, dtype=K.dtype, device=K.device)+.5)/5
    y, x = torch.meshgrid(coords, coords, indexing="ij")
    xx, yy = (x-K[0,2])/K[0,0], (y-K[1,2])/K[1,1]
    origin = spec["origin"]
    previous = torch.zeros_like(x, dtype=torch.bool)
    cloud = None
    camera = torch.eye(4, device=K.device, dtype=K.dtype)
    weights = []
    for rect, color in sorted(zip(spec["rectangles"], spec["colors"], strict=True)):
        z = rect[0]-origin[2]
        wx, wy = xx*z+origin[0], yy*z+origin[1]
        hits = (wx>=rect[1]) & (wx<rect[2]) & (wy>=rect[3]) & (wy<rect[4])
        hidden = hits & previous
        previous |= hits
        weights.append(int(hidden.sum()))
        if not hidden.any():
            continue
        sub_z = torch.where(hidden, z, 0.)
        rgb = K.new_tensor(color).expand(size,size,3)
        layer = pixel_layer(rgb, K.new_full((size,size),z),K,camera,layer_id=1,
                            subpixel_depth=sub_z)
        cloud = layer if cloud is None else merge_layers(cloud,layer)
    return cloud,weights


def integrate(scene, K, focus, offsets, size, hidden):
    """Average radiance and exact compositing weights using the same rasterizer."""
    rgb = 0
    total_t = 0
    visible_weight = 0
    hidden_weight = 0
    hidden_rgb = 0
    if hidden:
        marker = (scene.source_frames==1).to(scene.colors.dtype)[:,None]
        scene = replace(scene, colors=torch.cat((scene.colors, marker, scene.colors*marker), dim=1))
    for samples in offsets.split(4):
        value, alpha = raster(scene,K,focus,samples,size,size,return_alpha=True)
        rgb += value[...,:3].sum(0)
        total_t += (1-alpha).sum(0)
        if hidden:
            hidden_weight += value[...,3].sum(0)
            hidden_rgb += value[...,4:7].sum(0)
            visible_weight += (alpha-value[...,3]).sum(0)
        else:
            visible_weight += alpha.sum(0)
    n = len(offsets)
    zero = torch.zeros_like(visible_weight)
    v = dict(rgb=rgb/n, T=total_t/n, visible_weight=visible_weight/n,
             hidden_weight=hidden_weight/n if hidden else zero,
             hidden_rgb=hidden_rgb/n if hidden else torch.zeros_like(rgb))
    v["visible_rgb"] = v["rgb"] - v["hidden_rgb"]
    return {k:a.cpu().numpy() for k,a in v.items()}


def profile_geometry(spec, measures):
    _,_,labels=card_depth(spec)
    x=measures["edge_x"]
    top,bottom=measures.get("vertical_band", [int(labels.shape[0]/2)-7,int(labels.shape[0]/2)+8])
    component=measures.get("component")
    adjacent=int(labels[(top+bottom)//2,int(np.ceil(x+1))])-1
    colors=np.asarray(spec["colors"])[[0,adjacent]]
    if component is None:
        component=int(np.argmax(abs(colors[1]-colors[0])))
    c0,c1=colors[:,component]
    return x,top,bottom,component,c0,c1


def save_panel(dest, spec, case, images, diagnostics, measurements):
    nx, top, bottom, channel, c0, c1 = profile_geometry(spec, measurements["Cycles"])
    x = np.arange(spec["size"])+.5-nx
    visible = diagnostics["visible"]
    a = max(0,int(nx)-26)
    b = min(spec["size"],int(nx)+26)
    ymin,ymax=max(0,top-15),min(spec["size"],bottom+15)
    sl=np.s_[ymin:ymax,a:b]
    figure, axes = plt.subplots(3,6,figsize=(15,8),layout="constrained")
    for j,(name,rgb) in enumerate(images.items()):
        axes[0,j].imshow(linear_to_srgb(torch.from_numpy(rgb[sl])).clamp(0,1).numpy())
        val=measurements[name]["width_px"]
        axes[0,j].set_title(f"{name}\n{val:.2f} px" if val is not None else name)
        axes[0,j].axis("off")
        p=(rgb[top:bottom,:,channel].mean(0)-c0)/(c1-c0)
        cy=(images["Cycles"][top:bottom,:,channel].mean(0)-c0)/(c1-c0)
        axes[1,j].plot(x,cy,label="Cycles",color="black",linestyle="--")
        axes[1,j].plot(x,p,label=name,color="tab:blue")
        axes[1,j].axvline(0,color="gray",linestyle=":")
        axes[1,j].axhline(.1,color="gray",linestyle=":",linewidth=.6)
        axes[1,j].axhline(.9,color="gray",linestyle=":",linewidth=.6)
        axes[1,j].set_xlim(-20,20)
        axes[1,j].set_xlabel("Distance from edge (px)")
        axes[1,j].set_ylim(-.9,1.2)
        if j==0:
            axes[1,j].set_ylabel("Normalized linear profile")
        axes[1,j].legend(fontsize=8)
        if name in diagnostics:
            field=diagnostics[name]
            for key,color,shape in (("T","black","-"),("visible_weight","tab:blue","-"),("hidden_weight","tab:orange","-")):
                axes[2,j].plot(x,field[key][top:bottom].mean(0),label=key,color=color,linestyle=shape)
            if name=="hidden":
                axes[2,j].plot(x,visible["T"][top:bottom].mean(0),label="visible-only T",color="gray",linestyle="--")
            axes[2,j].set_xlim(-20,20)
            axes[2,j].set_ylim(-.03,1.03)
            axes[2,j].legend(fontsize=8)
        else:
            axes[2,j].axis("off")
    figure.suptitle(f"{spec['name']} / {case['id']} · same sensor crop, shared edge definition")
    figure.savefig(dest,dpi=135)
    plt.close(figure)


def sides(spec, image, measures):
    x,top,bottom,_,_,_=profile_geometry(spec,measures)
    xx=np.arange(spec["size"])+.5-x
    rows={}
    for side,mask in (("front_8px",(xx>=-8)&(xx<0)),("back_8px",(xx>=0)&(xx<8))):
        rows[side]={key:(values[top:bottom][:,mask].mean(axis=(0,1)).tolist())
                    for key,values in image.items() if key!="rgb"}
    return rows


@torch.inference_mode()
def evaluate_cards():
    from route3_v2data_pose_f2 import device_wait

    device_wait(8)
    setup(8)
    cv2.setNumThreads(1)
    source = ARCHIVE/"cards"
    out = OUT/"cards"
    started = monotonic()
    rows=[]
    skips=[]
    for spec in read(source/"plan.json")["cards"]:
        dest=out/spec["name"]
        dest.mkdir(parents=True,exist_ok=True)
        K_np,z,_=card_depth(spec)
        size=spec["size"]
        K=torch.as_tensor(K_np,device="cuda")
        depth=K.new_tensor(z)
        rgb=K.new_tensor(linear_exr(source/spec["name"]/"pinhole.exr"))
        original=pixel_layer(rgb,depth,K,torch.eye(4,device=K.device,dtype=K.dtype))
        hidden_cloud,hidden_weights=exact_hidden(spec,K)
        if hidden_cloud is None:
            raise ValueError(f"{spec['name']} has no exact hidden rectangle portions")
        for case in spec["cases"]:
            if not case["fstop"]:
                continue
            key=case["id"]
            receipt=dest/f"{key}.json"
            if receipt.is_file():
                rows.append(read(receipt))
                continue
            device_wait(8)
            try:
                diagnostics={}
                with np.load(source/spec["name"]/f"{key}-rendered.npz") as a:
                    archived=a["Route3"]
                truth=linear_exr(source/spec["name"]/f"{key}.exr")
                for arm,(count,sigma,opacity,hidden) in FACTORS.items():
                    visible=original
                    if sigma!=.14:
                        visible=replace(visible,scales=visible.scales*(sigma/.14))
                    if opacity!=.999:
                        visible=replace(visible,opacities=torch.full_like(visible.opacities,opacity))
                    scene=merge_layers(visible,hidden_cloud) if hidden else visible
                    offsets=aperture_disk(count,.05/(2*case["fstop"]),device=K.device,dtype=K.dtype)
                    diagnostics[arm]=integrate(scene,K,case["focus"],offsets,size,hidden)
                    del scene,visible
                replay=float(abs(archived-diagnostics["visible"]["rgb"]).max())
                if replay>5e-6:
                    raise ValueError(f"Archive replay mismatch, {spec['name']}/{key}: {replay}")
                images=dict(Cycles=truth,**{k:v["rgb"] for k,v in diagnostics.items()})
                measures={name:width(spec,im) for name,im in images.items()}
                scores={name:region_sse(im,truth,np.ones(truth.shape[:2],bool)) for name,im in images.items()}
                values={name:sides(spec,field,measures["Cycles"]) for name,field in diagnostics.items()}
                for arm,field in diagnostics.items():
                    closure=field["T"]+field["visible_weight"]+field["hidden_weight"]
                    if float(abs(closure-1).max())>1.5e-5:
                        raise ValueError(f"Compositing weight mismatch {spec['name']}/{key}/{arm}")
                path=dest/f"{key}.png"
                save_panel(path,spec,case,images,diagnostics,measures)
                arrays={f"{name}/{field}":v for name,d in diagnostics.items() for field,v in d.items()}
                save_npz(dest/f"{key}.npz",Cycles=truth,**arrays)
                row=dict(card=spec["name"],case=key,measurements=measures,scores=scores,
                         transmittance_sides=values,panel=str(path.relative_to(OUT)),
                         previous_visible_replay_max=replay,hidden_subpixel_samples=hidden_weights)
                save_json(receipt,row)
                rows.append(row)
                print("POSE_CARDS",spec["name"],key,{k:v["width_px"] for k,v in measures.items()},
                      round(monotonic()-started,1),flush=True)
            except (OSError,RuntimeError,ValueError,KeyError) as error:
                if "mismatch" in str(error):
                    raise
                skips.append(dict(card=spec["name"],case=key,reason=repr(error)))
                print("POSE_CARDS_SKIP",spec["name"],key,repr(error),flush=True)
            torch.cuda.empty_cache()
        del original,hidden_cloud
    if not rows:
        raise RuntimeError("No card completed")
    result=dict(factors={k:dict(aperture_samples=n,sigma_px=s,visible_opacity=o,analytic_hidden=h)
                         for k,(n,s,o,h) in FACTORS.items()},rows=rows,skips=skips,
                psnr_domain="Linear RGB, full 512×512 including uncovered rays",
                hidden="Occluded exact rectangle portions computed at native 5×5 subpixels, rendered with original Gaussian defaults and joint depth sorting",
                seconds=monotonic()-started)
    save_json(out/"summary.json",result)
    return result


if __name__=="__main__":
    evaluate_cards()
