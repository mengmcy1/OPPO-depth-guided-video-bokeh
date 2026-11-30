"""Export native checkpoint clouds in the target OpenCV camera coordinate system."""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch.nn.functional import normalize

SH0 = .28209479177387814
GIB = 2**30


def read(path):
    return json.loads(path.read_text())


def srgb_to_linear(rgb):
    rgb = rgb.clamp_min(0)
    return torch.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055).pow(2.4))


def similarity(source, target, rotation=None):
    """Fit target = scale * R @ source + t. Optional known rotation for provided poses."""
    x0, y0 = source.mean(0), target.mean(0)
    x, y = source-x0, target-y0
    if np.square(x).sum() < 1e-12:
        raise ValueError("Camera translations have insufficient baseline for scale recovery")
    if rotation is None:
        u, _, vh = np.linalg.svd(y.T @ x)
        sign = np.ones(3)
        sign[-1] = np.sign(np.linalg.det(u @ vh))
        rotation = (u*sign) @ vh
    scale = float(((x@rotation.T)*y).sum()/np.square(x).sum())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Nonpositive fitted camera scale")
    t = y0-scale*(rotation@x0)
    residual = np.linalg.norm(scale*(source@rotation.T)+t-target,axis=1)
    return scale, rotation, t, float(np.sqrt(np.mean(residual**2)))


def identity():
    return (1.,np.eye(3),np.zeros(3),0.)


def align_estimated_poses(source, target):
    """Fit camera centers; resolve the undetermined roll of a collinear trajectory."""
    src, dst = source[:, :3, 3], target[:, :3, 3]
    centered = dst-dst.mean(0)
    _, singular, directions = np.linalg.svd(centered, full_matrices=False)
    if singular[0] < 1e-6:
        raise ValueError("Target camera trajectory has insufficient baseline for pose alignment")
    if singular[1] > singular[0]*1e-4:
        return similarity(src,dst), False

    # At rank one, the center fit determines a single axis in each world.
    # Rotations only choose the twist around those axes; the centers still fit scale and shift.
    target_axis = directions[0]
    source_axis = (src-src.mean(0)).T @ (centered @ target_axis)
    if np.linalg.norm(source_axis) < 1e-12:
        raise ValueError("Estimated camera centers have no matching trajectory direction")
    source_axis /= np.linalg.norm(source_axis)
    hints = target[:, :3, :3] @ source[:, :3, :3].transpose(0,2,1)
    average = Rotation.from_matrix(hints).mean().as_matrix()
    correction, _ = Rotation.align_vectors(target_axis[None], (average @ source_axis)[None])
    return similarity(src,dst,rotation=correction.as_matrix() @ average), True


def measure(call):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    value=call()
    torch.cuda.synchronize()
    return value,dict(seconds=time.monotonic()-start,
                      peak_allocated_gib=torch.cuda.max_memory_allocated()/GIB,
                      peak_reserved_gib=torch.cuda.max_memory_reserved()/GIB)


def compose_quaternions(left, right):
    aw,av = left[0],left[1:]
    bw,bv = right[:,0],right[:,1:]
    w = aw*bw-(bv*av).sum(-1)
    v = aw*bv+bw[:,None]*av+torch.cross(av.expand_as(bv),bv,dim=-1)
    return normalize(torch.cat((w[:,None],v),1),dim=-1)


def camera_cloud(means, quats, scales, opacities, colors, transform, c2w, layers=None):
    scal,rotation,shift,_ = transform
    r = c2w[:3,:3].T @ rotation
    t = c2w[:3,:3].T @ (shift-c2w[:3,3])
    quat = Rotation.from_matrix(r).as_quat()[[3,0,1,2]]
    means = scal*(means.float()@means.new_tensor(r,dtype=torch.float32).T)+means.new_tensor(t,dtype=torch.float32)
    values = dict(means=means,quats=compose_quaternions(quats.new_tensor(quat,dtype=torch.float32),quats.float()),
                  scales=scales.float()*scal,opacities=opacities.float().flatten(),colors=colors.float(),
                  source_frames=torch.zeros(len(means),device=means.device,dtype=torch.long) if layers is None else layers.long())
    finite = torch.ones(len(means),device=means.device,dtype=torch.bool)
    for value in values.values():
        finite &= torch.isfinite(value.reshape(len(means),-1)).all(1)
    finite &= (values["scales"]>0).all(1)&(values["opacities"]>=0)&(values["opacities"]<=1)
    if not finite.all():
        raise ValueError(f"Native cloud has {int((~finite).sum())} invalid Gaussians")
    return values


def write_cloud(output, method, scene, frame, values, timing, camera=None):
    folder=output/"clouds"/method/scene/f"f{frame:03d}"
    folder.mkdir(parents=True,exist_ok=True)
    pending=folder/"cloud.part"
    torch.save({k:t.detach().cpu() for k,t in values.items()},pending)
    pending.replace(folder/"cloud.pt")
    if camera is not None:
        path = folder/"camera.json"
        staged = path.with_suffix(".part")
        staged.write_text(json.dumps(camera,ensure_ascii=False,allow_nan=False,indent=2)+"\n")
        staged.replace(path)
    (folder/"inference.json").write_text(json.dumps(timing,ensure_ascii=False,allow_nan=False,indent=2)+"\n")


def camera_record(K, target_c2w, *, source, input_wh, original_wh=(512,512), crop_box=None):
    """Map the model's pixel camera back to the uncropped target raster."""
    w,h = input_wh
    ow,oh = original_wh
    x0,y0,x1,y1 = crop_box if crop_box is not None else (0,0,ow,oh)
    scaled = np.array([[(x1-x0)/w,0,x0],[0,(y1-y0)/h,y0],[0,0,1]]) @ K
    c2w = np.array(target_c2w,copy=True)
    if not (scaled.shape==(3,3) and np.isfinite(scaled).all() and (np.diag(scaled)[:2]>0).all()
            and c2w.shape==(4,4) and np.isfinite(c2w).all() and np.allclose(c2w[3],[0,0,0,1],atol=1e-6,rtol=0)
            and np.allclose(c2w[:3,:3].T @ c2w[:3,:3],np.eye(3),atol=2e-4)
            and np.linalg.det(c2w[:3,:3])>0):
        rot=c2w[:3,:3]
        raise ValueError(f"Invalid native target camera: K shape {scaled.shape}, fx/fy {np.diag(scaled)[:2]}, "
                         f"c2w shape {c2w.shape}, bottom row {c2w[-1]}, "
                         f"rotation det {np.linalg.det(rot):.7f}, orthogonality error {np.max(abs(rot.T@rot-np.eye(3))):.7f}")
    c2w[3]=[0,0,0,1]
    return dict(K=scaled.tolist(),c2w=c2w.tolist(),source=source,
                model_image_wh=list(input_wh),target_image_wh=list(original_wh))


def selected(args, name):
    return not args.scene or any(name.startswith(prefix) for prefix in args.scene)


def target_frames(args, item, available):
    return [t["frame"] for t in item["targets"] if t["frame"] in available
            and (not args.frames or t["frame"] in args.frames)]


def complete_export(args, method, scene, frames):
    def ready(frame):
        folder = args.output/"clouds"/method/scene/f"f{frame:03d}"
        return ((folder/"cloud.pt").is_file() and (folder/"inference.json").is_file()
                and (not args.native_camera or (folder/"camera.json").is_file()))
    return not args.smoke and all(ready(frame) for frame in frames)


def save_failure(output, method, scene, frames, error):
    for frame in frames:
        folder=output/"clouds"/method/scene/f"f{frame:03d}"
        folder.mkdir(parents=True,exist_ok=True)
        if not (folder/"cloud.pt").is_file():
            (folder/"failure.json").write_text(json.dumps(dict(error=str(error),type=type(error).__name__))+"\n")


def infinisplat(args):
    sys.path.insert(0,str(args.source/"InfiniSplat_v2/src"))
    from infinisplat import Pipeline
    net=Pipeline.from_pretrained(str(args.weights),device="cuda:0")
    items=read(args.output/"inventory.json")
    items=[item for item in items if selected(args,item["name"])]
    modes=args.mode or ("provided","da3-pose")
    for item in items:
        scene=item["name"]
        folder=args.output/"input"/scene
        with np.load(folder/"cameras.npz") as orig:
            allframes=orig["frames"]
            view_indices=np.unique(np.rint(np.linspace(0,len(allframes)-1,args.smoke)).astype(int)) if args.smoke else np.arange(len(allframes))
            frames=allframes[view_indices]
            poses,k=(None,None) if args.native_camera else (orig["c2w"][view_indices],orig["K"][view_indices])
        paths=[folder/f"f{frame:03d}.png" for frame in frames]
        for mode in modes:
            method="InfiniSplat-v2-"+mode
            try:
                required=target_frames(args,item,frames)
                if complete_export(args,method,scene,required):
                    continue
                incoming=dict(c2w=poses,intrinsics=k) if mode=="provided" else None
                result,timing=measure(lambda:net(paths,cameras=incoming,pose_mode=mode,long_side=args.long_side,max_views=13))
                cloud=result["splats"]
                recovered=result["c2w"].cpu().numpy().astype(np.float64)
                if mode=="provided":
                    rotation=poses[0,:3,:3] @ recovered[0,:3,:3].T
                    transform=similarity(recovered[:,:3,3],poses[:,:3,3],rotation=rotation)
                    targets=poses
                    gauge="provided cameras restore the RDNorm gauge using known rotations and center baselines"
                else:
                    prior=result["camera_prior"]["c2w"].numpy().astype(np.float64)
                    scale,_,_,rms=similarity(recovered[:,:3,3],prior[:,:3,3])
                    targets=recovered.copy()
                    targets[:,:3,3]*=scale
                    transform=(scale,np.eye(3),np.zeros(3),rms)
                    gauge="DA3 raw estimated camera scale restored from effective RDNorm and estimated prior baselines"
                timing.update(input_views=len(frames),input_side=args.long_side,gaussians=len(cloud["means"]),
                              color="SH0 DC evaluated as released sRGB, then converted to linear RGB",
                              alignment=gauge,scale=transform[0],camera_center_rms=transform[3])
                colors=srgb_to_linear(cloud["sh"][:,0]*SH0+.5)
                if args.smoke:
                    print("INFINI_SMOKE",scene,mode,timing,flush=True)
                else:
                    for f in required:
                        index=int(np.flatnonzero(frames==f)[0])
                        values=camera_cloud(*(cloud[key] for key in ("means","quats","scales","opacities")),
                                              colors,transform,targets[index])
                        camera=None
                        if args.native_camera:
                            prep=result["metadata"]["inputs"][index]
                            camera=camera_record(result["intrinsics"][index].cpu().numpy(),targets[index],
                                source="InfiniSplat effective DA3 target camera in the native restored gauge",
                                input_wh=prep["processed_wh"],original_wh=prep["original_wh"],crop_box=prep["crop_box"])
                        write_cloud(args.output,method,scene,f,values,timing,camera)
                    print("INFINI_EXPORT",scene,mode,timing,flush=True)
                del result,cloud
            except (RuntimeError,ValueError,KeyError,OSError) as error:
                print("INFINI_SKIP",scene,mode,type(error).__name__,str(error),flush=True)
                torch.cuda.empty_cache()
                if args.smoke:
                    raise
                save_failure(args.output,method,scene,required,error)


def native_color(means, center, harmonics):
    """Freeze view-dependent SH at the target pupil center."""
    if harmonics.shape[1] == 1:
        value = SH0*harmonics[:,0]
    else:
        from gsplat import spherical_harmonics
        directions=normalize(means-center,dim=-1)
        degree=int(round(harmonics.shape[1]**.5))-1
        if (degree+1)**2!=harmonics.shape[1]:
            raise ValueError("Unexpected spherical harmonic basis size")
        value=spherical_harmonics(degree,directions.float(),harmonics.float())
    return srgb_to_linear(value+.5)


def init_anysplat(args):
    from unittest.mock import patch
    from src.model.model.anysplat import AnySplat
    from src.model.encoder.vggt.models.vggt import VGGT

    if args.backbone is None:
        return AnySplat.from_pretrained(str(args.weights),strict=True).eval().cuda().requires_grad_(False)

    def local_vggt(_name, *params, **kw):
        original=VGGT()
        state=torch.load(args.backbone,map_location="cpu",weights_only=True,mmap=True)
        original.load_state_dict(state,strict=True)
        return original

    # Same released VGGT weights already held on the data disk.
    with patch.object(VGGT,"from_pretrained",side_effect=local_vggt):
        net=AnySplat.from_pretrained(str(args.weights),strict=True)
    return net.eval().cuda().requires_grad_(False)


@torch.inference_mode()
def anysplat(args):
    sys.path.insert(0,str(args.source))
    from src.utils.image import process_image
    from src.model.encoder.common.gaussians import build_covariance
    net=init_anysplat(args)
    for item in read(args.output/"inventory.json"):
        scene=item["name"]
        if not selected(args,scene):
            continue
        dest=args.output/"input"/scene
        with np.load(dest/"cameras.npz") as camera:
            frames=camera["frames"]
            truth=None if args.native_camera else camera["c2w"]
        if args.smoke:
            indices=np.unique(np.rint(np.linspace(0,len(frames)-1,args.smoke)).astype(int))
            frames=frames[indices]
            if truth is not None:
                truth=truth[indices]
        required=target_frames(args,item,frames)
        if complete_export(args,"AnySplat",scene,required):
            continue
        try:
            def infer():
                views=torch.stack([process_image(dest/f"f{f:03d}.png") for f in frames])[None].cuda()
                return net.inference((views+1)*.5)
            (cloud,estimated),timing=measure(infer)
            poses=estimated["extrinsic"][0].cpu().numpy().astype(np.float64)
            if args.native_camera:
                transform,targets=identity(),poses
                intrinsics=estimated["intrinsic"][0].cpu().numpy()
                timing.update(alignment="Native predicted OpenCV camera, no world alignment",scale=1.)
            else:
                transform,roll_resolved=align_estimated_poses(poses,truth)
                targets=truth
                timing.update(alignment="Umeyama of estimated 13-view centers to GT; raster from target GT pose",
                    scale=transform[0],camera_center_rms=transform[3],collinear_center_roll_from_camera_rotations=roll_resolved)
            means,quats,scales=(getattr(cloud,key)[0] for key in ("means","rotations","scales"))
            expected=build_covariance(scales.float(),quats.float())
            if not torch.allclose(expected,cloud.covariances[0].float(),atol=1e-7,rtol=1e-4):
                raise ValueError("Predicted scales and rotations do not reconstruct the exported world covariance")
            quats=quats[:,[3,0,1,2]]
            timing.update(input_views=len(frames),input_side=448,gaussians=len(means),
                color="gsplat SH evaluation at the target center; sRGB to linear")
            if args.smoke:
                print("ANYSPLAT_SMOKE",scene,timing,flush=True)
            else:
                for frame in required:
                    index=int(np.flatnonzero(frames==frame)[0])
                    world_center=targets[index,:3,3]
                    s,r,t,_=transform
                    src_center=(world_center-t)@r/s
                    colors=native_color(means,means.new_tensor(src_center),cloud.harmonics[0].transpose(1,2))
                    fields=camera_cloud(means,quats,scales,cloud.opacities[0],colors,transform,targets[index])
                    camera=None
                    if args.native_camera:
                        pixel_K=np.diag([448,448,1]) @ intrinsics[index]
                        camera=camera_record(pixel_K,targets[index],source="AnySplat predicted normalized intrinsics and c2w",
                                             input_wh=(448,448))
                    write_cloud(args.output,"AnySplat",scene,frame,fields,timing,camera)
                print("ANYSPLAT_EXPORT",scene,timing,flush=True)
            del cloud,estimated
        except (RuntimeError,ValueError,KeyError,OSError) as error:
            print("ANYSPLAT_SKIP",scene,type(error).__name__,str(error),flush=True)
            torch.cuda.empty_cache()
            if args.smoke:
                raise
            save_failure(args.output,"AnySplat",scene,required,error)


def restore_nystrom(source):
    """Use the original pure-Python attention removed from Blackwell xFormers."""
    import xformers.components.attention as attention

    if hasattr(attention,"NystromAttention"):
        return
    if source is None:
        raise ImportError("UniDepth v1 requires the released NystromAttention component")
    spec=importlib.util.spec_from_file_location("xformers.components.attention.nystrom",source)
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    attention.NystromAttention=module.NystromAttention


def init_flash3d(args):
    from hydra import compose, initialize_config_dir
    import huggingface_hub
    from unittest.mock import patch
    from models.model import GaussianPredictor
    from models.encoder import resnet_encoder

    with initialize_config_dir(config_dir=str((args.source/"configs").resolve()),version_base=None):
        cfg=compose(config_name="config",overrides=[
            "+experiment=layered_re10k","model.depth.version=v1","model.gaussian_rendering=false",
            "model.backbone.weights_init=random","data_loader.batch_size=1",
            f"dataset.width={args.long_side}",f"dataset.height={args.long_side}","dataset.pad_border_aug=0"])
    original=torch.hub.load
    download=huggingface_hub.hf_hub_download

    def local_hub(repo, name, **kwargs):
        if args.backbone is not None and repo=="lpiccinelli-eth/UniDepth":
            kwargs.pop("force_reload",None)
            return original(str(args.backbone),name,source="local",**kwargs)
        return original(repo,name,**kwargs)

    def local_weights(repo_id,filename,**kwargs):
        if repo_id=="lpiccinelli/unidepth-v1-vitl14" and args.backbone is not None:
            path=args.weights/"UniDepth-v1-vitl14"/filename
            if not path.is_file():
                raise FileNotFoundError(path)
            return str(path)
        return download(repo_id,filename,**kwargs)

    restore_nystrom(args.nystrom_source)
    builders={n:(builder,None) for n,(builder,_) in resnet_encoder.RESNETS.items()}
    # The published Flash3D checkpoint contains all ResNet parameters. The
    # current upstream constructor otherwise fetches ImageNet weights first.
    with patch.object(torch.hub,"load",side_effect=local_hub), \
         patch.object(huggingface_hub,"hf_hub_download",side_effect=local_weights), \
         patch.dict(resnet_encoder.RESNETS,builders):
        net=GaussianPredictor(cfg)
    state=torch.load(args.weights/"model_re10k_v2.pth",map_location="cpu",weights_only=True,mmap=True)["model"]
    # Backprojection grids are regenerated for the requested square input.
    saved={k:v for k,v in state.items() if "backproject_depth" not in k}
    mismatch=net.load_state_dict(saved,strict=False)
    standalone=("backproject_depth.","models.unidepth_extended.unidepth.")
    leftover=[k for k in mismatch.missing_keys if not k.startswith(standalone)]
    if mismatch.unexpected_keys or leftover:
        raise RuntimeError(f"Unexpected Flash3D checkpoint keys, missing {leftover[:4]}, extra {mismatch.unexpected_keys[:4]}")
    net.set_eval()
    return net.eval().cuda().requires_grad_(False)


@torch.inference_mode()
def flash3d(args):
    sys.path.insert(0,str(args.source))
    from PIL import Image
    from einops import rearrange
    net=init_flash3d(args)
    for item in read(args.output/"inventory.json"):
        scene=item["name"]
        if not selected(args,scene):
            continue
        frames=target_frames(args,item,{t["frame"] for t in item["targets"]})
        for frame in (frames[:1] if args.smoke else frames):
            if complete_export(args,"Flash3D",scene,(frame,)):
                continue
            try:
                image=args.output/"input"/scene/f"f{frame:03d}.png"
                def infer():
                    with Image.open(image) as im:
                        rgb=np.asarray(im.convert("RGB").resize((args.long_side,args.long_side),Image.Resampling.LANCZOS)).copy()
                    value=torch.from_numpy(rgb).permute(2,0,1)[None].cuda().float()/255
                    return net({("color_aug",0,0):value})
                raw,timing=measure(infer)
                means=rearrange(raw["gauss_means"][:,:3],"v c p -> (v p) c")
                scales=rearrange(raw["gauss_scaling"],"v c h w -> (v h w) c")
                quats=rearrange(raw["gauss_rotation"],"v c h w -> (v h w) c")[:,[3,0,1,2]]
                opacity=rearrange(raw["gauss_opacity"],"v c h w -> (v h w) c")
                dc=rearrange(raw["gauss_features_dc"],"v c h w -> (v h w) 1 c")
                rest=raw.get("gauss_features_rest")
                coeff=torch.cat((dc,rearrange(rest,"v (s c) h w -> (v h w) s c",c=3)),dim=1) if rest is not None else dc
                colors=native_color(means,means.new_zeros(3),coeff)
                layers=torch.arange(raw["gauss_means"].shape[0],device=means.device).repeat_interleave(raw["gauss_means"].shape[-1])
                fields=camera_cloud(means,quats,scales,opacity,colors,identity(),np.eye(4),layers)
                timing.update(input_views=1,input_side=args.long_side,gaussians=len(means),
                    alignment="Native OpenCV target camera after official UniDepth backprojection",
                    color="Released Gaussian SH at the target center, sRGB to linear RGB")
                if args.smoke:
                    print("FLASH3D_SMOKE",scene,frame,timing,flush=True)
                else:
                    camera=None
                    if args.native_camera:
                        camera=camera_record(raw[("K_src",0)][0].cpu().numpy(),np.eye(4),
                            source="Flash3D UniDepth camera at the input frame",input_wh=(args.long_side,args.long_side))
                    write_cloud(args.output,"Flash3D",scene,frame,fields,timing,camera)
                    print("FLASH3D_EXPORT",scene,frame,timing,flush=True)
                del raw,fields
            except (RuntimeError,ValueError,KeyError,OSError) as error:
                print("FLASH3D_SKIP",scene,frame,type(error).__name__,str(error),flush=True)
                torch.cuda.empty_cache()
                if args.smoke:
                    raise
                save_failure(args.output,"Flash3D",scene,[frame],error)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method",choices=("infinisplat","anysplat","flash3d"))
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--weights",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--scene",nargs="+")
    parser.add_argument("--frames",type=int,nargs="+")
    parser.add_argument("--native-camera",action="store_true")
    parser.add_argument("--backbone",type=Path)
    parser.add_argument("--nystrom-source",type=Path,help="xFormers release Nystrom module needed by UniDepth v1")
    parser.add_argument("--long-side",type=int)
    parser.add_argument("--smoke",type=int,choices=(2,3,4))
    parser.add_argument("--mode",nargs="+",choices=("provided","da3-pose"))
    args=parser.parse_args()
    if args.long_side is None:
        args.long_side=512 if args.method=="flash3d" else 518
    if args.method=="flash3d" and args.long_side%32:
        parser.error("Flash3D input side must be divisible by 32")
    if args.native_camera and args.method=="infinisplat" and args.mode!=["da3-pose"]:
        parser.error("The native predicted InfiniSplat camera applies to --mode da3-pose")
    subprocess.run(["nvidia-smi","--query-gpu=memory.used,memory.total,utilization.gpu","--format=csv"],check=True)
    {"infinisplat":infinisplat,"anysplat":anysplat,"flash3d":flash3d}[args.method](args)


if __name__=="__main__":
    main()
