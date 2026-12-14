"""Isolated official external inference; invoke Python -I, no project imports."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import torch


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def pack(path,**value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.part.npz')
    np.savez_compressed(temp,**value);temp.replace(path)


def source(input_root):
    units=sorted(input_root.glob('development-*'))
    if len(units)!=15:raise ValueError(f'Require exactly 15 development scenes, found {len(units)}')
    for scene in units:
        with np.load(scene/'cameras.npz') as a:
            frames=a['frames'];K=a['K'].astype(np.float32);poses=a['c2w'].astype(np.float32)
        if list(frames)!=[1,6,11,16,21,26,30,35,40,45,50,55,60]:
            raise ValueError('Official 13 view window differs')
        rgb=[np.asarray(Image.open(scene/f'f{int(f):03d}.png').convert('RGB')) for f in frames]
        yield scene.name,frames,K,poses,rgb


def mda_model(repo,weights,arm,device="cuda"):
    sys.path[:0]=[str(repo),str(repo/'src')]
    # Match official choose_model without importing the unrelated VGGT wrapper.
    from src.training.da3_wrapper import DA3Wrapper
    from safetensors.torch import load_file
    mog=arm=='MDA'
    config=repo/'src/depth_anything_3/configs'/('da3-giant-cam-mog-sky.yaml' if mog else 'da3-giant.yaml')
    net=DA3Wrapper(str(config),**({'loss_type':'logl2'} if mog else {}))
    path=weights/'MDA/DA3_MOG_Sky_LogL2.ckpt' if mog else weights/'DA3-GIANT/model.safetensors'
    if mog:
        # Official Lightning checkpoint includes scheduler/config metadata.
        # Use weights-only loading with a narrow explicit allowlist. The
        # scheduler reference is inert metadata; it is never constructed.
        import typing,collections,functools
        from omegaconf.base import ContainerMetadata,Metadata
        from omegaconf.nodes import AnyNode
        from omegaconf.listconfig import ListConfig
        class SchedulerMetadata:pass
        safe=[ContainerMetadata,Metadata,AnyNode,ListConfig,functools.partial,
              torch.optim.AdamW,list,int,dict,collections.defaultdict,typing.Any,
              (SchedulerMetadata,'pl_bolts.optimizers.lr_scheduler.LinearWarmupCosineAnnealingLR')]
        with torch.serialization.safe_globals(safe):
            raw=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    else:raw=load_file(str(path),device='cpu')
    raw=raw.get('state_dict',raw);state={}
    for k,v in raw.items():
        for p in ('model.','net.net.','net.'):
            if k.startswith(p):k=k[len(p):];break
        state[k]=v
    missing,extra=net.net.load_state_dict(state,strict=False)
    if any(not k.startswith(('gs_head','gs_adapter','head.')) for k in missing):
        raise ValueError(f'Missing essential pretrained weights: {missing[:8]}')
    return net.eval().to(device),dict(checkpoint=str(path),size_bytes=path.stat().st_size,missing=list(missing),unexpected=list(extra))


def mda_views(rgb,K,poses):
    # Both arms have the identical full image resampling and calibrated intrinsics.
    import torchvision.transforms as tv
    size=504
    transform=tv.Compose([tv.Resize((size,size),antialias=True),tv.ToTensor(),
                          tv.Normalize([.485,.456,.406],[.229,.224,.225])])
    rows=[]
    for i,(image,k,p) in enumerate(zip(rgb,K,poses,strict=True)):
        intr=k.copy();intr[0]*=size/image.shape[1];intr[1]*=size/image.shape[0]
        rows.append(dict(img=transform(Image.fromarray(image))[None],
                         camera_pose=torch.from_numpy(p.copy())[None],
                         camera_intrinsics=torch.from_numpy(intr)[None]))
    return rows


def mda_predict(net,arm,rgb,K,poses,verify):
    import src.training.da3_wrapper as wrapper
    from unittest.mock import patch
    mog=arm=='MDA'
    opts=dict(cam_inp=True,gt_cam_output=False,output_normalize=False,use_sky_mask=mog)
    def run():
        with torch.no_grad():
            return net.inference(mda_views(rgb,K,poses),torch.device('cuda'),**opts)
    captured={}
    if mog:
        original=wrapper.find_gmm_mode_gpu_chunk
        def hook(preds,*args,**kwargs):
            d,idx=original(preds,*args,**kwargs)
            captured['centers']=torch.stack(preds['depth'],-1).detach()[0].cpu().float().numpy()
            # The official logl2 likelihood uses precision conf/alpha, alpha=.2.
            captured['sigma_log_depth']=torch.sqrt(.2/torch.stack(preds['depth_conf'],-1).clamp_min(1e-12)).detach()[0].cpu().float().numpy()
            captured['weights']=preds['mog_weight'].exp().detach()[0].cpu().float().numpy()
            captured['decoder_candidate_index']=idx.detach()[0].cpu().numpy().astype(np.int16)
            captured['mode_pre_sky']=d.detach()[0].cpu().float().numpy()
            return d,idx
        baseline=None
        if verify:
            old=run();baseline=old['depth'].detach().cpu();del old
            torch.cuda.empty_cache()
        with patch.object(wrapper,'find_gmm_mode_gpu_chunk',hook):
            answer=run()
        if verify and not torch.equal(baseline,answer['depth'].detach().cpu()):
            raise ValueError('Official decode hook changed final depth bits')
        if not captured:raise ValueError('Official mixture decode hook was not called')
        centers=captured['centers'];sigma=captured['sigma_log_depth'];weights=captured['weights']
        decoded=captured['mode_pre_sky']
        # Candidate indices from the exact solver may identify pair midpoints.
        # Also export a distinct component responsibility at the continuous mode.
        difference=np.log(np.maximum(decoded[...,None]+.1,1e-12))-np.log(np.maximum(centers+.1,1e-12))
        posterior=np.log(np.maximum(weights,1e-30))-.5*(difference/np.maximum(sigma,1e-12))**2-np.log(np.maximum(sigma,1e-12))
        selected=np.argmax(posterior,axis=-1).astype(np.int8)
        if answer['sky_mask'] is not None:
            sky=answer['sky_mask'][0].cpu().numpy().astype(bool)
            selected[sky]=-1;captured['sky']=sky
        captured['selected_component']=selected
    else:answer=run()
    depth=answer['depth'][0].detach().cpu().float().numpy()
    raw=answer['raw_preds']
    # No ground-truth depth normalization. Camera condition uses known K/c2w,
    # but the raw MDA/Giant output gauge is not independently certified metric.
    camera_scale=None
    if 'extrinsics' in raw:
        ext=raw['extrinsics'][0].detach().cpu().float().numpy()
        captured['pred_extrinsics']=ext
        w2c=np.broadcast_to(np.eye(4,dtype=np.float32),(len(ext),4,4)).copy()
        w2c[:,:3]=ext[:,:3]
        centers=np.linalg.inv(w2c)[:,:3,3]
        known=poses[:,:3,3]
        i,j=np.triu_indices(len(centers),1)
        dp=np.linalg.norm(centers[i]-centers[j],axis=1)
        dg=np.linalg.norm(known[i]-known[j],axis=1)
        good=(dp>1e-5)&(dg>1e-5)&np.isfinite(dp)&np.isfinite(dg)
        if good.any():
            ratios=dg[good]/dp[good]
            camera_scale=dict(pairs=int(good.sum()),known_over_pred_baseline_p10_p50_p90=np.quantile(ratios,[.1,.5,.9]).tolist(),
                              diagnostic_only=True)
    captured['depth']=depth
    return captured,dict(input_resolution=[504,504],output_resolution=list(depth.shape[1:]),views=13,
              known_pose_input=True,metric_confirmed=False,camera_scale_diagnostic=camera_scale,scale='native raw depth, provided camera conditioning; no GT depth scale and no physical G score',
              hook_final_depth_bitwise=True if mog and verify else None,
              component_selection='official candidate index and MAP responsibility at decoded continuous mode; sky=-1' if mog else None)


def depthpro_model(repo,weights,deps):
    sys.path[:0]=[str(repo/'src'),str(deps)]
    from dataclasses import replace
    from depth_pro_2.model import PRESETS,create_model_and_transforms
    path=weights/'depthpro2-h-eivtm5w7m5.pt'
    if path.is_file():
        config=replace(PRESETS['depthpro2-h'],checkpoint_uri=str(path),fov_checkpoint_uri=None)
        net,transform=create_model_and_transforms(config,device='cuda',precision=torch.bfloat16)
    else:
        from depth_pro_2.model import DepthPro2,to_normalized_tensor
        from safetensors.torch import load_file
        from functools import partial
        path=weights/'HF-H/model.safetensors'
        cfg=PRESETS['depthpro2-h']
        with torch.device('cuda'):
            net=DepthPro2(backbone_preset=cfg.backbone_preset,reassembled_blocks=cfg.reassembled_blocks,
                cross_frame_blocks=cfg.cross_frame_blocks,dims_reassemble=cfg.dims_reassemble,
                dim_decoder=cfg.dim_decoder,fov=False,precision=torch.bfloat16)
        net.load_state_dict(load_file(str(path),device='cpu'),strict=True)
        net=net.eval();transform=partial(to_normalized_tensor,device=torch.device('cuda'))
    return (net,transform),dict(checkpoint=str(path),size_bytes=path.stat().st_size,model='depthpro2-h',fov='disabled: use sensor fx')


def depthpro_predict(model,rgb,K):
    net,transform=model
    data=torch.stack([transform(x) for x in rgb]).cuda()
    if not np.allclose(K[:,0,0],K[0,0,0]):raise ValueError('External clip intrinsics differ')
    with torch.inference_mode():out=net.infer(data,f_px=float(K[0,0,0]))
    depth=out['depth'].cpu().float().numpy()
    return dict(depth=depth),dict(input_resolution=list(data.shape[-2:]),output_resolution=list(depth.shape[1:]),
                        views=len(rgb),known_pose_input=False,metric_confirmed=True,
                        scale='official focal-conditioned axial metric depth; calibrated sensor fx, no GT depth')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm',choices=('MDA','DA3-Giant','DepthPro2'),required=True)
    p.add_argument('--repo',type=Path,required=True);p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--dependencies',type=Path);p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--memory-gib',type=float,default=25.);p.add_argument('--only',nargs='*',default=());p.add_argument('--verify-hook-only',action='store_true')
    p.add_argument('--retain-observations',action='store_true',help='Save native outputs for all 13 input views')
    a=p.parse_args()
    if not sys.flags.isolated:raise ValueError('External model process must use Python -I')
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(min(1.,a.memory_gib*2**30/torch.cuda.get_device_properties(0).total_memory))
    torch.manual_seed(0)
    result=dict(arm=a.arm,repo_commit=subprocess.check_output(['git','-C',str(a.repo),'rev-parse','HEAD'],text=True).strip(),
                frames=[],skips=[],python=sys.version.split()[0],torch=torch.__version__)
    dest=a.output/a.arm
    if a.arm=='DepthPro2':net,metadata=depthpro_model(a.repo,a.weights,a.dependencies)
    else:net,metadata=mda_model(a.repo,a.weights,a.arm)
    result['model']=metadata
    if a.verify_hook_only:
        if a.arm!='MDA':raise ValueError('Only MDA has the mixture hook')
        checks=[]
        for scene,frames,K,poses,rgb in source(a.input):
            with torch.no_grad():
                answer=net.inference(mda_views(rgb,K,poses),torch.device('cuda'),cam_inp=True,gt_cam_output=False,
                                     output_normalize=False,use_sky_mask=True)
            sel=[int(np.where(frames==f)[0][0]) for f in (1,30,60)]
            raw=answer['depth'][0].detach().cpu().float().numpy()[sel]
            with np.load(dest/scene/'native.npz') as prev:
                hooked=prev['depth']
            ok=np.array_equal(raw,hooked)
            checks.append(dict(scene=scene,frames=[1,30,60],bitwise_equal=bool(ok),
                               max_abs=float(np.max(np.abs(raw-hooked)))))
            del answer
            print('MDA_HOOK_VERIFY',scene,ok,flush=True)
            torch.cuda.empty_cache()
        write(dest/'hook-verification.json',dict(frames=45,passed=sum(3 for v in checks if v['bitwise_equal']),rows=checks))
        if not all(v['bitwise_equal'] for v in checks):raise ValueError('Hook verification did not reproduce archived evaluated frames')
        return
    verified=False
    for scene,frames,K,poses,rgb in source(a.input):
        if a.only and scene.split('-')[1] not in a.only:continue
        packet=dest/scene/'native.npz'
        if packet.is_file() and packet.with_suffix('.json').is_file():
            if a.retain_observations:
                with np.load(packet) as cached:
                    if not np.array_equal(cached['frames'],frames) or 'sensor_fx' not in cached:
                        raise ValueError(f'Full-window native cache mismatch: {packet}')
            old=json.loads(packet.with_suffix('.json').read_text())
            result['frames'].append(old);verified|=bool(old.get('hook_final_depth_bitwise'));continue
        start=time.monotonic()
        try:
            torch.cuda.reset_peak_memory_stats()
            if a.arm=='DepthPro2':fields,metadata=depthpro_predict(net,rgb,K)
            else:fields,metadata=mda_predict(net,a.arm,rgb,K,poses,not verified)
            if a.arm=='MDA':verified=True
            retained=frames if a.retain_observations else np.asarray([1,30,60])
            sel=[int(np.where(frames==f)[0][0]) for f in retained]
            arrays={k:v[sel] if v.shape[0]==len(frames) else v for k,v in fields.items()}
            if a.retain_observations:
                arrays['sensor_fx']=K[:,0,0]
            pack(packet,frames=retained,**arrays)
            row=dict(scene=scene,seconds=time.monotonic()-start,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                     **metadata)
            if a.retain_observations and a.arm=='DepthPro2':
                row['sensor_fx_px']=float(K[0,0,0])
            write(packet.with_suffix('.json'),row);result['frames'].append(row)
            print('EXT_DONE',a.arm,scene,round(row['seconds'],2),flush=True)
        except (RuntimeError,OSError,ValueError,KeyError,AssertionError) as e:
            row=dict(scene=scene,reason=str(e));result['skips'].append(row)
            print('EXT_SKIP',a.arm,scene,str(e),flush=True)
            torch.cuda.empty_cache()
    write(dest/'receipt.json',result)


if __name__=='__main__':main()
