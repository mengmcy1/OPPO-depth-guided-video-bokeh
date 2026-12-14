"""Locked depth/optical scoring and candidate diagnostics for N/W/WV."""
import argparse
from collections import Counter
from functools import lru_cache
import math
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt,minimum_filter
import torch
from torch.nn import functional as F

from route3_v2data_thin_depth_train import OUT,BASE,START,ARMS,PAIR
from route3_v2data_stage1_da3_farhyp import ABLATION,model
from route3_v2data_stage1_da3_farhyp_eval import paired_rods
from route3_v2data_prior_ablation import adapted,read
import route3_v2data_prior_metrics as metrics
from route3_v2data_A_video import head,cloud
from route3_v2data_B_inputs import supervision
from route3_v2data_stage2_eval import f2_for
from route3_v2data_stage1_evaluate import p2_focus
from route3_v2data_E0_v4_optics import render
from route3_v2data_E_labels import inverse,stats
from route3_v2data_ffgs import score_support
from route3_ovg_subpixel import save_npz,save_json
from route3_upper_bound_evaluate import display
from src.aperture_renderer import aperture_disk
from src.ovg_tear_head import tear_features
from src.c1_bokehme import region_sse
from src.ovg_optics import raster

POSITIONS=('local','final')
READOUTS=('R1','R2','R3')
EXTERNAL=('MDA','DA3-Giant','DepthPro2')


def network(arm,step=10000):
    net=model('cuda')
    file=START if arm=='A' else BASE/arm/'checkpoints'/f'step-{step:06d}.pt'
    ck=torch.load(file,map_location='cpu',weights_only=True)
    net.load_state_dict(dict(ck['model'],**ck['ema']),strict=False)
    net.local_search='legacy8' if arm=='A' else arm
    net.capture_local_cost=True
    return net.eval()


def ratios(values,gt):
    e=np.abs(values-gt)
    return dict(pixels=int(len(e)),p50=float(np.median(e)) if len(e) else None,
                p95=float(np.quantile(e,.95)) if len(e) else None,
                within_3pct=int((e<=.03*np.maximum(gt,1e-9)).sum()))


def boundary(pred,ref,valid):
    # SMD-Nets SEE3/SEE5 using inverse meters as disparity; no normalization.
    # Edge threshold = 3% relative inverse step, tolerance = 2 px.
    gt=inverse(ref['gt']);b=ref['boundary']&valid
    edge=np.zeros_like(valid)
    for axis in (0,1):
        a=np.take(pred,range(pred.shape[axis]-1),axis=axis)
        c=np.take(pred,range(1,pred.shape[axis]),axis=axis)
        hit=np.abs(a-c)>.03*np.maximum(a,c)
        if axis==0:edge[:-1]|=hit;edge[1:]|=hit
        else:edge[:,:-1]|=hit;edge[:,1:]|=hit
    edge&=valid
    near=lambda m:cv2.dilate(m.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
    precision=int((edge&near(b)).sum());recall=int((b&near(edge)).sum())
    p=precision/max(1,int(edge.sum()));r=recall/max(1,int(b.sum()))
    out=dict(pred_edges=int(edge.sum()),gt_edges=int(b.sum()),precision_hits=precision,
             recall_hits=recall,F1=2*p*r/(p+r) if p+r else 0.)
    h,w=gt.shape
    tmp=np.pad(np.where(valid,gt,np.nan),2,constant_values=np.nan)
    for k in (3,5):
        e=np.full_like(gt,np.inf)
        for dy in range(-k//2+1,k//2+1):
            for dx in range(-k//2+1,k//2+1):
                step=abs(pred-tmp[2+dy:2+dy+h,2+dx:2+dx+w])
                e=np.fmin(e,step)
        q=e[b&np.isfinite(e)]
        out[f'SEE{k}']=dict(pixels=int(q.size),sum=float(q.astype(np.float64).sum()),
                             avg=float(q.mean()) if len(q) else None,
                             above_0_03=int((q>.03).sum()),above_0_10=int((q>.10).sum()))
    return out


def frame_depth(pred,ref,valid,zones):
    gt=inverse(ref['gt'])
    result=dict(rod_gap=paired_rods(ref,zones,pred),boundary=boundary(pred,ref,valid),
                errors={k:ratios(pred[m],gt[m]) for k,m in dict(zones,all=valid).items()})
    return result


def half_width(bins,labels):
    # Asymmetric half-distance to the adjacent bin on the side of the label.
    # End bins use the adjacent spacing, never the distance to the next valid bin.
    left=np.concatenate((bins[:,1:2]-bins[:,:1],np.diff(bins,axis=1)),axis=1)
    right=np.concatenate((np.diff(bins,axis=1),bins[:,-1:]-bins[:,-2:-1]),axis=1)
    return .5*np.where(labels[:,None]>=bins,right,left)+1e-7


def nearest(bins,gt,mask):
    err=np.abs(bins-gt[:,None]);good=mask.any(-1)
    index=np.where(mask,err,np.inf).argmin(-1)
    ix=np.arange(len(gt));diff=err[ix,index]
    half=half_width(bins,gt)[ix,index]
    rel=diff/np.maximum(gt,1e-8)
    return good,rel,(diff<=half)&good,(rel<=.03)&good


def compact_nearest(data):
    good,rel,hh,c3=data
    v=rel[good]
    return dict(candidates_present=int(good.sum()),half_hit=int(hh.sum()),three_pct_hit=int(c3.sum()),
                relative_p50=float(np.median(v)) if len(v) else None,
                relative_p90=float(np.quantile(v,.9)) if len(v) else None)


def candidate_diagnostic(diag,ref,zones,local_map,final_map):
    gt=inverse(ref['gt']); h,w=diag['shape']
    a={k:v.cpu().numpy() for k,v in diag.items() if torch.is_tensor(v)}
    loc=np.full((h,w),-1,np.int32)
    loc[a['y'],a['x']]=np.arange(len(a['y']))
    result={};curves=[];arrays={}
    # nearest opposite region defines two GT surfaces as in paired_rods.
    opposite={}
    for zone,other in (('rod','gap'),('gap','rod')):
        if zones[other].any():
            dist,index=distance_transform_edt(~zones[other],return_indices=True)
            opposite[zone]=(gt[tuple(index)],dist)
        else:opposite[zone]=(np.zeros_like(gt),np.full(gt.shape,np.inf))
    for zone in ('rod','gap'):
        y,x=np.nonzero(zones[zone]);idx=loc[y//4,x//4];entered=idx>=0
        yy,xx,ids=y[entered],x[entered],idx[entered]
        state=a['view_state'][ids]
        known=(state>=2).any(axis=(1,2));projected=(state>0).any(axis=(1,2))
        unknown_only=projected&~known
        # Unknown-only remains valid in inference but is not part of the known-depth
        # diagnostic denominator. Mixed known+unknown is counted separately.
        row=dict(pixels=int(len(y)),not_searched=int((~entered).sum()),
                 no_projection=int((~projected).sum()),unknown_only=int(unknown_only.sum()),
                 known_and_unknown=int((known&(state==1).any(axis=(1,2))).sum()),
                 projected_known=int(known.sum()),view_state_counts={str(s):int((state==s).sum()) for s in range(4)})
        yy,xx,ids=yy[known],xx[known],ids[known]
        bins=a['bins'][ids];valid=a['valid'][ids];cost=a['cost'][ids]
        labels=gt[yy,xx]; oth,dist=opposite[zone];other=oth[yy,xx]
        has_other=(dist[yy,xx]<=6)&(other>0)&(abs(labels-other)>.03*np.maximum(labels,other))
        if not len(labels):result[zone]=row;continue
        alln=nearest(bins,labels,np.ones_like(valid,bool));effective=nearest(bins,labels,valid)
        row.update(continuous_inside=int(((labels>=bins[:,0])&(labels<=bins[:,-1])).sum()),
                   all_candidates=compact_nearest(alln),valid_candidates=compact_nearest(effective),
                   no_valid=int((~valid.any(1)).sum()))
        masked=np.where(valid,cost,-np.inf)
        best=masked.argmax(1); ix=np.arange(len(labels));has=valid.any(1)
        bestz=bins[ix,best];hc=half_width(bins,labels)[ix,best];ho=half_width(bins,other)[ix,best]
        main_correct=has&(abs(bestz-labels)<=hc)
        main_other=has&has_other&(abs(bestz-other)<=ho)
        # Disjoint assignment if both half-width windows overlap.
        main_other &= ~main_correct | (abs(bestz-other)<abs(bestz-labels))
        main_correct &= ~main_other
        row['main_peak']=dict(correct=int(main_correct.sum()),opposite=int(main_other.sum()),
                              neither=int((has&~main_correct&~main_other).sum()),no_valid=int((~has).sum()))
        left=np.pad(masked[:,:-1],((0,0),(1,0)),constant_values=-np.inf)
        right=np.pad(masked[:,1:],((0,0),(0,1)),constant_values=-np.inf)
        peak=valid&(masked>=left)&(masked>=right)&((masked>left)|(masked>right))
        pc=peak&(abs(bins-labels[:,None])<=half_width(bins,labels))
        po=peak&(abs(bins-other[:,None])<=half_width(bins,other))&has_other[:,None]
        i1=np.where(pc,masked,-np.inf).argmax(1);i2=np.where(po,masked,-np.inf).argmax(1)
        dual=pc.any(1)&po.any(1)&(abs(i1-i2)>=2)
        p=a['prob'][ids]*valid
        p=p/np.maximum(p.sum(1,keepdims=True),1e-20)
        flat=has&(p.max(1)<2/np.maximum(valid.sum(1),1))
        r1=local_map['R1'][yy,xx]
        lo=np.minimum(bins[ix,i1],bins[ix,i2]);hi=np.maximum(bins[ix,i1],bins[ix,i2])
        between=dual&(r1>lo)&(r1<hi)
        # Explicit joint same-pixel flags; code bit 0 candidate, bit 1 correct peak, bit 2 between.
        bits=effective[2].astype(np.uint8)+2*main_correct.astype(np.uint8)+4*between.astype(np.uint8)
        row['WM_flags']={str(i):int((bits==i).sum()) for i in range(8)}
        row['dual_peaks']=int(dual.sum());row['flat']=int(flat.sum())
        row['readouts']={}
        for group,sel in (('all_known',np.ones(len(labels),bool)),('dual_peaks',dual),('flat',flat)):
            row['readouts'][group]={position:{r:ratios(values[r][yy[sel],xx[sel]],labels[sel]) for r in READOUTS}
                                      for position,values in [('local',local_map),('final',final_map)]}
        arrays[zone+'/flags']=bits
        arrays[zone+'/all_relative']=alln[1][alln[0]].astype(np.float32)
        arrays[zone+'/valid_relative']=effective[1][effective[0]].astype(np.float32)
        arrays[zone+'/pixel_yx']=np.stack((yy,xx),-1).astype(np.int16)
        arrays[zone+'/dual']=dual
        arrays[zone+'/flat']=flat
        for kind,flag,limit in [('dual',dual,3),('flat',flat,2)]:
            seen=set()
            for index in np.flatnonzero(flag):
                cell=int(ids[index])
                if cell in seen:continue
                seen.add(cell)
                curves.append(dict(kind=kind,zone=zone,pixel=[int(yy[index]),int(xx[index])],cell=[int(a['y'][cell]),int(a['x'][cell])],
                                   gt=float(labels[index]),other_gt=float(other[index]),bins=bins[index].tolist(),
                                   prob=p[index].tolist(),valid=valid[index].tolist(),best=int(best[index]),R1=float(r1[index])))
                if len(seen)>=limit:break
        result[zone]=row
    return result,curves,arrays


def quarter_local(net,p,shape):
    diag=net.local_cost_diagnostics[0]
    z=F.interpolate(p['fused_depth'].reciprocal()[:,None],shape,mode='bilinear',align_corners=False)[0,0].clone()
    z[diag['y'],diag['x']]=diag['local']+diag['delta']
    return z.cpu().numpy()


def zero_score(cl,K,focus,unit,frame,x,*,background_at=None):
    center=K.new_zeros((1,2))
    fill=(background_at(focus,center) if background_at is not None
          else f2_for(unit,None,frame,x,focus,center,version='v2'))
    pin=display(x['rgb'][0].permute(1,2,0).cpu().numpy())
    full=np.ones(pin.shape[:2],bool)
    return {k:region_sse(display(raster(cl,K,focus,center,512,512,bg)[0].cpu().numpy()),pin,full)
            for k,bg in [('visible',None),('combined',fill)]}


def optics(pred,tear,unit,frame,x,K,ref,zones,cases,*,modes=('P','G'),tear_on=True,panel=True,fill_cache=None,background_at=None,score_intrinsics=None,aperture_scale=1.,
           visible_scene=None,focus_distances=None):
    if not np.isfinite(aperture_scale) or aperture_scale<=0:
        raise ValueError("Positive finite aperture radius multiplier required")
    z=pred['depth1'][0];rgb=x['rgb'][0].permute(1,2,0)
    field=None
    if visible_scene is None and tear_on:
        feature=tear_features(pred['features'],x['rgb'],z[None].reciprocal()).half().float()
        field=(tear(feature).sigmoid()[0]>.5).cpu().numpy()
    cl=cloud(rgb,z,K,field) if visible_scene is None else visible_scene
    rows=[];pics={};skips=[]
    support_K=K.cpu().numpy() if score_intrinsics is None else score_intrinsics
    def background(focus,pupil):
        if background_at is not None:return background_at(focus,pupil)
        return f2_for(unit,None,frame,x,focus,pupil,version='v2')
    for case,subject,truth,support,region,gt_focus in cases:
        stop=case['fstop']
        own=(p2_focus(pred.get('focus_depth',z).cpu().numpy(),subject) if focus_distances is None
             else focus_distances[case['id']])
        pupil=aperture_disk(64,.05/(2*stop)*aperture_scale,device=K.device,dtype=K.dtype)
        masks=dict(score_support(unit,unit.name,case,ref,support_K),**{'rod_gap_roi':zones['rod']|zones['gap'],
                     'rod_roi':zones['rod'],'gap_roi':zones['gap']})
        masks[region]=support
        for mode,focus in [('P',own),('G',gt_focus)]:
            if mode not in modes:continue
            try:
                if focus is None:raise ValueError('Empty shared subject')
                cache_key=(float(focus),float(stop),float(aperture_scale))
                if mode=='G' and fill_cache is not None:
                    if cache_key not in fill_cache:
                        fill_cache[cache_key]=background(focus,pupil)
                    fill=fill_cache[cache_key]
                else:fill=background(focus,pupil)
                image=render(cl,None,K,focus,pupil,fill)[0]
                scores={k:region_sse(image,truth,m) for k,m in masks.items()}
                if any(scores[k]['pixels']!=int(m.sum()) for k,m in masks.items()):
                    raise ValueError('Nonfinite score support')
                rows.append(dict(case=case['id'],mode=mode,stop=stop,focus_index=case['focus_index'],
                    region=region,**{'对焦距离':float(focus)},gt_focus=float(gt_focus),scores=scores))
                if panel and frame==30 and stop==1.4:
                    pics[case['id']+'/'+mode]=image
                    pics[case['id']+'/truth']=truth
            except (OSError,RuntimeError,ValueError,KeyError) as e:
                skips.append(dict(case=case['id'],mode=mode,reason=str(e)))
    zero=zero_score(cl,K,1.4,unit,frame,x,background_at=background_at)
    return rows,pics,zero,skips


@lru_cache(maxsize=1)
def world_for(unit):
    from route3_v2data_B_labels import StaticWorld
    return StaticWorld(unit/'labels/scene-geometry.npz',512)


def oracle_grid(unit,frame):
    # Camera rays in local_cost have pixel centers (4x+2,4y+2), not
    # an adjacent native pixel's center (4x+2.5,4y+2.5). Ray-trace them.
    from route3_ovg_subpixel import intersect
    dest=OUT/'quarter-GT'/unit.name/f'f{frame:03d}.npz'
    if dest.is_file():
        with np.load(dest) as a:return a['inverse']
    yy,xx=np.mgrid[:128,:128]
    xy=np.stack((xx*4+1.5,yy*4+1.5),-1).reshape(-1,2)
    depth,_,ids=intersect(world_for(unit),frame,xy,1)
    z=depth.reshape(128,128)
    rho=np.divide(1,z,out=np.full_like(z,np.nan),where=z>0)
    save_npz(dest,inverse=rho,object_id=ids.reshape(128,128))
    return rho


def mixed_cells(ref,zones,valid):
    h,w=valid.shape
    grid=lambda a:a.reshape(h//4,4,w//4,4).transpose(0,2,1,3).reshape(h//4,w//4,16)
    rods=grid(zones['rod']).any(-1);gaps=grid(zones['gap']).any(-1)
    ids=grid(ref['object_id']);v=grid(valid)
    same=v.all(-1)&(ids==ids[...,:1]).all(-1)&~grid(ref['boundary']).any(-1)
    return {'single_surface':same.repeat(4,0).repeat(4,1)&valid,
            'rod_gap_mixed':(rods&gaps).repeat(4,0).repeat(4,1)&valid,
            'other_grid':(~same&~(rods&gaps)).repeat(4,0).repeat(4,1)&valid}


@torch.inference_mode()
def evaluate(arm,step,pose_mode,only=()):
    from route3_v2data_da3_pose_audit import OUT as BLIND
    from route3_v2data_da3_pose_correction import set_scale
    from route3_v2data_A_modules import mapped,native_path
    metrics.gpu_setup(dict(training=dict(max_process_gpu_gib=8)))
    net=network(arm,step);tear=head();start=monotonic()
    name_arm=arm if step==10000 else f'{arm}-{step}'
    for job in metrics.jobs():
        cohort,name,frame,unit,entry,_=job
        if cohort!='development' or (only and name.split('-')[1] not in only):continue
        dest=OUT/'eval'/pose_mode/name_arm/name/f'f{frame:03d}'
        if (dest/'report.json').is_file():continue
        try:
            item,x,k,ref,valid,zones,cases,skips=metrics.area_data(job,PAIR)
            K=x['K'].new_tensor(k)
            inputs=adapted(x,item,'R6' if pose_mode=='estimated' else 'R5',ABLATION)
            if pose_mode=='estimated':inputs=set_scale(inputs,read(BLIND/'blind-scales.json')[name]['multiplier'])
            net.local_oracle=K.new_tensor(oracle_grid(unit,frame))[None]
            rlist=READOUTS if pose_mode=='provided' and step==10000 else ('R1',)
            local={};final={};diag=None;scored={};pictures={};skips=list(skips);fill_cache={}
            for r in rlist:
                net.local_readout=r
                pred=net(inputs,protect_residual=True,render_heads=False,return_features=True)
                d=net.local_cost_diagnostics[0]
                if r=='R1':diag=d
                loc=quarter_local(net,pred,d['shape']);local[r]=loc.repeat(4,0).repeat(4,1)
                final[r]=pred['inverse1'][0].cpu().numpy()
                if len(rlist)==1:
                    rows,pic,zero,errors=([],{},None,[]) if step==5000 else optics(pred,tear,unit,frame,x,K,ref,zones,cases)
                else:rows,pic,zero,errors=optics(pred,tear,unit,frame,x,K,ref,zones,cases,fill_cache=fill_cache)
                scored[r]=dict(local=frame_depth(local[r],ref,valid,zones),final=frame_depth(final[r],ref,valid,zones),
                                  optical=rows,zero=zero)
                if r=='R3':
                    scored[r]['grid_groups']={p:{k:ratios(v[m],inverse(ref['gt'])[m]) for k,m in mixed_cells(ref,zones,valid).items()}
                                               for p,v in [('local',local[r]),('final',final[r])]}
                if arm=='A' and r=='R1' and step==10000 and pose_mode=='provided':
                    no,pic0,z0,err0=optics(pred,tear,unit,frame,x,K,ref,zones,cases,tear_on=False)
                    scored['no-tear']=dict(optical=no,zero=z0)
                    pictures.update({'no-tear/'+k:v for k,v in pic0.items()})
                    errors+=err0
                pictures.update({r+'/'+k:v for k,v in pic.items()})
                skips.extend(dict(readout=r,**e) for e in errors)
                del pred
            curves=[];diagresult={}
            if len(rlist)==3:
                diagresult,curves,flags=candidate_diagnostic(diag,ref,zones,local,final)
                save_npz(dest/'wm-flags.npz',**flags)
            roi={}
            for tag,m in [('small_gap_dual',None),('lamp_corner_f030',None)]:
                slug=name.split('-')[1]
                if tag=='small_gap_dual' and slug=='003':
                    lab=supervision(unit,frame,('depth1','depth2','valid_dual'))
                    m=valid&lab['valid_dual']&(lab['depth2']<=1.15*lab['depth1'])
                if tag=='lamp_corner_f030' and slug=='008' and frame==30:
                    m=np.zeros(valid.shape,bool);m[246:270,222:240]=True;m&=valid&np.isin(ref['object_id'],ref['foreground'])
                if m is not None:roi[tag]={r:ratios(z[m],inverse(ref['gt'])[m]) for r,z in final.items()}
            save_npz(dest/'depths.npz',**{f'{r}/final':z for r,z in final.items()},
                      **{f'{r}/local':z[::4,::4] for r,z in local.items()})
            if pictures:save_npz(dest/'pictures.npz',**pictures)
            save_json(dest/'report.json',dict(arm=name_arm,scene=name,frame=frame,pose=pose_mode,readouts=scored,
                     candidates=diagresult,curves=curves,roi=roi,skips=skips,seconds=monotonic()-start))
            print('THIN_EVAL',pose_mode,name_arm,name,frame,len(curves),flush=True)
        except (OSError,RuntimeError,ValueError,KeyError,AssertionError) as e:
            save_json(dest/'failure.json',dict(scene=name,frame=frame,arm=name_arm,pose=pose_mode,reason=str(e)))
            print('THIN_EVAL_SKIP',name_arm,name,frame,str(e),flush=True)
            torch.cuda.empty_cache()


@torch.inference_mode()
def supplement(arm):
    metrics.gpu_setup(dict(training=dict(max_process_gpu_gib=6)))
    net=network(arm);tear=head()
    for job in metrics.jobs():
        cohort,name,frame,unit,entry,_=job
        if cohort!='development':continue
        dest=OUT/'eval/provided'/arm/name/f'f{frame:03d}'
        if not (dest/'report.json').is_file():continue
        if (dest/'candidate-exact.json').exists():continue
        item,x,k,ref,valid,zones,cases,skips=metrics.area_data(job,PAIR)
        inputs=adapted(x,item,'R5',ABLATION);K=x['K'].new_tensor(k)
        # Early A replay used a neighboring saved center sample. Keep that
        # archive untouched; exact quarter ray is the reported R3 instead.
        exact=dest/'R3-exact'
        if not (exact/'report.json').is_file():
            net.local_readout='R3';net.local_oracle=K.new_tensor(oracle_grid(unit,frame))[None]
            pred=net(inputs,protect_residual=True,render_heads=False,return_features=True)
            loc=quarter_local(net,pred,net.local_cost_diagnostics[0]['shape'])
            fin=pred['inverse1'][0].cpu().numpy()
            rows,pictures,zero,errors=optics(pred,tear,unit,frame,x,K,ref,zones,cases)
            ll=loc.repeat(4,0).repeat(4,1)
            result=dict(local=frame_depth(ll,ref,valid,zones),final=frame_depth(fin,ref,valid,zones),optical=rows,zero=zero,
                         grid_groups={p:{k:ratios(v[m],inverse(ref['gt'])[m]) for k,m in mixed_cells(ref,zones,valid).items()}
                                      for p,v in [('local',ll),('final',fin)]})
            save_npz(exact/'depths.npz',**{'R3/local':loc,'R3/final':fin})
            if pictures:save_npz(exact/'pictures.npz',**{'R3/'+k:v for k,v in pictures.items()})
            save_json(exact/'report.json',dict(R3=result,skips=errors,label='exact quarter-center GT ray from registered mesh, not nearest native pixel'))
            del pred
        if not (zones['rod']|zones['gap']).any():
            save_json(dest/'candidate-exact.json',dict(metrics={},curves=[]));continue
        net.local_readout='R1'
        pred=net(inputs,protect_residual=True,render_heads=False)
        with np.load(dest/'depths.npz') as a,np.load(exact/'depths.npz') as b:
            local={r:(b if r=='R3' else a)[r+'/local'].repeat(4,0).repeat(4,1) for r in READOUTS}
            final={r:(b if r=='R3' else a)[r+'/final'] for r in READOUTS}
        if not np.array_equal(pred['inverse1'][0].cpu().numpy(),final['R1']):
            raise ValueError('Candidate-only replay changed frozen R1')
        result,curves,flags=candidate_diagnostic(net.local_cost_diagnostics[0],ref,zones,local,final)
        save_npz(dest/'candidate-raw.npz',**flags)
        save_json(dest/'candidate-exact.json',dict(metrics=result,curves=curves))
        print('THIN_SUPPLEMENT',arm,name,frame,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--arm',choices=('A',*ARMS),required=True)
    p.add_argument('--step',type=int,default=10000);p.add_argument('--pose',choices=('provided','estimated'),default='provided')
    p.add_argument('--only',nargs='*',default=());p.add_argument('--supplement',action='store_true')
    a=p.parse_args()
    # Per-arm output lock prevents the follow chain and a parallel evaluator
    # from ever writing the same case simultaneously. Acquire before CUDA.
    import fcntl
    lock=OUT/'eval'/'.locks'/f'{a.pose}-{a.arm}-{a.step}.lock'
    lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX)
        supplement(a.arm) if a.supplement else evaluate(a.arm,a.step,a.pose,a.only)
