"""Thin-match fixed-support paired depth, visibility and K64 evaluation."""
import argparse
from collections import Counter
from functools import lru_cache
from pathlib import Path
from time import monotonic
import json
import numpy as np
import torch

import route3_v2data_prior_metrics as metrics
from route3_v2data_thin_match_train import (OUT, ROOT, PAIR, THRESHOLDS, ARMS, START, setup,
                    frozen, label_fields, counts_coverage, coverage, key)
from route3_v2data_thin_depth_train import OUT as THIN_DEPTH
from route3_v2data_thin_depth_eval import optics
from route3_v2data_prior_ablation import adapted, read, OUT as ABLATION
from route3_v2data_da3_pose_audit import OUT as BLIND
from route3_v2data_da3_pose_correction import set_scale
from route3_v2data_stage1_da3_farhyp_eval import paired_rods
from route3_v2data_A_video import head
from route3_ovg_subpixel import save_json, save_npz
from src.ovg_thin_match import ThinMatch, search_mask, pairs, centres_at, bins_at, visibility

STATES={0:'no_projection',1:'unknown_only',2:'known_accepted',3:'known_rejected',4:'not_routed'}

# The original run deliberately retains the pre-registered unconstrained s.
# Negative g reverses the proposal's direction; learned probabilities and peak
# locations are diagnostic, not interpretable as matching depth in that case.
GATE_INTERPRETATION = 'g<0 时不可按“匹配深度”解读主峰落点、学习后读出与学习后平坦率；固定温度8的原始分数平坦率、实际写回ρ_new与成片仍为主要证据。'


def load_arm(arm,step):
    p=OUT/'training'/arm/'checkpoints'/f'step-{step:06d}.pt'
    model=ThinMatch().cuda().eval()
    ck=torch.load(p,map_location='cpu',weights_only=True)
    model.load_state_dict(ck['ema'])
    return model


def eval_labels(item):
    p=OUT/'dev-labels'/(key(item)+'.npz')
    if not p.exists():
        gt,valid,rod,gap=label_fields(item,dev=True)
        save_npz(p,gt=gt,reliable=valid,rod=rod,gap=gap,pairs=pairs(gt,rod,gap,valid))
    with np.load(p) as d:return {k:d[k] for k in d.files}


def quant(v):
    v=np.asarray(v).reshape(-1)
    v=v[np.isfinite(v)]
    return dict(n=len(v),p10=float(np.quantile(v,.1)) if len(v) else None,p50=float(np.median(v)) if len(v) else None,
                p90=float(np.quantile(v,.9)) if len(v) else None,p95=float(np.quantile(v,.95)) if len(v) else None)


def gate_vectors(data,arm):
    """All routed pixels, not the 20k normal-pixel matching subset."""
    mask=data['mask']
    a=data['A'];h=data[arm+'_hat'];g=data[arm+'_gate'];z=data['gt']
    valid=data['gt_valid'] & np.isfinite(z) & (z>0) & np.isfinite(a) & (a>0) & np.isfinite(h) & (h>0)
    out={'all_gate':np.asarray(g[mask],np.float32)}
    for name in ('rod','gap','normal'):
        m=mask & valid & data['gate_'+name]
        aa,hh,gg,zz=(v[m] for v in (a,h,g,z))
        proposal=np.sign(hh-aa)
        target=np.sign(1/zz-aa)
        out[name]=dict(gate=gg,log_ratio=np.log(hh/aa),
                       proposal=proposal,target=target)
    return out


def gate_count(v):
    sign={'positive':v>0,'negative':v<0,'zero':v==0}
    counts={k:int(m.sum()) for k,m in sign.items()}
    return dict(**quant(v),**counts,
                fractions={k:n/len(v) if len(v) else None for k,n in counts.items()},
                by_sign={k:quant(v[m]) for k,m in sign.items()})


def summarize_gate_vectors(v):
    result={'all_routed_gate':gate_count(v['all_gate'])}
    for name in ('rod','gap','normal'):
        d=v[name];p,t,g=d['proposal'],d['target'],d['gate']
        agree=p==t
        nonzero=t!=0
        active=g!=0
        # Exact sign; zero is its own category. Also expose nonzero-GT and
        # nonzero-g subsets so ties and unavailable proposals cannot inflate
        # the interpretation of the direction-consistency numerator.
        result[name]=dict(gate=gate_count(g),log_hat_over_A=quant(d['log_ratio']),
             direction=dict(pixels=len(p),same=int(agree.sum()),rate=float(agree.mean()) if len(p) else None,
                            proposal_zero=int((p==0).sum()),target_zero=int((t==0).sum()),
                            nonzero_gt_pixels=int(nonzero.sum()),nonzero_gt_same=int((agree&nonzero).sum()),
                            nonzero_gt_rate=float(agree[nonzero].mean()) if nonzero.any() else None,
                            nonzero_gate_pixels=int(active.sum()),nonzero_gate_same=int((agree&active).sum()),
                            nonzero_gate_rate=float(agree[active].mean()) if active.any() else None),
             interpretation=GATE_INTERPRETATION)
    return result


def pair_arrays(rho,gt,pp,mask,state):
    zr=gt.ravel()[pp[:,0]];zg=gt.ravel()[pp[:,1]]
    ar=rho.ravel()[pp[:,0]];ag=rho.ravel()[pp[:,1]]
    return dict(pair_gt_ratio=zg/zr,pair_ratio=ar/ag,pair_ratio_error=abs(np.log(ar/ag)-np.log(zg/zr)),
                rod_log_error=abs(np.log(ar*zr)),gap_log_error=abs(np.log(ag*zg)),
                rod_meter_error=abs(1/ar-zr),gap_meter_error=abs(1/ag-zg),
                route_count=mask.ravel()[pp].sum(1),pair_states=state.ravel()[pp])


def pair_summary(arr):
    res={k:quant(arr[k]) for k in ('pair_gt_ratio','pair_ratio','pair_ratio_error','rod_log_error','gap_log_error',
                                   'rod_meter_error','gap_meter_error')}
    res['routes']={str(i):int((arr['route_count']==i).sum()) for i in range(3)}
    res['visibility']={}
    for k,st in STATES.items():
        out={}
        for i,side in enumerate(('rod','gap')):
            m=arr['pair_states'][:,i]==k
            out[side]={q:quant(arr[q][m]) for q in ('pair_ratio_error','pair_ratio',side+'_log_error',side+'_meter_error')}
        res['visibility'][st]=out
    res['joint_states']={f'{STATES[i]}/{STATES[j]}':int(((arr['pair_states'][:,0]==i)&(arr['pair_states'][:,1]==j)).sum())
                       for i in STATES for j in STATES}
    return res


def connected_by_state(ref,zones,rho,state):
    # Exactly the registered connected rod segments, with each segment
    # assigned the modal visibility category of its rod and its gap endpoints.
    import cv2
    from scipy.ndimage import distance_transform_edt
    rod,gap=zones['rod'],zones['gap']
    result={side:{name:Counter() for name in STATES.values()} for side in ('rod','gap')};result['joint']={}
    if not rod.any() or not gap.any():return result
    dist,xy=distance_transform_edt(~gap,return_indices=True)
    gt=np.divide(1.,ref['gt'],where=ref['gt']>0,out=np.zeros_like(ref['gt']))
    gy,gx=xy;other=gt[gy,gx]
    close=rod&(dist<=6)&(gt>1.03*other);mid=.5*(gt+other)
    for y in range(0,rod.shape[0],16):
        for x in range(0,rod.shape[1],16):
            tile=np.s_[y:y+16,x:x+16]
            if not close[tile].any():continue
            for identity in np.unique(ref['object_id'][tile][close[tile]]):
                n,comp=cv2.connectedComponents((rod[tile]&(ref['object_id'][tile]==identity)).astype(np.uint8),connectivity=4)
                for j in range(1,n):
                    yy,xx=np.where((comp==j)&close[tile])
                    if not len(yy):continue
                    yy+=y;xx+=x;ay,ax=gy[yy,xx],gx[yy,xx]
                    r=bool((rho[yy,xx]>mid[yy,xx]).mean()>.5)
                    g=bool((rho[ay,ax]<mid[yy,xx]).mean()>.5)
                    v=dict(pairs=1,correct=int(r and g),rod_to_back=int(not r),gap_to_front=int(not g),matched_pixel_pairs=len(yy))
                    sr=STATES[int(np.bincount(state[yy,xx],minlength=5).argmax())]
                    sg=STATES[int(np.bincount(state[ay,ax],minlength=5).argmax())]
                    result['rod'][sr].update(v);result['gap'][sg].update(v)
                    result['joint'].setdefault(sr+'/'+sg,Counter()).update(v)
    return result


def state_map(info,shape,mask):
    out=np.full(shape,4,np.uint8)
    if not len(info.get('indices',[])):return out
    a=info['state']
    v=torch.where((a==2).any((1,2)),2,torch.where((a==3).any((1,2)),3,torch.where((a==1).any((1,2)),1,0)))
    out.ravel()[info['indices'].cpu().numpy()]=v.byte().cpu().numpy()
    return out


def match_summary(info,lab,pp,normal_idx,mask):
    rho=lab['gt'].ravel()
    indices=info['indices'].cpu().numpy()
    lookup=np.full(rho.size,-1,np.int32);lookup[indices]=np.arange(len(indices))
    rod,gap=lab['rod']&lab['reliable'],lab['gap']&lab['reliable']
    # All reliable rod/gap pixels and exactly 20k seeded normal samples
    # across the 45-frame development cohort. Non-routed counts retained.
    samples=np.unique(np.concatenate((np.flatnonzero(rod|gap),normal_idx)))
    ids=lookup[samples];chosen=ids>=0
    ids=ids[chosen];sampled=samples[chosen]
    res=dict(sample_pixels=len(samples),entered=len(ids))
    keep=torch.as_tensor(ids,device=info['indices'].device)
    arrays={name:info[name][keep].cpu().numpy() for name in ('bins','base','far','fallback','hat','new','gate','score','probability','valid','state')}
    arrays['indices']=sampled
    arrays['gt']=rho[sampled]
    arrays['zone']=np.where(rod.ravel()[sampled],0,np.where(gap.ravel()[sampled],1,2)).astype(np.uint8)
    by_index=np.full(len(rho),-1,np.int32);by_index[sampled]=np.arange(len(sampled))
    valid=arrays['valid']
    n=valid.sum(1);good=n>0
    raw=arrays['score'].astype(np.float64)*8
    raw=np.where(valid,raw,-1e10)
    raw=np.exp(raw-raw.max(1,keepdims=True))*valid
    raw=raw/np.maximum(raw.sum(1,keepdims=True),1e-12)
    arrays['raw_flat']=good&(raw.max(1)<2/np.maximum(n,1))
    arrays['learned_flat']=good&(arrays['probability'].max(1)<2/np.maximum(n,1))
    arrays['has']=good
    for name,prob in (('raw',raw),('learned',arrays['probability'])):
        win=prob.argmax(1);ix=np.arange(len(n))
        peaks=arrays['bins'][ix,win];half=np.where((win>=16)&arrays['fallback'],np.log(4)/30,np.log(16)/30)
        arrays[name+'_peak']=peaks;arrays[name+'_half_log_interval']=half
        arrays[name+'_correct']=good&(abs(np.log(peaks*rho[sampled]))<=half)
    # Pair-specific opposite surface identities, preserving repeated gap pairs.
    refs=by_index[pp]
    endpoint_shape=refs.shape
    for name in ('raw','learned'):
        categories=np.full(endpoint_shape,3,np.uint8) # 3 absent/invalid, 0 correct,1 other,2 neither
        for side in range(2):
            r=refs[:,side];other=pp[:,1-side];here=pp[:,side]
            v=(r>=0)
            v[v]=good[r[v]]
            p=r[v];peak=arrays[name+'_peak'][p];half=arrays[name+'_half_log_interval'][p]
            correct=abs(np.log(peak*rho[here[v]]))<=half
            opposite=abs(np.log(peak*rho[other[v]]))<=half
            categories[v,side]=np.where(correct,0,np.where(opposite,1,2))
        arrays[name+'_pair_peak']=categories
    # Save every routed candidate/view four-state separately once per frame.
    for zone,z in [('rod',0),('gap',1),('normal',2)]:
        m=arrays['zone']==z
        res[zone]=dict(sampled=int(((rod if z==0 else gap if z==1 else lab['reliable']&~rod&~gap).ravel()[samples]).sum()) if z<2 else len(normal_idx),
                       entered=int(m.sum()),valid=int((m&good).sum()),raw_flat=int((m&arrays['raw_flat']).sum()),
                       learned_flat=int((m&arrays['learned_flat']).sum()),gate=quant(arrays['gate'][m]))
    return res,arrays


@torch.no_grad()
def evaluate(pose,step,monitor=False,only=()):
    setup(12)
    net=frozen();tear=head()
    mods={k:load_arm(k,step) for k in ARMS}
    w=read(OUT/'window.json')['selected']
    t=monotonic()
    jobs=[j for j in metrics.jobs() if j[0]=='development']
    if len(jobs)!=45:raise ValueError(f'Development job count not 45: {len(jobs)}')
    for i,job in enumerate(jobs):
        _,name,frame,unit,entry,_=job
        if only and name.split('-')[1] not in only:continue
        root=OUT/('monitor-5000' if monitor else 'eval')/pose/name/f'f{frame:03d}'
        if (root/'report.json').exists():continue
        try:
            item,x,k,ref,valid,zones,cases,skips=metrics.area_data(job,PAIR)
            K=x['K'].new_tensor(k)
            inputs=adapted(x,item,'R6' if pose=='estimated' else 'R5',ABLATION)
            if pose=='estimated':inputs=set_scale(inputs,read(BLIND/'blind-scales.json')[name]['multiplier'])
            lab=eval_labels(item);pp=lab['pairs']
            base=net(inputs,protect_residual=True,render_heads=False,return_features=True)
            mask,old,rgb=search_mask(inputs,base,THRESHOLDS)
            bmask=mask[0].cpu().numpy();oldmask=old[0].cpu().numpy()
            normal=zones['normal']&lab['reliable']
            n=np.flatnonzero(normal)
            # 20,000 exact quota across 45 frames; each quota sampled uniformly
            # from that frame's common reliable normal region.
            quota=20000//45+(i<20000%45)
            normal_idx=np.random.default_rng([20261209,i]).choice(n,min(quota,len(n)),replace=False)
            data=dict(A=base['inverse1'][0].cpu().numpy(),mask=bmask,old_mask=oldmask,
                      rgb_detail=rgb[0].cpu().numpy(),gt=lab['gt'],reliable=lab['reliable'],
                      paired_indices=pp,rod=lab['rod'],gap=lab['gap'],rgb=inputs['rgb'][0].permute(1,2,0).cpu().numpy(),
                      normal_indices=normal_idx,gt_valid=valid,gate_rod=zones['rod'],gate_gap=zones['gap'],gate_normal=zones['normal'])
            rows={};pictures={};common_state=None;fill_cache={};diag_rows={};gate_rows={};prev_states=None
            for arm in ('A',*ARMS):
                if arm=='A':pred=base;info={}
                else:
                    pred,info=mods[arm](inputs,base,mask,w,arm,diagnostics=True)
                    state=state_map(info,bmask.shape,bmask)
                    view_states=info['state'].cpu().numpy()
                    if prev_states is not None and not np.array_equal(view_states,prev_states):
                        raise ValueError('HR/LR visibility mismatch')
                    if prev_states is None:
                        prev_states=view_states;common_state=state
                        save_npz(root/'visibility.npz',indices=info['indices'].cpu().numpy(),states=view_states)
                    res,arr=match_summary(info,lab,pp,normal_idx,bmask)
                    diag_rows[arm]=res
                    save_npz(root/f'{arm}-matching.npz',**arr)
                    h=base['inverse1'][0].cpu().numpy().copy();h.ravel()[info['indices'].cpu().numpy()]=info['hat'].cpu().numpy()
                    g=np.zeros(bmask.shape,np.float32);g.ravel()[info['indices'].cpu().numpy()]=info['gate'].cpu().numpy()
                    data[arm+'_hat']=h;data[arm+'_gate']=g
                    data[arm]=pred['inverse1'][0].cpu().numpy()
                    gate_rows[arm]=dict(s_ema=float(mods[arm].s),**summarize_gate_vectors(gate_vectors(data,arm)))
                    if not np.array_equal(data[arm][~bmask],data['A'][~bmask]):raise ValueError('Outside route modified')
                    del info
                rho=pred['inverse1'][0].cpu().numpy()
                do_opt=not monitor or (frame==30 and name.split('-')[1] in ('003','004','005','008'))
                optical,pics,zero,err=optics(pred,tear,unit,frame,x,K,ref,zones,cases,fill_cache=fill_cache) if do_opt else ([],{},None,[])
                pic={arm+'/'+k:v for k,v in pics.items()};pictures.update(pic)
                rows[arm]=dict(optical=optical,zero=zero,connected=paired_rods(ref,zones,rho))
                skips.extend(dict(arm=arm,**e) for e in err)
                del pred
            if common_state is None:raise ValueError('No candidate state map generated')
            data['state']=common_state
            ref_dp=THIN_DEPTH/'eval/external/DepthPro2'/name/f'f{frame:03d}/depths.npz'
            if ref_dp.exists():
                with np.load(ref_dp) as d:
                    raw=d['raw'];dp=np.divide(1,raw,where=(raw>0)&np.isfinite(raw)&d['valid'],out=np.full_like(raw,np.nan))
                    data['DepthPro2']=dp
            for arm in ('A',*ARMS,'DepthPro2'):
                if arm not in data:continue
                rho=data[arm]
                # For external depth ref only, exclude invalid endpoints and
                # explicitly report paired denominators.
                pair_ok=np.isfinite(rho.ravel()[pp]).all(1)&(rho.ravel()[pp]>0).all(1)
                used=pp[pair_ok]
                pa=pair_arrays(rho,lab['gt'],used,bmask,common_state)
                if arm not in rows:rows[arm]={}
                rows[arm]['pixel_pairs']=pair_summary(pa)
                for q,v in pa.items():data[arm+'/'+q]=v
                rows[arm]['connected_by_rod_state']=connected_by_state(ref,zones,rho,common_state)
                if arm in ARMS:
                    ph=pair_arrays(data[arm+'_hat'],lab['gt'],pp,bmask,common_state)
                    data[arm+'/hat_ratio_error']=ph['pair_ratio_error']
                    rows[arm]['hat_pair_ratio_error']=quant(ph['pair_ratio_error'])
            route={}
            for z in ('rod','gap'):
                mm=lab[z]&lab['reliable']
                route[z]=dict(pixels=int(mm.sum()),old=int((mm&oldmask).sum()),new=int((mm&bmask).sum()))
            cover=coverage(inputs,base,lab) if len(pp) else {}
            save_npz(root/'geometry.npz',**data)
            if pictures:save_npz(root/'pictures.npz',**pictures)
            save_json(root/'report.json',dict(scene=name,frame=frame,pose=pose,step=step,arms=rows,route=route,
                     coverage=cover,matching=diag_rows,gate_sign=gate_rows,gate_interpretation=GATE_INTERPRETATION,normal_samples=len(normal_idx),skips=skips,
                     seconds=monotonic()-t))
            print('MATCH_EVAL',pose,step,name,frame,len(pp),len(normal_idx),round(monotonic()-t,1),flush=True)
        except (OSError,RuntimeError,ValueError,KeyError) as e:
            # Contract violations are systemic, not skippable.
            if 'mismatch' in str(e).lower() or 'modified' in str(e) or 'no candidate state' in str(e).lower():
                raise
            save_json(root/'skipped.json',dict(scene=name,frame=frame,reason=repr(e)))
            print('MATCH_EVAL_SKIP',pose,name,frame,repr(e),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pose',choices=('provided','estimated'),default='provided')
    p.add_argument('--step',type=int,default=10000);p.add_argument('--monitor',action='store_true');p.add_argument('--only',nargs='*',default=())
    a=p.parse_args();evaluate(a.pose,a.step,a.monitor,a.only)
