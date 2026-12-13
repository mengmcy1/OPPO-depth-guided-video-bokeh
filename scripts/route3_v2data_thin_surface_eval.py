"""Matched development geometry and F2-v2 optics for the three surface arms."""
import argparse
from concurrent.futures import ProcessPoolExecutor

import hashlib
import subprocess
from time import monotonic

import numpy as np
import torch

from route3_ovg_subpixel import save_json, save_npz
from route3_upper_bound_evaluate import display
from route3_v2data_A_video import head
from route3_v2data_B_labels import StaticWorld
from route3_v2data_baseline_dev3 import SHAPE, central_square, coc_slope, model_canvas
from route3_v2data_baseline_dev3_methods import CONFIGS, REPOSITORIES, q8, renderer, unit_range
from route3_v2data_bokeh_dev15 import LEGACY
import route3_v2data_prior_metrics as metrics
from route3_v2data_prior_ablation import adapted
from route3_v2data_stage1_da3_farhyp_eval import paired_rods
from route3_v2data_stage1_evaluate import p2_focus
from route3_v2data_thin_depth_eval import optics
from route3_v2data_thin_match_train import frozen, setup
from route3_v2data_thin_surface_data import ARMS, DA3, OUT, ROOT, THIN_MATCH, four_views, nearest_four, read, routing
from route3_v2data_thin_surface_diagnostic import (
    DISPARITY_SCENES, D_READOUTS, disparity_diagnostics, fg_anchor, fg_diagnostics, seed_diagnostics,
    shared_focus_optics,
)
from src.c1_bokehme import region_sse
from src.ovg_thin_surface import ThinSurface, read_depth
from src.ovg_thin_match import pairs as depth_pairs


POSES = ('provided', 'estimated-one')
PANEL = {'003','004','005','008'}
READOUTS = ('A', 'B', 'C', 'D', 'B-soft', 'C-soft', 'D-noprop', 'D-FGanchor')
BOKEHME = 'BokehMe@A'


def development_jobs():
    rows = [j for j in metrics.jobs() if j[0]=='development']
    if len(rows)!=45 or len({j[1] for j in rows})!=15:
        raise ValueError('Development inventory mismatch')
    return rows


def visibility_job(job):
    _,name,frame,unit,_,_ = job
    path = OUT/'gt-visibility'/name/f'f{frame:03d}.npz'
    if path.exists():
        return
    world = StaticWorld(unit/'labels/scene-geometry.npz',512)
    c = world.center(frame,1)
    center = c['center_visible'].flatten()
    frames = [j+1 for j in nearest_four(frame-1,len(world.cameras))]
    labels = []
    known = []
    for other in frames:
        wp = world.world(c['local_surface_point'].reshape(-1,3),c['object_id'].flatten(),other)
        visible,inside,_,_ = world.visible(other,wp,c['object_id'].flatten(),tolerance=.001)
        labels.append((center&visible).reshape(512,512))
        known.append((center&inside).reshape(512,512))
    save_npz(path,visible=np.stack(labels),known=np.stack(known),frames=np.asarray(frames))


def train_models(step, smoke):
    models={}
    for arm in ARMS:
        folder = OUT/('smoke' if smoke else 'training')/arm
        checkpoint = folder/'checkpoints'/f'step-{step:06d}.pt'
        ck = torch.load(checkpoint,map_location='cpu',weights_only=True)
        net = ThinSurface(arm).cuda().eval()
        net.load_state_dict(ck['ema'])
        models[arm]=net
    return models


def numpy(t):
    return t.detach().cpu().numpy()


def per_zone(arm, pred, lab, info, ref, zones, visibility, arrays, candidate_cache=None):
    rho = numpy(pred['inverse1'][0])
    valid = lab['reliable']
    masks = {k:lab[k]&valid for k in ('rod','gap')}
    masks['normal'] = valid & ~(masks['rod']|masks['gap'])
    gt = lab['gt']
    gti = np.divide(1.,gt,out=np.zeros_like(gt),where=gt>0)
    pp=lab['pairs']
    roi=np.where(masks['rod'],0,np.where(masks['gap'],1,2))
    err = abs(rho-gti)
    result=dict(connected=paired_rods(ref,zones,rho),counts={},coverage={},states={})
    arrays[arm+'/inverse']=rho.astype(np.float32)
    for zone,m in masks.items():
        if zone!='normal':
            arrays[arm+'/'+zone+'/error']=err[m]
        result['counts'][zone]=int(m.sum())
    a,b = pp.T
    ratio = abs(np.log(rho.flat[a]/rho.flat[b])-np.log(gti.flat[a]/gti.flat[b]))
    arrays[arm+'/pair_ratio_error']=ratio
    if info is None:
        return result
    if not info:
        for zone in ('rod','gap'):
            m=masks[zone]
            result['coverage'][zone]=dict(total=int(m.sum()),routed=0,continuous=0,
                discrete=0,visible_discrete=0,primary_correct=0,
                written_correct=int((m&(err<=.03*gti)).sum()),written_correct_routed=0)
        if arm=='C':
            arrays['C/view_weights']=np.zeros((*rho.shape,4),np.float32)
        if arm in D_READOUTS:
            arrays[arm+'/states']=np.full(rho.shape,2,np.uint8)
            arrays[arm+'/rho_fg']=arrays['A/inverse'].copy()
            arrays[arm+'/rho_bg']=arrays['A/inverse'].copy()
            arrays[arm+'/c_bg']=np.zeros_like(rho)
            result['states']={k:[0,0,int(m.sum())] for k,m in masks.items()}
            result.update(seed_count=0,propagation_crop=None)
        return result
    idx = numpy(info['indices'])
    bins = numpy(info['bins'])
    candidates = numpy(info['valid'])
    good = candidates.any(1)
    expected = gti.ravel()[idx]
    hits = abs(bins-expected[:,None]) <= .03*expected[:,None]
    span = ((bins[:,[0,16]]<=expected[:,None])&(bins[:,[15,31]]>=expected[:,None])).any(1)
    main = numpy(info['primary'])
    choices = roi.ravel()[idx]
    valid_here = valid.ravel()[idx]
    reached = err<=.03*gti
    if 'far_peak' in info:
        main = np.where(choices==1,numpy(info['far_peak']),main)
    correct = good & (abs(main-expected)<=.03*expected)
    for j,zone in enumerate(('rod','gap')):
        s=(choices==j)&valid_here
        result['coverage'][zone]=dict(total=int(masks[zone].sum()),routed=int(s.sum()),
            continuous=int((s&span).sum()),discrete=int((s&hits.any(1)).sum()),
            visible_discrete=int((s&(hits&candidates).any(1)).sum()),
            primary_correct=int((s&correct).sum()),written_correct=int((masks[zone]&reached).sum()),
            written_correct_routed=int((s&reached.ravel()[idx]).sum()))
    if candidate_cache is not None:
        # Preserve all reliable rod/gap rows, plus the same seeded normal sample per readout.
        eligible = np.flatnonzero((choices<2)&valid_here)
        ordinary = np.flatnonzero((choices==2)&valid_here)
        sample = np.random.default_rng(20261213).choice(ordinary,min(444,len(ordinary)),replace=False)
        rows = np.sort(np.r_[eligible,sample])
        for k,v in dict(indices=idx,bins=bins,valid=candidates,view_weights=numpy(info['view_weights']),
                        view_states=numpy(info['view_state']),primary=main,continuous=span,hit=hits,
                        probability=numpy(info['probabilities']),zone=choices,keep=numpy(info['keep'])).items():
            candidate_cache[k]=v[rows]
    if 'state' in info:
        state=np.full(rho.size,2,np.uint8)
        state[idx]=numpy(info['state'])
        state=state.reshape(rho.shape)
        arrays[arm+'/states']=state
        for zone,m in masks.items():
            result['states'][zone]=np.bincount(state[m],minlength=3).tolist()
        for name in ('rho_fg','rho_bg','c_bg'):
            fill = arrays['A/inverse'].copy() if name!='c_bg' else np.zeros_like(rho)
            fill.ravel()[idx]=numpy(info[name])
            arrays[arm+'/'+name]=fill
        result['seed_count']=info['seed_count']
        result['propagation_crop']=info['bounds']
    if arm=='C':
        weights=numpy(info['view_weights'])
        rays_visible=visibility['visible'].reshape(4,-1)[:,idx].T
        available=weights.sum(1)>0
        choice=weights.argmax(1)
        for j,zone in enumerate(('rod','gap','normal')):
            use=(choices==j)&valid_here&available
            w=weights[use]
            if len(w):
                observed=rays_visible[use]
                any_visible=observed.any(1)
                mixed=any_visible&~observed.all(1)
                hits=rays_visible[use,choice[use]]
                result.setdefault('view_weights',{})[zone]=dict(pixels=int(use.sum()),
                    visible_available=int(any_visible.sum()),winning_visible=int(hits.sum()),
                    mixed_visibility=int(mixed.sum()),winning_visible_mixed=int((hits&mixed).sum()),
                    sum_weight_visible=float((w*rays_visible[use]).sum()),
                    mean_by_view=w.mean(0).tolist(),p10_p50_p90=np.quantile(w,[.1,.5,.9]).tolist())
        img=np.zeros((rho.size,4),np.float32)
        img[idx]=weights
        arrays['C/view_weights']=img.reshape(*rho.shape,4)
    return result


def bokehme_adapter():
    name='bokehme'
    path=ROOT/'configs'/CONFIGS[name]
    repo=ROOT.parent/REPOSITORIES[name]
    frozen=read(LEGACY/'inventory/bokehme-native.json')
    revision=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    if frozen['author_commit']!=revision or frozen['config_sha256']!=hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError('Frozen BokehMe configuration mismatch')
    return renderer(name,repo,read(path),'shared-depth')[1]


def bokeh_scores(controller, base, x, K, ref, unit, zones, cases, panel):
    z=numpy(base['depth1'][0])
    rgb=q8(model_canvas(display(numpy(x['rgb'][0].permute(1,2,0))))).astype(np.float32)/255
    inv=np.reciprocal(z.astype(np.float64))
    disparity=model_canvas(unit_range(inv))
    a=1/np.ptp(inv)
    b=-float(inv.min())*a
    rows,pictures,skips=[],{},[]
    for case,subject,truth,support,region,gt_focus in cases:
        k=case['id']
        focus=p2_focus(z,subject)
        stop=case['fstop']
        masks=metrics.score_support(unit,unit.name,case,ref,numpy(K))
        masks.update({region:support,'rod_roi':zones['rod'],'gap_roi':zones['gap'],
                      'rod_gap_roi':zones['rod']|zones['gap']})
        for mode,distance in (('P',focus),('G',gt_focus)):
            if distance is None:
                skips.append(dict(case=k,mode=mode,reason='Empty shared subject'))
                continue
            slope=coc_slope(numpy(K),stop,distance)*SHAPE[0]/512/abs(a)
            frame=int(k[1:4])
            seed=42+60*int(unit.name.split('-')[1])+frame-1
            raw,_=controller(rgb,disparity,a/distance+b,slope,None,subject,seed)
            image=central_square(raw.astype(np.float32)/255)
            if image.shape!=(512,512,3) or not np.isfinite(image).all():
                raise ValueError('BokehMe output contract mismatch')
            scores={name:region_sse(image,truth,v) for name,v in masks.items()}
            if any(v['excluded_nonfinite_pixels'] for v in scores.values()):
                raise ValueError('Nonfinite score support')
            rows.append(dict(case=k,mode=mode,stop=stop,focus_index=case['focus_index'],region=region,
                             对焦距离=float(distance),gt_focus=float(gt_focus),scores=scores))
            if panel and stop==1.4:
                pictures[k+'/'+mode]=image
    return rows,pictures,None,skips


def archived_a(name,frame,pose,a,panel):
    if pose=='estimated-one':
        return None
    src=THIN_MATCH/'eval/provided'/name/f'f{frame:03d}'
    if not (src/'report.json').is_file():
        return None
    with np.load(src/'geometry.npz') as stored:
        if not np.array_equal(stored['A'],numpy(a['inverse1'][0])):
            return None
    archive=read(src/'report.json')['arms']['A']
    pictures={}
    if panel and (src/'pictures.npz').is_file():
        with np.load(src/'pictures.npz') as stored:
            pictures={k[2:]:stored[k] for k in stored.files if k.startswith('A/')}
    return archive['optical'],pictures,archive['zero'],[]


@torch.no_grad()
def evaluate(pose, step, smoke=False, only=(), geometry_only=False):
    subprocess.run(['nvidia-smi','--query-gpu=name,memory.free,utilization.gpu','--format=csv'],check=True)
    setup(19)
    net=frozen()
    tear=head().requires_grad_(False)
    models=train_models(step,smoke)
    evaluation='smoke-eval-diagnostics' if smoke or step!=10000 else 'eval-geometry' if geometry_only else 'eval'
    controller=None if geometry_only else bokehme_adapter()
    jobs=development_jobs()
    jobs.sort(key=lambda j: not (j[1].split('-')[1]=='003' and j[2]==30))
    for job in jobs:
        _,name,frame,unit,_,_=job
        slug=name.split('-')[1]
        if only and slug not in only and f'{slug}/{frame}' not in only:
            continue
        root=OUT/evaluation/pose/name/f'f{frame:03d}'
        if (root/'report.json').is_file():
            continue
        panel=frame==30 and slug in PANEL
        began=monotonic()
        try:
            item,x,k,ref,valid,zones,cases,skipped=metrics.area_data(job,OUT)
            K=x['K'].new_tensor(k)
            estimated=pose!='provided'
            inputs=adapted(x,item,'R6' if estimated else 'R5',DA3)
            a=net(inputs,protect_residual=True,render_heads=False,return_features=True)
            mask,t,_=routing(inputs,a,tear)
            match,neighbors=four_views(item,inputs,'estimated' if estimated else 'provided',1.)
            with np.load(OUT/'dev-labels'/name/f'f{frame:03d}.npz') as f:
                lab={k:f[k] for k in f.files}
            if not (OUT/'gt-visibility'/name/f'f{frame:03d}.npz').is_file():
                visibility_job(job)
            with np.load(OUT/'gt-visibility'/name/f'f{frame:03d}.npz') as f:
                visible={k:f[k] for k in f.files}
            if list(visible['frames'])!=[j+1 for j in neighbors]:
                raise ValueError('GT visibility view order mismatch')
            results={}
            pictures={}
            predictions={'A':a}
            arrays=dict(rgb=numpy(x['rgb'][0].permute(1,2,0)),gt=lab['gt'],route=numpy(mask[0]),
                        reliable=lab['reliable'],rod=lab['rod'],gap=lab['gap'],tear=numpy(t[0]))
            results['A']=per_zone('A',a,lab,None,ref,zones,visible,arrays)
            for arm,model in models.items():
                pred,info=model(match,a,mask,t,diagnostics=True)
                if not torch.isfinite(pred['inverse1']).all() or (pred['inverse1']<=0).any():
                    raise ValueError('Depth output contract mismatch')
                if not torch.equal(pred['inverse1'][~mask],a['inverse1'][~mask]):
                    raise ValueError('Outside route modified')
                predictions[arm]=pred
                candidate={}
                results[arm]=per_zone(arm,pred,lab,info,ref,zones,visible,arrays,candidate)
                if candidate:
                    save_npz(root/f'{arm}-candidates.npz',**candidate)
                if arm in ('B','C'):
                    soft=read_depth(a,info['indices'],info['soft']) if info else a
                    predictions[arm+'-soft']=soft
                    results[arm+'-soft']=per_zone(arm+'-soft',soft,lab,info,ref,zones,visible,arrays)
                else:
                    anchor=fg_anchor(pred,a,info)
                    predictions['D-FGanchor']=anchor
                    results['D-FGanchor']=per_zone('D-FGanchor',anchor,lab,info,ref,zones,visible,arrays)
                    results['D']['seeds']=seed_diagnostics(info,ref,zones,arrays)
                    no,details=model(match,a,mask,t,diagnostics=True,noprop=True)
                    predictions['D-noprop']=no
                    results['D-noprop']=per_zone('D-noprop',no,lab,details,ref,zones,visible,arrays)
                del info
            valid=ref['valid']&np.isfinite(ref['gt'])&(ref['gt']>0)
            rod,gap=valid&zones['rod'],valid&zones['gap']
            roi=dict(rod=rod,gap=gap,normal=valid&~(rod|gap))
            fg_pairs=depth_pairs(ref['gt'],rod,gap,valid)
            gt=np.divide(1.,ref['gt'],out=np.zeros_like(ref['gt']),where=valid)
            for arm in D_READOUTS:
                diag,vectors=fg_diagnostics(arrays[arm+'/states'],arrays[arm+'/inverse'],arrays[arm+'/rho_fg'],
                                            arrays['A/inverse'],gt,fg_pairs,roi)
                results[arm]['fg_diagnostic']=diag
                arrays.update({arm+'/fg_abs_log/'+k:v for k,v in vectors.items()})
            if slug in DISPARITY_SCENES:
                save_npz(root/'disparity.npz',**disparity_diagnostics(unit,item,lab,inputs,match,neighbors))
            paired_focus=[]
            if not geometry_only:
                if panel:
                    pictures.update({'GT/'+c['id']:truth for c,_,truth,_,_,_ in cases if c['fstop']==1.4})
                f2_cache={}
                reproduced={}
                for arm in READOUTS:
                    p=predictions[arm]
                    # Equal depths re-use exactly the same A+tear+F2 v2 image.
                    copy=next((a1 for a1 in reproduced if torch.equal(predictions[a1]['depth1'],p['depth1'])),None)
                    if copy is not None:
                        rep=reproduced[copy]
                    else:
                        reused=archived_a(name,frame,pose,a,panel) if arm=='A' else None
                        rep=reused if reused is not None else optics(p,tear,unit,frame,x,K,ref,zones,cases,
                                                                      panel=panel,fill_cache=f2_cache)
                    reproduced[arm]=rep
                    r,images,zero,errors=rep
                    if any('Nonfinite score support' in p['reason'] for p in errors):
                        raise ValueError('Nonfinite score support')
                    results[arm].update(optical=r,zero=zero,copied_from=copy)
                    pictures.update({arm+'/'+key:value for key,value in images.items()})
                    skipped.extend(dict(arm=arm,**e) for e in errors)
                r,images,_,errors=bokeh_scores(controller,a,x,K,ref,unit,zones,cases,panel)
                results[BOKEHME]=dict(optical=r)
                pictures.update({BOKEHME+'/'+key:value for key,value in images.items()})
                skipped.extend(dict(arm=BOKEHME,**e) for e in errors)
                paired_focus,common_images=shared_focus_optics(
                    predictions['D'],predictions['D-FGanchor'],tear,unit,frame,x,K,ref,zones,cases,
                    results['D']['optical'],results['D-FGanchor']['optical'],f2_cache,panel)
                pictures.update({'common-P/'+key:value for key,value in common_images.items()})
            save_npz(root/'geometry.npz',**arrays)
            if pictures:
                save_npz(root/'pictures.npz',**pictures)
            seconds=monotonic()-began
            save_json(root/'report.json',dict(scene=name,frame=frame,pose=pose,scale=1.,results=results,
                      shared_P_focus=paired_focus,route_pixels=int(mask.sum()),skips=skipped,seconds=seconds))
            print('THIN_SURFACE_EVAL',pose,slug,frame,len(lab['pairs']),round(seconds,2),flush=True)
        except (OSError, RuntimeError, ValueError, KeyError) as e:
            if any(s in str(e).lower() for s in ('modified','mismatch','nonfinite score support','f2 cache')):
                raise
            save_json(root/'skipped.json',dict(scene=name,frame=frame,pose=pose,reason=str(e)))
            print('THIN_SURFACE_SKIP',pose,name,frame,repr(e),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pose',choices=POSES,default='provided')
    p.add_argument('--step',type=int,default=10000)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--geometry-only',action='store_true')
    p.add_argument('--only',nargs='*',default=())
    p.add_argument('--prepare-visibility',action='store_true')
    a=p.parse_args()
    if a.prepare_visibility:
        with ProcessPoolExecutor(max_workers=6) as pool:
            list(pool.map(visibility_job,development_jobs()))
    else:
        evaluate(a.pose,a.step,a.smoke,a.only,a.geometry_only)
