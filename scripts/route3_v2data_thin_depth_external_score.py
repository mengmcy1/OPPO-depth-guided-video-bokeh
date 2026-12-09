"""Score external depth without using GT alignment in the physical render."""
import argparse
from collections import Counter
import numpy as np
import cv2
import torch
from scipy.ndimage import distance_transform_edt

from route3_v2data_thin_depth_eval import OUT,PAIR,EXTERNAL,frame_depth,optics,ratios
from route3_v2data_E_labels import inverse
from route3_v2data_prior_metrics import jobs,area_data,gpu_setup
from route3_v2data_stage1_da3_farhyp_eval import paired_rods
from route3_ovg_subpixel import save_json,save_npz
from route3_v2data_prior_ablation import read


def align80(z,ref,valid):
    rho=inverse(z);gt=inverse(ref['gt'])
    keep=valid&np.isfinite(rho)&(rho>0)
    x=rho[keep].astype(np.float64); y=gt[keep].astype(np.float64)
    if len(x)<200 or np.std(x)<1e-8:raise ValueError('No usable inverse depth variation for diagnostic affine')
    A=np.column_stack((x,np.ones_like(x)))
    coeff=np.linalg.lstsq(A,y,rcond=None)[0]
    for _ in range(3):
        residual=np.abs(A@coeff-y)
        selected=np.argpartition(residual,int(.8*len(residual)))[:int(.8*len(residual))]
        coeff=np.linalg.lstsq(A[selected],y[selected],rcond=None)[0]
    a,b=map(float,coeff)
    fit=dict(a=a,b=b,pixels=int(keep.sum()),trim_fraction=.8,iterations=3,diagnostic_only=True)
    if a<=0 or not np.isfinite(coeff).all():
        fit.update(valid=False,reason='nonpositive affine slope; not a meaningful surface classification')
        return None,fit
    fit['valid']=True
    return (a*rho+b).astype(np.float32),fit


def nearest_resize(x):
    return cv2.resize(x,(512,512),interpolation=cv2.INTER_NEAREST_EXACT)


def mode_analysis(centers,selected,aligned,ref,zones,fit):
    gt=inverse(ref['gt']);rho=fit['a']*inverse(centers)+fit['b']
    result={}
    for k,o in (('rod','gap'),('gap','rod')):
        if not zones[o].any():continue
        dist,ii=distance_transform_edt(~zones[o],return_indices=True)
        other=gt[tuple(ii)]
        m=zones[k]&(dist<=6)&(other>0)&(abs(other-gt)>.03*np.maximum(other,gt))
        y,x=np.nonzero(m);g=gt[y,x];h=other[y,x];d=rho[y,x];sel=selected[y,x]
        valid=np.isfinite(d)&(d>0)&np.isfinite(centers[y,x])&(centers[y,x]>0)
        correct=valid&(abs(d-g[:,None])<abs(d-h[:,None]))
        near=correct&(abs(d-g[:,None])<=.10*g[:,None])
        selected_valid=(sel>=0)&(sel<d.shape[-1])
        s=np.clip(sel,0,d.shape[-1]-1);ix=np.arange(len(sel))
        chosen_correct=selected_valid&correct[ix,s]
        chosen_other=selected_valid&valid[ix,s]&~correct[ix,s]
        exist=correct.any(1)
        result[k]=dict(pixels=len(y),correct_surface_mode_exists=int(exist.sum()),
                       correct_mode_exists_within_10pct=int(near.any(1).sum()),
                       correct_mode_selected=int((exist&chosen_correct).sum()),
                       exists_but_other_selected=int((exist&chosen_other).sum()),
                       exists_but_sky_or_invalid=int((exist&~chosen_correct&~chosen_other).sum()),
                       decoded_correct_surface=int((abs(aligned[y,x]-g)<abs(aligned[y,x]-h)).sum()))
    return result


@torch.inference_mode()
def evaluate(arm):
    gpu_setup(dict(training=dict(max_process_gpu_gib=8)))
    for job in jobs():
        cohort,name,frame,unit,entry,_=job
        if cohort!='development':continue
        src=OUT/'external'/arm/name/'native.npz'
        dest=OUT/'eval/external'/arm/name/f'f{frame:03d}'
        if (dest/'report.json').is_file():continue
        try:
            meta=read(src.with_suffix('.json'))
            with np.load(src) as a:
                i=int(np.where(a['frames']==frame)[0][0])
                raw=nearest_resize(a['depth'][i])
                valid_depth=np.isfinite(raw)&(raw>0)
                z=np.where(valid_depth,raw,1e4).astype(np.float32)
                mixture=None
                if arm=='MDA':
                    centers=np.stack([nearest_resize(a['centers'][i,...,j]) for j in range(a['centers'].shape[-1])],axis=-1)
                    selected=nearest_resize(a['selected_component'][i].astype(np.float32)).astype(np.int16)
                    weights=np.stack([nearest_resize(a['weights'][i,...,j]) for j in range(a['weights'].shape[-1])],axis=-1)
                    sigma=np.stack([nearest_resize(a['sigma_log_depth'][i,...,j]) for j in range(a['sigma_log_depth'].shape[-1])],axis=-1)
                    mixture=dict(centers=centers,selected=selected,weights=weights,sigma_log_depth=sigma)
            item,x,k,ref,valid,zones,cases,skips=area_data(job,PAIR)
            gt=inverse(ref['gt'])
            try:aligned,fit=align80(raw,ref,valid)
            except ValueError as e:aligned,fit=None,dict(valid=False,reason=str(e),diagnostic_only=True,trim_fraction=.8)
            raw_scores=frame_depth(inverse(z),ref,valid,zones)
            compared=frame_depth(aligned,ref,valid&valid_depth,{k:m&valid_depth for k,m in zones.items()}) if aligned is not None else None
            K=x['K'].new_tensor(k)
            pred=dict(depth1=K.new_tensor(z)[None],focus_depth=K.new_tensor(np.where(valid_depth,raw,0)))
            rows,pics,zero,errors=optics(pred,None,unit,frame,x,K,ref,zones,cases,
                                         modes=('P','G') if meta['metric_confirmed'] else ('P',),tear_on=False)
            diag=mode_analysis(mixture['centers'],mixture['selected'],aligned,ref,zones,fit) if mixture and aligned is not None else None
            save_npz(dest/'depths.npz',raw=raw,aligned=aligned if aligned is not None else inverse(raw),
                     affine_valid=np.asarray(aligned is not None),valid=valid_depth,**(mixture or {}))
            if aligned is None:errors.append(dict(scope='affine classification only',reason=fit['reason']))
            if pics:save_npz(dest/'pictures.npz',**pics)
            save_json(dest/'report.json',dict(arm=arm,scene=name,frame=frame,metadata=meta,affine_diagnostic=fit,
                invalid_pixels=int((~valid_depth).sum()),raw=raw_scores,aligned=compared,optical=rows,zero=zero,
                mixture=diag,skips=list(skips)+errors))
            print('EXT_SCORE',arm,name,frame,flush=True)
        except (OSError,RuntimeError,ValueError,KeyError,IndexError) as e:
            save_json(dest/'failure.json',dict(arm=arm,scene=name,frame=frame,reason=str(e)))
            print('EXT_SCORE_SKIP',arm,name,frame,str(e),flush=True)
            torch.cuda.empty_cache()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--arm',choices=EXTERNAL,required=True)
    evaluate(p.parse_args().arm)
