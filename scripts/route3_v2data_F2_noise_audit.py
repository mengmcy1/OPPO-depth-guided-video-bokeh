"""CPU-only audit of input-frequency transfer on the archived continuous wall masks."""
from pathlib import Path
import json
import numpy as np
import cv2

from route3_v2data_F2_guard import OUT,OLD,plan,array,read,video,ROOT,save_json
from route3_v2data_A_video import temporal_truth,observed_rgb,display,region_sse,pool
from route3_v2data_stage3a import thin_surface_ids

RECORD=ROOT/'03_实验记录/records/route3-v2data-F2-noise-audit-2026-12-08.json'
FRAMES=(25,30,34)
METHODS=('input','d','BokehMe-d','GT')


def highpass(x):
    return x-cv2.GaussianBlur(x,(0,0),2,borderType=cv2.BORDER_REFLECT_101)


def run():
    cv2.setNumThreads(1)
    scenes={}
    for name in plan()['scenes']:
        code=name.split('-')[1]
        if code not in ('004','005'):continue
        u=video.unit_for(name)
        geom=array(u/'labels/scene-geometry.npz')
        wid=int(geom['object_ids'][np.where(geom['object_names']=='background_wall')[0][0]])
        radio=read(u/'labels/radiance-audit.json')
        rows=[]
        for frame in FRAMES:
            t=temporal_truth(name,frame)
            old=array(OLD/'films'/name/f'f{frame:03d}.npz')
            new=array(OUT/'continuous'/name/f'f{frame:03d}.npz')
            mask=t['subject'][1]&t['valid']&(t['oid']==wid)
            kernel=np.ones((9,9),np.uint8)
            mask=cv2.erode(mask.astype(np.uint8),kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
            rod=np.isin(t['oid'],thin_surface_ids(u))
            mask &= ~(cv2.dilate(rod.astype(np.uint8),kernel)>0)
            far=array(OLD/'supports'/name/f'f{frame:03d}.npz')['tracking']
            images={'input':display(observed_rgb(u,frame)),
                    'd':new.get('guard/d',old['d']), 'BokehMe-d':old['BokehMe-d'], 'GT':old['GT_tracking']}
            ref=images['GT']; hp={a:highpass(im) for a,im in images.items()}
            n=int(mask.sum());nfar=int(far.sum())
            if not n or not nfar:raise ValueError('Empty wall or far support')
            scores={}
            for a,im in images.items():
                s=region_sse(im,ref,mask)
                if a=='GT':s.update(psnr=None,psnr_infinite=True)
                q=hp[a][mask].astype(np.float64)
                hf_sse=float(np.square(q).sum())
                scores[a]=dict(score=s,hf_sse=hf_sse,hf_rms=float(np.sqrt(hf_sse/(3*n))))
            # A shared high-frequency component of d's error associated with
            # input-vs-reference differences, measured only on flat wall.
            x=(hp['input']-hp['GT'])[mask].astype(np.float64).ravel()
            y=(hp['d']-hp['GT'])[mask].astype(np.float64).ravel()
            bm=(hp['BokehMe-d']-hp['GT'])[mask].astype(np.float64).ravel()
            xx=float(x@x);yy=float(y@y);xy=float(x@y);xb=float(x@bm)
            alpha=xy/xx
            shared=alpha*alpha*xx
            target=region_sse(images['d'],ref,far)
            btarget=region_sse(images['BokehMe-d'],ref,far)
            proxy=shared/n*nfar
            raw_proxy=scores['input']['score']['sse']/n*nfar
            rows.append(dict(frame=frame,wall_pixels=n,far_pixels=nfar,wall_far_overlap=int((mask&far).sum()),
                scores=scores,far_d=target,far_BokehMe=btarget,
                estimate=dict(hf_input_error_sse=xx,hf_d_error_sse=yy,input_d_hf_error_corr=xy/np.sqrt(xx*yy),
                    input_d_projection_alpha=alpha,input_BokehMe_projection_alpha=xb/xx,
                    shared_hf_wall_sse=shared,uniform_far_projection_sse=proxy,
                    uniform_far_projection_fraction=proxy/target['sse'],
                    raw_input_residual_far_proxy_sse=raw_proxy,
                    raw_input_residual_far_proxy_fraction=raw_proxy/target['sse'])))
            # Retain the actual mask for future reproducibility, no render.
            p=OUT/'noise-audit'/name/f'f{frame:03d}-mask.npz'
            p.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(p,wall=mask)
        summed={a:dict(score=pool([r['scores'][a]['score'] for r in rows]),
              hf_rms=float(np.sqrt(sum(r['scores'][a]['hf_sse'] for r in rows)/(3*sum(r['wall_pixels'] for r in rows))))) for a in METHODS}
        summed['GT']['score'].update(psnr=None,psnr_infinite=True)
        far=sum(r['far_d']['sse'] for r in rows)
        proxy=sum(r['estimate']['uniform_far_projection_sse'] for r in rows)
        raw=sum(r['estimate']['raw_input_residual_far_proxy_sse'] for r in rows)
        scenes[name]=dict(rows=rows,pooled=summed,
           sampling=dict(observation_pinhole_samples=radio['pinhole_samples'],reference_K=64,
                         samples_per_subview=radio['optical_samples_per_subview']),
           estimate=dict(far_d_SSE=far,uniform_far_projection_sse=proxy,uniform_far_projection_fraction=proxy/far,
                    raw_input_residual_far_proxy_sse=raw,raw_input_residual_far_proxy_fraction=raw/far,
                    overlap=sum(r['wall_far_overlap'] for r in rows)))
    result=dict(scenes=scenes,
       mask='GT P2 far subject AND valid background_wall, 9x9 erosion then exclude all designated rod pixels within 4 px (9x9 dilation).',
       color_space='display RGB [0,1] via registered linear-to-sRGB display transform; compare existing corrected d and unchanged BokehMe-d to GT_tracking.',
       high_frequency='Full-image Gaussian sigma=2, reflected border, then RMS of RGB residual on the wall mask; no mask padding contamination near rod boundary.',
       estimate='Project high-pass d-minus-reference residual onto high-pass input-minus-reference residual on wall, alpha=dot(d_error,input_error)/dot(input_error,input_error). Shared wall SSE density times far mask pixel count; divide by measured far d SSE. This is a uniform-density extrapolation proxy, not a measured causal far-noise fraction. Raw input residual-density extrapolation is a second sensitivity proxy, includes blur/texture differences.',
       no_GPU=True,GT_self_PSNR='infinity, exact zero SSE')
    save_json(OUT/'noise-audit'/'summary.json',result)
    save_json(RECORD,result)
    print(json.dumps({n:{'pooled':v['pooled'],'estimate':v['estimate']} for n,v in scenes.items()},ensure_ascii=False,indent=2))

if __name__=='__main__':run()
