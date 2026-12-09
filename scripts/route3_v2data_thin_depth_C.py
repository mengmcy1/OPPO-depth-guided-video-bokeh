"""Matched f030/f1.4 specialist and B310 image comparison on development only."""
import argparse
import json
from pathlib import Path
import numpy as np
import cv2

from route3_v2data_thin_depth_train import ROOT,OUT
from route3_v2data_B_inputs import library_unit_paths
from route3_v2data_prior_metrics import regions
from route3_v2data_ffgs import reference
from route3_v2data_stage1_evaluate import p2_focus
from route3_v2data_ffgs_report import draw_grid,image_scalar
from route3_v2data_stage1_visualize import rgb_image,largest_error_crop
from route3_ovg_subpixel import save_json,save_npz
from src.c1_bokehme import region_sse

B310=ROOT.parent/'route3-existing-B310-20261201/outputs/route3-v2data-existing-methods-B310-2026-12-01'
DEV15=ROOT.parent/'route3-bokeh-dev15-20261130/outputs/route3-v2data-bokeh-baselines-dev15-2026-11-30'
SAME=OUT/'C-same-depth'
METHODS=('bokehme','mpib','drbokeh','SHARP-full','Flash3D-full','InfiniSplat-v2-provided','AnySplat','any2bokeh-native')
P1=set(METHODS[:3])|{'any2bokeh-native'}
THIN=('003','004','005','008')
IDS=('f030-focus0-N1.4','f030-focus1-N1.4')


def read(p):return json.loads(p.read_text())


def prepare():
    for unit in library_unit_paths('dev'):
        name=unit.name
        source=B310/'inputs'/name/'f030'
        dest=SAME/'inputs'/name/'f030'
        if dest.with_suffix('.json').is_file():continue
        frame=OUT/'eval/provided/A'/name/'f030'
        if not (frame/'report.json').is_file():
            print('C_PREPARE_SKIP',name,'Frozen A f030 absent',flush=True);continue
        a=read(frame/'report.json')
        with np.load(frame/'depths.npz') as d:depth=1/d['R1/final']
        meta=read(source.with_suffix('.json'))
        with np.load(source.with_suffix('.npz')) as v:arrays={k:v[k] for k in v.files}
        arrays['depth']=depth
        with np.load(B310/'optical-support'/name/'f030.npz') as support:
            for case in meta['cases']:
                cid=case['id']
                rows=[r for r in a['readouts']['R1']['optical'] if r['case']==cid and r['mode']=='P']
                if len(rows)!=1:raise ValueError(f'Mainline mismatch: {name}/{cid}')
                focus=p2_focus(depth,support[cid+'/subject'])
                if abs(focus-rows[0]['对焦距离'])>1e-6 or abs(case['gt_focus']-rows[0]['gt_focus'])>1e-6:
                    raise ValueError('Focal protocol differs')
                case['our_focus']=focus
        save_npz(dest.with_suffix('.npz'),**arrays)
        save_json(dest.with_suffix('.json'),meta)


def same_depth(method):
    from route3_v2data_bokeh_dev15 import render_frozen,packets
    def source():
        for scene,frame,path,meta in packets(SAME):
            if frame==30:yield scene,frame,path,meta
    render_frozen(SAME,method,'shared-depth',packet_source=source(),
                  optical_support=B310/'optical-support',memory_gib=8)
    receipt=SAME/'inventory'/f'{method}-shared-depth.json'
    data=read(receipt);data['depth']='frozen A 1b 30k EMA R1, native 512';save_json(receipt,data)


def pred_path(method,name):
    if method.endswith('@A'):return SAME/'predictions'/(method[:-2]+'-shared-depth')/name/'f030'
    if method in METHODS[:3]:return DEV15/'predictions'/(method+'-native')/name/'f030'
    return B310/'predictions'/method/name/'f030'


def score():
    rows=[];skips=[];panels=[]
    for unit in library_unit_paths('dev'):
        name=unit.name;slug=name.split('-')[1]
        meta=read(B310/'inputs'/name/'f030.json')
        a=OUT/'eval/provided/A'/name/'f030'
        if not (a/'pictures.npz').is_file():skips.append(dict(scene=name,reason='frozen A missing'));continue
        report=read(a/'report.json')
        with np.load(B310/'inputs'/name/'f030.npz') as d:K=d['K']
        ref=reference(unit,name,30,K);valid=ref['valid']&(ref['gt']>0)
        zones=regions(name,unit,ref,valid)
        with np.load(a/'pictures.npz') as own,np.load(B310/'optical-support'/name/'f030.npz') as support:
            for c in meta['cases']:
                cid=c['id'];idx=c['focus_index'];region=('near_in_focus','far_recoverable')[idx]
                gt=support[cid+'/truth'];masks={k:support[cid+'/'+k] for k in (region,'boundary_2px','full_image')}
                masks['rod_gap_roi']=zones['rod']|zones['gap'];masks['gap_roi']=zones['gap'];masks['rod_roi']=zones['rod']
                for mode in ('P','G'):
                    key=cid+'/'+mode
                    if 'R1/'+key not in own:skips.append(dict(scene=name,case=cid,mode=mode,reason='A missing'));continue
                    if not np.array_equal(own['R1/'+cid+'/truth'],gt):raise ValueError('B310 truth differs from A')
                    m=own['R1/'+key]
                    baseline={k:region_sse(m,gt,v) for k,v in masks.items()}
                    arow=next(r for r in report['readouts']['R1']['optical'] if r['case']==cid and r['mode']==mode)
                    for k in masks:
                        if baseline[k]['pixels']!=arow['scores'][k]['pixels'] or abs(baseline[k]['sse']-arow['scores'][k]['sse'])>1e-6:
                            raise ValueError(f'B310 support mismatch {name}/{cid}/{k}')
                    rows.append(dict(scene=name,case=cid,mode=mode,method='A-mainline',protocol='P2' if mode=='P' else 'G',
                                     focus_index=idx,**{'对焦距离':arow['对焦距离']},scores=baseline))
                    images={'A-mainline':m,'GT':gt}
                    for method in (*METHODS,'bokehme@A','mpib@A','drbokeh@A'):
                        if method in P1 and slug=='003':
                            skips.append(dict(scene=name,case=cid,mode=mode,method=method,
                                reason='协议下不可计分：P1 reference inverse-depth span below .005'));continue
                        path=pred_path(method,name)
                        if not path.with_suffix('.json').is_file() or not path.with_suffix('.npz').is_file():
                            skips.append(dict(scene=name,case=cid,mode=mode,method=method,reason='missing archived prediction'));continue
                        raw=read(path.with_suffix('.json'))
                        found=next((r for r in raw['rows'] if r['case']==cid and r['mode']==mode),None)
                        if found is None:
                            skips.append(dict(scene=name,case=cid,mode=mode,method=method,reason='no matching registered cell'));continue
                        with np.load(path.with_suffix('.npz')) as d:
                            if key not in d:continue
                            image=d[key]
                        native_protocol='P1' if method in P1 else ('P2' if mode=='P' else 'G')
                        scores={k:region_sse(image,gt,v) for k,v in masks.items()}
                        if any(scores[k]['pixels']!=baseline[k]['pixels'] for k in masks):
                            skips.append(dict(scene=name,case=cid,mode=mode,method=method,reason='nonfinite or mismatched score support'));continue
                        focus=found.get('focus_used_m',found.get('focus_m',found.get('actual_focus_m')))
                        rows.append(dict(scene=name,case=cid,mode=mode,method=method,protocol=native_protocol,focus_index=idx,
                            **{'对焦距离':focus},scores=scores,matched_A=baseline,
                            comparable_protocol=method not in P1,source=str(path)))
                        images[method]=image
                    if slug in THIN and mode=='P':
                        path=OUT/'panels/C'/f'dev{slug}-{"near" if idx==0 else "far"}.png'
                        fixed='SHARP-full'
                        cols=('GT','A-mainline',fixed,'bokehme@A')
                        crop=largest_error_crop(m,gt,masks[region])
                        draw_grid(path,f'dev{slug} f030 f/1.4 P2 | SHARP fixed comparison',cols,
                                  [('full',[rgb_image(images[k]) if k in images else None for k in cols]),
                                   ('crop',[rgb_image(images[k]).crop(crop) if k in images else None for k in cols]),
                                   ('error 0-.25',[image_scalar(abs(images[k]-gt).mean(-1),.25,cv2.COLORMAP_INFERNO).crop(crop) if k in images and k!='GT' else None for k in cols])])
                        panels.append(str(path.relative_to(OUT)))
    from route3_v2data_ffgs_report import pool
    background={}
    plan=read(B310/'plan.json')
    training=[s['scene'] for s in plan['scenes'] if s['partition']=='training' and s['category']=='thin_structure']
    for method in METHODS:
        parts={'near_in_focus':[],'far_recoverable':[]}
        for scene in training:
            src=B310/'scores'/method/scene/'f030.json'
            if not src.is_file():continue
            for r in read(src)['rows']:
                if r['mode']!='P':continue
                reg=('near_in_focus','far_recoverable')[r['focus_index']]
                parts[reg].append(r['psnr_metrics'][reg])
        background[method]={k:pool(v) for k,v in parts.items()}
    save_json(OUT/'C-results.json',dict(training_background=dict(note='本方法有训练偏置，不比；仅复用B310外部方法既有训练场景数字',scenes=len(training),methods=background),rows=rows,skips=skips,panels=panels,scope='dev only f030 f/1.4 all masks same; P1 diagnostic separate; training B310 thin_structure not compared because ours trained there',
              same_depth='frozen A R1 front depth, own P target, no GT depth supplied',
              inputs={'A':'13 observations, supplied poses; DA3 prior, A+18k tear+F2 v2','bokehme/mpib/drbokeh':'single RGB; native depth or A same depth; native P1 GT-calibrated relative depth',
                      'SHARP-full/Flash3D-full':'single RGB; complete native cloud with neutral in-frame fill',
                      'InfiniSplat-v2-provided/AnySplat':'13 observations; supplied / predicted camera; no F2',
                      'Any-to-Bokeh':'8 observations, own video depth; P1 only'}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('prepare','same-depth','score'))
    p.add_argument('--method',choices=METHODS[:3]);a=p.parse_args()
    {'prepare':prepare,'same-depth':lambda:same_depth(a.method),'score':score}[a.action]()
