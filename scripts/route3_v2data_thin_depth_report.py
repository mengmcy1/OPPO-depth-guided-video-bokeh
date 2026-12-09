"""Aggregate matched SSE, candidate diagnostics, and fixed panels."""
from collections import Counter,defaultdict
import json
import os
from pathlib import Path
import shutil
import time

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from route3_v2data_thin_depth_train import ROOT,OUT,BASE,ARMS
from route3_v2data_thin_depth_eval import EXTERNAL,READOUTS
from route3_v2data_B_inputs import library_unit_paths,cameras,observed_rgb,to_srgb8,supervision
from route3_v2data_ffgs import reference
from route3_v2data_prior_metrics import regions
from route3_v2data_E_labels import inverse
from route3_v2data_ffgs_report import draw_grid,image_scalar,pool
from route3_v2data_stage1_visualize import rgb_image
from route3_ovg_subpixel import save_json
from route3_v2data_thin_depth_C import B310,DEV15

RECORD=ROOT/'03_实验记录/records/route3-v2data-thin-depth-2026-12-08.json'
OUTPUTS=('A',*ARMS)
GROUPS={'thin':('003','004','005','008'),'scale':('010','014')}
EXTERNAL_DIRS=(ROOT.parent/'ext-mda',ROOT.parent/'ext-depthpro2')


def read(p):return json.loads(p.read_text())


def group(name):
    slug=name.split('-')[1]
    return next((n for n,ids in GROUPS.items() if slug in ids),'other')


def scoped(name):return ('all',group(name),name)


def fmt(x,n=3):return '—' if x is None else f'{x:.{n}f}'


def qstats(parts):
    v=np.concatenate(parts) if parts else np.empty(0)
    return dict(pixels=int(len(v)),p50=float(np.median(v)) if len(v) else None,
                p90=float(np.quantile(v,.90)) if len(v) else None,p95=float(np.quantile(v,.95)) if len(v) else None)


def joined_pairs(a,b):
    # Each input keyed by (scene,case,mode). Pair only equal supports.
    common=sorted(a.keys()&b.keys());scenes=defaultdict(lambda:([],[]))
    for k in common:
        if a[k]['pixels']!=b[k]['pixels']:raise ValueError(f'Pair denominator changed: {k}')
        if a[k]['pixels']:
            scenes[k[0]][0].append(a[k]);scenes[k[0]][1].append(b[k])
    rows={s:dict(new=pool(x),base=pool(y)) for s,(x,y) in scenes.items()}
    diffs={s:v['new']['psnr']-v['base']['psnr'] for s,v in rows.items()}
    n=pool([a[k] for k in common]);o=pool([b[k] for k in common])
    d=np.asarray(list(diffs.values()))
    return dict(new=n,base=o,delta_db=n['psnr']-o['psnr'] if n['psnr'] is not None else None,
                per_scene={s:dict(**v,delta_db=diffs[s]) for s,v in rows.items()},n_scenes=len(d),
                median_db=float(np.median(d)) if len(d) else None,sd_db=float(d.std(ddof=1)) if len(d)>1 else None,
                positive=int((d>0).sum()),negative=int((d<0).sum()),tied=int((d==0).sum()),common_cases=len(common))


def all_reports():
    for mode in ('provided','estimated','external'):
        root=OUT/'eval'/mode
        for p in sorted(root.glob('*/*/f*/report.json')):
            yield mode,p.parent,read(p)


def aggregate():
    unit_map={u.name:u for u in library_unit_paths('dev')}
    data={};tables=defaultdict(dict);all_depth=defaultdict(list);boundary=defaultdict(Counter);pairs=defaultdict(Counter)
    zero=defaultdict(list);skips=[];candidates=defaultdict(list);curves=[];roi=defaultdict(list);foci=[]
    candidate_readouts=defaultdict(list);mixture_counts=defaultdict(Counter);candidate_frames=[];external_frames=[]
    for mode,dest,report in all_reports():
        scene=report['scene'];frame=report['frame'];arm=report['arm'];unit=unit_map[scene]
        cat=group(scene);paths=(dest/'depths.npz')
        K,_=cameras(unit);ref=reference(unit,scene,frame,K)
        valid=ref['valid']&np.isfinite(ref['gt'])&(ref['gt']>0)
        zones=regions(scene,unit,ref,valid);gt=inverse(ref['gt'])
        with np.load(paths) as depths:
            if mode=='external':
                rsets={'raw':dict(final=report['raw'],optical=report['optical'],zero=report['zero'])}
                values={'raw/final':inverse(np.where(depths['valid'],depths['raw'],1e4))}
                if report['aligned'] is not None:
                    rsets['affine-diagnostic']=dict(final=report['aligned'])
                    values['affine-diagnostic/final']=depths['aligned']
                pred_valid=depths['valid']
            else:
                rsets=report['readouts']
                values={k:depths[k] for k in depths.files}
                exact=dest/'R3-exact'
                if arm=='A' and mode=='provided' and 'R3' in rsets and not (exact/'report.json').is_file():
                    # Preliminary nearest-native-pixel R3 is never presented as exact.
                    rsets={k:v for k,v in rsets.items() if k!='R3'}
                    for k in ('R3/local','R3/final'):values.pop(k,None)
                    report['skips'].append(dict(readout='R3',reason='exact quarter center replay not available'))
                if (exact/'report.json').is_file():
                    er=read(exact/'report.json')
                    rsets=dict(rsets,R3=er['R3'])
                    report['skips']+=er.get('skips',[])
                    with np.load(exact/'depths.npz') as ef:
                        values.update({k:ef[k] for k in ef.files})
                if (dest/'candidate-exact.json').is_file():
                    er=read(dest/'candidate-exact.json');report['candidates']=er['metrics'];report['curves']=er['curves']
                pred_valid=np.ones_like(valid)
            for r,rdata in rsets.items():
                label=arm+'/'+r
                for pos in ('local','final'):
                    key=r+'/'+pos
                    if key not in values:continue
                    z=values[key]
                    if pos=='local':z=z.repeat(4,0).repeat(4,1)
                    b=rdata[pos]['boundary'];pr=rdata[pos]['rod_gap']
                    for scope in scoped(scene):
                        pk=(mode,label,pos,scope)
                        pairs[pk].update(pr)
                        br=boundary[pk]
                        for k in ('pred_edges','gt_edges','precision_hits','recall_hits'):br[k]+=b[k]
                        for k in (3,5):
                            for f in ('pixels','sum','above_0_03','above_0_10'):
                                br[f'SEE{k}/{f}']+=b[f'SEE{k}'][f]
                        for zone,m in dict(zones,all=valid).items():
                            select=m&pred_valid if mode=='external' and r=='affine-diagnostic' else m
                            all_depth[(*pk,zone)].append(abs(z[select]-gt[select]).astype(np.float32))
                        if r=='R3':
                            from route3_v2data_thin_depth_eval import mixed_cells
                            for zone,m in mixed_cells(ref,zones,valid).items():
                                all_depth[(*pk,zone)].append(abs(z[m]-gt[m]).astype(np.float32))
                    if pos=='final' and frame==30 and '-008-' in scene:
                        for name,sl in [('lamp_corner_f030',np.s_[246:270,222:240]),('lamp_upper',np.s_[246:258,222:240]),('lamp_lower',np.s_[258:270,222:240])]:
                            m=np.zeros(gt.shape,bool);m[sl]=True;m&=valid&np.isin(ref['object_id'],ref['foreground'])
                            roi[(mode,label,name)].append(abs(z[m]-gt[m]))
                    if pos=='final' and '-003-' in scene:
                        lab=supervision(unit,frame,('valid_dual','depth1','depth2'))
                        m=valid&lab['valid_dual']&(lab['depth2']<=1.15*lab['depth1'])
                        roi[(mode,label,'small_gap_dual')].append(abs(z[m]-gt[m]))
                for row in rdata.get('optical',[]):
                    foci.append(dict(arm=label,pose=mode,scene=scene,frame=frame,case=row['case'],protocol=row['mode'],
                                     **{'对焦距离':row['对焦距离']},gt_focus=row['gt_focus']))
                    for scope in scoped(scene):
                        for region,score in row['scores'].items():
                            cell=(mode,label,scope,row['mode'],row['stop'],row['focus_index'],region)
                            tables[cell][(scene,row['case'],row['mode'])]=score
                if rdata.get('zero'):
                    for k,v in rdata['zero'].items():zero[mode,label,k].append(v)
        if mode=='external':
            external_frames.append(dict(arm=arm,scene=scene,frame=frame,affine=report['affine_diagnostic'],invalid=report['invalid_pixels'],
                                        mixture=report['mixture']))
            for region,v in (report['mixture'] or {}).items():
                for scope in scoped(scene):mixture_counts[arm,scope,region].update(v)
        if report.get('candidates'):
            candidate_frames.append(dict(arm=arm,scene=scene,frame=frame,metrics=report['candidates']))
            arraypath=dest/'candidate-raw.npz'
            if not arraypath.is_file():arraypath=dest/'wm-flags.npz'
            with np.load(arraypath) as raw:
                for zone,v in report['candidates'].items():
                    for scope in scoped(scene):
                        candidates[arm,scope,zone].append((v,{k:raw[zone+'/'+k] for k in ('all_relative','valid_relative','dual','flat') if zone+'/'+k in raw}))
                        if zone+'/pixel_yx' not in raw:continue
                        yy,xx=raw[zone+'/pixel_yx'].T
                        labels=gt[yy,xx]
                        for subset,sel in [('known',np.ones(len(yy),bool)),('dual',raw[zone+'/dual']),('flat',raw[zone+'/flat']),('dual_nonflat',raw[zone+'/dual']&~raw[zone+'/flat']),('dual_flat',raw[zone+'/dual']&raw[zone+'/flat'])]:
                            for r in READOUTS:
                                for pos in ('local','final'):
                                    arr=values[r+'/'+pos]
                                    y,yx=(yy//4,xx//4) if pos=='local' else (yy,xx)
                                    candidate_readouts[arm,scope,zone,subset,r,pos].append(abs(arr[y[sel],yx[sel]]-labels[sel]).astype(np.float32))
            curves.extend(dict(arm=arm,scene=scene,frame=frame,**c) for c in report['curves'])
        skips.extend(dict(arm=arm,pose=mode,scene=scene,frame=frame,**s) for s in report.get('skips',[]))
    for p in (OUT/'eval').glob('*/*/*/f*/failure.json'):skips.append(read(p))
    depth={}
    for k,v in all_depth.items():depth['/'.join(k)]=qstats(v)
    btable={}
    for k,v in boundary.items():
        p=v['precision_hits']/max(1,v['pred_edges']);r=v['recall_hits']/max(1,v['gt_edges'])
        btable['/'.join(k)]=dict(**v,F1=2*p*r/(p+r) if p+r else 0.,
             **{f'SEE{i}_avg':v[f'SEE{i}/sum']/v[f'SEE{i}/pixels'] if v[f'SEE{i}/pixels'] else None for i in (3,5)})
    pairtable={}
    for k,v in pairs.items():
        n=v['pairs'];pairtable['/'.join(k)]=dict(**v,**{f'{r}_fraction':v[r]/n if n else None for r in ('correct','rod_to_back','gap_to_front')})
    optic={}
    for key,rows in tables.items():
        mode,label,scope,p,stop,i,region=key
        obj=dict(pooled=pool(rows.values()))
        for baseline in ('A/R1','N/R1','A/no-tear'):
            if baseline==label:continue
            target=tables.get((mode,baseline,scope,p,stop,i,region))
            if mode=='external' and baseline=='A/no-tear':
                target=tables.get(('provided',baseline,scope,p,stop,i,region))
            if target is not None:obj['versus_'+baseline]=joined_pairs(rows,target)
        optic['|'.join(map(str,key))]=obj
    ztable={'/'.join(k):dict(**pool(v),passed=sum(r['psnr'] is not None and r['psnr']>=(50 if k[-1]=='visible' else 60) for r in v),total=len(v)) for k,v in zero.items()}
    cand={}
    for k,items in candidates.items():
        t=Counter();m=Counter();wm=Counter();views=Counter();allrel=[];validrel=[]
        for r,arrays in items:
            for f in ('pixels','not_searched','no_projection','unknown_only','known_and_unknown','projected_known','continuous_inside','no_valid','dual_peaks','flat'):
                t[f]+=r.get(f,0)
            m.update(r.get('main_peak',{}));wm.update(r.get('WM_flags',{}));views.update(r.get('view_state_counts',{}))
            for f in ('all_candidates','valid_candidates'):
                for j in ('candidates_present','half_hit','three_pct_hit'):t[f+'/'+j]+=r.get(f,{}).get(j,0)
            if 'dual' in arrays:t['dual_and_flat']+=int((arrays['dual']&arrays['flat']).sum())
            allrel.extend([arrays['all_relative']] if 'all_relative' in arrays else [])
            validrel.extend([arrays['valid_relative']] if 'valid_relative' in arrays else [])
        den=t['projected_known'];c=dict(**t,main_peak=dict(m),wm_counts=dict(wm),view_states=dict(views),
          all_relative=qstats(allrel),valid_relative=qstats(validrel),
          denominator=den,all_pixels=t['pixels'],
          wm_joint_fraction={str(i):wm[str(i)]/den if den else None for i in range(8)},
          joint_categories=dict(all_three=wm['7']/den if den else None,
              candidate_exists_peak_wrong=(wm['1']+wm['5'])/den if den else None,
              candidate_absent=sum(wm[str(i)] for i in (0,2,4,6))/den if den else None))
        cand['/'.join(k)]=c
    return dict(depth=depth,boundary=btable,rod_gap=pairtable,optical=optic,zero=ztable,candidates=cand,curves=curves,
                roi={'/'.join(k):qstats(v) for k,v in roi.items()},focus_distances=foci,skips=skips,
                candidate_readout_groups={'/'.join(k):qstats(v) for k,v in candidate_readouts.items()},
                candidate_frames=candidate_frames,MDA_mixture={'/'.join(k):dict(v) for k,v in mixture_counts.items()},
                external_frames=external_frames),tables


def candidate_gates(result,tables):
    out={}
    p=result['rod_gap'];opt=result['optical'];zero=result['zero']
    for arm in ARMS:
        label=arm+'/R1'
        base='provided/A/R1/final/'
        cur='provided/'+label+'/final/'
        key='|'.join(map(str,('provided',label,'all','P',1.4,0,'near_in_focus')))
        main=opt.get(key,{}).get('versus_A/R1',{})
        a=main.get('median_db');a_ok=a is not None and a>=-.1
        zeros=[zero.get('provided/'+label+'/'+k,{}) for k in ('visible','combined')]
        b_ok=all(v.get('total')==45 and v.get('passed')==v.get('total') for v in zeros)
        rr=Counter();rb=Counter();guard_rods={}
        for scene in sorted({s.split('/')[-1] for s in p if s.startswith(cur) and ('-004-' in s or '-005-' in s)}):
            x=p[cur+scene];y=p[base+scene];rr.update({k:x[k] for k in ('pairs','gap_to_front')});rb.update({k:y[k] for k in ('pairs','gap_to_front')})
            guard_rods[scene]=dict(rod_to_wall_delta_pp=100*(x['rod_to_back_fraction']-y['rod_to_back_fraction']),
                                  simultaneous_delta_pp=100*(x['correct_fraction']-y['correct_fraction']))
        gap_b=rb['gap_to_front']/rb['pairs'] if rb['pairs'] else None;gap_a=rr['gap_to_front']/rr['pairs'] if rr['pairs'] else None
        gap_delta={}
        for m in ('P','G'):
            key='|'.join(map(str,('provided',label,'thin',m,1.4,1,'gap_roi')))
            gap_delta[m]=opt.get(key,{}).get('versus_A/R1',{}).get('delta_db')
        c_ok=gap_b is not None and gap_a is not None and gap_a<gap_b and all(v is not None and v>0 for v in gap_delta.values())
        d_ok=len(guard_rods)==2 and all(x['rod_to_wall_delta_pp']<=5 and x['simultaneous_delta_pp']>=0 for x in guard_rods.values())
        severe=[];cases=0
        for m in ('P','G'):
            for stop in (1.4,2.):
                key=('provided',label,'all',m,stop,0,'near_in_focus')
                basekey=('provided','A/R1','all',m,stop,0,'near_in_focus')
                x=tables.get(key,{});y=tables.get(basekey,{})
                for k in sorted(x.keys()&y.keys()):
                    if x[k]['pixels'] and y[k]['pixels']==x[k]['pixels']:
                        cases+=1;delta=x[k]['psnr']-y[k]['psnr']
                        if delta<-1:severe.append(dict(scene=k[0],case=k[1],mode=m,delta_db=delta,pixels=x[k]['pixels']))
        e_ok=cases>0 and not severe
        complete=len(list((OUT/'eval/provided'/arm).glob('*/*/report.json')))==45
        omitted=[]
        for mode in ('P','G'):
            for stop in (1.4,2.):
                for i,region in enumerate(('near_in_focus','far_recoverable')):
                    x=tables.get(('provided',label,'all',mode,stop,i,region),{})
                    y=tables.get(('provided','A/R1','all',mode,stop,i,region),{})
                    for k in y.keys()-x.keys():
                        if y[k]['pixels']:omitted.append(dict(scene=k[0],case=k[1],mode=mode,pixels=y[k]['pixels']))
        complete=complete and not omitted
        out[arm]=dict(a=dict(pass_=a_ok,P_f1_4_near_scene_median=a),
                      b=dict(pass_=b_ok,zero=zeros),c=dict(pass_=c_ok,gap_to_rod_A=gap_b,gap_to_rod_new=gap_a,far_gap_psnr_delta=gap_delta),
                      d=dict(pass_=d_ok,scenes=guard_rods),e=dict(pass_=e_ok,paired_cases=cases,regressed=severe),
                      full_45_frames=complete,missing_baseline_cells=omitted,eligible=complete and all((a_ok,b_ok,c_ok,d_ok,e_ok)))
    return out


def c_summary():
    path=OUT/'C-results.json'
    if not path.is_file():return dict(status='not completed')
    c=read(path);groups=defaultdict(dict)
    old=read(ROOT/'03_实验记录/records/route3-v2data-existing-methods-B310-2026-12-01.json')
    excluded={r['scene']:r['reason'] for r in old['specialist_skipped_scenes']}
    for r in c['skips']:
        if r.get('reason')=='missing archived prediction' and r.get('scene') in excluded:
            r['archive_reason']=excluded[r['scene']]
        elif r.get('method')=='any2bokeh-native' and r.get('mode')=='G':
            r['archive_reason']='Historical Any-to-Bokeh only P1, no G arm'
    c['observations']={
        'dev003-far':'A及固定SHARP均保留竖杆；BokehMe@A局部杆边更软，三者在紫色块下缘仍有误差。',
        'dev004-near':'A与BokehMe@A的粉色杆均比参考宽；SHARP的块边过清，A与同深度BokehMe较接近该虚化外观。',
        'dev005-far':'A比SHARP的过清亮杆更接近参考的宽模糊，但杆宽不均；BokehMe@A仍有纵向误差，不能视为深度已正确。',
        'dev008-far':'BokehMe@A的下方家具更接近参考的离焦宽度；A仍有细轮廓，SHARP此处家具明显过清。'
    }
    for row in c['rows']:
        for scope in scoped(row['scene']):
            for k,v in row['scores'].items():
                groups[row['method'],scope,row['mode'],row['protocol'],row['focus_index'],k][(row['scene'],row['case'],row['mode'])]=v
    summary={}
    for key,rows in groups.items():
        method,scope,mode,protocol,i,region=key
        base=groups.get(('A-mainline',scope,mode,'P2' if mode=='P' else 'G',i,region))
        item=dict(pooled=pool(rows.values()))
        if base and protocol!='P1' and method!='A-mainline':
            item['pair']=joined_pairs(rows,base)
        summary['|'.join(map(str,key))]=item
    c['tables']=summary
    return c


def panel_depth():
    units={u.name.split('-')[1]:u for u in library_unit_paths('dev')}
    titles=('RGB','GT inverse','A/R1','A/R2','N/R1','N/R2','W/R1','W/R2','WV/R1','WV/R2',*EXTERNAL)
    panels=[]
    for slug in ('003','004','005','008'):
        unit=units[slug];name=unit.name;K,_=cameras(unit);ref=reference(unit,name,30,K)
        valid=ref['valid']&(ref['gt']>0);gt=inverse(ref['gt']);zones=regions(name,unit,ref,valid)
        rgb=Image.fromarray(to_srgb8(observed_rgb(unit,30)))
        rho=[None,gt];panel_titles=list(titles);invalid_external=set()
        for a in OUTPUTS:
            file=OUT/'eval/provided'/a/name/'f030/depths.npz'
            if file.is_file():
                with np.load(file) as d:rho.extend([d['R1/final'],d['R2/final']])
            else:rho.extend([None,None])
        for a in EXTERNAL:
            file=OUT/'eval/external'/a/name/'f030/depths.npz'
            if file.is_file():
                with np.load(file) as d:
                    rho.append(d['aligned'])
                    if 'affine_valid' in d and not bool(d['affine_valid']):
                        invalid_external.add(len(rho)-1);panel_titles[len(rho)-1]+=' raw'
            else:rho.append(None)
        maxrho=float(np.quantile(gt[valid],.99))
        def mismatch(z):
            if z is None:return None
            image=np.asarray(rgb).copy().astype(np.float32)*.5
            for k,o,col in [('rod','gap',(255,65,60)),('gap','rod',(40,210,255))]:
                if not zones[o].any():continue
                dist,idx=distance_transform_edt(~zones[o],return_indices=True);other=gt[tuple(idx)]
                wrong=zones[k]&(dist<=6)&(abs(z-other)<abs(z-gt))
                image[wrong]=col
            return Image.fromarray(image.astype(np.uint8))
        depthim=[rgb]+[image_scalar(z,maxrho,cv2.COLORMAP_TURBO) if z is not None else None for z in rho[1:]]
        rows=[('inverse depth',depthim),('red rod→wall / cyan gap→rod',[rgb]+[mismatch(z) if i not in invalid_external else None for i,z in enumerate(rho[1:],1)])]
        if invalid_external:
            native=[None]*len(rho)
            for i in invalid_external:
                z=rho[i];valid_z=np.isfinite(z)&(z>0)
                vmax=float(np.quantile(z[valid_z],.99)) if valid_z.any() else 1.
                native[i]=image_scalar(z,vmax,cv2.COLORMAP_TURBO)
            rows.append(('native own scale',native))
        if slug=='008':
            for box,label in [((222,246,240,258),'upper lamp'),((222,258,240,270),'lower lamp')]:
                rows.append((label,[im.crop(box) if im else None for im in depthim]))
        dst=OUT/'panels/depth'/f'dev{slug}.png'
        draw_grid(dst,f'dev{slug} f030 | inverse 0-{maxrho:.2f} m^-1 | external affine diagnostic unless raw',panel_titles,rows);panels.append(str(dst.relative_to(OUT)))
        # Actual self-contained P/G optical images; R3 excluded from non-oracle candidate views.
        for focus in (0,1):
            for mode in ('P','G'):
                key=f'f030-focus{focus}-N1.4'
                pictures=[];captions=[];truth=None
                for a in OUTPUTS:
                    file=OUT/'eval/provided'/a/name/'f030/pictures.npz'
                    if file.is_file():
                        with np.load(file) as d:
                            if 'R1/'+key+'/'+mode in d:
                                pictures.append(rgb_image(d['R1/'+key+'/'+mode]))
                                rr=read(file.parent/'report.json')['readouts']['R1']['optical']
                                sr=next(v for v in rr if v['case']==key and v['mode']==mode)
                                captions.append(a+'/R1 '+fmt(sr['scores'][sr['region']]['psnr'],2))
                                truth=rgb_image(d['R1/'+key+'/truth'])
                for a in EXTERNAL:
                    file=OUT/'eval/external'/a/name/'f030/pictures.npz'
                    if file.is_file():
                        with np.load(file) as d:
                            if key+'/'+mode in d:
                                pictures.append(rgb_image(d[key+'/'+mode]))
                                rr=read(file.parent/'report.json')['optical']
                                sr=next(v for v in rr if v['case']==key and v['mode']==mode)
                                captions.append(a+' '+fmt(sr['scores'][sr['region']]['psnr'],2))
                if not pictures:continue
                dst=OUT/'panels/optical'/f'dev{slug}-{focus}-{mode}.png'
                rows=[('render',[truth,*pictures])]
                if slug!='008' and (zones['rod']|zones['gap']).any():
                    from route3_v2data_stage1_visualize import largest_error_crop
                    crop=largest_error_crop(np.asarray(pictures[0]).astype(np.float32)/255,np.asarray(truth).astype(np.float32)/255,zones['rod']|zones['gap'])
                    rows.append(('same rod/gap crop',[im.crop(crop) for im in [truth,*pictures]]))
                if slug=='008':
                    for box,label in [((222,246,240,258),'upper lamp'),((222,258,240,270),'lower lamp')]:
                        rows.append((label,[im.crop(box) for im in [truth,*pictures]]))
                draw_grid(dst,f'dev{slug} {mode} focus{focus} f/1.4',('Cycles',*captions),rows)
                panels.append(str(dst.relative_to(OUT)))
    return panels


def curve_panels(curves):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # Distinct cells in the new 32-bin arms. Prefer WV, W, N; never select by metrics.
    seen=set();cases=[]
    for kind,n in [('dual',3),('flat',2)]:
        def quality(r):
            p=np.asarray(r['prob']);v=np.asarray(r['valid'])
            flat=p.max()<2/max(1,int(v.sum()))
            bins=np.asarray(r['bins'])
            i,j=sorted((int(np.argmin(abs(bins-r['gt']))),int(np.argmin(abs(bins-r['other_gt'])))))
            prominence=float(min(p[i],p[j])-p[i:j+1].min())
            return (flat if kind=='dual' else False,-prominence if kind=='dual' else 0,
                    r['scene'],r['frame'],r['cell'],r['arm'])
        for r in sorted(curves,key=quality):
            if r['kind']!=kind or len(r['bins'])!=32:continue
            tag=(r['scene'],r['frame'],tuple(r['cell']))
            if tag in seen:continue
            seen.add(tag);cases.append(r)
            if sum(v['kind']==kind for v in cases)>=n:break
    panels=[]
    for j,r in enumerate(cases,1):
        x=np.asarray(r['bins']);p=np.asarray(r['prob']);v=np.asarray(r['valid']);b=r['best'];scene=r['scene']
        fig,axes=plt.subplots(1,2,figsize=(10,3.5))
        ax=axes[0];ax.plot(x,p,'o-',label='valid probability');ax.scatter(x[~v],p[~v],marker='x',color='red',label='invalid')
        ax.axvspan(x[max(0,b-1)],x[min(len(x)-1,b+1)],alpha=.2,color='green',label='R2 window')
        for val,label,col in [(r['gt'],'GT target','k'),(r['other_gt'],'GT opposite','grey'),(r['R1'],'R1','orange')]:
            ax.axvline(val,color=col,linestyle='--',label=label)
        flat=p.max()<2/max(1,int(v.sum()))
        ax.set(xlabel='inverse depth (m^-1)',ylabel='probability',title=f"{r['arm']} {r['kind']}"+(' (also flat)' if r['kind']=='dual' and flat else ''));ax.legend(fontsize=7)
        src=OUT/'eval/external/MDA'/scene/f"f{r['frame']:03d}/depths.npz"
        ax=axes[1]
        if src.is_file():
            report=read(src.parent/'report.json')
            fit=report['affine_diagnostic'];y,x0=r['pixel']
            with np.load(src) as d:
                centers=inverse(d['centers'][y,x0]);w=d['weights'][y,x0]
                aligned_ok=fit.get('valid',True)
                if aligned_ok:centers=fit['a']*centers+fit['b']
                selected=int(d['selected'][y,x0]); sig=d['sigma_log_depth'][y,x0]
            for i,(c,val) in enumerate(zip(centers,w)):
                ax.vlines(c,0,val,color='orange' if i==selected else 'steelblue');ax.scatter(c,val)
            if aligned_ok:
                ax.axvline(r['gt'],color='k',ls='--');ax.axvline(r['other_gt'],color='grey',ls='--')
            ax.set(xlabel='diagnostic aligned inverse depth' if aligned_ok else 'native inverse depth (unaligned)',ylabel='mixture mass',title=f'MDA (selected={selected})')
            ax.text(.02,.98,'sigma_log: '+', '.join(f'{v:.3f}' for v in sig),va='top',fontsize=7,transform=ax.transAxes)
        else:ax.text(.5,.5,'MDA unavailable',ha='center',va='center',transform=ax.transAxes)
        fig.suptitle(f"{scene} f{r['frame']:03d} cell {r['cell']} {r['zone']}")
        dest=OUT/'panels/curves'/f'{j:02d}-{r["kind"]}.png';dest.parent.mkdir(parents=True,exist_ok=True)
        fig.tight_layout();fig.savefig(dest,dpi=160);plt.close(fig);panels.append(str(dest.relative_to(OUT)))
    return dict(panels=panels,selected=cases,dual=sum(r['kind']=='dual' for r in cases),flat=sum(r['kind']=='flat' for r in cases))


def size(path):
    return sum(p.stat().st_size for p in path.rglob('*') if p.is_file() and not p.is_symlink()) if path.is_dir() else 0


def report():
    d,t=aggregate();d['gates']=candidate_gates(d,t);d['C']=c_summary()
    d['A0']=read(OUT/'A0.json');plan=read(OUT/'plan.json');f2=read(OUT/'f2-receipt.json')
    d['training']=dict(expected_batch_sequence_sha256=plan['batch_sequence_sha256'],shared_F2_manifest_sha256=f2['sha256'],
        required_F2_frames=len(f2['frames']),receipts={a:read(BASE/a/'receipt.json') for a in ARMS if (BASE/a/'receipt.json').is_file()})
    d['external']={a:read(OUT/'external'/a/'receipt.json') for a in EXTERNAL if (OUT/'external'/a/'receipt.json').is_file()}
    hook=OUT/'external/MDA/hook-verification.json'
    if hook.is_file():d['MDA_hook_verification']=read(hook)
    pilot=OUT/'external-pilot/MDA/receipt.json'
    if pilot.is_file():d['external_pilot']=dict(status='14 GiB cap concurrent pilot; final external receipt authoritative',**read(pilot))
    for p in sorted((OUT/'logs').glob('*.failure.json')):
        item=read(p)
        if item.get('stage','').startswith('C-same-'):
            method=item['stage'].removeprefix('C-same-')
            receipt=OUT/'C-same-depth/inventory'/f'{method}-shared-depth.json'
            if receipt.is_file() and read(receipt).get('completed',0)>0:item['resolution']='recovered by separate retry; final C rows are authoritative'
        d['skips'].append(item)
    d['panels']=panel_depth();d['curves_selected']=curve_panels(d.pop('curves'))
    d['storage']=dict(experiment_bytes=size(OUT),external_workspace_bytes=sum(size(x) for x in EXTERNAL_DIRS),
                      added_F2_bytes=sum(size(Path(r['source'])) for r in f2['frames'] if 'F2-v2-cache/rebuilt' in r['source']))
    d['storage']['total_bytes']=sum(d['storage'].values())
    d['scope']='dev15 and existing 1b training pool only, no independent test; WM not executed'
    d['R3_protocol']='exact quarter-center ray (4x+2,4y+2) from registered mesh; A preliminary nearest native ray kept archived, R3-exact subfolder is authoritative. Single surface: all 16 GT valid, same object ID, no GT depth-boundary label; rod-gap mixed: both registered rod and gap present.'
    d['training_protocol_note']='All training arms used the same actual 10k hashes and v2 frame manifest receipt; first run runtime resolver audit executed but JSONL omitted field. Recovered exact execution list from checkpoint hashes and per-step optical flags; no retraining.'
    d['method_sources']={'MDA':'https://github.com/biansy000/MDA','DepthPro2':'https://github.com/apple-aiml-research/ml-depth-pro-2','SEE':'https://www.cvlibs.net/publications/Tosi2021CVPR.pdf'}
    d['image_observations']={
        'depth/dev003.png':'N/W/WV仍保留杆但杆–缝局部错层；外部 MDA/Giant 在该诊断仿射下多数细杆贴背景；DepthPro2 的杆纹更清楚。',
        'depth/dev004.png':'R1各臂仍有近层宽条与底部拉近的大块，W/WV R2增加颗粒状跳变；外部三臂的对齐逆深度在该场接近墙面常值。',
        'depth/dev005.png':'A/N/W/WV均残留杆下方近层连片；R2未恢复整体杆缝分离。MDA此帧仿射为负，展示native原尺度、不做错层分类；Giant与DepthPro2能画出细杆轮廓但大部分深度仍被分到背景。',
        'depth/dev008.png':'MDA/Giant对齐后上灯罩和细灯柱轮廓较锐，A及三臂仍有橙色过渡带；只说明诊断几何，不等于物理深度。',
        'optical/dev005-1-P.png':'自有四臂仍有杆宽和虚化强度差，MDA原尺度上方过度模糊、下方杆清晰；Giant与DepthPro2的细杆远焦过清。',
        'optical/dev008-1-G.png':'自有四臂的灯罩/灯柱均比参考更清晰，DepthPro2在G焦更加明显。'
    }
    save_json(OUT/'summary.json',d);write_compact_record(d)
    markdown(d)


def write_compact_record(d):
    # The complete detailed machine record (including duplicated group and
    # per-scene rows) stays in outputs. Keep every score and pair denominator
    # in a compact, documented tuple layout in the Git record.
    def score(v):return [v['pixels'],v['sse'],v['psnr'],v.get('cases')]
    def compact_table(table,scope_index):
        aggregate={};per_scene={}
        for k,v in table.items():
            scope=k.split('|')[scope_index]
            if scope not in ('all','thin','scale','other'):
                per_scene[k]=score(v['pooled']);continue
            row={'pooled':score(v['pooled'])}
            for tag,p in v.items():
                if tag=='pooled':continue
                pair={a:b for a,b in p.items() if a not in ('new','base','per_scene')}
                pair['new']=score(p['new']);pair['base']=score(p['base'])
                if scope=='all':
                    pair['per_scene']={scene:[m['new']['pixels'],m['new']['sse'],m['base']['sse'],m['delta_db']]
                                       for scene,m in p['per_scene'].items()}
                row[tag]=pair
            aggregate[k]=row
        return aggregate,per_scene
    result=dict(d)
    result['optical'],result['optical_per_scene']=compact_table(d['optical'],2)
    result['C']=dict(d['C'])
    result['C']['tables'],result['C']['per_scene_scores']=compact_table(d['C'].get('tables',{}),1)
    result['C']['rows']=[dict(row,scores={k:score(v) for k,v in row['scores'].items()},
                                 **({'matched_A':{k:score(v) for k,v in row['matched_A'].items()}} if 'matched_A' in row else {}))
                           for row in d['C'].get('rows',[])]
    result['score_tuple_fields']=['pixels','sse','psnr','cases']
    result['matched_per_scene_tuple_fields']=['common_pixels','new_sse','baseline_sse','delta_db']
    result['full_machine_record']=str((OUT/'summary.json').relative_to(ROOT))
    result['record_layout']='Optical keys preserve arm/mode/scene/fstop/region; aggregated all-scope pair per-scene values retain matched pixel count and both SSE. Per-scene raw pooled tuples are in optical_per_scene. C rows retain exact per-case matched-A support, compact score tuples. Full frame reports, arrays, and uncompressed summary are local.'
    RECORD.parent.mkdir(parents=True,exist_ok=True)
    tmp=RECORD.with_suffix('.part')
    tmp.write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
    tmp.replace(RECORD)


def markdown(d):
    lines=['# Route 3 细结构深度轮','', '## 怎么读','',
           '- A = 冻结 A 30k EMA；N 窄32、W 对数宽32、WV 仅在 W 上放宽低置信目标的遮挡检查；N→W 同时改变宽度与采样，不是单一因素。R1 为加权平均，R2 为 argmax±1 有效 bin 主峰平均，R3-像素只诊断候选，R3-格用真实 1/4 格中心射线的 GT 网格首命中深度替换 delta（局部替换诊断，不是画质上限）。A 的初始近邻中心样本归档保留，R3-exact 为正式诊断；单表面格须16个像素均有效、同物体且没有GT深度边界，杆墙混合格须同时有杆与缝。',
           '- P 焦为同一主体在各臂自身几何选焦，G 为登记的共同真值焦；历史修正自估位姿 A 的34.80/25.72仅作旧参照，本轮所有配对使用同入口冻结 A；逐帧“对焦距离”在 JSON。各臂 K64、F2 v2，主线用冻结18k撕裂头；外部臂无撕裂，与 A/no-tear 比。历史 P1 单列。',
           '- PSNR 按合并 SSE/(3×pixel)；配对只用共同有效像素数。杆/缝错层率按 A1 的 16px 连通杆段、最近6px GT缝及逆深度中点；越低越好，同时正确越高越好。边界F1以相邻逆深度相对3%变化和2px容差；SEE3/5 以GT边界处预测逆深度与3×3/5×5有效GT邻域最小绝对误差，单位m^-1，越小越好（SMD-Nets 论文 https://www.cvlibs.net/publications/Tosi2021CVPR.pdf）。',
           '- 半格距用该候选在目标一侧的相邻实际 bin 距离的一半；3%为绝对相对逆深度精度。未知-only、未进入、无投影单列；同时存在已知/未知的像素归入已知分母。有效候选可由未知源深度的 RGB 匹配贡献，不改变原语义。','',
           '## 1. A0','',f"8-bin 冻结回放 max|Δ|={d['A0']['replay']['frozen_archive_max_abs']:.3g}；全无效、部分有效、负分池化及形状测试通过。",'',
           '## 2. 训练配对哈希','',f"计划批次哈希：`{d['training']['expected_batch_sequence_sha256']}`；实际计划 F2清单：`{d['training']['shared_F2_manifest_sha256']}`。",'',
           '|臂|完成步数|实际批次哈希|实际F2哈希|训练秒|','|---|---:|---|---|---:|']
    for a,r in d['training']['receipts'].items():lines.append(f"|{a}|{r['steps']}|{r['actual_batch_sequence_sha256']}|{r['F2_frames_sha256']}|{r['measured_seconds']:.1f}|")
    lines+=['','## 3. 候选诊断（分母为有已知投影的杆/缝像素）','','|臂/场景/区|总像素|未搜|无投影|未知-only|主分母|范围内|全部候选半距|有效半距|有效3%|主峰正确|双峰|平坦|双峰且平坦|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    frac=lambda a,b:fmt(100*a/b,2)+'%' if b else '—'
    for key,v in d['candidates'].items():
        den=v['denominator'];lines.append(f"|{key}|{v['pixels']}|{v['not_searched']}|{v['no_projection']}|{v['unknown_only']}|{den}|{frac(v['continuous_inside'],den)}|{frac(v['all_candidates/half_hit'],den)}|{frac(v['valid_candidates/half_hit'],den)}|{frac(v['valid_candidates/three_pct_hit'],den)}|{frac(v['main_peak'].get('correct',0),den)}|{v['dual_peaks']}|{v['flat']}|{v.get('dual_and_flat',0)}|")
    lines+=['','全部/有效候选相对误差 p50/p90、主峰归属、逐像素组合计数及逐帧诊断见 JSON；旧 B fine_covered=50.86%，beats_local=83.15% 是匹配分数，不是GT正确率，selected=7.84%。','',
           '## 4. 读出主表','', '|臂/读出/位置/分组/区|像素|逆深度绝对误差p50|p95|','|---|---:|---:|---:|']
    for k,v in d['depth'].items():
        if len(k.split('/'))==6 and k.split('/')[4] in ('all','thin','scale','other'):
            lines.append(f"|{k}|{v['pixels']}|{fmt(v['p50'])}|{fmt(v['p95'])}|")
    lines+=['','|臂/区/候选子组/读出/位置|像素|p50|p95|','|---|---:|---:|---:|']
    for k,v in d['candidate_readout_groups'].items():
        if '/all/' in k and ('/dual/' in k or '/flat/' in k or '/dual_nonflat/' in k or '/dual_flat/' in k):
            lines.append(f"|{k}|{v['pixels']}|{fmt(v['p50'])}|{fmt(v['p95'])}|")
    lines+=['','|臂/位置/场景|配对数|杆到墙|缝到杆|同时正确|F1|SEE3|SEE5|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,v in d['rod_gap'].items():
        if k.endswith('/all') or '-004-' in k or '-005-' in k:
            b=d['boundary'][k]
            lines.append(f"|{k}|{v['pairs']}|{frac(v['rod_to_back'],v['pairs'])}|{frac(v['gap_to_front'],v['pairs'])}|{frac(v['correct'],v['pairs'])}|{fmt(b['F1'])}|{fmt(b['SEE3_avg'])}|{fmt(b['SEE5_avg'])}|")
    lines+=['','|臂/组/焦/光圈/主体/区域|合并PSNR|像素数|对A配对中位|对N配对中位|','|---|---:|---:|---:|---:|']
    for k,v in d['optical'].items():
        parts=k.split('|')
        if parts[2] not in ('all','thin','scale','other') or parts[6] not in ('near_in_focus','far_recoverable','gap_roi','boundary_2px','full_image'):continue
        lines.append(f"|{k.replace(chr(124),' / ')}|{fmt(v['pooled']['psnr'])}|{v['pooled']['pixels']}|{fmt(v.get('versus_A/R1',{}).get('median_db'))}|{fmt(v.get('versus_N/R1',{}).get('median_db'))}|")
    lines+=['','## 5. 候选判定','', '|臂|a近焦|b零光圈|c缝|d杆|e新增失焦|登记候选|','|---|---|---|---|---|---|---|']
    for a,v in d['gates'].items():
        lines.append(f"|{a}|{v['a']['pass_']}|{v['b']['pass_']}|{v['c']['pass_']}|{v['d']['pass_']}|{v['e']['pass_']}|{v['eligible']}|")
    lines+=['','阈值：a 主表P f/1.4近焦配对中位≥−0.1dB；b 仅可见层≥50、完整≥60dB，45帧；c dev004/005池化缝到杆下降且细结构远焦缝ROI的P/G合并PSNR均上升；d 每场杆到墙不增加>5个百分点且同时正确不下降；e 所有P/G近焦两档相对A下降>1dB者逐例列于JSON。只登记，不替换主线。','',
           '## 6. WM 同像素组合','', '|臂/区域|三者同时真|正确候选有但主峰错|正确候选缺失|','|---|---:|---:|---:|']
    for k,v in d['candidates'].items():
        if '/all/' not in k:continue
        w=v['joint_categories'];lines.append(f"|{k}|{fmt(w['all_three'])}|{fmt(w['candidate_exists_peak_wrong'])}|{fmt(w['candidate_absent'])}|")
    lines+=['','未执行 WM。实际同像素判读如下：']
    for arm in OUTPUTS:
        v=[d['candidates'].get(f'{arm}/all/{z}',{}) for z in ('rod','gap')]
        counts=Counter()
        for r in v:counts.update(r.get('wm_counts',{}))
        den=sum(counts.values())
        if den:
            total=sum(r.get('all_pixels',0) for r in v)
            triple=counts['7']/den;wrong=(counts['1']+counts['5'])/den;absent=sum(counts[str(i)] for i in (0,2,4,6))/den
            triple_all=counts['7']/total if total else 0
            conclusion=('满足 WM 多数条件，仅建议后续' if triple_all>.5 else '候选缺失为主，先查搜索采样/可见性' if absent>.5 else '正确候选有但主峰错为主，优先全分辨率匹配' if wrong>.5 else '混合结果，无一个指定组合占多数，不登记 WM')
            lines.append(f'- {arm}: 已知分母三真 {triple:.2%}，候选存在主峰错 {wrong:.2%}，缺失 {absent:.2%}；三真占全杆缝 {triple_all:.2%}；{conclusion}。')
    lines+=['','其他组合保留在 JSON，不混用各列边际率。','',
           '## 7. 外部臂','']
    for a,v in d['external'].items():
        sample=v['frames'][0] if v['frames'] else {}
        lines.append(f"- {a}: {len(v['frames'])}/15场；{sample.get('input_resolution')}→{sample.get('output_resolution')}，{sample.get('scale')}，commit {v['repo_commit']}。")
    if 'MDA_hook_verification' in d:
        v=d['MDA_hook_verification'];lines.append(f"- MDA 独立无钩子重放：{v['passed']}/{v['frames']} 个评价帧逐位一致。")
    for k,v in d['MDA_mixture'].items():
        if '/all/' in k:
            lines.append(f"- {k}: {v['pixels']}像素，正确表面模态存在 {v['correct_surface_mode_exists']}，选择正确 {v['correct_mode_selected']}，有但选错 {v['exists_but_other_selected']}，有但sky/无效 {v['exists_but_sky_or_invalid']}。")
    lines+=['','|外部臂/组/焦/光圈/区域|PSNR|共同像素|对A无撕裂配对中位|','|---|---:|---:|---:|']
    for k,v in d['optical'].items():
        if not k.startswith('external|') or k.split('|')[2] not in ('all','thin'):continue
        pair=v.get('versus_A/no-tear',{})
        lines.append(f"|{k.replace(chr(124),' / ')}|{fmt(v['pooled']['psnr'])}|{pair.get('new',{}).get('pixels',0)}|{fmt(pair.get('median_db'))}|")
    lines+=['','外部几何诊断按逐帧截尾80%逆深度仿射，绝不用于渲染。尺度未确认仅P诊断；Depth Pro 2使用已知fx，512数据无法利用高分辨率优势。MDA各分量及错层逐帧记录见 evaluation。','',
           '## 8. C 部分','', 'B310训练细结构场仅作背景，本方法有训练偏置、不比；dev003在P1协议下不可计分。预注册标准（以后）：场景胜率≥70%、配对中位≥0.5dB、场景bootstrap CI不含0、其他区域不退化，本轮不判定。','',
           '|方法/组/焦/协议/主体/区域|合并PSNR|像素|相对A配对中位|','|---|---:|---:|---:|']
    for k,v in d['C'].get('tables',{}).items():
        if k.split('|')[1] not in ('all','thin'):continue
        lines.append(f"|{k.replace(chr(124),' / ')}|{fmt(v['pooled']['psnr'])}|{v['pooled']['pixels']}|{fmt(v.get('pair',{}).get('median_db'))}|")
    if d['C'].get('training_background'):
        lines+=['','B310训练薄结构类别历史数值（本方法有训练偏置，不与A比较）：','|方法|近焦|远焦|','|---|---:|---:|']
        for a,v in d['C']['training_background']['methods'].items():
            lines.append(f"|{a}|{fmt(v['near_in_focus']['psnr'])}|{fmt(v['far_recoverable']['psnr'])}|")
    lines+=['','C 固定展示方法为 SHARP-full，不按逐场最优挑选。已看图：']
    for k,v in d['C'].get('observations',{}).items():lines.append(f'- [C/{k}](panels/C/{k}.png)：{v}')
    lines+=['','## 9. skips','',f"共 {len(d['skips'])} 条主评记录，逐案原因见 JSON；C skips {len(d['C'].get('skips',[]))}。警告：外部没有成功收据的臂不可视为已完成。",'',
           '## 10. 存储','',f"新增估计 {d['storage']['total_bytes']/1e9:.3f} GB（实验、外部仓库/权重、实际重建F2）。",'',
           '## 图片','',*[f"- [{p}]({p})" for p in d['panels']+d['curves_selected']['panels']+d['C'].get('panels',[])],
           '', '已查看的代表面板：',*[f"- [{p}](panels/{p})：{v}" for p,v in d['image_observations'].items()]]
    (OUT/'汇总.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':report()
