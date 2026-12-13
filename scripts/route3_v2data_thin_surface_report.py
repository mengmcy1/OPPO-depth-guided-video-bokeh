"""Pool development metrics and apply the predeclared registration thresholds."""
import argparse
import csv
from collections import Counter, defaultdict
import math
from pathlib import Path

import numpy as np

from route3_ovg_subpixel import save_json
from route3_v2data_thin_surface_eval import BOKEHME, PANEL, POSES, READOUTS
from route3_v2data_thin_surface_data import ARMS, OUT, ROOT, read
from route3_v2data_thin_surface_diagnostic import D_READOUTS


PRIMARY = {'003', '004', '005'}
METHODS = ('A', BOKEHME, *READOUTS[1:])
REGIONS = ('near_in_focus', 'far_recoverable', 'boundary_2px', 'full_image')
COUNTERS = ('rod_to_back', 'gap_to_front', 'correct')
FG_REGIONS = ('all','rod','gap','normal')
FG_FIELDS = tuple(f'fg_abs_log/{zone}/{key}' for zone in FG_REGIONS for key in ('rho_fg','rho_A'))
DISPARITY_FIELDS = ('disparity_px','rod_reprojection_px','wall_reprojection_px',
                    'rod_error_over_disparity','wall_error_over_disparity')
RECORD = Path('03_实验记录/records/route3-v2data-thin-surface-2026-12-13.json')


def tag(scene):
    return scene.split('-')[1]


def rate(n,d):
    return n/d if d else None


def median(items):
    return float(np.median(items)) if len(items) else None


def psnr(rows):
    n=sum(r['pixels'] for r in rows)
    return -10*math.log10(max(sum(r['sse'] for r in rows)/(3*n),1e-12)) if n else None


def score_rows(frames,arm):
    rows=defaultdict(dict)
    for _,f in frames:
        for r in f['results'][arm].get('optical',()):
            for region in REGIONS:
                s=r['scores'].get(region)
                if s and s['pixels']:
                    rows[r['stop'],r['mode'],region][f['scene'],f['frame'],r['case']]=s
    return rows


def optics(frames,arm):
    rows=score_rows(frames,arm)
    controls=score_rows(frames,'A')
    result={}
    for (stop,mode,region),values in rows.items():
        base=controls[(stop,mode,region)]
        common=sorted(values.keys()&base.keys())
        if any(values[k]['pixels']!=base[k]['pixels'] for k in common):
            raise ValueError(f'Optical support mismatch: {arm}/{stop}/{mode}/{region}')
        scenes=defaultdict(list)
        for k in common:
            scenes[k[0]].append(k)
        paired=[psnr([values[k] for k in ids])-psnr([base[k] for k in ids]) for ids in scenes.values()]
        pooled=psnr([values[k] for k in common])
        result[f'{stop:g}/{mode}/{region}']=dict(psnr=pooled,
             pooled_delta=pooled-psnr([base[k] for k in common]) if common else None,
             scene_median=median(paired),same_direction=sum(x>0 for x in paired),
             tied=sum(x==0 for x in paired),scenes=len(scenes),cases=len(common),control_cases=len(base),
             pixels=sum(values[k]['pixels'] for k in common))
    return result


def geometry(frames,arm,errors):
    arm='A' if arm==BOKEHME else arm
    counts=Counter()
    coverage=defaultdict(Counter)
    states=defaultdict(lambda: np.zeros(3,dtype=np.int64))
    views=defaultdict(list)
    fg_counts,seeds=Counter(),Counter()
    fg_states=defaultdict(lambda: np.zeros(3,dtype=np.int64))
    for _,f in frames:
        r=f['results'][arm]
        counts.update(r['connected'])
        for k,v in r['coverage'].items():
            coverage[k].update(v)
        for k,v in r['states'].items():
            states[k]+=v
        for k,v in r.get('view_weights',{}).items():
            views[k].append(v)
        diag=r.get('fg_diagnostic',{})
        fg_counts.update({k:v for k,v in diag.items() if k!='state_counts'})
        for k,v in diag.get('state_counts',{}).items():
            fg_states[k]+=v
        seeds.update(r.get('seeds',{}))
    p50=lambda k: median(np.concatenate([errors[path,arm,k] for path,_ in frames]))
    ans=dict(counts=dict(counts),rates={k:rate(counts[k],counts['pairs']) for k in COUNTERS},
             inverse_error_p50={k:p50(k+'/error') for k in ('rod','gap')},
             states_FG_BG_U={k:[rate(int(n),int(v.sum())) for n in v] for k,v in states.items()},
             state_pixels={k:int(v.sum()) for k,v in states.items()},
             ratio_error_p50=p50('pair_ratio_error'),coverage=dict(coverage))
    if arm in D_READOUTS:
        ans['fg_diagnostic']=dict(counts=dict(fg_counts),
            gap_fg_rate=rate(fg_counts['gap_fg'],int(fg_states['gap'].sum())),
            GT_states_FG_BG_U={k:[rate(int(n),int(v.sum())) for n in v] for k,v in fg_states.items()},
            GT_state_pixels={k:int(v.sum()) for k,v in fg_states.items()},
            fg_rod_to_wall_rate=rate(fg_counts['rod_fg_to_wall'],fg_counts['rod_fg_pairs']),
            abs_log_error_p50={k.removeprefix('fg_abs_log/'):p50(k) for k in FG_FIELDS})
    if arm=='D':
        ans['seeds']=dict(counts=dict(seeds),fraction={k:rate(seeds[k],seeds['total'])
                          for k in ('rod','gap','normal','unlabelled')})
    if views:
        ans['view_weights']={}
        for k,v in views.items():
            n=sum(x['pixels'] for x in v)
            nv=sum(x['visible_available'] for x in v)
            hit=sum(x['winning_visible'] for x in v)
            mixed=sum(x.get('mixed_visibility',0) for x in v)
            mixed_hit=sum(x.get('winning_visible_mixed',0) for x in v)
            ans['view_weights'][k]=dict(pixels=n,GT_visible=nv,largest_weight_visible=hit,
                agreement=rate(hit,nv),mixed_visibility=mixed,agreement_mixed=rate(mixed_hit,mixed),
                mean_weight_on_visible=sum(x['sum_weight_visible'] for x in v)/n,
                mean_by_view=(sum(np.asarray(x['mean_by_view'])*x['pixels'] for x in v)/n).tolist(),
                median_frame_p10_p50_p90=np.median([x['p10_p50_p90'] for x in v],axis=0).tolist())
    return ans



def quantile_summary(values):
    finite=values[np.isfinite(values)]
    q=np.quantile(finite,[.5,.9]).tolist() if len(finite) else [None,None]
    return dict(n=len(finite),p50=q[0],p90=q[1])


def disparity_summary(frames):
    summaries={}
    for path,f in frames:
        src=path/'disparity.npz'
        if not src.is_file():
            continue
        scene=summaries.setdefault(f['scene'],defaultdict(list))
        with np.load(src) as z:
            for label in ('D4','HR2'):
                block={k:z[label+'/'+k] for k in DISPARITY_FIELDS}
                for i,neighbor in enumerate(z[label+'/frames']):
                    item=dict(center=f['frame'],neighbor=int(neighbor),
                              **{k:v[i] for k,v in block.items()})
                    scene[label,i+1].append(item)
                    scene[label,0].append(item)
    result={}
    for scene,sets in summaries.items():
        result[scene]={}
        for (label,slot),rows in sorted(sets.items()):
            result[scene][f'{label}/{slot}']=dict(
                pairs_by_view=sum(len(r['disparity_px']) for r in rows),
                temporal_frames=[[r['center'],r['neighbor']] for r in rows],
                **{k:quantile_summary(np.concatenate([r[k] for r in rows])) for k in DISPARITY_FIELDS})
    return result


def focus_summary(frames):
    groups=defaultdict(list)
    for _,f in frames:
        for row in f.get('shared_P_focus',()):
            groups[row['stop'],row['focus_index']].append(row)
    answer={}
    for (stop,index),rows in groups.items():
        focus_a=np.asarray([r['D_actual_m'] for r in rows])
        focus_b=np.asarray([r['anchor_actual_m'] for r in rows])
        optical={}
        for region in REGIONS:
            selected=[r['scores'][region] for r in rows if region in r['scores']]
            a=psnr([r['D'] for r in selected])
            b=psnr([r['anchor'] for r in selected])
            pixels=sum(r['D']['pixels'] for r in selected)
            optical[region]=dict(pixels=pixels,D_psnr=a,anchor_psnr=b,
                anchor_minus_D_db=b-a if pixels else None,
                image_mean_abs_RGB=(sum(r['mean_absolute_RGB']*r['D']['pixels']
                    for r in selected if r['D']['pixels'])/pixels) if pixels else None)
        answer[f'{stop:g}/focus{index}']=dict(
            cases=len(rows),D_actual_m_p50=median(focus_a),anchor_actual_m_p50=median(focus_b),
            distance_shift_abs_m_p50=median(abs(focus_a-focus_b)),
            distance_shift_abs_m_max=float(abs(focus_a-focus_b).max()),
            unequal_focus=int((focus_a!=focus_b).sum()),
            unequal_hard_depth=sum(not r['identical_hard_depth'] for r in rows),matched_focus_optics=optical)
    return answer


def write_focus_index(poses):
    path=OUT/'D-FGanchor-actual-P-focus.tsv'
    fields=('pose','scene','frame','case','aperture','focus_index','D_actual_m','anchor_actual_m',
            'common_focus_m','region','pixels','D_psnr','anchor_psnr','anchor_minus_D_db','mean_absolute_RGB')
    entries=0
    with path.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,dialect='excel-tab')
        writer.writeheader()
        for pose in poses:
            for source in sorted((OUT/'eval'/pose).glob('*/*/report.json')):
                f=read(source)
                for r in f.get('shared_P_focus',()):
                    for k,v in r['scores'].items():
                        writer.writerow(dict(pose=pose,scene=f['scene'],frame=f['frame'],case=r['case'],
                            aperture=r['stop'],focus_index=r['focus_index'],D_actual_m=r['D_actual_m'],
                            anchor_actual_m=r['anchor_actual_m'],common_focus_m=r['common_focus_m'],
                            region=k,pixels=v['D']['pixels'],D_psnr=v['D']['psnr'],anchor_psnr=v['anchor']['psnr'],
                            anchor_minus_D_db=v['anchor_minus_D_db'],mean_absolute_RGB=v['mean_absolute_RGB']))
                        entries+=1
    return path.name if entries else None

def collect(pose):
    root=OUT/'eval'/pose
    frames=[(p.parent,read(p)) for p in sorted(root.glob('*/*/report.json'))]
    if not frames:
        return {}
    by_scene=defaultdict(list)
    errors={}
    for path,f in frames:
        by_scene[f['scene']].append((path,f))
        with np.load(path/'geometry.npz') as z:
            for arm in READOUTS:
                fields=('rod/error','gap/error','pair_ratio_error')
                if arm in D_READOUTS:
                    fields+=FG_FIELDS
                for field in fields:
                    errors[path,arm,field]=z[arm+'/'+field]
    groups=dict(all=frames,thin4=[r for r in frames if tag(r[1]['scene']) in PANEL],
                other11=[r for r in frames if tag(r[1]['scene']) not in PANEL],
                primary3=[r for r in frames if tag(r[1]['scene']) in PRIMARY])
    def summarize(items):
        return {arm:dict(geometry=geometry(items,arm,errors),optics=optics(items,arm))
                for arm in METHODS}
    return dict(frames=len(frames),scenes={k:summarize(v) for k,v in by_scene.items()},
                groups={k:summarize(v) for k,v in groups.items() if v},
                disparity=disparity_summary(frames),
                shared_P_focus=dict(pooled=focus_summary(frames),scenes={k:focus_summary(v) for k,v in by_scene.items()}),
                failures=[read(p) for p in sorted(root.glob('*/*/skipped.json')) if not (p.parent/'report.json').exists()],
                optical_skips=[dict(scene=f['scene'],frame=f['frame'],**s) for _,f in frames for s in f['skips']])


def gates(report):
    passed={}
    if not report:
        return dict(arms=passed,registered=None)
    groups,scenes=report['groups'],report['scenes']
    for arm in ARMS:
        def delta(scope,k):
            a=scope.get(arm,{}).get('geometry',{}).get('rates',{}).get(k)
            b=scope.get('A',{}).get('geometry',{}).get('rates',{}).get(k)
            return a-b if a is not None and b is not None else None
        rod=delta(groups.get('thin4',{}),'rod_to_back')
        joint=delta(groups.get('primary3',{}),'correct')
        per_rod={tag(n):delta(g,'rod_to_back') for n,g in scenes.items() if tag(n) in PANEL}
        per_joint={tag(n):delta(g,'correct') for n,g in scenes.items() if tag(n) in PRIMARY}
        def opt(scope,mode,region):
            return groups.get(scope,{}).get(arm,{}).get('optics',{}).get(f'1.4/{mode}/{region}',{})
        far=opt('all','P','far_recoverable')
        near=opt('all','P','near_in_focus')
        truth=opt('all','G','far_recoverable')
        other=opt('other11','P','far_recoverable')
        def enough(metric,threshold):
            return metric.get('cases')==metric.get('control_cases') and ge(metric.get('pooled_delta'),threshold)
        def ge(x,n):
            return x is not None and x+1e-10>=n
        checks=dict(a=rod is not None and rod<=.02+1e-10 and len(per_rod)==4 and
                      all(x is not None and x<=.10+1e-10 for x in per_rod.values()),
                    b=joint is not None and joint>0 and sum(x is not None and x>0 for x in per_joint.values())>=2,
                    c=enough(far,.3) and ge(far.get('scene_median'),0) and far.get('scenes')==15,
                    d=enough(near,-.1),e=enough(truth,0),f=enough(other,-.1))
        passed[arm]=dict(checks=checks,all_pass=all(checks.values()) and len(scenes)==15 and report['frames']+len(report.get('failures',()))==45,
            rod_delta=rod,rod_by_scene=per_rod,joint_delta=joint,joint_by_scene=per_joint,
            P_far_delta=far.get('pooled_delta'),P_far_scene_median=far.get('scene_median'),
            P_near_delta=near.get('pooled_delta'),G_far_delta=truth.get('pooled_delta'),
            other11_P_far_delta=other.get('pooled_delta'))
    eligible=[k for k,v in passed.items() if v['all_pass']]
    return dict(arms=passed,registered=max(eligible,key=lambda k:passed[k]['P_far_delta']) if eligible else None)


def route_statistics():
    groups=defaultdict(lambda: dict(frames=0,route_pixels=0,rod=Counter(),gap=Counter()))
    for row in read(OUT/'route-receipt.json'):
        if 'skip' in row:
            continue
        g=groups[row['scene']]
        g['frames']+=1
        g['route_pixels']+=row['route_pixels']
        for k in ('rod','gap'):
            g[k].update(row[k])
    for g in groups.values():
        for k in ('rod','gap'):
            g[k]=dict(g[k],recall=rate(g[k]['routed'],g[k]['total']))
    return dict(groups)


def training_summary():
    result={}
    for arm in ARMS:
        folder=OUT/'training'/arm
        states=[folder/p for p in ('receipt.json','progress.json') if (folder/p).exists()]
        result[arm]=read(states[0]) if states else {}
        check=folder/'unit-tests.json'
        if check.exists():
            first=read(check)
            values=first.pop('candidate_logits_l1')
            first['candidate_grad_l1_range']=[min(values),max(values)]
            first['per_candidate_gradients']=f'training/{arm}/unit-tests.json'
            result[arm]['first_step']=first
    return result


def panels(source=None, output='panels'):
    from matplotlib import pyplot as plt
    from matplotlib.colors import ListedColormap, Normalize
    from matplotlib.cm import ScalarMappable
    from matplotlib.patches import Patch
    from route3_upper_bound_evaluate import display

    source=source or OUT/'eval/provided'
    directory=OUT/output
    directory.mkdir(parents=True,exist_ok=True)
    paths=[]
    for p in sorted(source.glob('*/f030/geometry.npz')):
        scene=tag(p.parent.parent.name)
        if scene not in PANEL:
            continue
        if not (p.parent/'pictures.npz').is_file():
            continue
        with np.load(p) as z, np.load(p.parent/'pictures.npz') as image:
            region=z['rod']|z['gap']
            yy,xx=np.where(region)
            if not yy.size:
                continue
            crop=np.s_[max(0,yy.min()-32):yy.max()+33,max(0,xx.min()-32):xx.max()+33]
            rgb=display(z['rgb'][crop])
            inverse=np.divide(1,z['gt'],out=np.zeros_like(z['gt']),where=z['gt']>0)[crop]
            vmin,vmax=np.quantile(inverse[inverse>0],[.02,.98])
            def show(axis,title,array,**kw):
                axis.imshow(array,**kw)
                axis.set_title(title,fontsize=9)
                axis.axis('off')
            fig,ax=plt.subplots(2,4,figsize=(13,7),layout='constrained')
            show(ax[0,0],'RGB and route',rgb)
            tint=np.zeros((*rgb.shape[:2],4),np.float32)
            tint[:,:,1:3]=1
            tint[:,:,3]=z['route'][crop]*.25
            ax[0,0].imshow(tint)
            colors=['#ef665e','#5098cd','#a9a7a2']
            show(ax[0,1],'D surface assignment',z['D/states'][crop],
                 cmap=ListedColormap(colors),vmin=0,vmax=2)
            ax[0,1].legend(handles=[Patch(color=c,label=n) for c,n in zip(colors,('FG','BG','U'))],
                           loc='lower center',ncols=3,fontsize=7,framealpha=.9)
            show(ax[0,2],'D propagation confidence',z['D/c_bg'][crop],cmap='viridis',vmin=0,vmax=1)
            show(ax[0,3],'A inverse depth',z['A/inverse'][crop],cmap='magma',vmin=vmin,vmax=vmax)
            for a,key,title in zip(ax[1],('D/rho_fg','D/rho_bg','D/inverse',None),
                                   ('D foreground','D background','D final','GT inverse')):
                show(a,title,z[key][crop] if key else inverse,cmap='magma',vmin=vmin,vmax=vmax)
            scale=ScalarMappable(norm=Normalize(vmin,vmax),cmap='magma')
            fig.colorbar(scale,ax=[ax[0,3],*ax[1]],orientation='horizontal',shrink=.56,
                         label='Inverse depth (1/m)',pad=.015)
            p_out=directory/f'dev{scene}-f030-states-depth-route.png'
            fig.savefig(p_out,dpi=140)
            plt.close(fig)
            paths.append(str(p_out.relative_to(OUT)))
            fig,ax=plt.subplots(1,4,figsize=(12,3),layout='constrained')
            for j,a in enumerate(ax):
                show(a,('−2','−1','+1','+2')[j]+' frame weight',z['C/view_weights'][crop][...,j],
                     cmap='viridis',vmin=0,vmax=1)
            p_out=directory/f'dev{scene}-f030-C-weights.png'
            fig.savefig(p_out,dpi=140)
            plt.close(fig)
            paths.append(str(p_out.relative_to(OUT)))
            f=read(p.parent/'report.json')
            far=next((r['case'] for r in f['results']['A']['optical'] if r['focus_index']==1 and r['stop']==1.4),None)
            if far is None or 'GT/'+far not in image:
                continue
            truth=image['GT/'+far][crop]
            for mode in ('P','G'):
                ordered=[('GT',truth)]+[(arm,image[arm+'/'+far+'/'+mode][crop]) for arm in METHODS
                                      if arm+'/'+far+'/'+mode in image]
                fig,ax=plt.subplots(2,len(ordered),figsize=(2.4*len(ordered),5),squeeze=False,layout='constrained')
                for j,(arm,pixels) in enumerate(ordered):
                    show(ax[0,j],arm,pixels)
                    show(ax[1,j],'Mean RGB absolute error',np.abs(pixels-truth).mean(-1),
                         cmap='inferno',vmin=0,vmax=.25)
                p_out=directory/f'dev{scene}-f030-far-{mode}.png'
                fig.savefig(p_out,dpi=140)
                plt.close(fig)
                paths.append(str(p_out.relative_to(OUT)))
            common_key='common-P/'+far
            if common_key+'/D' in image and common_key+'/D-FGanchor' in image:
                d=image[common_key+'/D'][crop]
                anchor=image[common_key+'/D-FGanchor'][crop]
                actual=next(row['common_focus_m'] for row in f['shared_P_focus'] if row['case']==far)
                fig,ax=plt.subplots(1,4,figsize=(12,3.5),layout='constrained')
                fig.suptitle(f'Shared far focus at {actual:.4f} m · f/1.4')
                show(ax[0],'GT optical reference',truth)
                show(ax[1],'D',d)
                show(ax[2],'D-FGanchor',anchor)
                show(ax[3],'Mean |D − D-FGanchor| RGB',np.abs(d-anchor).mean(-1),
                     cmap='inferno',vmin=0,vmax=.25)
                scale=ScalarMappable(norm=Normalize(0,.25),cmap='inferno')
                fig.colorbar(scale,ax=ax[3],orientation='horizontal',shrink=.8,pad=.025)
                p_out=directory/f'dev{scene}-f030-far-shared-P.png'
                fig.savefig(p_out,dpi=140)
                plt.close(fig)
                paths.append(str(p_out.relative_to(OUT)))
    return paths


def training_figure():
    import json
    from matplotlib import pyplot as plt

    logs=[OUT/'training'/a/'steps.jsonl' for a in ARMS]
    if not all(x.exists() for x in logs):
        return None
    fig,axes=plt.subplots(3,1,figsize=(10,8),sharex=True,layout='constrained')
    for arm,path in zip(ARMS,logs):
        with path.open() as f:
            rows=[json.loads(s) for s in f]
        for start in range(0,len(rows),100):
            block=rows[start:start+100]
            step=block[-1]['step']
            kept=[r['keep'] for r in block if 'keep' in r]
            if kept:
                axes[0].scatter(step,np.mean(kept),s=7,color='C'+str(ARMS.index(arm)))
            pairs=sum(r.get('pairs',0) for r in block)
            if pairs:
                axes[2].scatter(step,sum(r.get('rod_to_wall',0) for r in block)/pairs,
                                s=7,color='C'+str(ARMS.index(arm)))
            if arm=='D':
                states=[r['states'][i] for r in block if r.get('states') for i in (0,1) if r['states'][i]]
                if states:
                    for i,value in enumerate(np.mean(states,axis=0)):
                        axes[1].scatter(step,value,s=7,color='C'+str(i))
    axes[0].set_ylabel('Keep probability · B / C / D')
    axes[1].set_ylabel('D state probabilities · FG / BG / U')
    axes[2].set_ylabel('Training pair rods assigned to wall')
    axes[2].set_xlabel('Shared batch index')
    path=OUT/'training-curves.png'
    fig.savefig(path,dpi=150)
    plt.close(fig)
    return path.name


def fmt(value, percent=False):
    if value is None:
        return '—'
    return f'{100*value:.2f}%' if percent else f'{value:.4f}'



def diagnostic_tables(condition):
    group=condition['groups']['all']
    lines=['### D 的状态与读出归因','',
           '| 读出 | 真值杆 FG / BG / U | 真值缝判 FG | FG 内全体 ρ_fg / ρ_A 绝对 log 误差 p50 | FG 杆 ρ_fg / ρ_A 绝对 log 误差 p50 | 配对的 FG 杆写到墙 |',
           '|---|---|---:|---:|---:|---:|']
    for arm in D_READOUTS:
        g=group[arm]['geometry']
        d=g['fg_diagnostic']
        state=d['GT_states_FG_BG_U'].get('rod',(None,)*3)
        p50=d['abs_log_error_p50']
        def errors(zone):
            return ' / '.join(fmt(p50[f'{zone}/{k}']) for k in ('rho_fg','rho_A'))
        counts=d['counts']
        cells=[arm,' / '.join(fmt(r,True) for r in state),fmt(d['gap_fg_rate'],True),
               errors('all'),errors('rod'),f"{fmt(d['fg_rod_to_wall_rate'],True)} "
               f"({counts['rod_fg_to_wall']}/{counts['rod_fg_pairs']})"]
        lines.append('| '+' | '.join(cells)+' |')
    lines+=['','状态和误差使用真值有效像素。锚定消融沿用 D 的 FG 提议与状态。写墙率在有真值墙配对的 FG 杆上，比较最终读出与配对逆深度中点。','',
            '### D 的背景种子','',
            '| 场景 | 种子数 | 真值缝 | 真值杆 | 真值普通 | 真值无效 |',
            '|---|---:|---:|---:|---:|---:|']
    for name,v in condition['scenes'].items():
        seeds=v['D']['geometry']['seeds']
        values=['dev'+tag(name),str(seeds['counts'].get('total',0))]
        values.extend(fmt(seeds['fraction'][k],True) for k in ('gap','rod','normal','unlabelled'))
        lines.append('| '+' | '.join(values)+' |')
    lines+=['','### D 与 D-FGanchor 的同焦成片','',
            '每个光学格使用 D 的实际 P 对焦距离。表内成片差为 D-FGanchor 减 D。实际逐帧 P 距离与同焦差值见 TSV。','',
            '| 光圈与焦点 | 有效格数 | 不同 P 距离格数 | P 距离差绝对值 p50 (m) | 焦点区域 ΔPSNR (dB) | 全图 ΔPSNR (dB) | 全图 RGB 绝对差均值 |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for k,o in sorted(condition['shared_P_focus']['pooled'].items()):
        optical=o['matched_focus_optics']
        focus_region='near_in_focus' if k.endswith('focus0') else 'far_recoverable'
        rgb=optical['full_image']
        values=[k,str(o['cases']),str(o['unequal_focus']),fmt(o['distance_shift_abs_m_p50']),
                fmt(optical[focus_region]['anchor_minus_D_db']),fmt(rgb['anchor_minus_D_db']),fmt(rgb['image_mean_abs_RGB'])]
        lines.append('| '+' | '.join(values)+' |')
    lines+=['','### 杆墙视差可分性','',
            '两种方法在同一批可靠配对的杆像素射线上投影杆深度与配对墙深度。重投影误差相对给定相机，分母为同视图内的杆墙视差。'
            '只汇总两点在给定与实际邻帧中均入画的配对，近零视差从比值分母去除。HR2 使用旧 HR 的两个帧槽，位姿使用表中条件。邻帧格按 f001、f030、f060 顺序。','',
            '| 场景 | 方法 / 邻帧槽 | 实际邻帧 | 有效配对观测 | 视差 px p50 / p90 | 杆误差÷视差 p50 / p90 | 墙误差÷视差 p50 / p90 |',
            '|---|---|---|---:|---:|---:|---:|']
    for scene,records in condition['disparity'].items():
        for label in ('D4','HR2'):
            keys=sorted(k for k in records if k.startswith(label+'/'))
            for k in keys:
                o=records[k]
                group=k.endswith('/0')
                method = 'D 四邻帧' if label=='D4' else '旧 HR 两邻帧'
                method += '合并' if group else f'第 {k.split("/")[1]} 路'
                views='—' if group else ' / '.join(f'f{n:03d}' for _,n in o['temporal_frames'])
                nums=f"{o['disparity_px']['n']}/{o['pairs_by_view']}"
                cols=[fmt(o[key]['p50'])+' / '+fmt(o[key]['p90']) for key in
                      ('disparity_px','rod_error_over_disparity','wall_error_over_disparity')]
                lines.append('| '+' | '.join(['dev'+tag(scene),method,views,nums,*cols])+' |')
    return lines+['']

def markdown(report):
    done=report['complete']
    selected=report['registration']['registered']
    lines=['# 怎么读','',
           '先看给定位姿的表面归属，再看同一支撑上的成片，最后查配对误差与四级覆盖。',
           'B、C 主行用保留或局部期望读出，B-soft、C-soft 用训练期凸组合。D-noprop 复用 D 的权重。',
           '登记用给定位姿 f/1.4 的六条门槛，自估位姿与 f/2 结果放在对应条件的表中。BokehMe@A 的表面归属与 A 相同。',
           '近焦、远焦、边界和全图按相同帧与参考配对。成片单元格为合并 PSNR / 相对 A 的逐场景中位数 / 提升场数。',
           'D-FGanchor 复用 D 同一次前向，只在最终 FG 写回时使用 A。自估条件固定 E1 倍率 1，以 P 汇报，G 留在机器记录。',
           'D 的传播裁块来自可观测的路由区域外接框并外扩 32 px。',
           '覆盖的前三列分别检查区间、候选和主峰。末列检查输出深度，计入通过保留 A 或背景传播到达真值的像素。','',
           '## 结论','',
           (f'登记 {selected}。' if selected else '保持 A。') if done else '正式评价尚未完成，当前登记为 A。','',
           '## 标签和路由','',
           '| 场景 | 原配对 | 现配对 | 路由像素 | 杆召回 | 缝召回 |',
           '|---|---:|---:|---:|---:|---:|']
    pairs=report['label_pairs']
    route_alerts=[]
    for name,r in report['routing'].items():
        lines.append(f"| dev{tag(name)} | {pairs['old'].get(name,'—')} | "
                     f"{pairs['new'].get(name,'—')} | {r['route_pixels']} | "
                     f"{fmt(r['rod']['recall'],True)} | {fmt(r['gap']['recall'],True)} |")
        if tag(name)=='003' and any(r[k]['recall'] is not None and r[k]['recall']<.8 for k in ('rod','gap')):
            route_alerts.append('dev003 未路由的可靠像素分别由静态掩码排除或三种路由条件均未触发，原始计数见机器记录。')
    lines+=['',*route_alerts,'[dev003 f030 标签叠加](dev003-f030-label-overlay.png)','',
            '[训练曲线](training-curves.png)','']
    for pose,condition in report['evaluation'].items():
        if not condition:
            continue
        heading='给定位姿' if pose=='provided' else '自估位姿 E1（倍率 1）'
        lines += [f'## {heading}','', '### 表面归属','',
            '| 方法 | 杆到墙 | 缝到杆 | 同时正确 | 杆逆深度误差 p50 | 缝逆深度误差 p50 |',
            '|---|---:|---:|---:|---:|---:|']
        group=condition['groups']['all']
        for arm in METHODS:
            g=group[arm]['geometry']
            val=[fmt(g['rates'][k],True) for k in COUNTERS]
            val.extend(fmt(g['inverse_error_p50'][k]) for k in ('rod','gap'))
            lines.append('| '+' | '.join([arm,*val])+' |')
        lines += ['','D 的 FG / BG / U 占比分别如下。','']
        for key,val in group['D']['geometry']['states_FG_BG_U'].items():
            lines.append('- '+dict(rod='杆',gap='缝',normal='普通')[key]+' '+ ' / '.join(fmt(x,True) for x in val))
        lines+=['',*diagnostic_tables(condition),'### 成片','']
        for scope in ('all','thin4','other11'):
            methods=condition['groups'].get(scope)
            if not methods:
                continue
            for stop in (1.4,2.):
                for mode in (('P','G') if pose=='provided' else ('P',)):
                    lines += [f'#### {scope} · f/{stop:g} · {mode}','',
                        '| 方法 | 近焦焦内 | 远焦可恢复区 | 边界 ±2 px | 全图 |','|---|---:|---:|---:|---:|']
                    def cell(arm,k):
                        s=methods[arm]['optics'].get(f'{stop:g}/{mode}/{k}')
                        return f"{fmt(s['psnr'])} / {fmt(s['scene_median'])} / {s['same_direction']}" if s else '—'
                    for arm in METHODS:
                        lines.append('| '+' | '.join([arm,*[cell(arm,k) for k in REGIONS]])+' |')
                    lines.append('')
        lines+=['### 配对比值误差','']
        lines.extend(f"- {arm} {fmt(group[arm]['geometry']['ratio_error_p50'])}" for arm in METHODS)
        lines+=['','### 四阶段覆盖','',
                '| 方法 | 区域 | 可靠像素 | 路由 | 连续区间命中 | 离散候选命中 | 主峰正确 | 写回到达 |',
                '|---|---|---:|---:|---:|---:|---:|---:|']
        for arm in READOUTS[1:]:
            for zone,c in group[arm]['geometry']['coverage'].items():
                vals=[c[k] for k in ('total','routed','continuous','discrete','primary_correct','written_correct')]
                lines.append('| '+' | '.join(map(str,[arm,zone,*vals]))+' |')
        lines+=['','逐场景数值、C 的权重分布及与真值可见性的一致率见机器记录。','']
    if report['registration']['arms']:
        lines += ['## 登记门槛','', '| 方法 | a | b | c | d | e | f |',
                  '|---|---|---|---|---|---|---|']
        for arm,tests in report['registration']['arms'].items():
            lines.append('| '+' | '.join([arm,*['通过' if tests['checks'][k] else '未通过' for k in 'abcdef']])+' |')
        lines += ['', 'a 检查合并杆到墙率相对 A 至多增加 2 个百分点，单场至多增加 10 个百分点。',
                  'b 检查 dev003、004、005 的杆缝同时正确率合并提升，并至少两场提升。',
                  'c 检查 P 远焦可恢复区合并提升至少 0.3 dB，15 场差值中位数至少为 0。',
                  'd 检查 P 近焦焦内差值至少为 −0.1 dB。',
                  'e 检查 G 远焦可恢复区差值至少为 0。',
                  'f 检查其余 11 场 P 远焦可恢复区差值至少为 −0.1 dB。','']
    lines += ['## 复现入口','',
        '开发标签由 scripts/route3_v2data_thin_surface_data.py 生成。训练脚本读取旧 thin-match 的固定批次方案。',
        '评价脚本加载 10k EMA，以 --pose 选择实际评价条件。汇总脚本的 --poses 与评价目录对应。',
        '新 B/C 的训练期读出及 D-noprop 沿用同一权重的正式评价支撑。所有图表使用给定位姿。','']
    lines+=['## 图表索引','']
    focus_table=report['artifacts']['actual_P_focus_table']
    if focus_table:
        lines.append(f'- [D 与 D-FGanchor 逐帧实际 P 对焦距离及同焦成片差值]({focus_table})')
    lines.extend(f'- [{Path(p).stem}]({p})' for p in report['artifacts']['panels'])
    return '\n'.join(lines)+'\n'


def pose_receipt(expected):
    relative=Path('outputs/route3-v2data-pose-condition-2026-12-13/step0-summary.json')
    source=ROOT.parent/'route3-stage1-da3-farhyp-20261130'/relative
    modes=list(expected)
    receipt=dict(modes=modes,registration_pose='provided')
    if source.is_file() and len(modes)==2:
        from route3_v2data_B_batch import sha256
        results=read(source)
        receipt.update(step0=str(relative),step0_sha256=sha256(source),
                       proposed=results['proposed_estimated'],frames=results['scored_frames'])
    return receipt


def build(expected,record):
    data={key:collect(key) for key in expected}
    training=training_summary()
    complete=all(training[arm].get('steps')==10000 for arm in ARMS) and all(
        data[key].get('frames',0)+len(data[key].get('failures',()))==45 for key in expected)
    images=panels() if data.get('provided') else []
    curve=training_figure()
    focus_table=write_focus_index(expected) if any(data.values()) else None
    registration=gates(data.get('provided'))
    if not complete:
        registration['registered']=None
    record_benchmark=OUT/'step500-preflight/match-benchmark.json'
    record_bokeh=OUT/'step500-preflight/bokehme-replay.json'
    bokeh_replay=read(record_bokeh) if record_bokeh.is_file() else []
    report=dict(complete=complete,config=read(OUT/'config.json'),training=training,
        pose_condition=pose_receipt(expected),
        label_pairs=read(OUT/'label-pairs.json'),routing=route_statistics(),evaluation=data,
        registration=registration,
        matching_numeric_check=read(record_benchmark) if record_benchmark.is_file() else None,
        bokehme_replay=dict(frames=['dev003/f030'],cases=len(bokeh_replay),
            max_absolute_rgb=max((v['max_abs'] for v in bokeh_replay),default=None)),
        artifacts=dict(output=str(OUT.name),
          label_overlay='dev003-f030-label-overlay.png',panels=images,training_figure=curve,
          reports='eval/<pose>/<scene>/f<frame>/report.json',summary='汇总.md',
          actual_P_focus_table=focus_table,disparity='eval/<pose>/<scene>/f<frame>/disparity.npz'))
    (OUT/'汇总.md').write_text(markdown(report),encoding='utf-8')
    save_json(record,report)
    print('THIN_SURFACE_REPORT',complete,report['registration'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--poses',nargs='+',choices=POSES,default=POSES)
    p.add_argument('--record',type=Path,default=RECORD)
    args=p.parse_args()
    build(args.poses,args.record)
