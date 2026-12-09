"""Exact pooled, paired and signed-gate reporting for the frozen-A HR/LR experiment."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import math
import subprocess
import time

import cv2
import numpy as np
from PIL import Image
import torch

from route3_v2data_thin_match_train import OUT, ROOT, ARMS, digest, read
from route3_v2data_thin_match_eval import quant, pair_summary, gate_vectors, summarize_gate_vectors, GATE_INTERPRETATION
from route3_v2data_thin_depth_report import joined_pairs
from route3_v2data_ffgs_report import pool, draw_grid, image_scalar
from route3_v2data_stage1_visualize import rgb_image, largest_error_crop
from route3_upper_bound_evaluate import display
from route3_ovg_subpixel import save_json
from route3_v2data_B_batch import sha256

ALL=('A',*ARMS)
DEPTH_ARMS=(*ALL,'DepthPro2')
PAIR_KEYS=('pair_gt_ratio','pair_ratio','pair_ratio_error','rod_log_error','gap_log_error','rod_meter_error','gap_meter_error','route_count','pair_states')
GROUPS={'thin':('003','004','005','008'),'scale':('010','014')}
RECORD=ROOT/'03_实验记录/records/route3-v2data-thin-match-2026-12-09.json'
POSES=('provided','estimated')

def f(v,n=3):return '—' if v is None else f'{v:.{n}f}'
def pct(n,d):return None if d==0 else 100*n/d
def group(name):return next((g for g,ids in GROUPS.items() if name.split('-')[1] in ids),'other')
def slug(name):return name.split('-')[1]
def ratio(n,d):return n/d if d else None

def segment_summary(c):
    c=dict(c);n=c.get('pairs',0)
    return dict(c,correct_rate=ratio(c.get('correct',0),n),rod_to_back_rate=ratio(c.get('rod_to_back',0),n),gap_to_front_rate=ratio(c.get('gap_to_front',0),n))


def training():
    plan=read(OUT/'plan.json');win=read(OUT/'window.json')
    out=dict(plan={k:v for k,v in plan.items() if k not in ('sequence','pool')},
             window={k:v for k,v in win.items() if k!='rows'},
             eta_500=read(OUT/'eta-500.json'),arms={})
    out['labels']={k:v for k,v in read(OUT/'labels-receipt.json').items() if k!='rows'}
    for arm in ARMS:
        p=OUT/'training'/arm
        rec=read(p/'receipt.json');ini=read(p/'initial.json')
        ckpath=p/'checkpoints/step-010000.pt'
        ck=torch.load(ckpath,map_location='cpu',weights_only=True)
        rows=[json.loads(l) for l in (p/'steps.jsonl').read_text().splitlines()]
        if len(rows)!=10000 or rec['batch_sequence_sha256']!=plan['batch_sequence_sha256']:raise ValueError('Training receipt mismatch')
        curves=[]
        for end in range(1000,10001,1000):
            rr=rows[end-1000:end];absrows=[r for r in rr if r['abs_grad']];pairrows=[r for r in rr if r['pairs']>0]
            curves.append(dict(step=end,s=rr[-1]['s'],seconds=rr[-1]['elapsed'],
                 abs_mean=float(np.mean([r['abs'] for r in absrows])) if absrows else None,
                 pair_mean=float(np.mean([r['pair'] for r in pairrows])) if pairrows else None,
                 gate_mean=float(np.mean([r['gate'] for r in absrows])) if absrows else None,
                 abs_steps=len(absrows),pair_steps=sum(r['pair_grad'] for r in rr)))
        out['arms'][arm]=dict(receipt=rec,initial=ini,curve=curves,s_raw=float(ck['model']['s']),s_ema=float(ck['ema']['s']),sha256=sha256(ckpath))
    if len({a['receipt']['init_sha256'] for a in out['arms'].values()})!=1:raise ValueError('Initial parameter mismatch')
    return out


def merge_gate(parts):
    if not parts:return None
    v={'all_gate':np.concatenate([p['all_gate'] for p in parts])}
    for z in ('rod','gap','normal'):
        v[z]={k:np.concatenate([p[z][k] for p in parts]) for k in ('gate','log_ratio','proposal','target')}
    return summarize_gate_vectors(v)


def load_pose(root,pose,require_gate=True):
    frames=[];skips=[]
    for p in sorted((root/pose).glob('*/f*/skipped.json')):skips.append(read(p))
    for p in sorted((root/pose).glob('*/f*/report.json')):
        r=read(p);d=p.parent
        row=dict(report=r,folder=d,scene=r['scene'],frame=r['frame'],group=group(r['scene']),pairs={},gates={},match={})
        with np.load(d/'geometry.npz') as a:
            for arm in DEPTH_ARMS:
                if arm+'/pair_ratio' not in a:continue
                row['pairs'][arm]={k:a[arm+'/'+k] for k in PAIR_KEYS}
                if arm in ARMS:
                    row['pairs'][arm]['hat_ratio_error']=a[arm+'/hat_ratio_error']
                    if require_gate:
                        row['gates'][arm]=gate_vectors(a,arm)
            if require_gate:
                if 'gate_sign' not in r:raise ValueError(f'Gate diagnostic missing {p}')
        for arm in ARMS:
            with np.load(d/f'{arm}-matching.npz') as a:
                row['match'][arm]={k:a[k] for k in ('zone','has','raw_flat','learned_flat','gate','raw_pair_peak','learned_pair_peak','raw_correct','learned_correct')}
        frames.append(row)
        skips.extend(dict(scene=r['scene'],frame=r['frame'],**e) for e in r['skips'])
    return frames,skips


def combine_depth(frames,arm):
    parts=[v['pairs'][arm] for v in frames if arm in v['pairs']]
    if not parts:return None
    data={k:np.concatenate([x[k] for x in parts]) for k in PAIR_KEYS}
    pp=pair_summary(data)
    pp['frame_median_ratios']=[dict(scene=r['scene'],frame=r['frame'],pred=quant(r['pairs'][arm]['pair_ratio'])['p50'],
                                  gt=quant(r['pairs'][arm]['pair_gt_ratio'])['p50']) for r in frames if arm in r['pairs'] and len(r['pairs'][arm]['pair_ratio'])]
    if pp['frame_median_ratios']:
        pp['median_of_frame_medians']=float(np.median([r['pred'] for r in pp['frame_median_ratios']]))
        pp['gt_median_of_frame_medians']=float(np.median([r['gt'] for r in pp['frame_median_ratios']]))
    count=Counter();states=defaultdict(Counter)
    for r in frames:
        d=r['report']['arms'].get(arm,{})
        con=d.get('connected')
        if con is None:
            for v in d.get('connected_by_rod_state',{}).get('rod',{}).values():count.update(v)
        else:count.update(con)
        for side,values in d.get('connected_by_rod_state',{}).items():
            for state,v in values.items():states[side+'/'+state].update(v)
    result=dict(pixel_pairs=pp,connected=segment_summary(count),connected_by_state={k:segment_summary(v) for k,v in states.items()})
    if arm in ARMS:
        result['hat_ratio_error']=quant(np.concatenate([x['hat_ratio_error'] for x in parts]))
    return result


def combine_matching(frames,arm):
    rows=[r['match'][arm] for r in frames]
    stats={}
    for zone,z in [('rod',0),('gap',1),('normal',2)]:
        v=Counter()
        gates=[]
        for r,m in zip(frames,rows):
            v.update({k:int(r['report']['matching'][arm][zone][k]) for k in ('sampled','entered','valid','raw_flat','learned_flat')})
            mm=m['zone']==z;gates.append(m['gate'][mm])
            v.update(raw_correct=int((mm&m['raw_correct']).sum()),learned_correct=int((mm&m['learned_correct']).sum()))
        stats[zone]=dict(v,raw_flat_rate=ratio(v['raw_flat'],v['valid']),learned_flat_rate=ratio(v['learned_flat'],v['valid']),
                         gate=quant(np.concatenate(gates)),interpretation=GATE_INTERPRETATION)
    stats['pair_peaks']={}
    for name in ('raw','learned'):
        arr=np.concatenate([r[name+'_pair_peak'] for r in rows])
        stats['pair_peaks'][name]={side:{k:int((arr[:,i]==code).sum()) for code,k in enumerate(('correct','other_surface','neither','invalid_or_unrouted'))}
                                   for i,side in enumerate(('rod','gap'))}
    return stats


def combine_optical(frames):
    data=defaultdict(dict);zero=defaultdict(list);foci=[]
    for r in frames:
        for arm in ALL:
            row=r['report']['arms'][arm]
            if row['zero'] is not None:zero[arm].append(row['zero'])
            for v in row['optical']:
                key=(r['scene'],v['case'],v['mode'])
                label=f"{v['mode']}/f{v['stop']}/{v['focus_index']}"
                for k,score in v['scores'].items():
                    data[arm,label,k][key]=score
                foci.append(dict(scene=r['scene'],frame=r['frame'],arm=arm,case=v['case'],mode=v['mode'],
                                 focus_m=v['对焦距离'],gt_focus_m=v['gt_focus']))
    result={}
    for label,k in sorted({(label,k) for _,label,k in data}):
        base=data['A',label,k]
        result.setdefault(label,{})[k]={}
        for arm in ALL:
            cur=data[arm,label,k]
            if not cur or not base:continue
            v=joined_pairs(cur,base)
            v['positive_extra_sse_per_scene']={scene:max(0.,d['new']['sse']-d['base']['sse']) for scene,d in v['per_scene'].items()}
            v['positive_extra_sse']=sum(v['positive_extra_sse_per_scene'].values())
            v['positive_extra_sse_per_case']=sum(max(0.,cur[q]['sse']-base[q]['sse']) for q in cur.keys()&base.keys())
            result[label][k][arm]=v
    z={}
    for arm in ALL:
        z[arm]={}
        for kind,lim in [('visible',50),('combined',60)]:
            rr=[q[kind] for q in zero[arm]]
            z[arm][kind]=dict(**pool(rr),pass_count=sum(q['psnr']>=lim for q in rr),total=len(rr),minimum=min((q['psnr'] for q in rr),default=None),threshold=lim)
    return dict(table=result,zero=z,focus=foci),data


def scope_report(frames,require_gate=True,include_optical=True):
    ds={arm:combine_depth(frames,arm) for arm in DEPTH_ARMS}
    ms={arm:combine_matching(frames,arm) for arm in ARMS}
    gs={arm:merge_gate([r['gates'][arm] for r in frames]) for arm in ARMS} if require_gate else {}
    opt,cur=combine_optical(frames) if include_optical else ({},{})
    route={zone:dict(sum_counter({k:row['report']['route'][zone][k] for k in ('pixels','old','new')} for row in frames)) for zone in ('rod','gap')}
    cover={w:dict(sum_counter(r['report']['coverage'].get('windows',{}).get(w,{}) for r in frames)) for w in ('15','31')}
    return dict(frames=len(frames),depth=ds,matching=ms,gate_sign=gs,optical=opt,routing=route,coverage=cover,
                normal_samples=sum(r['report']['normal_samples'] for r in frames)),cur


def sum_counter(parts):
    c=Counter()
    for p in parts:c.update(p)
    return c


def evaluate_all(root=OUT/'eval',monitor=False):
    poses=('provided',) if monitor else POSES
    allres={};data={};skips=[]
    for pose in poses:
        frames,err=load_pose(root,pose,not monitor)
        if not frames:raise ValueError(f'No frames for {pose}')
        scopes={'all':frames}
        scopes.update({g:[r for r in frames if r['group']==g] for g in ('thin','scale','other')})
        scopes.update({s:[r for r in frames if r['scene']==s] for s in sorted({r['scene'] for r in frames})})
        allres[pose]={}
        for scope,rr in scopes.items():
            if not rr:continue
            res,cur=scope_report(rr,not monitor)
            if scope!='all':res['optical'].pop('focus',None)
            else:data[pose]=cur
            allres[pose][scope]=res
        skips.extend(dict(pose=pose,**e) for e in err)
        print('MATCH_REPORT',('monitor' if monitor else 'final'),pose,len(frames),flush=True)
    return allres,data,skips


def outcome(res,raw,arm):
    gates={};declines=[]
    def row(p,scope,label,region):
        return res[p][scope]['optical']['table'].get(label,{}).get(region,{}).get(arm)
    d={}
    for pose in POSES:
        d[pose]={s:None if (r:=row(pose,'all',f'P/f{s}/0','near_in_focus')) is None else r['median_db'] for s in (1.4,2.0)}
    gates['a']=dict(pass_=all(v is not None and v>=-.1 for rr in d.values() for v in rr.values()),values=d)
    zz={p:res[p]['all']['optical']['zero'][arm] for p in POSES}
    gates['b']=dict(pass_=all(v['pass_count']==v['total']==45 for z in zz.values() for v in z.values()),values=zz)
    c={};d={};e={};self_far={}
    for tag in ('004','005'):
        scene=next(s for s in res['provided'] if s.startswith('development-'+tag+'-'))
        q=res['provided'][scene]['depth'];a=q['A'];n=q[arm]
        p=a['pixel_pairs'];r=n['pixel_pairs'];ac=a['connected'];nc=n['connected']
        c[tag]=dict(base_ratio_error=p['pair_ratio_error']['p50'],new_ratio_error=r['pair_ratio_error']['p50'],
                    base_gap_to_rod=ac['gap_to_front_rate'],new_gap_to_rod=nc['gap_to_front_rate'])
        d[tag]=dict(base_rod_to_wall=ac['rod_to_back_rate'],new_rod_to_wall=nc['rod_to_back_rate'],
                    base_rod_log_error=p['rod_log_error']['p50'],new_rod_log_error=r['rod_log_error']['p50'])
        near=row('provided',scene,'P/f1.4/0','near_in_focus');far=row('provided',scene,'P/f1.4/1','far_recoverable')
        e[tag]=dict(near_db=near['delta_db'] if near else None,far_db=far['delta_db'] if far else None)
        v=row('estimated',scene,'P/f1.4/1','far_recoverable');self_far[tag]=None if v is None else v['delta_db']
    gates['c']=dict(pass_=all(v['new_ratio_error'] is not None and v['base_ratio_error'] is not None and v['new_ratio_error']<v['base_ratio_error'] and v['new_gap_to_rod'] is not None and v['base_gap_to_rod'] is not None and v['new_gap_to_rod']<v['base_gap_to_rod'] for v in c.values()),values=c)
    gates['d']=dict(pass_=all(v['new_rod_to_wall'] is not None and v['base_rod_to_wall'] is not None and v['new_rod_to_wall']<=v['base_rod_to_wall']+.05 and v['new_rod_log_error'] is not None and v['base_rod_log_error'] is not None and v['new_rod_log_error']<=v['base_rod_log_error'] for v in d.values()),values=d)
    gates['e']=dict(pass_=all(v['near_db'] is not None and v['far_db'] is not None and v['near_db']>=-.5 and v['far_db']>=0 for v in e.values()),values=e,estimated_far_only=self_far)
    for pose,values in raw.items():
        for (a,label,region),cur in values.items():
            if a!=arm or region!='near_in_focus' or not label.endswith('/0'):continue
            base=values.get(('A',label,region),{})
            for q in cur.keys()&base.keys():
                if cur[q]['pixels']!=base[q]['pixels']:raise ValueError('near mask denominator mismatch')
                if cur[q]['pixels'] and cur[q]['psnr']-base[q]['psnr'] < -1:
                    declines.append(dict(pose=pose,scene=q[0],case=q[1],mode=q[2],delta_db=cur[q]['psnr']-base[q]['psnr'],pixels=cur[q]['pixels']))
    gates['f']=dict(pass_=not any(r['pose']=='provided' and slug(r['scene']) not in ('004','005') for r in declines),declines=declines)
    return dict(candidate=all(v['pass_'] for v in gates.values()),gates=gates)


def panel_images():
    paths=[];directory=OUT/'panels'
    def register(p):paths.append(str(p.relative_to(OUT)))
    def src(tag,pose='provided'):
        p=next((OUT/'eval'/pose).glob('development-'+tag+'-*'),None)
        return p/'f030' if p is not None else None
    def arrays(path):
        if not path or not path.exists():return {}
        with np.load(path) as a:return {k:a[k] for k in a.files}
    def scalar(x,hi):return image_scalar(x,hi,cv2.COLORMAP_TURBO)
    for tag in ('003','004','005','008'):
        root=src(tag);d=arrays(root/'geometry.npz') if root else {}
        if not d:continue
        rgb=rgb_image(display(d['rgb']))
        gt=np.divide(1,d['gt'],out=np.zeros_like(d['gt']),where=d['gt']>0)
        hi=float(np.quantile(gt[gt>0],.99));values=[gt,*[d.get(a) for a in DEPTH_ARMS]]
        cols=['RGB','GT','A','LR','HR','DepthPro2']
        depth=[None if a is None else scalar(a,hi) for a in values]
        pp=d['paired_indices'];r,g=pp[:,0],pp[:,1];mid=(gt.ravel()[r]+gt.ravel()[g])*.5
        wrong=[];heat=[]
        for a in DEPTH_ARMS:
            if a not in d:wrong.append(None);heat.append(None);continue
            rho=d[a].ravel();mark=np.zeros((*gt.shape,3),np.float32);mark[:]=display(d['rgb'])*.4
            mark.reshape(-1,3)[r[rho[r]<=mid]]=(1,.1,.1)
            mark.reshape(-1,3)[g[rho[g]>=mid]]=(.1,.4,1)
            wrong.append(rgb_image(mark))
            err=np.zeros_like(gt);good=np.isfinite(rho[r])&np.isfinite(rho[g])&(rho[r]>0)&(rho[g]>0)
            ev=abs(np.log(rho[r[good]]/rho[g[good]])-np.log(gt.ravel()[r[good]]/gt.ravel()[g[good]]))
            np.maximum.at(err.ravel(),r[good],ev);np.maximum.at(err.ravel(),g[good],ev)
            heat.append(scalar(err,2.))
        path=directory/f'dev{tag}-depth.png'
        lines=[('Inverse metres, shared scale',[rgb,*depth]),('Wrong layer: rod red / gap blue',[rgb,None,*wrong]),('Paired log-ratio absolute error, 0-2',[rgb,None,*heat])]
        if tag=='008':
            for box,name in [((222,246,240,258),'upper lamp'),((222,258,240,270),'lower lamp')]:
                lines.append((name,[rgb.crop(box),*[a.crop(box) if a else None for a in depth]]))
        draw_grid(path,f'dev{tag} f030 | frozen A / LR / HR; depth reference only',cols,lines);register(path)
        if tag=='003':
            def overlay(mask):
                im=display(d['rgb']).copy();im[mask]=.5*im[mask]+.5*np.array([1,0,0]);return rgb_image(im)
            path=directory/'dev003-routing.png'
            draw_grid(path,'dev003 | old A entrance vs union plus RGB detail',['RGB','Old A','New union','RGB detail'],
                      [('Routed pixels in red',[rgb,overlay(d['old_mask']),overlay(d['mask']),overlay(d['rgb_detail'])])]);register(path)
        for pose in (POSES if tag=='004' else ('provided',)):
            rr=src(tag,pose)
            pics=arrays(rr/'pictures.npz') if rr else {}
            if not pics:continue
            rep=read(rr/'report.json')
            for focus in (0,1):
                case=f'f030-focus{focus}-N1.4'
                truth=pics.get('A/'+case+'/truth')
                if truth is None:continue
                for mode in ('P','G'):
                    ims=[pics.get(a+'/'+case+'/'+mode) for a in ALL]
                    if any(a is None for a in ims):continue
                    crop=largest_error_crop(ims[0],truth,d['rod']|d['gap'])
                    def caption(a):
                        v=next(x for x in rep['arms'][a]['optical'] if x['mode']==mode and x['case']==case)
                        return f"{a} {v['对焦距离']:.2f}m {f(v['scores'][v['region']]['psnr'],2)}dB"
                    im=[rgb_image(x) for x in [truth,*ims]]
                    line=[('Full RGB',im),('Same crop',[x.crop(crop) for x in im]),
                          ('RGB error 0-.25',[None,*[image_scalar(abs(a-truth).mean(-1),.25,cv2.COLORMAP_INFERNO).crop(crop) for a in ims]])]
                    if tag=='008':
                        for box,name in [((222,246,240,258),'upper lamp'),((222,258,240,270),'lower lamp')]:
                            line.append((name,[a.crop(box) for a in im]))
                    path=directory/f'dev{tag}-{pose}-{focus}-{mode}.png'
                    draw_grid(path,f'dev{tag} f030 {pose} {mode} f/1.4', ['Cycles',*[caption(a) for a in ALL]],line);register(path)
                    if mode=='P':
                        path=directory/'self-models'/f'dev{tag}-{pose}-{focus}-P.png'
                        draw_grid(path,f'dev{tag} {pose} P | own geometry + own focus, no GT displayed',[caption(a) for a in ALL],
                                  [('Own output',im[1:]),('Same crop',[x.crop(crop) for x in im[1:]])]);register(path)
    # Matched reliable pair curves: both endpoints routed; no cherry-picking by outcome.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    count=0
    for tag in ('003','004','005'):
        root=src(tag);d=arrays(root/'geometry.npz') if root else {}
        if not d:continue
        m={a:arrays(root/f'{a}-matching.npz') for a in ARMS}
        if not all(m.values()):continue
        by={a:{int(p):i for i,p in enumerate(v['indices'])} for a,v in m.items()}
        pairs=d['paired_indices']
        valid=[(int(r),int(g)) for r,g in pairs if all(int(r) in by[a] and int(g) in by[a] for a in ARMS)]
        n_draw=1 if tag!='005' else max(1,3-count)
        choices=[valid[i] for i in np.linspace(0,len(valid)-1,min(n_draw,len(valid))+2,dtype=int)[1:-1]] if valid else []
        for ri,gi in choices:
            fig,axs=plt.subplots(2,2,figsize=(14,8),constrained_layout=True)
            for i,(side,p,other) in enumerate([('Rod',ri,gi),('Gap',gi,ri)]):
                for j,a in enumerate(ARMS):
                    v=m[a];ix=by[a][p];b=v['bins'][ix];ok=v['valid'][ix];ax=axs[i,j];right=ax.twinx()
                    order=np.argsort(b);q=order[ok[order]]
                    ax.plot(b[q],v['score'][ix,q],'.-',label='raw correlation')
                    right.plot(b[q],v['probability'][ix,q],'o-',color='orange',label='learned p')
                    markers=[(1/d['gt'].ravel()[p],'GT endpoint','green'),(1/d['gt'].ravel()[other],'GT other','limegreen'),
                             (v['base'][ix],'A','black'),(v['far'][ix],'far centre' if not v['fallback'][ix] else 'far centre (fallback group)','gray'),
                             (v['hat'][ix],'hat','purple'),(v['new'][ix],'new','red')]
                    for x,label,col in markers:ax.axvline(x,color=col,ls='--',label=label,alpha=.85)
                    ax.set_xscale('log');ax.set_title(f"{a} {side}, g={v['gate'][ix]:.3f}");ax.set_xlabel('inverse depth (m^-1)')
                    ax.legend(fontsize=7,loc='best');right.set_ylabel('learned probability')
            fig.suptitle(f'dev{tag} f030 | paired endpoints {ri//512,ri%512} / {gi//512,gi%512}; negative g reverses hat')
            path=directory/f'dev{tag}-pair-curve-{count+1}.png';fig.savefig(path,dpi=130);plt.close(fig);register(path);count+=1
    return paths


def write_markdown(result):
    tr=result['training'];res=result['evaluation'];lines=[
      '# Route 3 细结构原图跨帧匹配对照',
      '## 怎么读',
      '- A 为冻结兜底；LR、HR 同初始化、同候选、同训练序列，唯一比较因素是描述子图先 4×4 池化还是原图采样。',
      '- 像素对以可靠杆像素到 6px 内最近可靠缝像素为分母（允许重复缝）；连通杆段沿用登记的 16px tile / 同一物体连通段，两个分母不可混用。',
      '- 原始平坦率用温度8，学习后用读出概率；越低表示概率更集中，不自动等于匹配正确。ρ_hat 为写回前期望，ρ_new 为实际输出。',
      '- P 为各自深度选同一主体焦距，G 为各臂共同真值焦距；给定位姿、自估位姿分别评价。PSNR 先加 SSE 再按 3×像素数换算，越大越好；误差和错层率越小越好。',
      '- Depth Pro 2 只作为深度参照：使用 RGB 和相机内参 fx，未用位姿；真实视频缺内参时需另行验证。',
      '## 门控符号（追加诊断）',
      '训练保持原始未约束 s，不做重训。'+GATE_INTERPRETATION,
      '符号一致率以掩码且 GT 中心深度有效、各区全部像素为分母（不是 20,000 普通样本）；精确 sign，0 单列；另给 GT 方向非零和 g 非零的比例。',
      '| Arm | s raw | s EMA |','|---|---:|---:|']
    for a in ARMS:
        rr=tr['arms'][a];lines.append(f"| {a} | {rr['s_raw']:.6f} | {rr['s_ema']:.6f} |")
    lines+=['','| 位姿 / 臂 / 区域 | 像素数 | g正 / 负 / 零 | g p10/p50/p90 | log(ρ_hat/ρ_a) p50 | 符号一致率 | GT方向非零一致率 | 非零g一致率 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for pose in POSES:
        for arm in ARMS:
            v=res[pose]['all']['gate_sign'][arm]
            for zone in ('all_routed_gate','rod','gap','normal'):
                r=v[zone];g=r if zone=='all_routed_gate' else r['gate'];dr=r.get('direction',{})
                vals='/'.join(f(g[k]) for k in ('p10','p50','p90'))
                lines.append(f"| {pose}/{arm}/{zone} | {g['n']} | {g['positive']} / {g['negative']} / {g['zero']} | {vals} | {f(r.get('log_hat_over_A',{}).get('p50'))} | {f(dr.get('rate'))} | {f(dr.get('nonzero_gt_rate'))} | {f(dr.get('nonzero_gate_rate'))} |")
    lines+=['','## 1. 单元检查、共同序列、候选覆盖','批次 SHA256：`'+tr['plan']['batch_sequence_sha256']+'`。',
            f"窗口 {tr['window']['selected']}；训练帧 B/C native 512/256；窗口按连续覆盖率选择，打平取15。"]
    for arm in ARMS:
        a=tr['arms'][arm];test=a['receipt']['unit_tests'];lines.append(f"- {arm}：关闭写回与 s=0 逐位一致={test['off_bitwise']}/{test['s0_bitwise']}；第一次 s 梯度 {test['first_gradient']['s']:.6g}，第一次更新后描述子梯度 {test['post_first_update_gradient']['descriptor']:.6g}。参数 {a['initial']['parameters']:,}，训练 {a['receipt']['seconds']/60:.1f} min。")
    lines+=['| 范围 / 窗口 | 配对数 | 连续覆盖 | 离散3% | 可见性后3% | 至少一档有效 |','|---|---:|---:|---:|---:|---:|']
    def coverage_row(label,c):
        n=c.get('pairs',0)
        return f"| {label} | {n} | {f(pct(c.get('continuous',0),n),2)}% | {f(pct(c.get('discrete',0),n),2)}% | {f(pct(c.get('visible_discrete',0),n),2)}% | {f(pct(c.get('visible_any',0),n),2)}% |"
    for w,c in tr['window']['counts'].items():lines.append(coverage_row('train/'+w,c))
    for pose in POSES:
        for name,q in res[pose].items():
            if name.startswith(('development-004','development-005')):
                for w,c in q['coverage'].items():lines.append(coverage_row(pose+'/'+slug(name)+'/'+w,c))
    lines+=['','## 2. 训练配对与梯度步数',f"训练可靠配对 {tr['window']['routing']}，{tr['window']['scenes']} 场 / {tr['window']['frames']} 帧；按档 {tr['window']['by_tier']}。",
            '| 臂 | 步数 | 绝对项均值 | 配对项均值 | g均值 | s |','|---|---:|---:|---:|---:|---:|']
    for a in ARMS:
        for q in tr['arms'][a]['curve']:lines.append(f"| {a} | {q['step']} | {f(q['abs_mean'])} | {f(q['pair_mean'])} | {f(q['gate_mean'])} | {f(q['s'])} |")
        lines.append(f"- {a} 梯度步数：{tr['arms'][a]['receipt']['grad_steps']}；G/R 均为 0。")
    lines+=['','## 3. 杆缝几何','| 位姿/范围 | 臂 | 像素对 | GT/预测的帧中位比值 | log比值误差 p50/p90 | 杆/缝 log误差 p50 | 杆/缝 米误差 p50 | 连通段数 | 杆到墙/缝到杆/同时正确 |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for pose in POSES:
        for scope,x in res[pose].items():
            if scope not in ('all','thin') and not scope.startswith(('development-003','development-004','development-005','development-008')):continue
            for a,rr in x['depth'].items():
                if rr is None:continue
                p=rr['pixel_pairs'];c=rr['connected']
                lines.append(f"| {pose}/{scope if len(scope)<12 else slug(scope)} | {a} | {p['pair_ratio']['n']} | {f(p.get('gt_median_of_frame_medians'))}/{f(p.get('median_of_frame_medians'))} | {f(p['pair_ratio_error']['p50'])}/{f(p['pair_ratio_error']['p90'])} | {f(p['rod_log_error']['p50'])}/{f(p['gap_log_error']['p50'])} | {f(p['rod_meter_error']['p50'])}/{f(p['gap_meter_error']['p50'])} | {c.get('pairs',0)} | {f(c['rod_to_back_rate'])}/{f(c['gap_to_front_rate'])}/{f(c['correct_rate'])} |")
    lines+=['各可见性状态、两端入掩码计数及连通段按端点众数分类见 summary.json 中 depth；未搜索与无有效投影不并入未知深度。','','## 4. 匹配信号',
            GATE_INTERPRETATION,
            '| 位姿/范围 | 臂/区域 | 搜索 / 有效 | 原始平坦率 | 学习后平坦率（诊断） |','|---|---|---:|---:|---:|']
    for pose in POSES:
        for scope,x in res[pose].items():
            if scope!='all' and not scope.startswith(('development-003','development-004','development-005','development-008')):continue
            for a,rr in x['matching'].items():
                for z in ('rod','gap','normal'):
                    q=rr[z];lines.append(f"| {pose}/{scope if scope=='all' else slug(scope)} | {a}/{z} | {q['entered']}/{q['valid']} | {f(q['raw_flat_rate'])} | {f(q['learned_flat_rate'])} |")
    lines+=['主峰正确面/另一面/都不在，以及 ρ_hat / ρ_new 的配对误差与所有分母见机器记录 matching 与 depth。','','## 5. 光学四格',
            '| 位姿/范围 | 焦法/光圈/主体 | 区域 | A | LR (中位差/正负) | HR (中位差/正负) |','|---|---|---|---:|---:|---:|']
    for p in POSES:
        for scope in ('all','thin','scale','other'):
            for lab,metrics in res[p][scope]['optical']['table'].items():
                for name,arms in metrics.items():
                    if name not in ('near_in_focus','far_recoverable','rod_gap_roi','boundary_2px'):continue
                    def cell(a):
                        q=arms.get(a)
                        if not q:return '—'
                        return f"{f(q['new']['psnr'],2)} ({f(q['median_db'],2)};{q['positive']}/{q['negative']})"
                    lines.append(f"| {p}/{scope} | {lab} | {name} | {f(arms.get('A',{}).get('new',{}).get('psnr'),2)} | {cell('LR')} | {cell('HR')} |")
    lines+=['逐场景配对、有效像素、正向额外 SSE、各 case 焦距及零光圈见 JSON。','','## 6. 候选判定（a–f）']
    for a,o in result['candidate_decisions'].items():
        lines.append(f"- {a}：{'候选' if o['candidate'] else '不登记候选'}；"+'，'.join(f"{k}={'通过' if v['pass_'] else '未通过'}" for k,v in o['gates'].items()))
    lines.append('分辨率比较（HR−LR）：'+json.dumps(result['resolution'],ensure_ascii=False))
    if 'review_conclusion' in result:lines.append(result['review_conclusion'])
    lines+=['','## 7. F2/S2',result.get('extra_note','按候选判定执行；若无候选，不补渲。'),
            '','## 8. 图、skips 与存储']
    for path in result['panels']:
        observation=result.get('panel_observations',{}).get(path,'')
        lines.append('- ['+path+']('+path+')'+('：'+observation if observation else ''))
    lines.append(f"- skips：{len(result['skips'])}；详见 JSON。输出占用 {result['output_bytes']/2**30:.2f} GiB。")
    (OUT/'汇总.md').write_text('\n'.join(lines)+'\n')


def compact_record(result):
    """Keep all unique measurements; remove repetitions across nested scopes."""
    from copy import deepcopy
    d=deepcopy(result)
    for name in ('evaluation','monitor'):
        for pose,scopes in d[name].items():
            for scope,row in scopes.items():
                for label,metrics in row.get('optical',{}).get('table',{}).items():
                    for region,arms in metrics.items():
                        for arm,v in arms.items():
                            if scope!='all':
                                v.pop('per_scene',None)
                                v.pop('positive_extra_sse_per_scene',None)
                if scope in ('all','thin','scale','other'):
                    for v in row['depth'].values():
                        if v is not None:v['pixel_pairs'].pop('frame_median_ratios',None)
    d['record_note']='完整重复分组与逐帧原始明细保存在本轮 outputs/summary.json 与各帧 report.json；每个姿态 all 中保留全部光学逐场景配对，非 all 分组保留合并配对统计，逐帧杆缝比值保留在场景条目。'
    return d


def collect():
    t=time.monotonic();tr=training();res,raw,skips=evaluate_all()
    mon,_,monerr=evaluate_all(OUT/'monitor-5000',monitor=True)
    decisions={a:outcome(res,raw,a) for a in ARMS}
    resolution={}
    for pose in POSES:
        resolution[pose]={}
        for scope in res[pose]:
            if not scope.startswith(('development-004','development-005')):continue
            rr=res[pose][scope]
            resolution[pose][slug(scope)]=dict(ratio_error_delta=rr['depth']['HR']['pixel_pairs']['pair_ratio_error']['p50']-rr['depth']['LR']['pixel_pairs']['pair_ratio_error']['p50'],
                raw_flat_delta={z:rr['matching']['HR'][z]['raw_flat_rate']-rr['matching']['LR'][z]['raw_flat_rate'] if rr['matching']['HR'][z]['raw_flat_rate'] is not None and rr['matching']['LR'][z]['raw_flat_rate'] is not None else None for z in ('rod','gap')})
    panels=panel_images()
    result=dict(training=tr,evaluation=res,monitor=mon,candidate_decisions=decisions,resolution=resolution,
                gate_interpretation=GATE_INTERPRETATION,skips=skips+monerr,panels=panels)
    candidates=[a for a,v in decisions.items() if v['candidate']]
    if candidates:
        from route3_v2data_thin_match_extra import extra
        result['extra']=extra(candidates)
        result['extra_note']='已对候选 '+','.join(candidates)+' 重做三难例 F2 / S2。详见 extra。'
    else:result['extra_note']='两支均未满足预设候选标准，按4.5不做额外 F2/S2。'
    result['output_bytes']=int(subprocess.check_output(['du','-sb',str(OUT)]).split()[0])
    result['collect_seconds']=time.monotonic()-t
    save_json(OUT/'summary.json',result)
    write_markdown(result)
    # Compact machine record, retaining pooled scores, per-scene paired values,
    # signed-gate detail and the focus receipts without any per-pixel arrays.
    save_json(RECORD,compact_record(result))
    save_json(OUT/'dispatch.json',dict(state='awaiting-panel-review',detail='Evaluation and aggregation complete; candidate decisions, gate signs and panels recorded; review before commit.',updated=time.strftime('%Y-%m-%d %H:%M:%S %z')))
    print('MATCH_SUMMARY',RECORD,flush=True)

if __name__=='__main__':collect()
