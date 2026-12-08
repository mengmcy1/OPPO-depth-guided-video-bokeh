"""Frozen A/GT geometry x S2 evidence, and exact F2 contribution audit."""
from collections import defaultdict
from dataclasses import replace
import sys
import time

import cv2
import numpy as np
import torch

from route3_v2data_F2_guard import OUT as GUARD, OLD, CORRECTION, FRAMES, PREVIOUS, plan, array, read, video, ROOT, save_json, save_npz, PAIR
from route3_v2data_A_video import head, reference, temporal_truth, region_sse, pool, render, aperture_disk, GaussianScene, gpu_setup, cameras, load_net
from route3_v2data_A_video_correct import inputs_for
from route3_v2data_A_video_report import quantiles
from route3_v2data_E0_rerender import make_visible
from route3_v2data_optics import observed_background, read_f2, _read_f2
from route3_v2data_f2_versions import resolve, checked_entry, MANIFEST
from route3_ovg_1b_optical_data import place, f2_lama_lookup
from route3_upper_bound_evaluate import display
from src.layered_aperture import merge_layers
from src.ovg_optics import raster
from src.ovg_tear_head import tear_features

OUT=ROOT/'outputs/route3-v2data-F2-v2-geometry-hidden-2026-12-08'
RECORD=ROOT/'03_实验记录/records/route3-v2data-F2-v2-geometry-hidden-2026-12-08.json'
ARMS=('d','d-S2','g-tear','g-tear-S2','g','g-S2')


def archived(name,frame,arm):
    with np.load(GUARD/'continuous'/name/f'f{frame:03d}.npz') as f:
        k='guard/'+arm
        if k in f:return f[k]
    p=OLD if arm=='d' else CORRECTION
    with np.load(p/'films'/name/f'f{frame:03d}.npz') as f:return f[arm]


def replay_check(image,prior,label):
    err=float(np.max(np.abs(image-prior)))
    if not np.isfinite(err) or err>1e-5:raise ValueError(f'{label} replay mismatch: {err}')
    return err


def place_s2(parents,t,fg,z,maximum,K):
    if not parents or not parents['recoverable'].any():
        return None,dict(eligible=0,placed=0,moved=0,shrunk=0,dropped=0,total=0)
    hidden,stats=place(parents,t['z'],t['valid']&~np.isin(t['oid'],fg),z,K,512,order_depth=maximum)
    return hidden,stats


def tagged_render(visible,hidden,K,focus,offsets,fill,mask):
    domain=int(mask.sum())*len(offsets)
    if hidden is None or not len(hidden.means):
        return render(visible,None,K,focus,offsets,fill)[0],dict(rays=0,domain=domain,weight=0.,fraction=0. if domain else None)
    scene=merge_layers(visible,hidden)
    tag=scene.colors.new_zeros((len(scene.means),1));tag[len(visible.means):]=1
    # Same channel layout as the existing E0 trace, with a hidden mass channel.
    scene=replace(scene,colors=torch.cat((scene.colors,tag,scene.colors*tag),dim=1))
    rgb=0; count=0; mass=0.
    m=torch.as_tensor(mask,device=K.device)
    for rays,bg in zip(offsets.split(4),fill.split(4),strict=True):
        value,alpha=raster(scene,K,focus,rays,512,512,return_alpha=True)
        rgb+=(value[...,:3]+(1-alpha[...,None])*bg).clamp(0,1).sum(0)
        w=value[...,3][:,m]
        count+=int((w>1e-3).sum())
        mass+=float(w.double().sum())
    return display((rgb/len(offsets)).cpu().numpy()),dict(rays=count,domain=domain,weight=mass,fraction=count/domain if domain else None)


def cache_scene(entry,unit,K,version=None):
    if version is None: # diagnostic F2-A only, not an unversioned production read
        checked_entry(entry,unit,int(entry.name[1:]))
        fields,cloud=_read_f2(entry,unit)
    else:fields,cloud=read_f2(entry,unit,version=version)
    return fields,GaussianScene(**{k:v.to(K.device) for k,v in cloud.items()})


def source_audit(visible,unit,frame,K,focus,offsets,mask,truth,expected,expected_a):
    # Use actual rendered point opacity and premultiplied RGB; no re-ordering.
    entry=resolve(unit,frame,version='v2')
    data,cloud=cache_scene(entry,unit,K,'v2')
    path=GUARD/'F2-A'/unit.name/f'f{frame:03d}'
    adata,acloud=cache_scene(path,unit,K)
    m=torch.as_tensor(mask,device=K.device)
    totals=defaultdict(float); parts=defaultdict(lambda:0)
    for rays in offsets.split(4):
        vis,av=raster(visible,K,focus,rays,512,512,return_alpha=True)
        T=1-av
        def components(fields,point):
            p,ap=raster(point,K,focus,rays,512,512,return_alpha=True)
            l=f2_lama_lookup(fields['background_depth'],fields['fill_rgb_linear'],K,focus,rays,(512,512))
            return T[...,None]*p,T[...,None]*(1-ap[...,None])*l,T*ap,T*(1-ap)
        p,l,wp,wl=components(data,cloud)
        pa,la,wpa,wla=components(adata,acloud)
        for k,v in [('point_weight',wp),('lama_weight',wl),('point_weight_A',wpa),('lama_weight_A',wla),('visible_T',T)]:
            totals[k]+=float(v[:,m].double().sum())
        for k,v in [('visible',vis),('point',vis+p),('lama',vis+l),('both',vis+p+l),('A',vis+pa+la)]:
            parts[k]+=v.clamp(0,1).sum(0)
        for k,v in [('point_linear_difference',p-pa),('lama_linear_difference',l-la)]:
            totals[k]+=float(v[:,m].abs().double().sum())
    n=len(offsets);imgs={k:display((v/n).cpu().numpy()) for k,v in parts.items()}
    parity=replay_check(imgs['both'],expected,'F2 decomposition v2')
    parity_a=replay_check(imgs['A'],expected_a,'F2 decomposition diagnostic A')
    scores={k:region_sse(v,truth,mask) for k,v in imgs.items()}
    s={k:r['sse'] for k,r in scores.items()}
    # Half the interaction allocated to each source; incremental SSE relative
    # to the same visible-only image (black residual). Exact signed closure.
    interaction=s['both']-s['point']-s['lama']+s['visible']
    pdelta=s['point']-s['visible']+.5*interaction
    ldelta=s['lama']-s['visible']+.5*interaction
    weight=totals['visible_T']; rays=int(mask.sum())*n
    if abs(totals['point_weight']+totals['lama_weight']-weight)>1e-5*max(weight,1):
        raise ValueError('F2 weight closure failed')
    fit=read(GUARD/'mappings/A'/unit.name/f'f{frame:03d}.json')['mapping']
    return dict(rays=rays,**totals,
                point_fraction=totals['point_weight']/weight if weight else None,
                lama_fraction=totals['lama_weight']/weight if weight else None,
                scores=scores,delta_sse_point=pdelta,delta_sse_lama=ldelta,interaction_sse=interaction,
                closure=s['visible']+pdelta+ldelta-s['both'],replay_max=parity,replay_A_max=parity_a,
                A_fit=dict(accepted=fit['accepted'],fallback=fit['fallback'],slope=fit['slope'],intercept=fit['intercept']),
                A_vs_v2_mae=float(np.abs(imgs['A'][mask]-imgs['both'][mask]).mean()),
                A_vs_v2_max=float(np.max(np.abs(imgs['A']-imgs['both']))))


@torch.inference_mode()
def evaluate(only=None):
    gpu_setup(dict(training=dict(max_process_gpu_gib=14)))
    model=load_net(PAIR,'A').requires_grad_(False); tear=head(); start=time.monotonic()
    for name,spec in plan()['scenes'].items():
        if only and name.split('-')[1]!=only[0]:continue
        unit=video.unit_for(name); K,_=cameras(unit); K=torch.as_tensor(K,device='cuda')
        offsets=aperture_disk(64,.05/2.8,device='cuda',dtype=K.dtype)
        fg=array(unit/'labels/scene-geometry.npz')['foreground_object_ids']
        for f in FRAMES:
            if only and f!=only[1]:continue
            dest=OUT/'frames'/name/f'f{f:03d}.npz'
            if dest.is_file() and dest.with_suffix('.json').is_file():continue
            began=time.monotonic(); t=temporal_truth(name,f)
            support=array(OLD/'supports'/name/f'f{f:03d}.npz'); mask=support['tracking']
            truth=reference(name,f,'tracking');focus=spec['trajectory'][str(f)]['tracking']
            label=array(CORRECTION/'geometry-reference'/name/f'f{f:03d}.npz')
            meta=read(CORRECTION/'geometry-reference'/name/f'f{f:03d}.json')
            if meta['focus_m']!=focus:raise ValueError('S2 evidence focus mismatch')
            parents={k:label[k] for k in ('uv','depth','colors_linear','recoverable')} if 'uv' in label else None
            x=inputs_for(unit,f)
            pred=model(x,protect_residual=True,render_heads=False,return_features=True)
            old=array(PREVIOUS/'predictions'/name/f'f{f:03d}.npz')['A']
            err=float(np.max(abs(pred['depth1'][0].cpu().numpy()-old)))
            if err>1e-4:raise ValueError('Frozen A replay differs')
            z=K.new_tensor(old);rgb=x['rgb'][0].permute(1,2,0)
            field=(tear(tear_features(pred['features'],x['rgb'],z[None].reciprocal()).half().float()).sigmoid()[0]>.5).cpu().numpy()
            fill=observed_background(dict(tiers='B',unit=unit,frame=f),x,focus,offsets,version='v2')
            vis,maximum=make_visible(rgb,z,K,field)
            d=archived(name,f,'d')
            off=replay_check(render(vis,None,K,focus,offsets,fill)[0],d,'d no S2')
            hidden,counts=place_s2(parents,t,fg,z,maximum,K)
            ds2,weights=tagged_render(vis,hidden,K,focus,offsets,fill,mask)
            placement={'d-S2':dict(**counts,ray_contribution=weights,retained_gaussians=len(hidden.means) if hidden is not None else 0)}
            del hidden
            decomposition=None
            if name.split('-')[1] in ('004','005'):
                with np.load(GUARD/'continuous'/name/f'f{f:03d}.npz') as ff:old_a=ff['A/d']
                decomposition=source_audit(vis,unit,f,K,focus,offsets,mask,truth,d,old_a)
            del vis,maximum
            gt=K.new_tensor(np.where(t['valid']&np.isfinite(t['z'])&(t['z']>0),t['z'],1e4).astype(np.float32))
            vis,maximum=make_visible(rgb,gt,K,label['tear']!=0)
            hidden,counts=place_s2(parents,t,fg,gt,maximum,K)
            gs2,weights=tagged_render(vis,hidden,K,focus,offsets,fill,mask)
            placement['g-tear-S2']=dict(**counts,ray_contribution=weights,retained_gaussians=len(hidden.means) if hidden is not None else 0)
            gerr=replay_check(gs2,archived(name,f,'g-tear-S2'),'GT S2 trace')
            if placement['d-S2']['eligible']!=placement['g-tear-S2']['eligible'] or placement['d-S2']['eligible']!=meta['witness']['qualified']:
                raise ValueError('S2 eligible set differs')
            images={a:ds2 if a=='d-S2' else archived(name,f,a) for a in ARMS}
            scores={a:{k:region_sse(im,truth,m) for k,m in [('far',mask),('full',support['full'])]} for a,im in images.items()}
            for a,v in scores.items():
                if v['far']['pixels']!=int(mask.sum()) or v['full']['pixels']!=int(support['full'].sum()):raise ValueError('Score support changed')
            save_npz(dest,**{'d-S2':ds2})
            save_json(dest.with_suffix('.json'),dict(scene=name,frame=f,focus=focus,source=str(resolve(unit,f,version='v2')),
                      parity=dict(d_max_abs=off,gt_S2_max_abs=gerr,A_depth_max_m=err),placement=placement,
                      scores=scores,decomposition=decomposition,seconds=time.monotonic()-began))
            print('F2_V2_2x2',name,f,round(scores['d-S2']['far']['psnr'],3),placement['d-S2']['eligible'],placement['d-S2']['placed'],round(time.monotonic()-began,1),flush=True)
            del vis,hidden,maximum,fill,pred,x
            torch.cuda.empty_cache()
    if not only:save_json(OUT/'receipt.json',dict(frames=33,seconds=time.monotonic()-start,peak_vram_bytes=torch.cuda.max_memory_reserved()))


def summary():
    from route3_v2data_A_video import draw_grid,rgb_image,image_scalar,largest_error_crop
    all_scores=defaultdict(list);all_values=defaultdict(list);all_denoms=defaultdict(int)
    by_scene={};all_placement=defaultdict(list);decomp={}
    for name in plan()['scenes']:
        rows=[read(OUT/'frames'/name/f'f{f:03d}.json') for f in FRAMES]
        masks=[array(OLD/'supports'/name/f'f{f:03d}.npz') for f in FRAMES]
        truth=[reference(name,f,'tracking') for f in FRAMES]
        pairs=[array(PREVIOUS/'truth'/name/f'pair-{a:03d}-{b:03d}.npz') for a,b in zip(FRAMES[:-1],FRAMES[1:])]
        arms={}
        for a in ARMS:
            pics=[array(OUT/'frames'/name/f'f{f:03d}.npz')[a] if a=='d-S2' else archived(name,f,a) for f in FRAMES]
            errors=[x-y for x,y in zip(pics,truth)]
            vals=defaultdict(list);denoms=defaultdict(int);pair_rows=[]
            for i,p in enumerate(pairs):
                src,tar,w=p['source'],p['target'],p['weights']
                v=np.abs((errors[i+1].reshape(-1,3)[tar]*w[...,None]).sum(1)-errors[i].reshape(-1,3)[src]).mean(-1)
                r={}
                for k,m in [('far','tracking'),('rod_edge','rod_edge')]:
                    support=masks[i][m].ravel()
                    selected=v[support[src]&np.isfinite(v)];denom=int(support.sum())
                    vals[k].append(selected);denoms[k]+=denom;r[k]=quantiles(selected,denom)
                pair_rows.append(dict(frames=[FRAMES[i],FRAMES[i+1]],regions=r))
            opt={k:pool([row['scores'][a][k] for row in rows]) for k in ('far','full')}
            for k in opt:all_scores[a,k].extend(row['scores'][a][k] for row in rows)
            for k,v in vals.items():all_values[a,k].extend(v);all_denoms[a,k]+=denoms[k]
            arms[a]=dict(optical=opt,temporal={k:quantiles(np.concatenate(v),denoms[k]) for k,v in vals.items()},pairs=pair_rows)
        placement={}
        for a in ('d-S2','g-tear-S2'):
            data=[row['placement'][a] for row in rows]
            all_placement[a].extend(data);placement[a]=aggregate_placement(data)
        by_scene[name]=dict(arms=arms,placement=placement,frames=rows)
        if rows[0]['decomposition'] is not None:decomp[name]=aggregate_sources([r['decomposition'] for r in rows])
        i=FRAMES.index(30);actual={a:array(OUT/'frames'/name/'f030.npz')[a] if a=='d-S2' else archived(name,30,a) for a in ARMS}
        crop=largest_error_crop(actual['d'],truth[i],masks[i]['tracking'])
        def err(x):return image_scalar(abs(x-truth[i]).mean(-1),.25,cv2.COLORMAP_INFERNO)
        path=OUT/'panels'/f"dev{name.split('-')[1]}-f030.png"
        keys=('Cycles','d','d-S2','g-tear','g-tear-S2','g','g-S2')
        imgs=[truth[i],*[actual[a] for a in ARMS]]
        draw_grid(path,f"dev{name.split('-')[1]} f030 | GT tracking, F2 v2",['Cycles',*[f"{a} {rows[i]['scores'][a]['far']['psnr']:.2f} dB" for a in ARMS]],
                 [('Full RGB',[rgb_image(x) for x in imgs]),('Crop',[rgb_image(x).crop(crop) for x in imgs]),
                  ('Crop |error| 0-.25',[None,*[err(x).crop(crop) for x in imgs[1:]]])])
    overall={a:dict(optical={k:pool(all_scores[a,k]) for k in ('far','full')},
                    temporal={k:quantiles(np.concatenate(all_values[a,k]),all_denoms[a,k]) for k in ('far','rod_edge')}) for a in ARMS}
    result=dict(recipe='v2',cache_registry=str(MANIFEST.relative_to(ROOT)),frames=33,pairs=30,focus='archived GT tracking; f/1.4 K64',
                scenes=by_scene,overall=overall,placement={a:aggregate_placement(v) for a,v in all_placement.items()},
                source_decomposition=decomp,receipt=read(OUT/'receipt.json'),
                source_definition='T_vis alpha_point and T_vis (1-alpha_point); RGB premultiplied front-to-back; exact per-ray integration/clamp then display. Signed Shapley SSE deltas against visible-only black residual, with interaction and closure. Not absolute independent error percentages.',
                placement_definition='eligible/placed are parent points before footprint rule; moved/shrunk/dropped are individual sub-Gaussians; ray mass >1e-3 is actual compositing weight of hidden Gaussians on scored K64 rays; denominator score pixels x64.')
    result['resolver_checks']=read(OUT/'resolver-checks.json')
    result['entrypoints']={
        'production_read':'route3_v2data_optics.observed_background/read_f2 and route3_v2data_stage2_eval.f2_for: version required; no default',
        'A_1b':'route3_v2data_stage1.train/route3_v2data_dryrun.stage_objective: f2_version required; frozen DA3 A and historical dispatch explicitly v1; new --f2-version v2 resolves per frame',
        'Query':'route3_v2data_query_a_gates.train_scene: f2_version required; historical prepare/evaluate explicitly v1. Stage 2/3 and historic Query evaluation use explicit v1; new experiments call version=v2',
        'continuous':'A_video, A_video_correct are historical v1; F2_guard_eval guard path v2, F2-A explicitly diagnostic; this experiment v2',
        'static':'stage1_evaluate --f2-version mandatory and v2 registry only; historical A_modules/prior_metrics and other archived evaluations explicit v1; guard re-score v2',
        'legacy':'no audited v2 cache; new v2 request rejects legacy F2 (generic static evaluator records legacy not evaluated).',
        'on_demand':'route3_v2data_f2_versions.py prepare --scene UNIT --frame N: existing audited unchanged can register original; audited changed or unaudited rebuild both paths; unavailable raw priors or missing registered cache raises. New training extensions per-frame; no whole-train regeneration.'
    }
    result['parity_max']={k:max(row['parity'][k] for scene in by_scene.values() for row in scene['frames']) for k in ('d_max_abs','gt_S2_max_abs','A_depth_max_m')}
    result['panels']=[str(p.relative_to(OUT)) for p in sorted((OUT/'panels').glob('*.png'))]
    save_json(OUT/'summary.json',result)
    save_json(RECORD,result)
    write_report(result)


def aggregate_placement(rows):
    out={k:sum(r.get(k,0) for r in rows) for k in ('eligible','placed','total','moved','shrunk','dropped','retained_gaussians')}
    ray={k:sum(r['ray_contribution'][k] for r in rows) for k in ('rays','domain','weight')}
    ray['fraction']=ray['rays']/ray['domain'] if ray['domain'] else None
    out['ray_contribution']=ray
    return out


def aggregate_sources(rows):
    keys=('rays','point_weight','lama_weight','point_weight_A','lama_weight_A','visible_T','point_linear_difference','lama_linear_difference','delta_sse_point','delta_sse_lama','interaction_sse','closure')
    out={k:sum(r[k] for r in rows) for k in keys}
    out.update(point_fraction=out['point_weight']/out['visible_T'],lama_fraction=out['lama_weight']/out['visible_T'],
               scores={k:pool([r['scores'][k] for r in rows]) for k in rows[0]['scores']},
               A_fit_accepted=sum(r['A_fit']['accepted'] for r in rows),
               A_fit_rejected=sum(not r['A_fit']['accepted'] for r in rows),
               replay_max=max(r['replay_max'] for r in rows),replay_A_max=max(r['replay_A_max'] for r in rows),
               A_vs_v2_mae=sum(r['A_vs_v2_mae']*r['rays'] for r in rows)/out['rays'],
               A_vs_v2_max=max(r['A_vs_v2_max'] for r in rows))
    return out


def write_report(r):
    def short(s):return 'dev'+s.split('-')[1]
    def p(v):return '不可评价' if v is None else f'{v:.5f}'
    groups=[('合并',dict(arms=r['overall'],placement=r['placement']))]+[(short(s),v) for s,v in r['scenes'].items()]
    lines=['# F2 v2 接入、三难例 2×2 与来源分解','',
           '## 怎么读','',
           '- 33 帧（三个已经按不稳定程度选出的难例，f025–035），各帧真值主体跟焦，f/1.4、K64。全图/远焦 PSNR 越大越好，按总 SSE/(3×像素) 合并；时序 p95 越小越好，用原有 30 个相邻帧对的同表面对应、同一源帧评分掩码，display RGB 通道平均绝对残差变化。dev010 无登记杆边。不是全开发集结论。',
           '- d = A + 18k 预测撕裂 + F2 v2；d-S2 = 同一可见层 + S2@0.90 + F2 v2 回退。g-tear / g-tear-S2 同义但中心深度与撕裂均用 GT。g/g-S2 不做连接插值，保留历史参照。预测/GT 撕裂标签不同，2×2 不单独隔离中心深度和撕裂。',
           '- eligible/placed 按见证父点计数；total、moved、shrunk、dropped、retained 按子高斯计数（每父点25个）。有效贡献光线是隐藏层在全局深度排序的真实权重 > 0.001 的 K64 评分光线；权重总量除总评分光线还可得到平均贡献。S2 无合格见证时退回相同 F2。','',
           '## P0：F2 v2 注册表与入口','',
           '开发45帧、连续33帧，去掉重复f030后75帧；13帧必须读重建缓存，62帧逐帧审计后复用v1。正式读取不指定版本报错，未注册、缺文件、目录覆盖均拒绝。保留 fit 默认关闭，不改历史输出。历史 v1 是明确选择，不是新实验默认。登记表：'+str(MANIFEST.relative_to(ROOT)), '',
           '|入口|配方选择|','|---|---|']
    for k,v in r['entrypoints'].items():lines.append(f'|{k}|{v}|')
    lines+=['','验证：75/75 路径与几何 manifest 一致，8 项拒绝条件通过；33/33 d 关闭 S2 与归档逐像素相同，GT S2 标签光线复测也完全相同。','',
            '## 2×2 与无撕裂参照','','|场景|臂|远焦 dB|全图 dB|远焦时序 p95|杆边时序 p95|','|---|---|---:|---:|---:|---:|']
    for n,v in groups:
        for a in ARMS:
            m=v['arms'][a]; lines.append(f"|{n}|{a}|{m['optical']['far']['psnr']:.3f}|{m['optical']['full']['psnr']:.3f}|{p(m['temporal']['far']['p95'])}|{p(m['temporal']['rod_edge']['p95'])}|")
    lines+=['','|场景|S2 臂|eligible|placed|moved|shrunk|dropped|有效贡献光线/全部|比例|平均贡献权重|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for n,v in groups:
        for a,m in v['placement'].items():
            q=m['ray_contribution']
            lines.append(f"|{n}|{a}|{m['eligible']}|{m['placed']}|{m['moved']}|{m['shrunk']}|{m['dropped']}|{q['rays']}/{q['domain']}|{q['fraction']:.2%}|{q['weight']/q['domain']:.6f}|")
    lines+=['','合并 d-S2 − d 远焦 +0.289 dB、全图 +0.046 dB，GT 几何同样替换 +4.450 / +0.375 dB。两臂 274,967/274,967 个合格父点均放置成功，无 shrink/drop；A 有效贡献光线 65.29%（GT 95.73%），且全光线平均隐藏贡献权重仅约 0.053（GT 0.638）。主要限制位于③真实光线贡献，不是②放置成功率；其中包含 A 遮挡及几何归属的影响，不能把 GT 撕裂及中心深度影响独立归因。优先修可见几何的表面归属与遮挡。dev004 差异最大；dev010 评分远焦区域很小且 A 的 S2 反降，单列不外推。A 的 S2 提高合并 PSNR 但远焦时序 p95 0.04675→0.05072、杆边0.04475→0.04617，提示后续背景记忆要检查跨帧对应同一表面能力；这不是已证实的时序因果。静态旧 v1 G 参照 30.72→31.08 dB 仅方向一致。','',
            '## F2 来源分解','',
            'render_f2 对每条子光圈先计算 A-color 点云的预乘 RGB P、累计不透明度 alpha，再用移位 LaMa 查表 L 填剩余 T。可见层预乘 V，剩余透射率 T_vis 后，实际线性 RGB = V + T_vis P + T_vis (1-alpha)L。两部分权重 w_point=T_vis alpha，w_LaMa=T_vis(1-alpha)。颜色先逐光线裁剪、K64平均、再 display。以下 SSE 用可见层单独（残余黑）为共同基线，分别关/开两项，交互项 I=SSE_both−SSE_point−SSE_LaMa+SSE_visible。点云增量=SSE_point−SSE_visible+I/2；LaMa同理；两项为 signed Shapley SSE 变化，不是误差的独立绝对占比。负数表示减少平方误差，基线+两项=完整SSE。','',
            '|场景|评分光线数|点云权重总量|LaMa权重总量|点云占比|LaMa占比|','|---|---:|---:|---:|---:|---:|']
    for n,v in r['source_decomposition'].items():
        lines.append(f"|{short(n)}|{v['rays']}|{v['point_weight']:.3f}|{v['lama_weight']:.3f}|{v['point_fraction']:.5%}|{v['lama_fraction']:.5%}|")
    lines+=['','|场景|可见层 SSE|点云增量|LaMa增量|交互 I（已各分一半）|完整 SSE|完整 dB|F2-A dB|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for n,v in r['source_decomposition'].items():
        lines.append(f"|{short(n)}|{v['scores']['visible']['sse']:.3f}|{v['delta_sse_point']:+.3f}|{v['delta_sse_lama']:+.3f}|{v['interaction_sse']:+.3f}|{v['scores']['both']['sse']:.3f}|{v['scores']['both']['psnr']:.5f}|{v['scores']['A']['psnr']:.5f}|")
    lines+=['','dev005 F2-A→A 拟合 0/11 接受（11/11 恒等映射），F2 v2 与 F2-A 点云权重完全相同，点云占剩余透射99.925%，LaMa仅0.075%。远焦 display RGB MAE 4.34e-6，整帧最大差0.001173；远焦 SSE 551.237→551.232。补洞掩码和背景深度改变而 SHARP 点云几何未对齐到 A，颜色锚定重新执行但变化极小。因此撤回“F2 跟随 A 无效”的结论。dev004 对照有7/11拟合通过，F2-A远焦25.355低于v2的25.654；这里也只能评价具体配方。真实完整合成与归档的最大差≤2.39e-7，分解闭合误差浮点级。','',
            '## 图像观察（已看图）','',
            '- [dev004 f030](panels/dev004-f030.png)：A 的细粉色杆偏清、过窄，S2 不能消掉杆的纵向高误差条；GT 几何下 S2 使杆周围误差大幅减少。',
            '- [dev005 f030](panels/dev005-f030.png)：A 前景竖杆的虚化宽度与参考不同，S2 后误差热图仍有纵向条纹；GT 几何臂更接近参考的虚化外观。',
            '- [dev010 f030](panels/dev010-f030.png)：A 两列几乎不变，GT 两列留有墙/箱子交界的细亮线；不能从该帧推断全场 S2 有益。','',
            '## 运行与约束','',
            f"33帧完整运行 {r['receipt']['seconds']:.1f} s（包含跳过已完成的1帧 smoke），PyTorch 进程峰值预留 {r['receipt']['peak_vram_bytes']/2**30:.2f} GiB；未训练，不改旧输出、未读独立测试场景。逐帧结果与全部相邻帧对见 summary.json。"]
    (OUT/'汇总.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    if sys.argv[1]=='one':evaluate((sys.argv[2],int(sys.argv[3])))
    elif sys.argv[1]=='evaluate':evaluate()
    elif sys.argv[1]=='summary':summary()
