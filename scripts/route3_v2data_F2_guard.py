"""Read-only historical affine audit and opt-in F2 reconstruction."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch

from route3_ovg_1c import AFFINE_GUARD, affine_guard, fit, SEED, HIGH
from route3_v2data_A_video_correct import OLD,OUT as CORRECTION,FRAMES,PREVIOUS,plan,array,read,video,ROOT,save_json,save_npz
from route3_v2data_B_inputs import library_unit_paths,observation,cameras,observed_rgb
from route3_v2data_A_modules import native_path,mapped
from route3_v2data_B_f2 import build_frame
from route3_v2data_stage2_train import STAGE1
from route3_v2data_stage1_da3_farhyp import OUT as PAIR
from route3_ovg_subpixel import TRAIN_FRAMES

OUT=ROOT/'outputs/route3-v2data-F2-guard-2026-12-08'
CONFIG=ROOT/'03_实验记录/records/route3-v2data-F2-guard-2026-12-08-config.json'
RECORD=ROOT/'03_实验记录/records/route3-v2data-F2-guard-2026-12-08.json'
STATIC=(1,30,60)


def guard_row(unit,frame,raw,old):
    d=raw['depth'].astype(np.float32);c=raw['confidence'].astype(np.float32)
    sharp,ds=d[:2]
    valid=(c[0]>0)&np.isfinite(sharp)&(sharp>0)
    common=valid&(c[1]>=HIGH)&np.isfinite(ds)&(ds>0)
    seed=int(read(unit/'scene-spec.json')['seed'])
    pixels=np.random.default_rng([SEED,seed,frame]).permutation(np.flatnonzero(common))
    train=pixels[len(pixels)//5:]
    # Audit the actual old accepted parameters, not a refit on fp16.
    guard=affine_guard(sharp,valid,train,float(old['slope']),float(old['intercept']))
    changed=bool(old['accepted'] and guard['reasons'])
    return dict(scene=unit.name,frame=frame,old_accepted=old['accepted'],old_fallback=old['fallback'],
        slope=old['slope'],intercept=old['intercept'],**guard,changed=changed,
        new_slope=1. if changed else old['slope'],new_intercept=0. if changed else old['intercept'],
        original_fit_pixels=old['fit_pixels'],reconstructed_fit_pixels=len(train),fit_count_matches=len(train)==old['fit_pixels'])


def archived_unit(args):
    unit,frames=args
    rows={r['frame']:r for r in read(unit/'observations/priors/summary.json')['rows']}
    out=[]
    for f in frames:
        raw=array(unit/'observations/priors'/f'f{f:03d}.npz')
        out.append(guard_row(unit,f,raw,rows[f]))
    return out


def summary(rows):
    changed=[r for r in rows if r['changed']]
    count=Counter('+'.join(r['reasons']) for r in changed)
    return dict(total=len(rows),accepted=sum(r['old_accepted'] for r in rows),changed=len(changed),
        categories=dict(count),fit_count_mismatches=sum(not r['fit_count_matches'] for r in rows),
        scenes=len(set(r['scene'] for r in changed)),changed_rows=changed)


def archived_audit():
    start=time.monotonic()
    units={part:library_unit_paths(part) for part in ('train','dev')}
    for part,ls in units.items():
        with ProcessPoolExecutor(max_workers=8) as p:
            rows=[r for block in p.map(archived_unit,[(u,TRAIN_FRAMES if part=='train' else STATIC) for u in ls]) for r in block]
        save_json(OUT/(part+'-audit.json'),dict(rows=rows,summary=summary(rows)))
        print('F2_GUARD_AUDIT',part,summary(rows)['total'],summary(rows)['changed'],summary(rows)['categories'],flush=True)
    save_json(OUT/'archive-audit-receipt.json',dict(seconds=time.monotonic()-start))


def regenerate():
    import route3_v2data_A_video_F2 as original
    original.OUT=OUT
    original.priors(profile=True)


def raw_prior(unit,frame):
    p=unit/'observations/priors'/f'f{frame:03d}.npz'
    if p.is_file():
        old=next(r for r in read(unit/'observations/priors/summary.json')['rows'] if r['frame']==frame)
        return array(p),old,None
    p=OUT/'F2-priors'/unit.name/f'f{frame:03d}.npz'
    old=read(OLD/'F2-priors'/unit.name/f'f{frame:03d}.json')
    replay=read(p.with_suffix('.json'))
    return array(p),old,replay


def continuous_audit():
    rows=[]
    for name in plan()['scenes']:
        unit=video.unit_for(name)
        for f in FRAMES:
            raw,old,replay=raw_prior(unit,f)
            row=guard_row(unit,f,raw,old)
            if replay is not None:
                row['regeneration']=dict(accepted=replay['accepted'],slope=replay['slope'],intercept=replay['intercept'],
                  fit_pixels=replay['fit_pixels'],matches_decision=replay['accepted']==old['accepted'],
                  parameter_abs_delta=[abs(replay[k]-old[k]) for k in ('slope','intercept')])
            rows.append(row)
    save_json(OUT/'continuous-audit.json',dict(rows=rows,summary=summary(rows)))
    print('F2_CONTINUOUS_AUDIT',summary(rows)['changed'],summary(rows)['categories'],flush=True)


def exposure():
    from route3_v2data_stage1_da3_farhyp import data_for
    from route3_v2data_stage1 import batch_plan,phase_tiers
    old=read(OUT/'train-audit.json')['summary']; changed={(r['scene'],r['frame']) for r in old['changed_rows']}
    inv=data_for('A',PAIR)
    base=PAIR/'training'; path=base/'A/1b/steps.jsonl'
    ck=torch.load(base/'A/1b/checkpoints/step-030000.pt',map_location='cpu',weights_only=True)
    schedule=phase_tiers('1b')
    ref={i:set(read(base/'reference-pools'/f'step-{i:06d}.json')['scene_ids']) for i in range(0,30000,5000)}
    found=[]; affected=[];seen=0
    for line in path.open():
        row=json.loads(line);s=row['step']
        if row['tier']!='B' or not row['optical']:continue
        assert str(schedule[s-1])=='B'
        item,spec,seed=batch_plan(inv,'1b',s,'B',ref[min(25000,(s-1)//5000*5000)])
        ident=[str(v) for v in item]+[str(spec['focus']),str(spec['fstop'])]
        digest=hashlib.sha256(json.dumps(ident).encode()).hexdigest()
        if digest!=ck['batches'][s-1]:raise ValueError(f'Frozen batch identity differs at {s}')
        scene=item[1];f=TRAIN_FRAMES[item[2]]
        r=dict(step=s,scene=scene,frame=f,focus=spec['focus'],fstop=spec['fstop'])
        found.append(r)
        if (scene,f) in changed:affected.append(r)
    save_json(OUT/'exposure.json',dict(B_optical_batches=len(found),verified_hashes=len(found),
      affected_batches=len(affected),affected_scenes=len({r['scene'] for r in affected}),
      affected_frames=len({(r['scene'],r['frame']) for r in affected}),affected=affected))


def cases(unit,frame,continuous):
    orig=STAGE1/'development-F2'/unit.name/f'f{frame:03d}' if (not continuous or frame==30) else OLD/'F2'/unit.name/f'f{frame:03d}'
    return read(orig/'manifest.json')['focus_aperture_cases']


def row_for(unit,frame,raw):
    K,poses=cameras(unit)
    return dict(rgb=observed_rgb(unit,frame),K=K,pose=poses[frame-1],
                depth=raw['depth'].astype(np.float32).copy(),confidence=raw['confidence'].astype(np.float32).copy())


def reconstruct():
    torch.set_num_threads(2)
    changed={}
    for kind in ('continuous','dev'):
        for r in read(OUT/(kind+'-audit.json'))['summary']['changed_rows']:
            changed[(r['scene'],r['frame'])]=r
    allunits={u.name:u for u in library_unit_paths('dev')}
    for (name,f),r in sorted(changed.items()):
        unit=allunits[name];raw,old,_=raw_prior(unit,f);obs=row_for(unit,f,raw)
        # Both mask/background and SHARP cloud use raw/identity.
        al=dict(slope=1.,intercept=0.,accepted=False,fallback=r['reasons'][0])
        rec=build_frame(unit,f,cases(unit,f,f in FRAMES),OUT/'F2-guard',observed=obs,alignment=al,profile=True)
        save_json(OUT/'mappings/guard'/name/f'f{f:03d}.json',dict(mapping=al,old=r,receipt=rec['profile']))
        print('F2_BUILD_GUARD',name,f,rec['profile'],flush=True)
    for name in plan()['scenes']:
        unit=allunits[name];seed=int(read(unit/'scene-spec.json')['seed'])
        for f in FRAMES:
            raw,old,_=raw_prior(unit,f);obs=row_for(unit,f,raw)
            a=array(PREVIOUS/'predictions'/name/f'f{f:03d}.npz')['A']
            fitrow=dict(depth=obs['depth'].copy(),confidence=obs['confidence'].copy())
            fitrow['depth'][1]=a
            fitrow['confidence'][1]=np.isfinite(a)&(a>0)
            begin=time.monotonic()
            _,al=fit(name,f,fitrow,scene_seed=seed,guard_affine=True)
            fit_time=time.monotonic()-begin
            obs['depth'][0]=a
            obs['confidence'][0]=(np.isfinite(a)&(a>0)).astype(np.float32)
            rec=build_frame(unit,f,cases(unit,f,True),OUT/'F2-A',observed=obs,alignment=al,profile=True)
            save_json(OUT/'mappings/A'/name/f'f{f:03d}.json',dict(mapping=al,fit_seconds=fit_time,receipt=rec['profile']))
            print('F2_BUILD_A',name,f,rec['profile'],flush=True)
    save_json(OUT/'F2-receipt.json',dict(guard_frames=len(changed),A_frames=33))


if __name__=='__main__':
    {'archive':archived_audit,'priors':regenerate,'continuous':continuous_audit,'exposure':exposure,'F2':reconstruct}[sys.argv[1]]()
