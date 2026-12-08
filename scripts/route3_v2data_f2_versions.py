"""Explicit F2 recipe resolution. Historical caches are read-only."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from route3_v2data_loader import FORMAL_DATA, ROOT

GUARD = ROOT/'outputs/route3-v2data-F2-guard-2026-12-08'
VIDEO = ROOT/'outputs/route3-v2data-A-video-2026-12-08'
DEV = ROOT.parent/'route3-stage1-pair-20261122/outputs/route3-v2data-stage1-2026-11-22-01/development-F2'
MANIFEST = ROOT/'03_实验记录/records/route3-v2data-F2-v2-cache-2026-12-08.json'
EXTRA = ROOT/'outputs/route3-v2data-F2-v2-cache'
FILES = ('manifest.json', 'background.npz', 'a-color.pt')


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+f'.{os.getpid()}.part')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(path):
    return os.path.relpath(path, ROOT)


def require_version(version):
    if version not in ('v1','v2'):
        raise ValueError('Explicit F2 version required: v1 or v2')


def entry_at(root, scene, frame):
    return Path(root)/scene/f'f{frame:03d}'


def checked_entry(entry, unit, frame):
    for file in FILES:
        if not (entry/file).is_file():
            raise FileNotFoundError(f'F2 cache incomplete: {entry/file}; prepare the requested recipe first')
    meta = read(entry/'manifest.json')
    if meta['scene_id'] != unit.name or meta['frame'] != frame:
        raise ValueError(f'F2 cache identity mismatch: {entry}')
    if meta['geometry_manifest_sha256'] != digest(unit/'manifest.json'):
        raise ValueError(f'F2 geometry release mismatch: {entry}')
    return entry


def resolve(unit, frame, *, version, directory=None):
    require_version(version)
    unit = Path(unit)
    if version == 'v1':
        root=Path(directory or FORMAL_DATA/'derived-f2')
        if any(root.resolve().is_relative_to(p.resolve()) for p in (GUARD/'F2-guard',GUARD/'F2-A',EXTRA)):
            raise ValueError('F2 v1 cannot read a rebuilt v2 or diagnostic cache')
        return checked_entry(entry_at(root,unit.name,frame),unit,frame)
    if directory is not None:
        raise ValueError('F2 v2 accepts only registered sources, not a directory override')
    key = f'{unit.name}/f{frame:03d}'
    # Training extensions are explicit per-frame receipts, never implicit v1 fallback.
    extra = entry_at(EXTRA/'registry',unit.name,frame).with_suffix('.json')
    record = read(MANIFEST)['frames'].get(key) if MANIFEST.is_file() else None
    if record is None and extra.is_file():
        record = read(extra)
    if record is None:
        raise FileNotFoundError(f'F2 v2 unresolved {key}: run route3_v2data_f2_versions.py prepare --scene {unit} --frame {frame}')
    if record['status'] not in ('v2 rebuilt','v2 reuse v1') or not record.get('basis'):
        raise ValueError(f'F2 v2 missing proof: {key}')
    entry = ROOT/record['source']
    checked_entry(entry,unit,frame)
    if digest(entry/'manifest.json') != record['manifest_sha256']:
        raise ValueError(f'F2 v2 registered manifest changed: {entry}')
    return entry


def receipt(unit, frame, entry, status, basis):
    checked_entry(entry,unit,frame)
    return dict(scene=unit.name,frame=frame,source=relative(entry),status=status,basis=basis,
                manifest_sha256=digest(entry/'manifest.json'))


def register_evaluation():
    from route3_v2data_B_inputs import library_unit_paths
    units = {u.name:u for u in library_unit_paths('dev')}
    rows = {}
    for kind in ('dev','continuous'):
        file = GUARD/(kind+'-audit.json')
        for r in read(file)['rows']:
            name,frame = r['scene'],r['frame']
            key=f'{name}/f{frame:03d}'
            if not r['fit_count_matches']:
                raise ValueError(f'Unverified audit: {key}')
            basis=dict(audit=relative(file),changed=r['changed'],old_accepted=r['old_accepted'],
                       coverage=r['coverage'],reasons=r['reasons'],
                       old_mapping=[r['slope'],r['intercept']],v2_mapping=[r['new_slope'],r['new_intercept']])
            original=DEV if kind=='dev' or frame==30 else VIDEO/'F2'
            root=GUARD/'F2-guard' if r['changed'] else original
            row=receipt(units[name],frame,entry_at(root,name,frame),
                        'v2 rebuilt' if r['changed'] else 'v2 reuse v1',[basis])
            if key in rows:
                previous=rows[key]
                for field in ('source','status','manifest_sha256'):
                    if row[field]!=previous[field]:raise ValueError(f'Audits disagree: {key}')
                row['basis']=previous['basis']+row['basis']
            rows[key]=row
    assert len(rows)==75 and sum(r['status']=='v2 rebuilt' for r in rows.values())==13
    write(MANIFEST,dict(version='v2',guard_affine=True,frames=rows,
        coverage=dict(development=45,continuous=33,unique=75,rebuilt=13,reuse_v1=62),
        rule='audited changed -> rebuilt only; audited unchanged -> v1 reuse; unresolved -> explicit prepare; never implicit fallback',
        training='per-frame prepare, no bulk reconstruction',legacy='not audited for v2; reject rather than fallback'))


def prepare(unit,frame):
    """Explicitly prepare one requested training/development frame, not a bulk rebuild."""
    if not unit.name.startswith(('training-','development-')):
        raise ValueError('Only training/development are in scope')
    try:
        return resolve(unit,frame,version='v2')
    except FileNotFoundError:
        # Registered but missing caches must not be silently replaced with v1.
        if MANIFEST.is_file() and f'{unit.name}/f{frame:03d}' in read(MANIFEST)['frames']:
            raise
    from route3_v2data_B_f2 import build_frame
    from route3_v2data_F2_guard import raw_prior,row_for,guard_row
    from route3_ovg_1c import fit
    import numpy as np
    raw,old,_=raw_prior(unit,frame)
    row=guard_row(unit,frame,raw,old)
    source=entry_at(FORMAL_DATA/'derived-f2',unit.name,frame)
    if unit.name.startswith('development-'):
        source=entry_at(DEV,unit.name,frame)
    registry=entry_at(EXTRA/'registry',unit.name,frame).with_suffix('.json')
    if registry.exists():
        raise FileNotFoundError(f'Registered cache missing: {registry}; restore it before use')
    audit_file=GUARD/('train-audit.json' if unit.name.startswith('training-') else 'dev-audit.json')
    previous=next((r for r in read(audit_file)['rows'] if r['scene']==unit.name and r['frame']==frame),None)
    audited=previous is not None and previous==row and row['fit_count_matches']
    basis=dict(audit=relative(audit_file) if audited else 'fresh guard fit; no confirmed previous audit',**row)
    if audited and not row['changed'] and all((source/f).is_file() for f in FILES):
        record=receipt(unit,frame,source,'v2 reuse v1',[basis])
    else:
        obs=row_for(unit,frame,raw)
        if audited:
            alignment=dict(slope=row['new_slope'],intercept=row['new_intercept'],
                           accepted=old['accepted'] and not row['changed'])
            valid=(obs['confidence'][0]>0)&np.isfinite(obs['depth'][0])&(obs['depth'][0]>0)
            if alignment['accepted']:
                if 'aligned_sharp' in raw:
                    # Preserve the original mapped prior representation exactly.
                    obs['depth'][0]=raw['aligned_sharp'].astype(np.float32)
                else:
                    obs['depth'][0,valid]=1/(alignment['slope']/obs['depth'][0,valid].astype(np.float64)+alignment['intercept'])
        else:
            obs['depth'][0],alignment=fit(unit.name,frame,obs,scene_seed=int(read(unit/'scene-spec.json')['seed']),guard_affine=True)
            basis['fresh_guard_fit']=alignment
        if (source/'manifest.json').is_file():
            cases=read(source/'manifest.json')['focus_aperture_cases']
        else:
            meta=read(unit/'scene-spec.json')
            near=meta['near_anchor_m']
            cases=[(f,s) for f in (near,near*meta['depth_ratio']) for s in (1.4,2.)]
        dest=entry_at(EXTRA/'rebuilt',unit.name,frame)
        if dest.exists():
            raise FileExistsError(f'Unregistered existing output: {dest}')
        build_frame(unit,frame,cases,EXTRA/'rebuilt',observed=obs,alignment=alignment,profile=True)
        record=receipt(unit,frame,dest,'v2 rebuilt',[basis])
    write(registry,record)
    return resolve(unit,frame,version='v2')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('register-evaluation','prepare'))
    parser.add_argument('--scene',type=Path)
    parser.add_argument('--frame',type=int)
    args=parser.parse_args()
    if args.action=='register-evaluation':register_evaluation()
    elif args.scene is None or args.frame is None:parser.error('prepare requires --scene and --frame')
    else:print(prepare(args.scene.resolve(),args.frame))
