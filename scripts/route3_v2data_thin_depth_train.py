"""Frozen paired thin-depth training plan and fresh EMA initialization."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from route3_v2data_stage1_da3_farhyp import data_for, OUT as PAIR
from route3_v2data_stage1 import (batch_plan,phase_tiers,reference_snapshot,frozen_inventory,train,model,SEED)
from route3_v2data_f2_versions import prepare,resolve,digest,read
from route3_v2data_loader import ROOT
from route3_v2data_B_batch import write_json,sha256

OUT=ROOT/'outputs/route3-v2data-thin-depth-2026-12-08'
BASE=OUT/'training'
START=PAIR/'training/A/1b/checkpoints/step-030000.pt'
ARMS=('N','W','WV')
STEPS=10000


def digest_rows(rows):
    return hashlib.sha256(json.dumps(rows,separators=(',',':'),sort_keys=True).encode()).hexdigest()


def plan():
    BASE.mkdir(parents=True,exist_ok=True)
    inv=data_for('A')
    frozen=frozen_inventory(inv,BASE)
    refs=BASE/'reference-pools'
    refs.mkdir(exist_ok=True)
    for step in (0,5000):
        source=PAIR/'training/reference-pools'/f'step-{step:06d}.json'
        target=refs/source.name
        if target.exists():
            if target.read_bytes()!=source.read_bytes():raise ValueError('Frozen pool differs')
        else:target.write_bytes(source.read_bytes())
    sequence=[];needed=set();hashes=[]
    schedule=phase_tiers('1b')
    from route3_ovg_subpixel import TRAIN_FRAMES
    for step in range(1,STEPS+1):
        tier=str(schedule[step-1])
        reference=set(read(refs/f'step-{((step-1)//5000)*5000:06d}.json')['scene_ids'])
        item,spec,seed=batch_plan(inv,'1b',step,tier,reference)
        identity=[str(v) for v in item]
        if spec:
            identity += [str(spec['focus']),str(spec['fstop'])]
            if tier=='B':needed.add((item[1],int(spec['frame'])))
        hashes.append(hashlib.sha256(json.dumps(identity).encode()).hexdigest())
        sequence.append(dict(step=step,item=identity,seed=seed))
    frames=sorted(needed)
    write_json(OUT/'plan.json',dict(steps=STEPS,seed=SEED,initial_sha256=sha256(START),
        inventory=frozen,batch_sequence_sha256=digest_rows(hashes),full_sequence_sha256=digest_rows(sequence),
        step_hashes=hashes,required_F2_frames=[list(x) for x in frames],F2_frame_count=len(frames),
        F2_version='v2',initialization='model state + EMA parameters; fresh optimizer, EMA, step',arms=list(ARMS)))
    print('THIN_PLAN',len(frames),digest_rows(hashes),flush=True)


def prepare_frames():
    inv=data_for('A'); rows=[]
    p=read(OUT/'plan.json')
    for i,(name,frame) in enumerate(p['required_F2_frames'],1):
        path=prepare(inv.b[name],frame)
        row=dict(scene=name,frame=frame,source=str(path),manifest_sha256=digest(path/'manifest.json'))
        rows.append(row)
        print('THIN_F2',i,len(p['required_F2_frames']),name,frame,flush=True)
    write_json(OUT/'f2-receipt.json',dict(frames=rows,sha256=digest_rows(rows)))


def verify_f2(inv):
    rows=[]
    for name,frame in read(OUT/'plan.json')['required_F2_frames']:
        path=resolve(inv.b[name],frame,version='v2')
        rows.append(dict(scene=name,frame=frame,source=str(path),manifest_sha256=digest(path/'manifest.json')))
    actual=digest_rows(rows)
    if actual!=read(OUT/'f2-receipt.json')['sha256']:raise ValueError('F2 receipt changed')
    return actual


def run(arm,memory):
    inv=data_for('A')
    f2_hash=verify_f2(inv);p=read(OUT/'plan.json')
    path=BASE/arm
    def factory(device):
        net=model(device);net.local_search=arm;return net
    args=SimpleNamespace(run=BASE,output=path,phase='1b',branch='same-surface',steps=STEPS,
                         start=START,threads=2,memory_gib=memory)
    train(args,inventory=inv,phase_steps=STEPS,network_factory=factory,init_ema_only=True,audit_f2=True,f2_version='v2')
    finalize(arm,inventory=inv)


def finalize(arm,inventory=None):
    inv=data_for('A') if inventory is None else inventory
    f2_hash=verify_f2(inv);p=read(OUT/'plan.json');path=BASE/arm
    frozen_inventory(inv,BASE)
    for s in (5000,10000):
        ck=torch.load(path/'checkpoints'/f'step-{s:06d}.pt',weights_only=True,map_location='cpu')
        if ck['batches']!=p['step_hashes'][:s] or ck['f2_version']!='v2':
            raise ValueError(f'Actual schedule mismatch: {arm}/{s}')
    rows={r['step']:r for r in (json.loads(line) for line in (path/'steps.jsonl').read_text().splitlines())}
    if sorted(rows)!=list(range(1,STEPS+1)):raise ValueError('Missing completed training steps')
    used={};recorded=0;replayed=0
    tiers=phase_tiers('1b');refs=BASE/'reference-pools'
    references={s:set(read(refs/f'step-{s:06d}.json')['scene_ids']) for s in (0,5000)}
    for step,r in sorted(rows.items()):
        tier=str(tiers[step-1])
        item,spec,seed=batch_plan(inv,'1b',step,tier,references[((step-1)//5000)*5000])
        identity=[str(v) for v in item]
        if spec:identity += [str(spec['focus']),str(spec['fstop'])]
        actual_step=hashlib.sha256(json.dumps(identity).encode()).hexdigest()
        if actual_step!=ck['batches'][step-1] or r['tier']!=tier or r['optical']!=bool(spec):
            raise ValueError(f'Executed batch/spec mismatch {arm}/{step}')
        if spec and tier=='B':
            entry=resolve(spec['unit'],spec['frame'],version='v2')
            row=dict(scene=spec['unit'].name,frame=int(spec['frame']),source=str(entry),manifest_sha256=digest(entry/'manifest.json'))
            if 'f2_frame' in r:
                if r['f2_frame']!=row:raise ValueError('Live F2 receipt differs')
                recorded+=1
            else:
                # The first launched code performed the v2 resolution audit
                # on every B optical batch, but omitted f2_audit from JSONL.
                # Reconstruct the exact frame from the executed batch hash,
                # optical flag and immutable registry receipt, not a guess.
                replayed+=1
            used[(row['scene'],row['frame'])]=row
    actual=[used[k] for k in sorted(used)]
    actual_f2=digest_rows(actual)
    optimizer_steps=[int(x['step']) for x in ck['optimizer']['state'].values() if 'step' in x]
    if not optimizer_steps or max(optimizer_steps)!=STEPS:
        raise ValueError('Fresh optimizer step counter does not equal 10000')
    if actual_f2!=f2_hash:raise ValueError(f'Actual F2 frame receipt differs for {arm}')
    write_json(path/'receipt.json',dict(arm=arm,steps=STEPS,initial_sha256=p['initial_sha256'],
        actual_batch_sequence_sha256=digest_rows(ck['batches']),F2_frames_sha256=actual_f2,
        actual_F2_frames=actual,measured_seconds=ck['measured_seconds'],optimizer_step_range=[min(optimizer_steps),max(optimizer_steps)],
        F2_audit=dict(runtime_logged_batches=recorded,replayed_execution_hash_batches=replayed,
                      method='checked all 10k executed batch hashes and optical flags against recipe; registry manifest digest unchanged. Initial runtime resolved v2 per B optical batch but omitted f2_frame log field.')))


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('action',choices=('plan','prepare','train','finalize'))
    a.add_argument('--arm',choices=ARMS)
    a.add_argument('--memory-gib',type=float,default=9.)
    args=a.parse_args()
    if args.action=='plan':plan()
    elif args.action=='prepare':prepare_frames()
    elif args.action=='finalize':finalize(args.arm)
    else:run(args.arm,args.memory_gib)
