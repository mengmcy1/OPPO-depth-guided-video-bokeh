"""Run the shared thin-match sequence with a frozen A and matched B/C/D updates."""
import argparse
from collections import Counter
import json
import time

import numpy as np
import torch

from route3_ovg_subpixel import save_json, save_npz
from route3_v2data_A_video import MODULES, head
from route3_v2data_B_batch import sha256
from route3_v2data_ffgs import jobs
from route3_v2data_thin_match_train import (
    EMA, RATE, SEED, START, checkpoint, data_for, digest, frozen, selected_indices, setup,
)
from route3_v2data_thin_surface_data import ARMS, OUT, SEQUENCE, TRAIN_FRAMES, four_views, item_here, labels, read, routing
from src.ovg_thin_surface import ThinSurface


def train_labels(row, item):
    if item[0]=='B':
        from route3_v2data_thin_surface_data import needs_fallback, key
        if needs_fallback(item[1]):
            path = OUT/'training-labels'/(key(item)+'.npz')
            if path.exists():
                with np.load(path) as f:
                    return {k:f[k] for k in f.files}
            fields = labels(item,row['item'])
            save_npz(path,**fields)
            return fields
    return labels(item,row['item'])


@torch.no_grad()
def preflight(net, tear):
    from route3_ovg_1c import aligned_sample
    from route3_v2data_prior_ablation import adapted, OUT as DA3

    rows = []
    for job in (j for j in jobs() if j[0]=='development'):
        _,name,frame,_,_,_ = job
        tag = f'{name}/f{frame:03d}'
        path = OUT/'dev-labels'/name/f'f{frame:03d}.npz'
        try:
            with np.load(path) as f:
                lab={k:f[k] for k in f.files}
            item=('B',name,TRAIN_FRAMES.index(frame))
            x=adapted(aligned_sample(item,'cuda')[0],item,'R5',DA3)
            a=net(x,protect_residual=True,render_heads=False,return_features=True)
            mask,t,parts=routing(x,a,tear)
            matching, neighbors=four_views(item,x)
            if matching['neighbors'].shape[1]!=4:
                raise ValueError('Four-view input mismatch')
        except OSError as exc:
            rows.append(dict(scene=name,frame=frame,skip=str(exc)))
            continue
        m = mask[0].cpu().numpy()
        terms = [v[0].cpu().numpy() for v in parts]
        seg = {}
        for name_zone in ('rod','gap'):
            roi=lab['reliable']&lab[name_zone]
            seg[name_zone]=dict(total=int(roi.sum()),routed=int((m&roi).sum()),
                                static_rejected=int((roi&~terms[3]).sum()),
                                no_signal=int((roi&terms[3]&~(terms[0]|terms[1]|terms[2])).sum()))
        rows.append(dict(scene=name,frame=frame,neighbors=[j+1 for j in neighbors],route_pixels=int(m.sum()),**seg))
        save_npz(OUT/'routing'/tag/'masks.npz',mask=m,gradient=terms[0],tear_halo=terms[1],
                 low_conf=terms[2],static=terms[3],tear=t[0].cpu().numpy())
    save_json(OUT/'route-receipt.json',rows)


def objective(model, x, a, mask, t, lab, seed, *, check=False):
    gt,idx,pp=selected_indices(lab,mask,seed)
    work = None if model.arm=='D' else idx
    pred,info = model(x,a,mask,t,work,check=check)
    rho=pred['inverse1'].flatten()
    z=gt.flatten()
    absolute=(rho[idx].log()+z[idx].log()).abs().mean() if len(idx) else rho.new_zeros(())
    if len(pp):
        actual=rho[pp[:,0]].log()-rho[pp[:,1]].log()
        target=z[pp[:,1]].log()-z[pp[:,0]].log()
        pair_loss=(actual-target).abs().mean()
        # This per-batch monitor uses the same nearest reliable gap as the loss.
        rod=rho[pp[:,0]].detach()
        gtr,gtg=z[pp[:,0]].reciprocal(),z[pp[:,1]].reciprocal()
        onto=((rod-gtg).abs()<(rod-gtr).abs()).sum()
    else:
        pair_loss=rho.new_zeros(())
        onto=0
    gamble=rho.new_zeros(())
    states=None
    if 'state_prob' in info:
        ii=info['indices']
        r=torch.as_tensor(lab['rod']&lab['reliable'],device=rho.device).flatten()[ii]
        g=torch.as_tensor(lab['gap']&lab['reliable'],device=rho.device).flatten()[ii]
        p=info['state_prob']
        true=torch.where(r,p[:,0],p[:,1])
        take=r|g
        if take.any():
            gamble=-(true[take]+p[take,2]/2.).clamp_min(1e-8).log().mean()
        states=[(p[q].detach().mean(0).tolist() if q.any() else None) for q in (r,g,~take)]
    loss=absolute+pair_loss+gamble
    result=dict(abs=float(absolute.detach()),pair=float(pair_loss.detach()),gambler=float(gamble.detach()),
                abs_pixels=len(idx),pairs=len(pp),rod_to_wall=int(onto),states=states,
                keep=float(info['keep'].detach().mean()) if info else 1.,route=int(mask.sum()))
    return loss,result,pred,info


def train(selected, memory, smoke=False, resume=False, native=False):
    setup(memory)
    source=read(SEQUENCE)
    if sha256(START)!=source['A_sha256'] or digest(source['sequence'])!=source['batch_sequence_sha256']:
        raise ValueError('Frozen checkpoint or training sequence mismatch')
    if not (OUT/'label-pairs.json').exists():
        raise ValueError('Development label audit required before training')
    net=frozen()
    tear=head().requires_grad_(False)
    if not (OUT/'route-receipt.json').exists():
        preflight(net,tear)
    configuration=dict(source=str(SEQUENCE),source_sha256=sha256(SEQUENCE),
                       a_sha256=source['A_sha256'],tear_sha256=sha256(MODULES/'tear/step-018000.pt'),
                       batch_sequence_sha256=source['batch_sequence_sha256'],
                       arms=ARMS,steps=10000,lr=RATE,ema=EMA,pair_limit=4096,
                       matcher_views='four nearest native RGB frames; z-buffer projected observed depth for uncached B views',
                       A_inputs='historical frozen A input',F2='v2',U_odds=2,
                       matching_backend='native bilinear' if native else 'torch grid_sample',
                       propagation=dict(neighbors=8,iterations=12,pad_px=32),
                       route='A fused prior native 3% gradient OR 2px tear halo OR A confidence below .6, intersect static')
    save_json(OUT/'config.json',configuration)
    inventory=data_for('A')
    paths,models,ema,opts,counts,tests,files = {},{},{},{},{},{},{}
    start=time.monotonic()
    first_step = set()
    stage = 'smoke' if smoke else 'training'
    checkpoints = None
    if resume:
        for arm in selected:
            files_for_arm={p.name for p in (OUT/stage/arm/'checkpoints').glob('step-*.pt')}
            checkpoints=files_for_arm if checkpoints is None else checkpoints&files_for_arm
    shared_checkpoint=max(checkpoints) if checkpoints else None
    for arm in selected:
        torch.manual_seed(SEED)
        model=ThinSurface(arm,native=native).cuda().train()
        optim=torch.optim.AdamW(model.parameters(),lr=RATE)
        shadow={k:v.detach().clone() for k,v in model.state_dict().items()}
        path=OUT/stage/arm
        directory=path/'checkpoints'
        directory.mkdir(parents=True,exist_ok=True)
        log=path/'steps.jsonl'
        step=0
        counts[arm]=Counter()
        if log.exists():
            if not resume:
                raise FileExistsError(log)
            if shared_checkpoint:
                archive=torch.load(directory/shared_checkpoint,map_location='cuda',weights_only=True)
                step=archive['step']
                model.load_state_dict(archive['model'])
                shadow=archive['ema']
                optim.load_state_dict(archive['optimizer'])
            retained=[]
            for line in log.read_text().splitlines():
                entry=json.loads(line)
                if entry['step']<=step:
                    retained.append(line+'\n')
                    counts[arm].update({entry['tier']:int(entry.get('updated',False))})
            with log.open('w') as f:
                f.writelines(retained)
        first_step.add(step)
        if step and (path/'unit-tests.json').exists():
            tests[arm]=read(path/'unit-tests.json')
        paths[arm]=path
        models[arm],ema[arm],opts[arm]=model,shadow,optim
        files[arm]=log.open('a',buffering=1)
    if len(first_step)!=1:
        raise ValueError('Resume these arms from the same checkpoint step')
    hashes=list(source['sequence'][:first_step.pop()])
    try:
        for row in source['sequence'][len(hashes):(12 if smoke else 10000)]:
            step=row['step']
            item=item_here(row['item'])
            tier=item[0]
            hashes.append(row)
            rows={arm:dict(step=step,tier=tier,updated=False) for arm in selected}
            if tier in ('B','C'):
                try:
                    lab=train_labels(row,item)
                    with torch.no_grad():
                        x=inventory.load(item,'cuda')[0]
                        a=net(x,protect_residual=True,render_heads=False,return_features=True)
                        mask,t,_=routing(x,a,tear)
                        match,_=four_views(item,x)
                except OSError as exc:
                    for result in rows.values():
                        result['skipped']=str(exc)
                else:
                    for arm,mod in models.items():
                        loss,values,pred,info=objective(mod,match,a,mask,t,lab,row['seed'],check=arm not in tests)
                        if not torch.isfinite(loss) or not torch.isfinite(pred['depth1']).all() or (pred['depth1']<=0).any():
                            raise ValueError(f'Invalid depth or objective at {arm} step {step}')
                        if not torch.equal(pred['inverse1'][~mask],a['inverse1'][~mask]):
                            raise ValueError('Outside route modified')
                        if loss.requires_grad:
                            opts[arm].zero_grad(set_to_none=True)
                            if arm not in tests:
                                bias=mod.keep_bias.detach().clone()
                                with torch.no_grad():
                                    mod.keep_bias.fill_(torch.inf)
                                    off,_=mod(match,a,mask,t,info['indices'])
                                    mod.keep_bias.copy_(bias)
                                if not all(torch.equal(off[k],a[k]) for k in ('inverse1','depth1')):
                                    raise ValueError('Infinite keep bias identity mismatch')
                                d,g_keep=torch.autograd.grad(loss,(info['grad_logits'],mod.keep_bias),retain_graph=True,allow_unused=True)
                                magnitude=d.abs().sum(0) if d is not None else loss.new_zeros(32)
                                test=dict(step=step,identity=True,candidate_logits_l1=magnitude.tolist(),
                                          candidates_nonzero=int((magnitude>0).sum()),keep=values['keep'],
                                          keep_logit_grad=float(abs(g_keep)) if g_keep is not None else None)
                                if arm in ('B','C') and (not (magnitude>0).all() or not test['keep_logit_grad']):
                                    raise ValueError(f'Missing first-step candidate gradient: {test}')
                                tests[arm]=test
                                save_json(paths[arm]/'unit-tests.json',test)
                                print('THIN_SURFACE_FIRST',arm,test,flush=True)
                            loss.backward()
                            if any(not torch.isfinite(p.grad).all() for p in mod.parameters() if p.grad is not None):
                                raise ValueError(f'Nonfinite gradient at {arm}/{step}')
                            opts[arm].step()
                            with torch.no_grad():
                                for k,v in mod.state_dict().items():
                                    ema[arm][k].lerp_(v,1-EMA)
                            rows[arm]['updated']=True
                            counts[arm][tier]+=1
                        rows[arm].update(values)
                        del loss,pred,info
            elapsed=time.monotonic()-start
            for arm,result in rows.items():
                files[arm].write(json.dumps(dict(result,elapsed=elapsed),allow_nan=False)+'\n')
                if step%500==0 or smoke and step==12:
                    checkpoint(paths[arm]/'checkpoints'/f'step-{step:06d}.pt',models[arm],ema[arm],
                               opts[arm],step,hashes,elapsed)
                    save_json(paths[arm]/'progress.json',dict(step=step,elapsed=elapsed,grad_steps=counts[arm],
                                                            peak_gib=torch.cuda.max_memory_reserved()/2**30))
            if step%50==0 or smoke:
                print('THIN_SURFACE_TRAIN',step,elapsed,{k:v.get('keep') for k,v in rows.items()},flush=True)
    finally:
        for f in files.values():
            f.close()
    if not smoke:
        if digest(hashes)!=source['batch_sequence_sha256']:
            raise ValueError('Training sequence hash mismatch')
        for arm in selected:
            save_json(paths[arm]/'receipt.json',dict(steps=len(hashes),update_counts=counts[arm],
                      batch_sequence_sha256=digest(hashes),A_sha256=sha256(START),first_step=tests[arm],
                      peak_gib=torch.cuda.max_memory_reserved()/2**30))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    parser.add_argument('--memory',type=float,default=24.)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--native',action='store_true',help='Use the verified Triton descriptor scorer')
    args=parser.parse_args()
    train(args.arms,args.memory,args.smoke,args.resume,args.native)
