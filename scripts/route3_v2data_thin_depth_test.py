"""A0: frozen checkpoint replay, bin shapes, negative-score masking."""
import subprocess
from unittest.mock import patch

import torch
from torch import nn

from route3_v2data_thin_depth_train import OUT,START
from route3_v2data_B_batch import write_json
from src import ovg_net as m


class Ones(nn.Module):
    def forward(self,x):
        return x.new_ones((len(x),32,2,2))


class Zero(nn.Module):
    def forward(self,x):
        return x.new_zeros((len(x),32,2,2))


def mock_test():
    net=m.OVGNet(nn.Identity())
    net.shared_view=Ones();net.match=Zero();net.capture_local_cost=True
    features=torch.zeros(1,64,2,2);rgb=torch.zeros(1,3,8,8)
    neighbors=rgb[:,None].clone();rho=torch.ones(1,8,8)
    conf=torch.zeros_like(rho);motion=torch.zeros_like(rho,dtype=torch.bool)
    K=torch.eye(3)[None];Kn=K[:,None];pose=torch.eye(4)[None]
    pn=torch.ones(1,1,8,8)*100;cn=torch.ones_like(pn)
    def project(xyz,*_):
        valid=torch.zeros(xyz.shape[:-1],dtype=torch.bool);valid[1:,::4]=True
        z=torch.ones_like(valid,dtype=torch.float32)
        grid=torch.zeros((*valid.shape,2))
        return grid,valid,z
    def sample(im,grid,*_,**__):
        channels=im.shape[0]
        if channels==32:return torch.full((*grid.shape[:-1],32),-1/32**.5)
        return torch.full((*grid.shape[:-1],channels),100.)
    rows=[]
    with patch.object(m,'project',project),patch.object(m,'sample',sample):
        for arm in ('N','W','WV'):
            net.local_search=arm
            for readout in ('R1','R2','R3'):
                net.local_readout=readout;net.local_oracle=torch.ones(1,2,2)
                d,c,mask,_=net.local_cost(features,rgb,neighbors,rho,conf,motion,K,Kn,pose,pose[:,None],pn,cn)
                a=net.local_cost_diagnostics[0]
                assert a['bins'].shape==(4,32) and a['valid'].shape==(4,32)
                assert a['view_state'].shape==(4,32,1)
                assert d.shape==(1,1,2,2) and c.shape==(1,8,2,2)
                assert d[0,0,0,0]==0 and a['prob'][0].sum()==0
                assert (a['prob'][~a['valid']]==0).all()
                assert torch.isfinite(d).all() and torch.isfinite(c).all()
                assert (a['packed'][1:]<-.99).all(),a['packed']
                rows.append(dict(arm=arm,readout=readout,shape=list(c.shape),invalid_delta=float(d[0,0,0,0]),
                                 valid_negative_pool_min=float(a['packed'][1:].min())))
    return rows


@torch.inference_mode()
def real_test():
    import route3_v2data_prior_metrics as metrics
    from route3_v2data_stage1_da3_farhyp import ABLATION,OUT as PAIR
    from route3_v2data_prior_ablation import adapted
    from route3_v2data_stage1_da3_farhyp_eval import load_net
    from route3_v2data_A_modules import native_path,mapped
    job=next(j for j in metrics.jobs() if j[0]=='development' and '-005-' in j[1] and j[2]==30)
    item,x,*_=metrics.area_data(job,PAIR)
    x=adapted(x,item,'R5',ABLATION)
    net=load_net(PAIR,'A')
    ref=net(x,protect_residual=True,render_heads=False)['depth1']
    net.local_search='legacy8';net.local_readout='R1';net.capture_local_cost=True
    new=net(x,protect_residual=True,render_heads=False)['depth1']
    err=float((new-ref).abs().max())
    saved=torch.as_tensor(mapped(native_path(job[1],30),'depth1'),device=new.device)
    archive=float((new[0]-saved).abs().max())
    assert err<=1e-5 and archive<=1e-5,(err,archive)
    real=[]
    for arm in ('N','W','WV'):
        net.local_search=arm
        p=net(x,protect_residual=True,render_heads=False)['depth1']
        a=net.local_cost_diagnostics[0]
        assert a['bins'].shape[1]==32 and a['packed'].shape[1]==8
        assert (a['prob'][~a['valid']]==0).all()
        assert torch.isfinite(p).all()
        real.append(dict(arm=arm,selected_cells=len(a['bins']),valid_candidates=int(a['valid'].sum()),
                         known_rejected=int((a['view_state']==3).sum()),unknown_projected=int((a['view_state']==1).sum())))
    return dict(default_vs_explicit_max_abs=err,frozen_archive_max_abs=archive,real=real,case=job[1]+'/f030')


if __name__=='__main__':
    torch.set_num_threads(2)
    result=dict(synthetic=mock_test(),replay=real_test(),passed=True)
    write_json(OUT/'A0.json',result)
    print('A0_PASSED',result['replay'],flush=True)
