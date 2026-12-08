"""Resume the detached evaluation queue using its per-stage receipts."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from route3_v2data_A_video_plan import OUT, ROOT
from route3_ovg_subpixel import save_json

PY=Path(sys.executable)
SCRIPTS=ROOT/'scripts'
REC=ROOT/'03_实验记录/records/route3-v2data-A-video-2026-12-08.json'
DOC=ROOT/'03_实验记录/当前实验进度与方法论.md'
TRAILER='Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>'


def state(stage,**extra):
    save_json(OUT/'dispatch.json',dict(stage=stage,at=time.time(),**extra))


def live(pid):
    try: return Path(f'/proc/{pid}/stat').read_text().split(') ',1)[1][0]!='Z'
    except FileNotFoundError:return False


def wait_for(name,receipt):
    while not (OUT/receipt).exists():
        p=OUT/(name+'.pid')
        if p.is_file() and not live(int(p.read_text())):
            raise RuntimeError(f'{name} ended without receipt; see {name}.log')
        time.sleep(10)


def action(name,script,args,receipt):
    if (OUT/receipt).is_file():return
    state(name)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',PYTHONPATH=f'{ROOT}:{SCRIPTS}',
             OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    with (OUT/(name+'.log')).open('a',buffering=1) as log:
        p=subprocess.Popen([str(PY),'-u',str(SCRIPTS/script),*args],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        (OUT/(name+'.pid')).write_text(str(p.pid))
        if p.wait()!=0:raise RuntimeError(f'{name} failed; inspect {name}.log')
    if not (OUT/receipt).is_file():raise RuntimeError(f'{name} missing receipt')


def publish():
    subprocess.run(['git','fetch','origin','main'],cwd=ROOT,check=True)
    subprocess.run(['git','merge','--ff-only','origin/main'],cwd=ROOT,check=True)
    d=json.loads(REC.read_text())
    a=d['temporal']['overall']; vals=[]
    for k in ('a','b','c','d','e'):
        v=a[k]
        vals.append(f'{k} 远焦 {v["optical"]["far"]["psnr"]:.3f} dB / 时序 far p95 {v["temporal"]["far"]["p95"]:.5f}')
    header='**A 主线连续成片及撕裂分项结果（2026-12-08）**'
    s=DOC.read_text()
    if header not in s:
        line=header+' '+'；'.join(vals)+'。三场为按不稳定程度选出的难例，不泛化到全开发集。dev010 近焦主体无效；固定有值墙面组的深度分布后，焦距比累计帧间变化 1.199→0.085，远焦保留。撕裂 GT/分项替换见机器记录。[记录](records/'+REC.name+')'
        marker='**主线更新（2026-12-08，用户确认）**'
        anchor=next(x for x in s.splitlines() if x.startswith(marker))
        DOC.write_text(s.replace(anchor,anchor+'\n\n'+line,1))
    subprocess.run(['git','diff','--check'],cwd=ROOT,check=True)
    subprocess.run(['git','add','--',str(REC.relative_to(ROOT)),str(DOC.relative_to(ROOT))],cwd=ROOT,check=True)
    subprocess.run(['git','diff','--cached','--check'],cwd=ROOT,check=True)
    if subprocess.check_output(['git','diff','--cached','--name-only'],cwd=ROOT).strip():
        subprocess.run(['git','commit','-m','登记 A 主线连续成片与撕裂真值替换结果','-m',TRAILER],cwd=ROOT,check=True)
    subprocess.run(['git','push','origin','HEAD:main'],cwd=ROOT,check=True)
    save_json(OUT/'published.json',dict(commit=subprocess.check_output(['git','rev-parse','--short','HEAD'],cwd=ROOT,text=True).strip()))


def run():
    state('waiting_priors')
    wait_for('F2-priors','F2-priors-receipt.json')
    action('corrections','route3_v2data_A_video.py',['corrections'],'corrections-receipt.json')
    action('F2','route3_v2data_A_video_F2.py',['f2'],'F2-receipt.json')
    state('waiting_references')
    wait_for('references','references-receipt.json')
    wait_for('supports','supports-receipt.json')
    wait_for('dev010','dev010.json')
    action('films','route3_v2data_A_video.py',['films'],'films-receipt.json')
    action('report','route3_v2data_A_video_report.py',[],'summary.json')
    publish()
    state('complete')


if __name__=='__main__':
    with (OUT/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:run()
        except Exception as e:
            state('halted',error=str(e))
            raise
