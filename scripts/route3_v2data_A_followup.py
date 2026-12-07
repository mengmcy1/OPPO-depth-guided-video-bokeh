"""Persist the independent A-module queue and publish verified result receipts."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

from route3_v2data_A_modules import OUT, RECORDS, ROOT, read
from route3_v2data_B_batch import sha256
from route3_ovg_subpixel import save_json


REPO=ROOT
PYTHON=Path(sys.executable)
DA3_PY=ROOT.parent/'envs/infinisplat-v2/bin/python'
DOC=ROOT/'03_实验记录/当前实验进度与方法论.md'
TRAILER='Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>'
SCRIPT=ROOT/'scripts'
CONFIG=RECORDS/'route3-v2data-A-modules-2026-12-07-config.json'
E_CONFIG=RECORDS/'route3-v2data-A-E-2026-12-07-config.json'


def git(*args):
    return subprocess.check_output(['git',*map(str,args)],cwd=REPO,text=True).strip()


def commit(paths,title):
    git('fetch','origin','main')
    git('merge','--ff-only','origin/main')
    git('diff','--check')
    git('status','--short')
    git('add','--',*(str(p.relative_to(ROOT)) for p in paths))
    git('diff','--cached','--check')
    changed=git('diff','--cached','--name-only')
    if changed:
        git('commit','-m',title,'-m',TRAILER)
    git('push','origin','HEAD:main')
    return git('rev-parse','--short','HEAD')


def update_document(kind,result):
    stamp='2026-12-07'
    label={'tear':'A 几何模块二','E':'A 几何模块一 E-H2','temporal':'A 几何时序与跟焦'}[kind]
    header=f'**{label}结果（{stamp}）**'
    data=DOC.read_text()
    if header in data:
        return
    if kind in ('tear','E'):
        t=result['tables']
        values=[]
        for p in ('P','G'):
            for idx,zone in ((0,'near_in_focus'),(1,'far_recoverable')):
                row=t[f'development f/1.4 {p} {idx} {zone}']
                values.append(f"{p}{'近' if idx==0 else '远'} {row['A']['psnr']:.3f}→{row['new']['psnr']:.3f} dB（配对中位 {row['pair']['median_db']:+.3f}）")
        body='。'.join(values)+'。'
        if kind=='tear':
            e=result['edge_errors']['development all_edges']
            body+=f"原生中心及 P 焦距逐帧核对一致；GT 连通假台阶误撕 {e['false_step_error']:.2%}，GT 断边误连 {e['false_link_error']:.2%}。"
        else:
            q=result['depth']
            body+=f"选中 EMA {result['training']['selected']['step']} 步。训练前后掩码外分别核对 {q['initial_outside']['outside_pixels']:,}、{q['selected_outside']['outside_pixels']:,} 像素，均逐元素一致。"
            if result['interpretation']['only_focus_improvement']:
                body+='本轮判读为改善了对焦。'
    else:
        p=result['pooled']
        body=(f"15 场 165 帧／150 相邻帧对，共同可见表面上预测与 GT 深度变化差的 p50/p95，"
              f"A {p['A']['depth_change']['p50']:.4f}/{p['A']['depth_change']['p95']:.4f} m，"
              f"完整点云 SHARP {p['SHARP']['depth_change']['p50']:.4f}/{p['SHARP']['depth_change']['p95']:.4f} m。")
        if result['instability']['detected']:
            body+='按预先登记条件选出的连续光学补渲候选为 '+', '.join(result['instability']['selected'])+'，成本见记录，等待用户决定。'
    record=f'route3-v2data-A-{kind}-2026-12-07.json'
    line=f'{header} {body} [机器记录](records/{record})'
    marker='**固定 A 的隐藏层 Query 门控（2026-12-04）**'
    old=next(x for x in data.splitlines() if x.startswith(marker))
    data=data.replace(old,old+'\n\n'+line,1)
    top=next(x for x in data.splitlines() if x.startswith('> 更新时间：'))
    data=data.replace(top,f'> 更新时间：{stamp}（A 几何模块接入与时序）',1)
    DOC.write_text(data)


def cleanup_windows():
    from route3_v2data_A_E import RUN, MODE, local
    result_path=RECORDS/'route3-v2data-A-E-2026-12-07.json'
    result=read(result_path)
    if result['frames']!=54 or result['depth']['selected_outside']['changed_depth']!=0:
        raise RuntimeError('Cannot clean local E windows before complete verified evaluation')
    step=result['training']['selected']['step']
    checkpoint=RUN/MODE/f'step-{step:06d}.pt'
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    plan_path=RUN/'window-cleanup-plan.json'
    if plan_path.is_file():
        plan=read(plan_path)
    else:
        rows=read(RUN/'window-plan.json')['rows']
        exact=[local(row['scene'],row['frame'],row['shard']) for row in rows]
        if any(not p.is_file() for p in exact):
            raise FileNotFoundError('Missing registered window before cleanup')
        plan=dict(files=[dict(relative=str(p.relative_to(RUN)),bytes=p.stat().st_size) for p in exact],
                  count=len(exact),bytes=sum(p.stat().st_size for p in exact),
                  selected_checkpoint_sha256=sha256(checkpoint),
                  evaluation_sha256=sha256(OUT/'E/summary.json'))
        save_json(plan_path,plan)
    result['window_cleanup']=dict(status='registered',count=plan['count'],bytes=plan['bytes'],
                                 checkpoint_sha256=plan['selected_checkpoint_sha256'],
                                 scope='Only individually listed new E/windows/shard-*/*.npy files; shared A and old runs excluded.')
    save_json(result_path,result)
    commit([result_path],'登记 A 几何 E-H2 局部窗口清理范围')
    window_root=(RUN/'windows').resolve()
    deleted=0
    for row in plan['files']:
        path=RUN/row['relative']
        if not path.resolve().is_relative_to(window_root) or path.suffix!='.npy' or path.is_symlink():
            raise ValueError(f'Unexpected cleanup path {path}')
        if path.is_file():
            if path.stat().st_size!=row['bytes']:
                raise ValueError(f'Window changed before cleanup {path}')
            path.unlink()
            deleted+=1
    if any((RUN/r['relative']).exists() for r in plan['files']):
        raise RuntimeError('Window cleanup incomplete')
    result['window_cleanup'].update(status='complete',removed_files=plan['count'],reclaimed_bytes=plan['bytes'])
    save_json(result_path,result)
    save_json(OUT/'E/summary.json',result)
    save_json(RUN/'window-cleanup-receipt.json',result['window_cleanup'])


def publish(kind):
    # Synchronize before editing the shared progress document; planners may
    # have published new entries while a long training job was active.
    git('fetch','origin','main')
    git('merge','--ff-only','origin/main')
    if git('diff','--name-only','--',str(DOC.relative_to(ROOT))):
        raise RuntimeError('Shared progress document has local modifications; results retained')
    record=RECORDS/f'route3-v2data-A-{kind}-2026-12-07.json'
    result=read(record)
    if kind=='E':
        cleanup_windows()
        result=read(record)
    update_document(kind,result)
    revision=commit([record,DOC],f'登记固定 A 几何的{dict(tear="模块二撕裂头",E="模块一E-H2",temporal="时序几何与跟焦")[kind]}结果')
    save_json(OUT/kind/'published.json',dict(commit=revision,record=record.name))


def launch(name,commands):
    path=OUT/(name+'.log')
    log=path.open('a',buffering=1)
    shell=' && '.join(' '.join(__import__('shlex').quote(str(s)) for s in cmd) for cmd in commands)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',PYTHONPATH=f'{ROOT}:{SCRIPT}',
             OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    process=subprocess.Popen(['bash','-c',shell],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=env)
    save_json(OUT/(name+'.json'),dict(pid=process.pid,started=time.time(),commands=[list(map(str,c)) for c in commands]))
    return process


def active(pid):
    try:
        state=Path(f'/proc/{pid}/stat').read_text().split(') ',1)[1][0]
        return state!='Z'
    except (FileNotFoundError,IndexError):
        return False


def controller():
    e_prep=OUT/'E/windows-receipt.json'
    tear_result=OUT/'tear/summary.json'
    e_result=OUT/'E/summary.json'
    t_result=OUT/'temporal/summary.json'
    q=None
    e=None
    t=None
    last=None
    while True:
        if tear_result.is_file() and not (OUT/'tear/published.json').is_file():
            publish('tear')
        if e_prep.is_file() and not E_CONFIG.is_file() and q is None:
            q=launch('E-qualification',[[PYTHON,'-u',SCRIPT/'route3_v2data_A_E.py','qualify']])
        if q is not None and q.poll() not in (None,0) and not E_CONFIG.is_file():
            raise RuntimeError('E qualification failed; review E-qualification.log')
        if E_CONFIG.is_file() and tear_result.is_file() and e is None and not e_result.is_file():
            commit([E_CONFIG],'登记 A 几何 E-H2 掩码缓存与训练前逐像素核查')
            e=launch('E-followup',[[PYTHON,'-u',SCRIPT/'route3_v2data_A_E.py','fit'],
                                   [PYTHON,'-u',SCRIPT/'route3_v2data_A_E.py','postcheck'],
                                   [PYTHON,'-u',SCRIPT/'route3_v2data_A_modules.py','eval-E'],
                                   [PYTHON,'-u',SCRIPT/'route3_v2data_A_modules.py','report-E']])
        if tear_result.is_file() and e_prep.is_file() and t is None and not t_result.is_file():
            t=launch('temporal-followup',[[DA3_PY,'-u',SCRIPT/'route3_v2data_A_temporal.py','da3'],
                                          [PYTHON,'-u',SCRIPT/'route3_v2data_A_temporal.py','predict'],
                                          [PYTHON,'-u',SCRIPT/'route3_v2data_A_temporal.py','report']])
        if t_result.is_file() and not (OUT/'temporal/published.json').is_file():
            publish('temporal')
        if e_result.is_file() and not (OUT/'E/published.json').is_file():
            publish('E')
        stage=dict(tear=tear_result.is_file(),E_cache=e_prep.is_file(),E_qualified=E_CONFIG.is_file(),
                   E=e_result.is_file(),temporal=t_result.is_file())
        if stage!=last:
            save_json(OUT/'dispatch.json',dict(phase='complete' if all(stage.values()) else 'running',**stage,at=time.time()))
            print('A_MODULE_QUEUE',stage,flush=True)
            last=stage
        if all(stage.values()) and all((OUT/k/'published.json').is_file() for k in ('tear','E','temporal')):
            return
        for name,process,receipt in (('E',e,e_result),('temporal',t,t_result)):
            if process is not None and process.poll() not in (None,0) and not receipt.is_file():
                raise RuntimeError(f'{name} failed; inspect its follow-up log')
        # Detached preparation and tear commands already own their output
        # directories. Keep independent results intact and report any halted chain.
        for name,receipt in (('tear',tear_result),('E-prep',e_prep)):
            marker=OUT/(name+'.pid')
            if marker.is_file() and not receipt.is_file() and not active(int(marker.read_text())):
                raise RuntimeError(f'The {name} chain ended before its receipt')
        time.sleep(10)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('run','publish-tear','publish-E','publish-temporal'))
    args=parser.parse_args()
    if args.action=='run':
        with (OUT/'controller.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:
                controller()
            except Exception as exc:
                save_json(OUT/'dispatch.json',dict(phase='halted',error=str(exc),at=time.time()))
                raise
    else:
        publish(args.action.removeprefix('publish-'))
