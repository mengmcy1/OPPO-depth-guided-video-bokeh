"""Register the two exact target trajectories before rendering the selected scenes."""
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

from route3_v2data_A_temporal import OUT as PREVIOUS, FRAMES, GEOMETRY
from route3_v2data_B_inputs import library_unit_paths, cameras
from route3_v2data_B_batch import BLENDER, GPU_LOCK
from route3_ovg_subpixel import ROOT, save_json

OUT=ROOT/'outputs/route3-v2data-A-video-2026-12-08'
RECORD=ROOT/'03_实验记录/records/route3-v2data-A-video-2026-12-08-config.json'
ORDER=('005','010','004')


def plan():
    data={}
    for code in ORDER:
        unit=next(u for u in library_unit_paths('dev') if u.name.split('-')[1]==code)
        audit=json.loads((unit/'labels/radiance-audit.json').read_text())
        focus={}
        for frame in FRAMES:
            with np.load(PREVIOUS/'truth'/unit.name/f'f{frame:03d}.npz') as t:
                focus[str(frame)]=float(np.median(t['z'][t['subject'][1]]))
        k,_=cameras(unit)
        fixed=focus['30']
        data[unit.name]=dict(unit=str(unit),seed=audit['sampling_seed_base'],
            samples=audit['optical_samples_per_subview'],fps=24,
            trajectory={f:dict(fixed=fixed,tracking=v) for f,v in focus.items()},
            max_coc_radius_difference_px=max(abs(1/v-1/fixed)*float(k[0,0])*.05/2.8 for v in focus.values()))
    model=dict(geometry_sha256=GEOMETRY,tear_step=18000,tear_input_channels=75,hidden='F2',subviews=64)
    configuration=dict(problem='Separate focus jitter from visible-layer/F2 pipeline temporal residual in three preselected hard cases, and isolate false tears/false links.',
        comparison='a A/P; b A+tear/P; c b with causal 3-frame inverse focus median; d A+tear/GT tracking; e A+tear/fixed; complete SHARP and A-depth BokehMe d/e. Compare only within each target trajectory. Temporal error in display RGB with old GT correspondences and identical interpolation weights.',
        adoption='Mainline A+18k tear+F2+K64. E-H2 closed; no window rebuild. Causal filtering diagnostic only. No training.',
        dev010='Near subject invalid; retain far data. Cross walls/floor by raw DA3 validity.',
        model=model,scenes=data,frames=list(FRAMES),aperture=1.4,logical_refs=66,physical_refs=63,
        storage_limit_bytes=100_000_000_000,reference_cache='separate exact focus metadata; f030 hardlink only after identical focus/seed/stop/samples check')
    save_json(OUT/'plan.json',configuration)
    # Store only scene IDs, not server paths.
    small=json.loads(json.dumps(configuration))
    for value in small['scenes'].values(): value.pop('unit')
    save_json(RECORD,small)


def refs():
    root=OUT/'references'
    conf=json.loads((OUT/'plan.json').read_text())
    started=time.monotonic()
    for name in conf['scenes']:
        command=['flock',str(GPU_LOCK),str(BLENDER),'--background','--disable-autoexec','--threads','6',
            '--python-exit-code','1','--python',str(ROOT/'scripts/route3_v2data_A_video_cycles.py'),'--',
            '--plan',str(OUT/'plan.json'),'--output',str(root),'--scene',name]
        subprocess.run(['nvidia-smi','--query-gpu=memory.used,memory.free,utilization.gpu','--format=csv'],check=True)
        subprocess.run(command,check=True)
    save_json(OUT/'references-receipt.json',dict(logical=len(list(root.glob('*/*/*/metadata.json'))),physical=63,
                                                seconds=time.monotonic()-started))


if __name__=='__main__':
    {'plan':plan,'refs':refs}[sys.argv[1]]()
