"""Render only the registered continuous far-focus trajectories in a new directory."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from route3_v2data_B_render import configure, optical, integration_offsets
from route3_ovg_subpixel import save_json


def render_all(plan, root, scene_id):
    spec = plan['scenes'][scene_id]
    unit = Path(spec['unit'])
    bpy.ops.wm.open_mainfile(filepath=str(unit/'scene.blend'))
    scene = bpy.context.scene
    camera = scene.camera
    configure(scene, False)
    lens = camera.copy()
    lens.data = camera.data.copy()
    lens.animation_data_clear()
    lens.data.animation_data_clear()
    scene.collection.objects.link(lens)
    scene.camera = lens
    for frame in range(25, 36):
        scene.frame_set(frame)
        pose = camera.matrix_world.copy()
        for mode in ('fixed', 'tracking'):
            focus = spec['trajectory'][str(frame)][mode]
            root_case = root/mode/scene_id/f'f{frame:03d}'
            meta = root_case/'metadata.json'
            expected = dict(frame=frame,focus_m=focus,fstop=1.4,subviews=64,
                            seed=spec['seed']+frame,samples=spec['samples'],
                            trajectory=mode,scene=scene_id)
            if meta.is_file():
                old = json.loads(meta.read_text())
                if any(old[k] != v for k,v in expected.items()):
                    raise ValueError(f'Metadata mismatch {meta}')
                with np.load(root_case/'labels/reference-optics.npz') as a:
                    if not np.array_equal(a['aperture_xy'],integration_offsets(1.4)):
                        raise ValueError('Aperture sample mismatch')
                continue
            if root_case.exists():
                raise FileExistsError(f'Incomplete final reference: {root_case}')
            root_case.parent.mkdir(parents=True,exist_ok=True)
            stage = root_case.with_name('.'+root_case.name+'-attempt-'+str(time.time_ns()))
            stage.mkdir()
            started = time.monotonic()
            reused = mode=='tracking' and frame==30
            if reused:
                other = root/'fixed'/scene_id/f'f{frame:03d}'
                original = json.loads((other/'metadata.json').read_text())
                if any(original[k] != v for k,v in expected.items() if k!='trajectory'):
                    raise ValueError('f030 focus / seed differs across trajectories')
                (stage/'labels').mkdir()
                for suffix in ('optics','hdr'):
                    os.link(other/'labels'/f'reference-{suffix}.npz',stage/'labels'/f'reference-{suffix}.npz')
            else:
                optical(scene,lens,pose,stage,'reference',focus,1.4,expected['seed'],spec['samples'])
            save_json(stage/'metadata.json',dict(expected,reused_fixed=reused,seconds=time.monotonic()-started))
            stage.rename(root_case)
            print('A_VIDEO_REFERENCE',scene_id,frame,mode,focus,round(time.monotonic()-started,3),flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--scene',required=True)
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
    render_all(json.loads(a.plan.read_text()),a.output,a.scene)
