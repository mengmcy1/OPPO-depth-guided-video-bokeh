"""Render archived straight and thin-card geometry with one controlled camera."""
import json
from pathlib import Path
import sys

import bpy
from mathutils import Matrix


def render_card(spec, output):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene
    scene.render.engine="CYCLES"
    scene.cycles.device="CPU"
    scene.cycles.samples=256
    scene.cycles.use_adaptive_sampling=False
    scene.cycles.use_denoising=False
    scene.cycles.pixel_filter_type="BOX"
    scene.cycles.seed=410782
    scene.render.filter_size=1.0
    scene.render.threads_mode="FIXED"
    scene.render.threads=3
    scene.render.resolution_x=scene.render.resolution_y=spec["size"]
    scene.render.resolution_percentage=100
    scene.render.image_settings.file_format="OPEN_EXR"
    scene.render.image_settings.color_mode="RGB"
    scene.render.image_settings.color_depth="32"
    scene.view_settings.view_transform="Raw"
    scene.world=bpy.data.worlds.new("Black")
    scene.world.color=(0,0,0)
    camera=bpy.data.cameras.new("OpenCV card camera")
    obj=bpy.data.objects.new("OpenCV card camera",camera)
    scene.collection.objects.link(obj)
    obj.matrix_world=Matrix.Diagonal((1.,-1.,-1.,1.))
    obj.location=spec["origin"]
    scene.camera=obj
    camera.lens=50.
    camera.sensor_width=36.
    camera.sensor_fit="HORIZONTAL"
    camera.dof.aperture_blades=0
    for i,(rectangle,color) in enumerate(zip(spec["rectangles"],spec["colors"],strict=True)):
        z,left,right,top,bottom=rectangle
        mesh=bpy.data.meshes.new(f"card-{i}")
        mesh.from_pydata([(left,top,z),(right,top,z),(right,bottom,z),(left,bottom,z)],[],[(0,1,2,3)])
        layer=bpy.data.objects.new(f"card-{i}",mesh)
        scene.collection.objects.link(layer)
        material=bpy.data.materials.new(f"emission-{i}")
        material.use_nodes=True
        nodes=material.node_tree.nodes
        emit=nodes.new("ShaderNodeEmission")
        emit.inputs["Color"].default_value=(*color,1.)
        material.node_tree.links.new(emit.outputs["Emission"],nodes.get("Material Output").inputs["Surface"])
        mesh.materials.append(material)
    output.mkdir(parents=True,exist_ok=True)
    for case in spec["cases"]:
        file=output/(case["id"]+".exr")
        if file.is_file():
            continue
        camera.dof.use_dof=case["fstop"]>0
        if camera.dof.use_dof:
            camera.dof.focus_distance=case["focus"]
            camera.dof.aperture_fstop=case["fstop"]
        scene.render.filepath=str(file)
        bpy.ops.render.render(write_still=True)


if __name__=="__main__":
    path=Path(sys.argv[sys.argv.index("--")+1]).resolve()
    for spec in json.loads(path.read_text())["cards"]:
        render_card(spec,path.parent/spec["name"])
