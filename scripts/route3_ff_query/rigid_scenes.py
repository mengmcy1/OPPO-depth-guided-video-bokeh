"""Scanned objects that move rigidly in front of outdoor scenery, with true depth and a true large aperture.

Runs inside Blender:
  blender -b -P rigid_scenes.py -- --objects DIR --scenery DIR --out DIR --card 0 clip...
A clip is object:motion. The motions differ in what they can tell about the relief of the subject:

  across   it walks past while the camera turns after it. The view of it changes
  turn     it walks a little and turns about its own axis
  towards  it comes closer, seen from the front
  along    the camera moves beside it. The view of it stays, only the scenery changes: nothing to learn
  rest     it stands still and the camera moves

With +legs behind it, as in across+legs, a four-legged subject also swings its legs and nods. Its body stays rigid.
"""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

SIZE, FRAMES, LENS_FRAMES, BLUR = (1024, 576), 25, (4, 8, 12, 16, 20), 6.4
FACING = {"across": 20, "turn": 25, "towards": 68, "along": 30, "rest": 35}


def number(*words):
    """The same draw for the same words, in [0, 1)."""
    return int(hashlib.md5(" ".join(words).encode()).hexdigest()[:8], 16) / 2**32


def between(low, high, *words):
    return low + (high - low) * number(*words)


def load_object(folder):
    before = set(bpy.data.objects)
    bpy.ops.wm.obj_import(filepath=str(folder / "meshes/model.obj"), forward_axis="Y", up_axis="Z")
    parts = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    skin = bpy.data.materials.new("skin")
    skin.use_nodes = True
    tree = skin.node_tree
    picture = tree.nodes.new("ShaderNodeTexImage")
    picture.image = bpy.data.images.load(str(next((folder / "materials/textures").glob("texture.*"))))
    body = tree.nodes["Principled BSDF"]
    body.inputs["Roughness"].default_value = 0.65
    tree.links.new(picture.outputs["Color"], body.inputs["Base Color"])
    corners = []
    for o in parts:
        o.data.materials.clear()
        o.data.materials.append(skin)
        o.pass_index = 1
        corners += [o.matrix_world @ Vector(c) for c in o.bound_box]
    low, high = (np.array([f(v[i] for v in corners) for i in range(3)]) for f in (min, max))
    long = 0 if high[0] - low[0] >= high[1] - low[1] else 1
    size = max(high - low)
    base = Matrix.Rotation(math.radians(-90 if long else 0), 4, "Z") @ Matrix.Scale(1 / size, 4) @ Matrix.Translation(-Vector([(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]]))
    holder = bpy.data.objects.new("subject", None)
    bpy.context.scene.collection.objects.link(holder)
    for o in parts:
        o.matrix_world = base @ o.matrix_world
        o.parent = holder
    return holder, (high[2] - low[2]) / size


class Gait:
    """Legs that swing in diagonal pairs and a head that nods, on a mesh whose length lies along x. The subject is 1 long."""

    def __init__(self, holder, height, name):
        self.low, self.start, self.phase = 0.45 * height, 0.27, 2 * math.pi * number(name, "gait")
        self.parts = []
        for o in holder.children:
            co = np.empty(3 * len(o.data.vertices), dtype="f")
            o.data.vertices.foreach_get("co", co)
            to = np.array(o.matrix_local)
            self.parts.append((o.data, co.reshape(-1, 3) @ to[:3, :3].T + to[:3, 3], np.linalg.inv(to)))

    def pose(self, j, *, swing=0.13, nod=0.10, period=16):
        for mesh, at, back in self.parts:
            p, t = at.copy(), 2 * math.pi * j / period + self.phase
            pair = np.where((at[:, 0] > 0) == (at[:, 1] > 0), 0.0, math.pi)
            p[:, 0] += swing * np.sin(t + pair) * (np.clip(self.low - at[:, 2], 0, None) / self.low) ** 1.3
            p[:, 2] += nod * math.sin(t / 2) * np.clip(at[:, 0] - self.start, 0, None) / (0.5 - self.start)
            mesh.vertices.foreach_set("co", (p @ back[:3, :3].T + back[:3, 3]).astype("f").ravel())
            mesh.update()


def scenery(folder, name):
    skies, floors = sorted(folder.glob("*.hdr")), sorted(folder.glob("*.jpg"))
    world = bpy.context.scene.world = bpy.data.worlds.new("sky")
    world.use_nodes = True
    tree = world.node_tree
    sky = tree.nodes.new("ShaderNodeTexEnvironment")
    sky.image = bpy.data.images.load(str(skies[int(number(name, "sky") * len(skies))]))
    turn, where = tree.nodes.new("ShaderNodeMapping"), tree.nodes.new("ShaderNodeTexCoord")
    turn.inputs["Rotation"].default_value[2] = between(0, 2 * math.pi, name, "turn")
    tree.links.new(where.outputs["Generated"], turn.inputs["Vector"])
    tree.links.new(turn.outputs["Vector"], sky.inputs["Vector"])
    tree.links.new(sky.outputs["Color"], tree.nodes["Background"].inputs["Color"])
    bpy.ops.mesh.primitive_plane_add(size=60)
    ground = bpy.context.object
    paint = bpy.data.materials.new("ground")
    paint.use_nodes = True
    tree = paint.node_tree
    tile, where, scale = (tree.nodes.new(f"ShaderNode{n}") for n in ("TexImage", "TexCoord", "Mapping"))
    tile.image = bpy.data.images.load(str(floors[int(number(name, "floor") * len(floors))]))
    scale.inputs["Scale"].default_value = (18, 18, 18)
    tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.95
    tree.links.new(where.outputs["UV"], scale.inputs["Vector"])
    tree.links.new(scale.outputs["Vector"], tile.inputs["Vector"])
    tree.links.new(tile.outputs["Color"], tree.nodes["Principled BSDF"].inputs["Base Color"])
    ground.data.materials.append(paint)
    # A few upright cards at mixed distances, so that scenery is more than ground and sky.
    for i in range(5):
        bpy.ops.mesh.primitive_cube_add(size=1)
        block = bpy.context.object
        side = -1 if number(name, "side", str(i)) < 0.5 else 1
        block.scale = [between(0.3, 1.6, name, a, str(i)) for a in "xyz"]
        block.location = (side * between(0.6, 5, name, "at", str(i)), between(2.5, 9, name, "far", str(i)), block.scale[2] / 2)
        block.rotation_euler[2] = between(0, 3, name, "yaw", str(i))
        block.data.materials.append(paint)


def poses(name, motion, height):
    """Place and yaw of the subject, place of the camera and where it looks, for every frame."""
    way = 1 if number(name, "way") < 0.5 else -1
    yaw = way * math.radians(between(-8, 8, name, "yaw") + FACING[motion]) + (math.pi if number(name, "back") < 0.5 else 0)
    away = between(1.7, 2.3, name, "distance")
    ahead = Vector((math.cos(yaw), math.sin(yaw), 0))
    if motion == "towards" and ahead.y > 0:
        yaw, ahead = yaw + math.pi, -ahead
    rows = []
    for j in range(FRAMES):
        t = j / (FRAMES - 1) - 0.5
        shake = Vector((0.02 * math.sin(5 * t + 1), 0.015 * math.sin(7 * t), 0.012 * math.sin(6 * t + 2)))
        at, spin, eye = Vector((0, 0, 0)), 0.0, Vector((0, -away, height * 0.7 + between(0.05, 0.35, name, "eye")))
        if motion == "across":
            at = ahead * 1.0 * t
        elif motion == "turn":
            at, spin = ahead * 0.35 * t, way * math.radians(32) * t
        elif motion == "towards":
            at = ahead * 0.6 * t
        elif motion == "along":
            at = ahead * 1.0 * t
            eye = eye + at
        else:
            eye = eye + Vector((0.55 * t * way, 0.1 * t, 0.05 * t))
        look = at + Vector((0, 0, height * 0.5))
        rows.append((at, yaw + spin, eye + shake, look + shake * 0.3))
    return rows


def settings(card, samples):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    chosen = bpy.context.preferences.addons["cycles"].preferences
    chosen.compute_device_type = "OPTIX"
    chosen.get_devices()
    cards = [d for d in chosen.devices if d.type == "OPTIX"]
    for d in chosen.devices:
        d.use = d.type == "OPTIX" and cards.index(d) == card
    scene.cycles.device = "GPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPTIX"
    scene.render.use_persistent_data = True
    scene.render.resolution_x, scene.render.resolution_y = SIZE
    scene.view_settings.view_transform = "Standard"
    layer = bpy.context.view_layer
    layer.use_pass_z = layer.use_pass_object_index = True
    return scene


def shoot(scene, path, truth=None):
    """Render to path. truth also stores depth and the cover of the subject."""
    scene.use_nodes = truth is not None
    if truth is not None:
        tree = scene.node_tree
        tree.nodes.clear()
        source, sink = tree.nodes.new("CompositorNodeRLayers"), tree.nodes.new("CompositorNodeOutputFile")
        tree.links.new(source.outputs["Image"], tree.nodes.new("CompositorNodeComposite").inputs["Image"])
        sink.base_path, sink.format.file_format, sink.format.color_depth = str(truth.parent), "OPEN_EXR", "32"
        sink.file_slots.clear()
        for name, output in (("z", "Depth"), ("id", "IndexOB")):
            sink.file_slots.new(f"{truth.name}-{name}-")
            tree.links.new(source.outputs[output], sink.inputs[-1])
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def exr(path):
    image = bpy.data.images.load(str(path))
    image.colorspace_settings.name = "Non-Color"
    v = np.array(image.pixels[:], dtype="f").reshape(image.size[1], image.size[0], -1)[::-1, :, 0].copy()
    bpy.data.images.remove(image)
    return v


def clip(args, name):
    label, motion = name.split(":")
    out = args.out / f"{label}-{motion}"
    motion, _, limbs = motion.partition("+")
    if (out / "camera.json").exists():
        return
    (out / "input").mkdir(parents=True, exist_ok=True)
    (out / "lens").mkdir(exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.preferences.addon_enable(module="cycles")
    scene = settings(args.card, args.samples)
    subject, height = load_object(args.objects / label)
    scenery(args.scenery, label)
    camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera.data.lens, camera.data.sensor_width = 36.0 * between(1.05, 1.35, name, "zoom"), 36.0
    focal = camera.data.lens / 36.0 * SIZE[0]
    todo, log = range(FRAMES) if args.frames is None else args.frames, []
    places = poses(name, motion, height)
    gait = Gait(subject, height, name) if limbs else None

    def stand(j):
        at, yaw, eye, look = places[j]
        if gait:
            gait.pose(j)
        subject.matrix_world = Matrix.Translation(at) @ Euler((0, 0, yaw)).to_matrix().to_4x4()
        camera.matrix_world = Matrix.Translation(eye) @ (look - eye).to_track_quat("-Z", "Y").to_matrix().to_4x4()
        bpy.context.view_layer.update()

    for j in todo:
        stand(j)
        shoot(scene, out / f"input/{j:05}.png", out / f"part{j:02}")
        depth, cover = (exr(next(out.glob(f"part{j:02}-{n}-*.exr"))) for n in ("z", "id"))
        np.savez_compressed(out / f"truth-{j:02}.npz", disparity=(1 / np.clip(depth, 0.05, 1e4)).astype("f"), subject=cover > 0.5)
        for f in out.glob(f"part{j:02}-*.exr"):
            f.unlink()
        solid = 1 / depth[cover > 0.5]
        log.append(dict(frame=j, subject=float(solid.mean()), pose=[list(r) for r in camera.matrix_world.inverted() @ subject.matrix_world]))
    # Scenery at zero is the median of what the camera sees behind the subject. The aperture blurs it by BLUR
    # when the subject is in focus, both read in the middle of the clip.
    with np.load(out / f"truth-{todo[len(todo) // 2]:02}.npz") as z:
        far, near = float(np.median(z["disparity"][~z["subject"]])), float(z["disparity"][z["subject"]].mean())
    aperture = BLUR / (focal * (near - far))
    camera.data.dof.use_dof, camera.data.dof.aperture_fstop = True, camera.data.lens * 0.0005 / aperture
    scene.cycles.samples = args.lens_samples
    for j in LENS_FRAMES if args.frames is None else todo:
        stand(j)
        with np.load(out / f"truth-{j:02}.npz") as z:
            at = z["disparity"][z["subject"]]
        for n, disparity in dict(mean=at.mean(), front=np.quantile(at, 0.85), far=far).items():
            camera.data.dof.focus_distance = float(1 / max(disparity, 1e-4))
            shoot(scene, out / f"lens/{j:02}-{n}.png")
    (out / "camera.json").write_text(json.dumps(dict(focal=focal, far=far, aperture=aperture, motion=motion, frames=log)))


if __name__ == "__main__":
    c = argparse.ArgumentParser()
    c.add_argument("clips", nargs="+")
    c.add_argument("--objects", type=Path, required=True)
    c.add_argument("--scenery", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--card", type=int, default=0)
    c.add_argument("--samples", type=int, default=96)
    c.add_argument("--lens-samples", type=int, default=384)
    c.add_argument("--frames", type=int, nargs="+")
    options = c.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    for item in options.clips:
        clip(options, item)
        print("finished", item, flush=True)
