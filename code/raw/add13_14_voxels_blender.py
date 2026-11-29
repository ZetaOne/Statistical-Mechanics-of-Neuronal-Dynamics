"""Headless Blender voxel renderer shared by additions 13 (DP cluster) and 14 (3-D Ising FK clusters).

Input: an .npz with
    pts  (N, 3) integer voxel coordinates (x, y, z), z is drawn upwards
    rgb  (N, 3) colours in 0..1
    box  (3,)   optional extent of a wire frame to draw around the data (0 = none)
    view (2,)   optional camera azimuth / elevation in degrees
Output: a PNG.
Run:  ~/.local/bin/blender -b --python add13_14_voxels_blender.py -- in.npz out.png [width height samples]
"""
import sys
import math
import numpy as np
import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
src, out = argv[0], argv[1]
W = int(argv[2]) if len(argv) > 2 else 1400
H = int(argv[3]) if len(argv) > 3 else 1000
SPP = int(argv[4]) if len(argv) > 4 else 48
d = np.load(src)
pts = d["pts"].astype(float)
rgb = d["rgb"].astype(float)
box = d["box"] if "box" in d.files else np.zeros(3)
az, el = (d["view"] if "view" in d.files else (35.0, 22.0))
size = float(d["vox"]) if "vox" in d.files else 0.9

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

# ---- voxel mesh: one cube per voxel, faces between two occupied voxels are dropped
occ = set(map(tuple, pts.astype(int)))
corner = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float) - 0.5
faces_l = {(-1, 0, 0): (0, 4, 7, 3), (1, 0, 0): (1, 2, 6, 5), (0, -1, 0): (0, 1, 5, 4), (0, 1, 0): (3, 7, 6, 2),
           (0, 0, -1): (0, 3, 2, 1), (0, 0, 1): (4, 5, 6, 7)}
verts, faces, fcol = [], [], []
nv = 0
for p, c in zip(pts, rgb):
    pi = tuple(p.astype(int))
    vis = [f for n, f in faces_l.items() if (pi[0] + n[0], pi[1] + n[1], pi[2] + n[2]) not in occ or size < 0.999]
    if not vis:
        continue
    verts.extend(p + corner * size)
    for f in vis:
        faces.append(tuple(nv + i for i in f)); fcol.append(c)
    nv += 8
me = bpy.data.meshes.new("vox")
me.from_pydata([tuple(v) for v in verts], [], faces)
me.update()
attr = me.color_attributes.new("col", "FLOAT_COLOR", "CORNER")
cols = np.repeat(np.array([list(c) + [1.0] for c in fcol]), 4, axis=0)
attr.data.foreach_set("color", cols.ravel())
ob = bpy.data.objects.new("vox", me)
scene.collection.objects.link(ob)
mat = bpy.data.materials.new("voxmat"); mat.use_nodes = True
nt = mat.node_tree
bsdf = nt.nodes["Principled BSDF"]
an = nt.nodes.new("ShaderNodeVertexColor"); an.layer_name = "col"
nt.links.new(an.outputs["Color"], bsdf.inputs["Base Color"])
bsdf.inputs["Roughness"].default_value = 0.55
me.materials.append(mat)

# ---- optional wire box
if np.any(box > 0):
    bx = np.array(box, float)
    c8 = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]) * bx - 0.5
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    bm = bpy.data.meshes.new("box"); bm.from_pydata([tuple(v) for v in c8], edges, []); bm.update()
    bo = bpy.data.objects.new("box", bm); scene.collection.objects.link(bo)
    mod = bo.modifiers.new("w", "SKIN")
    for v in bm.skin_vertices[0].data:
        v.radius = (0.12 * max(bx) / 48, 0.12 * max(bx) / 48)
    bmat = bpy.data.materials.new("boxmat"); bmat.use_nodes = True
    bmat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.25, 0.27, 0.3, 1)
    bm.materials.append(bmat)

# ---- camera framing the data
lo, hi = pts.min(0), pts.max(0)
if np.any(box > 0):
    lo, hi = np.minimum(lo, 0), np.maximum(hi, box)
ctr = 0.5 * (lo + hi); rad = 0.5 * np.linalg.norm(hi - lo)
cam_d = bpy.data.cameras.new("cam"); cam_d.lens = 50
cam = bpy.data.objects.new("cam", cam_d); scene.collection.objects.link(cam); scene.camera = cam
a, e = math.radians(az), math.radians(el)
dist = rad / math.tan(math.radians(39.6 / 2) * min(1.0, W / H)) * 1.22
pos = ctr + dist * np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
cam.location = pos
dvec = ctr - pos
cam.rotation_euler = (math.atan2(math.hypot(dvec[0], dvec[1]), -dvec[2]), 0, math.atan2(dvec[1], dvec[0]) - math.pi / 2)
cam_d.clip_end = dist * 4

# ---- lights: key sun + soft world
sun = bpy.data.lights.new("sun", "SUN"); sun.energy = 3.0; sun.angle = math.radians(8)
so = bpy.data.objects.new("sun", sun); scene.collection.objects.link(so)
so.rotation_euler = (math.radians(40), math.radians(10), math.radians(az + 40))
world = bpy.data.worlds.new("w"); scene.world = world; world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (1, 1, 1, 1)
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.9

scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = SPP
try:
    scene.cycles.use_denoising = True
except Exception:
    pass
scene.view_settings.view_transform = "Standard"
scene.render.film_transparent = False
scene.render.resolution_x, scene.render.resolution_y = W, H
scene.render.resolution_percentage = 100
scene.render.filepath = out
bpy.ops.render.render(write_still=True)
print("rendered", out, len(pts), "voxels,", len(faces), "faces")
