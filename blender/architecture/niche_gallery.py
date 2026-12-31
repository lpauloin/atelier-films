"""niche_gallery.py (run by atelier/themes/niche_gallery.py inside Blender): the friends' dovecote. A tuff rock face in real relief (carved niches), portraits at the back of the niches,
tracking shot along the rock face by lamplight, then the camera enters the last niche until the photo fills the frame.
Usage: blender -b -P niche_gallery.py -- prepared_dir out_dir frames width height [test frames separated by commas, or first-last]
prepared_dir holds scene.json, with the keys niches: [{x, w, z0, z1, f (photo file)}], end: the last niche, DEPTH (depth of the niches), ZC (camera height), PPM (pixels per meter), HM, LM (height and length of the rock face, meters),
and the files relief.npy (height map of the rock face), rock_face.jpg, grain.png and the photos."""

import bpy, sys, os, math, json, numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../lib")
from bl_setup import script_args, metal_devices, every_device

a = script_args()
SRC, OUT, NF, W, H = a[0], a[1], int(a[2]), int(a[3]), int(a[4])
FRAME_RANGE = [int(x) for x in a[5].split("-")] if len(a) > 5 and "-" in a[5] else None
TRIAL = [int(x) for x in a[5].split(",")] if len(a) > 5 and not FRAME_RANGE else None
S = json.load(open(SRC + "/scene.json"))
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
try:
    pr = metal_devices(every_device)
    sc.cycles.device = "GPU"
except Exception as e:
    print("no GPU:", e)
sc.cycles.samples = 28
sc.render.use_persistent_data = True
sc.cycles.adaptive_threshold = 0.04
sc.cycles.use_denoising = True
sc.cycles.max_bounces = 4
sc.cycles.use_adaptive_sampling = True
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage, sc.render.fps = W, H, 100, 30
sc.frame_start, sc.frame_end = 1, NF
sc.render.image_settings.file_format = "JPEG"
sc.render.image_settings.quality = 95
sc.view_settings.view_transform = "Standard"
sc.view_settings.look = "None"
w = bpy.data.worlds.new("w")
sc.world = w
w.use_nodes = True
bg = next(n for n in w.node_tree.nodes if n.type == "BACKGROUND")
bg.inputs[0].default_value = (0.10, 0.075, 0.05, 1)
bg.inputs[1].default_value = 0.035


def mat_photo(name, img, emission):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    t = nt.nodes.new("ShaderNodeTexImage")
    t.image = bpy.data.images.load(img)
    t.extension = "EXTEND"
    e = nt.nodes.new("ShaderNodeEmission")
    e.inputs[1].default_value = emission
    nt.links.new(t.outputs[0], e.inputs[0])
    if emission >= 1:
        nt.links.new(e.outputs[0], o.inputs[0])
    else:
        d = nt.nodes.new("ShaderNodeBsdfDiffuse")
        nt.links.new(t.outputs[0], d.inputs[0])
        ad = nt.nodes.new("ShaderNodeAddShader")
        nt.links.new(e.outputs[0], ad.inputs[0])
        nt.links.new(d.outputs[0], ad.inputs[1])
        nt.links.new(ad.outputs[0], o.inputs[0])
    return m


def plane(name, x0, x1, z0, z1, y, m):
    me = bpy.data.meshes.new(name)
    me.from_pydata([(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)], [], [(0, 1, 2, 3)])
    uv = me.uv_layers.new()
    for i, c in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
        uv.data[i].uv = c
    me.materials.append(m)
    ob = bpy.data.objects.new(name, me)
    sc.collection.objects.link(ob)
    return ob


# the rock face: a grid displaced by the height map
rel = np.load(SRC + "/relief.npy")
nz, nx = rel.shape
PPM, HM, LM = S["PPM"], S["HM"], S["LM"]
xs = np.arange(nx, dtype=np.float32) / PPM
zs = HM - np.arange(nz, dtype=np.float32) / PPM
X, Z = np.meshgrid(xs, zs)
V = np.stack([X, rel, Z], -1).reshape(-1, 3)
idx = np.arange(nz * nx, dtype=np.int32).reshape(nz, nx)
F = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
me = bpy.data.meshes.new("rock_face")
me.vertices.add(len(V))
me.vertices.foreach_set("co", V.ravel())
me.loops.add(len(F) * 4)
me.loops.foreach_set("vertex_index", F.ravel())
me.polygons.add(len(F))
me.polygons.foreach_set("loop_start", np.arange(0, len(F) * 4, 4, dtype=np.int32))
me.polygons.foreach_set("loop_total", np.full(len(F), 4, dtype=np.int32))
me.update()
me.validate()
uvl = me.uv_layers.new()
UV = np.stack([X / (xs[-1]), Z / HM], -1).reshape(-1, 2)
uvl.data.foreach_set("uv", UV[F.ravel()].ravel())
me.polygons.foreach_set("use_smooth", np.ones(len(F), dtype=bool))
m = bpy.data.materials.new("tuff")
m.use_nodes = True
nt = m.node_tree
bs = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
t = nt.nodes.new("ShaderNodeTexImage")
t.image = bpy.data.images.load(SRC + "/rock_face.jpg")
nt.links.new(t.outputs[0], bs.inputs["Base Color"])
bs.inputs["Roughness"].default_value = 0.95
nz_ = nt.nodes.new("ShaderNodeTexImage")
nz_.image = bpy.data.images.load(SRC + "/grain.png")
nz_.image.colorspace_settings.name = "Non-Color"
bp = nt.nodes.new("ShaderNodeBump")
bp.inputs["Strength"].default_value = 0.55
bp.inputs["Distance"].default_value = 0.012
nt.links.new(nz_.outputs[0], bp.inputs["Height"])
nt.links.new(bp.outputs[0], bs.inputs["Normal"])
me.materials.append(m)
ob = bpy.data.objects.new("rock_face", me)
sc.collection.objects.link(ob)
# the ground
ms = bpy.data.materials.new("ground")
ms.use_nodes = True
b2 = next(n for n in ms.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
b2.inputs["Base Color"].default_value = (0.42, 0.32, 0.22, 1)
b2.inputs["Roughness"].default_value = 1.0
me2 = bpy.data.meshes.new("ground")
me2.from_pydata([(-3, -9, 0), (LM + 3, -9, 0), (LM + 3, 0.6, 0), (-3, 0.6, 0)], [], [(0, 1, 2, 3)])
me2.materials.append(ms)
sc.collection.objects.link(bpy.data.objects.new("ground", me2))
# the photos at the back of the niches
for i, c in enumerate(S["niches"]):
    plane(f"ph{i}", c["x"] - c["w"] / 2, c["x"] + c["w"] / 2, c["z0"], c["z1"], S["DEPTH"] - 0.035, mat_photo(f"m{i}", SRC + "/" + c["f"], 0.50))
c = S["end"]
plane("end", c["x"] - c["w"] / 2, c["x"] + c["w"] / 2, c["z0"], c["z1"], S["DEPTH"] - 0.035, mat_photo("mf", SRC + "/" + c["f"], 1.0))
# camera and lamp
cam = bpy.data.cameras.new("c")
cam.lens = 28
cam.sensor_width = 36
cam.clip_start = 0.05
co = bpy.data.objects.new("c", cam)
sc.collection.objects.link(co)
sc.camera = co
li = bpy.data.lights.new("lamp", "POINT")
li.energy = 105
li.color = (1.0, 0.86, 0.68)
li.shadow_soft_size = 0.10
lo = bpy.data.objects.new("lamp", li)
sc.collection.objects.link(lo)
DIST = 3.3
xa = S["niches"][0]["x"] - 1.9
xb = S["end"]["x"]
DF = S["end"]["w"] / (36 / 28) - (S["DEPTH"] - 0.035)  # distance from the rock face at which the last photo exactly fills the frame
ZC = S["ZC"]
ut = 0.74  # share of the time spent travelling along the rock face


def sm(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


for f in range(1, NF + 1):
    u = (f - 1) / (NF - 1)
    a = min(1.0, u / ut)
    k = 0.12 * sm(a / 0.12) + (a - 0.12) / 0.76 * 0.76 if a > 0.12 else 0.12 * (a / 0.12) ** 2  # starts gently then runs at constant speed
    k = min(1.0, max(0.0, k))
    end = sm((a - 0.86) / 0.14)  # slows down on arriving in front of the large niche
    x = xa + (xb - xa) * (k * (1 - 0.0) if a < 0.86 else (k + (1 - k) * end))
    e = sm((u - ut) / (1 - ut - 0.04))  # entering the last niche
    y = -(DIST + (DF - DIST) * e)
    yaw = math.radians(-9) * (1 - sm((a - 0.80) / 0.20))  # looks slightly ahead, then straight on
    z = ZC + 0.05 * math.sin(u * 14.0) * (1 - e)
    co.location = (x, y, z)
    co.rotation_euler = (math.radians(90), 0, yaw)
    lo.location = (x + 0.75 * (1 - e) + 0.10 * math.sin(u * 23.0), -1.25 * (1 - e) + (y + 0.5) * e, z + 0.45 + 0.06 * math.sin(u * 31.0 + 1))
    li.energy = (105 + 9 * math.sin(u * 57.0) + 6 * math.sin(u * 131.0)) * (1 + 0.3 * e)
    co.keyframe_insert("location", frame=f)
    co.keyframe_insert("rotation_euler", frame=f)
    lo.keyframe_insert("location", frame=f)
    li.keyframe_insert("energy", frame=f)
for ob_ in (co, lo, li):
    ad = ob_.animation_data
    if ad and ad.action:
        try:
            for fc in ad.action.fcurves:
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"
        except Exception:
            pass
if TRIAL:
    for f in TRIAL:
        sc.frame_set(f)
        sc.render.filepath = f"{OUT}/{f:04d}.jpg"
        bpy.ops.render.render(write_still=True)
else:
    if FRAME_RANGE:
        sc.frame_start, sc.frame_end = FRAME_RANGE
    sc.render.filepath = OUT + "/"
    bpy.ops.render.render(animation=True)
