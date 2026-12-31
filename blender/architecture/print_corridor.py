"""print_corridor.py (run by atelier/terrain/tunnel.py inside Blender): the camera rushes down a corridor of prints and stops full frame on the last one. No scenario file.
Usage: blender -b -P print_corridor.py -- textures_dir out_dir frames width height"""

import bpy, sys, math, glob, random

a = sys.argv[sys.argv.index("--") + 1 :]
TEX, OUT, NF, W, H = a[0], a[1], int(a[2]), int(a[3]), int(a[4])
random.seed(7)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
for e in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
    try:
        sc.render.engine = e
        break
    except TypeError:
        pass
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage, sc.render.fps = W, H, 100, 30
sc.frame_start, sc.frame_end = 1, NF
sc.render.image_settings.file_format = "JPEG"
sc.render.image_settings.quality = 94
sc.render.filepath = OUT + "/"
sc.view_settings.view_transform = "Standard"
try:
    sc.render.use_motion_blur = True
    sc.render.motion_blur_shutter = 0.6
except Exception:
    pass
w = bpy.data.worlds.new("w")
sc.world = w
w.use_nodes = True
bg = next(n for n in w.node_tree.nodes if n.type == "BACKGROUND")
bg.inputs[0].default_value = (0.16, 0.40, 0.78, 1)
bg.inputs[1].default_value = 1.0


def mat(name, img=None, colour=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    e = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(e.outputs[0], o.inputs[0])
    if img:
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = bpy.data.images.load(img)
        nt.links.new(t.outputs[0], e.inputs[0])
    else:
        e.inputs[0].default_value = (*colour, 1)
    return m


def card(name, lw, lh, m, pos, rot):
    me = bpy.data.meshes.new(name)
    me.from_pydata([(-lw / 2, 0, -lh / 2), (lw / 2, 0, -lh / 2), (lw / 2, 0, lh / 2), (-lw / 2, 0, lh / 2)], [], [(0, 1, 2, 3)])
    uv = me.uv_layers.new()
    for i, c in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
        uv.data[i].uv = c
    me.materials.append(m)
    o = bpy.data.objects.new(name, me)
    o.location = pos
    o.rotation_euler = rot
    sc.collection.objects.link(o)
    return o


white = mat("white", colour=(0.96, 0.96, 0.94))
F = sorted(glob.glob(TEX + "/*.jpg"))
step = 3.0
y = 9.0
for i, f in enumerate(F[:-1]):
    an = i * 2.399
    r = 2.7 + 0.5 * random.random()
    x, z = r * math.cos(an), r * math.sin(an) * 0.62
    rot = (math.radians(random.uniform(-5, 5)), math.radians(random.uniform(-9, 9)), math.radians(-x * 7))
    card(f"p{i}", 3.0, 2.0, mat(f"m{i}", f), (x, y, z), rot)
    card(f"b{i}", 3.16, 2.16, white, (x, y + 0.02, z), rot)
    y += step
yf = y + 1.5
card("end", 4.8, 2.7, mat("mf", F[-1]), (0, yf, 0), (0, 0, 0))
cf = [
    mat(f"c{k}", colour=c) for k, c in enumerate(((0.98, 0.78, 0.05), (0.02, 0.16, 0.55), (0.80, 0.04, 0.06), (0.95, 0.95, 0.95)))
]  # confetti: they make the speed visible
for k in range(420):
    an = random.uniform(0, 6.283)
    r = random.uniform(3.6, 9.0)
    s = random.uniform(0.08, 0.22)
    card(f"k{k}", s, s, cf[k % 4], (r * math.cos(an), random.uniform(2, yf - 6), r * math.sin(an)), [random.uniform(0, 3.1) for _ in range(3)])
cam = bpy.data.cameras.new("c")
cam.lens = 24
cam.sensor_width = 36
cam.clip_end = 400
co = bpy.data.objects.new("c", cam)
sc.collection.objects.link(co)
sc.camera = co
L = yf - 4.8 / 2 / (18 / 24)  # at this distance the last print exactly fills the frame
for f in range(1, NF + 1):
    u = (f - 1) / (NF - 1)
    sm = u * u * u * (u * (6 * u - 15) + 10)
    k = 0.30 * u + 0.70 * sm
    am = (1 - sm) * min(1.0, u * 6)
    co.location = (0.55 * math.sin(u * 9.0) * am, L * k, 0.30 * math.sin(u * 13.0 + 1) * am)
    co.rotation_euler = (math.radians(90 + 2.5 * math.sin(u * 11.0) * am), math.radians(7 * math.sin(u * 8.0) * am), math.radians(-3 * math.cos(u * 9.0) * am))
    co.keyframe_insert("location", frame=f)
    co.keyframe_insert("rotation_euler", frame=f)
bpy.ops.render.render(animation=True)
