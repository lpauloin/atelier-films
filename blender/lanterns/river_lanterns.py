"""river_lanterns.py: fifteen lanterns on the river: the camera pulls back, each person enters the frame in turn, and at the end everyone is there (Vietnam film A). No scenario file.
Usage: blender -b -P river_lanterns.py -- out_dir width height start end total samples sky.png portrait…     sky.png: night picture, horizon at 2/3 of its height"""

import bpy, sys, math, random, os
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../lib")
from bl_setup import script_args, cycles_scene, every_device
from bl_materials import node_of_type as tr

a = script_args()
OUT, W, H, D0, D1, N, SP = a[0], *map(int, a[1:7])
SKY = a[7]
PH = a[8:]
os.makedirs(OUT, exist_ok=True)
sc, pr = cycles_scene(every_device)[:2]
sc.cycles.samples = SP
sc.cycles.use_denoising = True
sc.cycles.denoising_use_gpu = True
sc.cycles.max_bounces = 4
sc.cycles.sample_clamp_indirect = 4
sc.render.resolution_x, sc.render.resolution_y = W, H
sc.render.use_persistent_data = True
sc.view_settings.view_transform = "Standard"
sc.render.image_settings.file_format = "JPEG"
sc.render.image_settings.quality = 94
random.seed(8)
w = bpy.data.worlds.new("w")
sc.world = w
w.use_nodes = True
bg = tr(w.node_tree.nodes, "BACKGROUND")
bg.inputs[0].default_value = (0.010, 0.018, 0.045, 1)
bg.inputs[1].default_value = 0.6


def paper_stock(name, img=None, strength=1.0):
    """rice paper lit from inside: fibers, lighter at the bottom; or a photo laid on this paper"""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    e = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(e.outputs[0], o.inputs[0])
    tc = nt.nodes.new("ShaderNodeTexCoord")
    no = nt.nodes.new("ShaderNodeTexNoise")
    no.inputs["Scale"].default_value = 38 if not img else 60
    no.inputs["Detail"].default_value = 8
    no.inputs["Distortion"].default_value = 0.35
    nt.links.new(tc.outputs["UV"], no.inputs["Vector"])
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = 0.3
    mr.inputs["From Max"].default_value = 0.7
    mr.inputs["To Min"].default_value = 0.80 if not img else 0.96
    mr.inputs["To Max"].default_value = 1.10 if not img else 1.03
    nt.links.new(no.outputs[0], mr.inputs["Value"])
    nt.links.new(mr.outputs[0], e.inputs[1])
    if img:
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = bpy.data.images.load(img)
        t.extension = "EXTEND"
        nt.links.new(tc.outputs["UV"], t.inputs[0])
        nt.links.new(t.outputs[0], e.inputs[0])
    else:
        sp = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(tc.outputs["UV"], sp.inputs[0])
        cr = nt.nodes.new("ShaderNodeValToRGB")
        nt.links.new(sp.outputs["Y"], cr.inputs[0])
        q = cr.color_ramp.elements
        q[0].color = (0.95 * strength, 0.42 * strength, 0.085 * strength, 1)
        q[1].color = (0.55 * strength, 0.13 * strength, 0.018 * strength, 1)
        q.new(0.28).color = (1.0 * strength, 0.56 * strength, 0.16 * strength, 1)
        nt.links.new(cr.outputs[0], e.inputs[0])
    return m


wood = bpy.data.materials.new("wood")
wood.use_nodes = True
b = tr(wood.node_tree.nodes, "BSDF_PRINCIPLED")
b.inputs["Base Color"].default_value = (0.13, 0.035, 0.014, 1)
b.inputs["Roughness"].default_value = 0.35
PAP = paper_stock("paper")
PAL = [paper_stock("p%d" % i, None, f) for i, f in enumerate((1.1, 0.85, 0.65))]


def obj(v, faces, m, uv=None, p=None):
    me = bpy.data.meshes.new("m")
    me.from_pydata(v, [], faces)
    me.materials.append(m)
    if uv:
        l = me.uv_layers.new()
        [setattr(l.data[i], "uv", uv[i % len(uv)]) for i in range(len(me.loops))]
    o = bpy.data.objects.new("o", me)
    sc.collection.objects.link(o)
    o.parent = p
    return o


def box(x0, x1, y0, y1, z0, z1, m, p):
    return obj(
        [(x, y, z) for z in (z0, z1) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))],
        [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)],
        m,
        None,
        p,
    )


UV = [(0, 0), (1, 0), (1, 1), (0, 1)]
LAN = []


def lantern(x, y, img=None, s=1.0, heading=0.0):
    p = bpy.data.objects.new("l", None)
    sc.collection.objects.link(p)
    p.scale = (s,) * 3
    LAN.append((p, x, y, heading, random.uniform(0, 6), random.uniform(0.85, 1.2)))
    l, z0, z1 = 0.46, 0.11, 1.03
    e = 0.024
    if img:
        obj([(-l, -l, z0), (l, -l, z0), (l, -l, z1), (-l, -l, z1)], [(0, 1, 2, 3)], paper_stock("ph", img), UV, p)
        for v in (
            [(l, -l, z0), (l, l, z0), (l, l, z1), (l, -l, z1)],
            [(-l, l, z0), (-l, -l, z0), (-l, -l, z1), (-l, l, z1)],
            [(l, l, z0), (-l, l, z0), (-l, l, z1), (l, l, z1)],
        ):
            obj(v, [(0, 1, 2, 3)], PAP, UV, p)
        for sx in (-1, 1):
            for sy in (-1, 1):
                box(sx * l - e, sx * l + e, sy * l - e, sy * l + e, 0, z1 + 0.07, wood, p)
        for z in (z0 - 0.015, z1 + 0.01):
            for sy in (-1, 1):
                box(-l, l, sy * l - e, sy * l + e, z - e, z + e, wood, p)
                box(sy * l - e, sy * l + e, -l, l, z - e, z + e, wood, p)
        box(-l * 1.3, l * 1.3, -l * 1.3, l * 1.3, -0.05, 0.03, wood, p)
        li = bpy.data.lights.new("p", "POINT")
        li.energy = 9
        li.color = (1, 0.50, 0.18)
        li.shadow_soft_size = 0.25
        q = bpy.data.objects.new("p", li)
        q.location = (0, -l - 0.30, 0.22)
        q.parent = p
        q.visible_glossy = False
        sc.collection.objects.link(q)
    else:
        m = random.choice(PAL)
        v = [
            (-0.3, -0.3, 0.02),
            (0.3, -0.3, 0.02),
            (0.3, 0.3, 0.02),
            (-0.3, 0.3, 0.02),
            (-0.38, -0.38, 0.62),
            (0.38, -0.38, 0.62),
            (0.38, 0.38, 0.62),
            (-0.38, 0.38, 0.62),
        ]
        obj(v, [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], m, UV, p)


# three rows, 3 at the back, 5 in the middle, 7 in front; the camera pulls back and rises above them: at the end no row hides another
R = [(x * 1.32, 0.0) for x in (0, -1, 1)] + [(x * 1.42, -4.2) for x in (0, -1, 1, -2, 2)] + [(x * 1.42, -7.8) for x in (0, -1, 1, -2, 2, -3, 3)]
for (x, y), img in zip(R, PH):
    lantern(x + random.uniform(-0.03, 0.03), y + random.uniform(-0.08, 0.08) + abs(x) * 0.06, img, 1.0, -math.atan2(x, 9.0) * 0.85)
for k in range(130):
    y = 3 + 62 * random.random() ** 1.3
    x = random.uniform(-1, 1) * (3.5 + y * 0.62)
    lantern(x, y, None, random.uniform(0.45, 0.8), random.uniform(0, 1.5))
for k in range(16):
    s = random.choice((-1, 1))
    y = random.uniform(-5, 2)
    lantern(s * random.uniform(6.2, 10.5), y, None, random.uniform(0.45, 0.65), random.uniform(0, 1.5))
# painted sky in the distance: its horizon is at the water surface, the water really reflects it
cm = bpy.data.materials.new("sky")
cm.use_nodes = True
nt = cm.node_tree
nt.nodes.clear()
o = nt.nodes.new("ShaderNodeOutputMaterial")
e = nt.nodes.new("ShaderNodeEmission")
t = nt.nodes.new("ShaderNodeTexImage")
t.image = bpy.data.images.load(SKY)
nt.links.new(t.outputs[0], e.inputs[0])
e.inputs[1].default_value = 1.7
nt.links.new(e.outputs[0], o.inputs[0])
cw = 150
ch_ = cw * t.image.size[1] / t.image.size[0]
hz = 0.325 * ch_
obj([(-cw / 2, 92, -hz), (cw / 2, 92, -hz), (cw / 2, 92, ch_ - hz), (-cw / 2, 92, ch_ - hz)], [(0, 1, 2, 3)], cm, UV)
water = bpy.data.materials.new("water")
water.use_nodes = True
nt = water.node_tree
b = tr(nt.nodes, "BSDF_PRINCIPLED")
b.inputs["Base Color"].default_value = (0.003, 0.006, 0.012, 1)
b.inputs["Roughness"].default_value = 0.06
b.inputs["Specular IOR Level"].default_value = 1.0
no = nt.nodes.new("ShaderNodeTexNoise")
no.noise_dimensions = "4D"
no.inputs["Scale"].default_value = 1.5
no.inputs["Detail"].default_value = 3
mp = nt.nodes.new("ShaderNodeMapping")
mp.inputs["Scale"].default_value = (1, 2.4, 1)
tc = nt.nodes.new("ShaderNodeTexCoord")
nt.links.new(tc.outputs["Object"], mp.inputs[0])
nt.links.new(mp.outputs[0], no.inputs["Vector"])
bu = nt.nodes.new("ShaderNodeBump")
bu.inputs["Strength"].default_value = 0.22
bu.inputs["Distance"].default_value = 0.22
nt.links.new(no.outputs[0], bu.inputs["Height"])
nt.links.new(bu.outputs[0], b.inputs["Normal"])
obj([(-120, -30, 0), (120, -30, 0), (120, 95, 0), (-120, 95, 0)], [(0, 1, 2, 3)], water)
ca = bpy.data.cameras.new("c")
ca.lens = 30
co = bpy.data.objects.new("c", ca)
sc.collection.objects.link(co)
sc.camera = co
li = lambda u: u * u * (3 - 2 * u)
for f in range(D0, min(D1, N)):
    fi = f"{OUT}/{f:04d}.jpg"
    if os.path.exists(fi) and os.path.getsize(fi) > 9000:
        continue
    T = f / 30
    u = f / (N - 1)
    s = min(1.0, max(0.0, (u - 0.02) / 0.86))
    s = 0.45 * li(s) + 0.55 * (1 - (1 - s) ** 1.6)
    no.inputs["W"].default_value = T * 0.22
    for p, x, y, heading, ph, v in LAN:
        p.location = (x + 0.03 * math.sin(T * 0.5 * v + ph), y, 0.018 * math.sin(T * 1.1 * v + ph))
        p.rotation_euler = (0.014 * math.sin(T * 0.9 * v + ph), 0.018 * math.sin(T * 0.7 * v + ph), heading + 0.035 * math.sin(T * 0.4 * v + ph))
    y = -3.55 - 11.6 * s**1.1
    z = 0.80 + 5.05 * (1 - (1 - s) ** 1.5)
    co.location = (0.06 * math.sin(T * 0.35), y, z)
    ex = math.atan2(z - 0.60, -y) * 0.80
    q = li(min(1.0, max(0.0, (s - 0.10) / 0.5)))
    pi_ = ex * (1 - q) + math.radians(25.0) * q - 0.03 * (1 - min(1.0, s / 0.15))
    aim = co.location + Vector((0, math.cos(pi_), -math.sin(pi_)))
    co.rotation_euler = (aim - co.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()
    sc.render.filepath = fi
    bpy.ops.render.render(write_still=True)
