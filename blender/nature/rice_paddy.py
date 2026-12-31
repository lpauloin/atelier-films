"""rice_paddy.py: rice paddy at sunset whose flooded plots reflect photos; the camera rises and ends straight above, full frame, on the central plot (Vietnam film A). No scenario file.
Usage: blender -b -P rice_paddy.py -- out_dir width height start end total samples central_photo other photos…     (frames start to end, end excluded; resumes where it stopped)"""

import bpy, sys, math, random, os
from mathutils import Vector, noise

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../lib")
from bl_setup import script_args, cycles_scene, every_device
from bl_materials import node_of_type as tr

a = script_args()
OUT, W, H, D0, D1, N, SP = a[0], *map(int, a[1:7])
PH = a[7:]
os.makedirs(OUT, exist_ok=True)
sc, pr = cycles_scene(every_device)[:2]
sc.cycles.samples = SP
sc.cycles.use_denoising = True
sc.cycles.denoising_use_gpu = True
sc.cycles.max_bounces = 5
sc.render.resolution_x, sc.render.resolution_y = W, H
sc.render.use_persistent_data = True
sc.view_settings.view_transform = "Standard"
sc.render.image_settings.file_format = "JPEG"
sc.render.image_settings.quality = 94
random.seed(4)
# evening sky: gold at the horizon, blue at the zenith; this is what the planted plots reflect
w = bpy.data.worlds.new("w")
sc.world = w
w.use_nodes = True
nt = w.node_tree
bg = tr(nt.nodes, "BACKGROUND")
tc = nt.nodes.new("ShaderNodeTexCoord")
sp = nt.nodes.new("ShaderNodeSeparateXYZ")
cr = nt.nodes.new("ShaderNodeValToRGB")
nt.links.new(tc.outputs["Generated"], sp.inputs[0])
nt.links.new(sp.outputs["Z"], cr.inputs[0])
nt.links.new(cr.outputs[0], bg.inputs[0])
e = cr.color_ramp.elements
e[0].position = 0.0
e[0].color = (1.0, 0.50, 0.16, 1)
e[1].position = 0.75
e[1].color = (0.16, 0.30, 0.55, 1)
m = e.new(0.22)
m.color = (0.95, 0.62, 0.34, 1)
bg.inputs[1].default_value = 0.75


def mat(name, c1, c2, r=0.8, scale=3.0, tl=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = tr(nt.nodes, "BSDF_PRINCIPLED")
    b.inputs["Roughness"].default_value = r
    b.inputs["Specular IOR Level"].default_value = 0.2
    no = nt.nodes.new("ShaderNodeTexNoise")
    no.inputs["Scale"].default_value = scale
    no.inputs["Detail"].default_value = 6
    ge = nt.nodes.new("ShaderNodeNewGeometry")
    nt.links.new(ge.outputs["Position"], no.inputs["Vector"])
    mx = nt.nodes.new("ShaderNodeValToRGB")
    mx.color_ramp.elements[0].position = 0.35
    mx.color_ramp.elements[1].position = 0.65
    mx.color_ramp.elements[0].color = (*c1, 1)
    mx.color_ramp.elements[1].color = (*c2, 1)
    nt.links.new(no.outputs[0], mx.inputs[0])
    nt.links.new(mx.outputs[0], b.inputs["Base Color"])
    if tl:  # translucent blades: the low sun shines through them
        o = tr(nt.nodes, "OUTPUT_MATERIAL")
        t = nt.nodes.new("ShaderNodeBsdfTranslucent")
        ms = nt.nodes.new("ShaderNodeMixShader")
        ms.inputs[0].default_value = tl
        nt.links.new(mx.outputs[0], t.inputs[0])
        nt.links.new(b.outputs[0], ms.inputs[1])
        nt.links.new(t.outputs[0], ms.inputs[2])
        nt.links.new(ms.outputs[0], o.inputs[0])
    return m


soil = mat("soil", (0.12, 0.15, 0.03), (0.24, 0.22, 0.06), 0.95, 2.5)
grass = [
    mat("h%d" % i, c, d, 0.6, 1.3, 0.5)
    for i, (c, d) in enumerate((((0.20, 0.40, 0.04), (0.42, 0.52, 0.07)), ((0.32, 0.44, 0.05), (0.60, 0.54, 0.12)), ((0.15, 0.33, 0.05), (0.30, 0.46, 0.07))))
]
rice = mat("rice", (0.25, 0.56, 0.06), (0.45, 0.68, 0.10), 0.5, 0.8, 0.5)
LEAF_NODES = []
RIPPLES = []


def water(img=None):
    m = bpy.data.materials.new("water")
    m.use_nodes = True
    nt = m.node_tree
    b = tr(nt.nodes, "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value = (0.010, 0.012, 0.008, 1)
    b.inputs["Roughness"].default_value = 0.05
    im = None
    if img:
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = im = bpy.data.images.load(img)
        t.extension = "EXTEND"
        nt.links.new(t.outputs[0], b.inputs["Emission Color"])
    if img:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        nz = nt.nodes.new("ShaderNodeTexNoise")
        nz.noise_dimensions = "4D"
        nz.inputs["Scale"].default_value = 9.0
        nz.inputs["Detail"].default_value = 2
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (0.8, 2.6, 1)
        s1 = nt.nodes.new("ShaderNodeVectorMath")
        s1.operation = "SUBTRACT"
        s1.inputs[1].default_value = (0.5, 0.5, 0.5)
        s2 = nt.nodes.new("ShaderNodeVectorMath")
        s2.operation = "SCALE"
        s2.inputs["Scale"].default_value = 0.030
        s3 = nt.nodes.new("ShaderNodeVectorMath")
        s3.operation = "ADD"
        nt.links.new(tc.outputs["UV"], mp.inputs[0])
        nt.links.new(mp.outputs[0], nz.inputs["Vector"])
        nt.links.new(nz.outputs["Color"], s1.inputs[0])
        nt.links.new(s1.outputs[0], s2.inputs[0])
        nt.links.new(tc.outputs["UV"], s3.inputs[0])
        nt.links.new(s2.outputs[0], s3.inputs[1])
        nt.links.new(s3.outputs[0], t.inputs[0])
        RIPPLES.append((nz, s2))
        b["ripple"] = len(RIPPLES) - 1
    if img:
        b.inputs["Emission Strength"].default_value = 0.92
        b.inputs["Specular IOR Level"].default_value = 0.30
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = 5.0
    n.inputs["Detail"].default_value = 3
    n.noise_dimensions = "4D"
    ge = nt.nodes.new("ShaderNodeNewGeometry")
    nt.links.new(ge.outputs["Position"], n.inputs["Vector"])
    bu = nt.nodes.new("ShaderNodeBump")
    bu.inputs["Strength"].default_value = 0.06
    nt.links.new(n.outputs[0], bu.inputs["Height"])
    nt.links.new(bu.outputs[0], b.inputs["Normal"])
    LEAF_NODES.append((n, b, bu))
    return m, im, b


def tufts(name, m, n, rx, ry, h0, h1, width=0.008):
    v, f = [], []
    for _ in range(n):
        X, Y = random.uniform(-rx, rx), random.uniform(-ry, ry)
        k0 = random.uniform(0.7, 1.2)
        for k in range(8):
            an = random.uniform(0, 6.28)
            h = random.uniform(h0, h1) * k0
            p = random.uniform(0.015, 0.06) * h / 0.15
            x, y = math.cos(an), math.sin(an)
            i = len(v)
            e = width
            v += [
                (X - y * e, Y + x * e, 0),
                (X + y * e, Y - x * e, 0),
                (X + x * p * 0.5 + y * e, Y + y * p * 0.5 - x * e, h * 0.7),
                (X + x * p * 0.5 - y * e, Y + y * p * 0.5 + x * e, h * 0.7),
                (X + x * p * 1.7, Y + y * p * 1.7, h),
            ]
            f += [(i, i + 1, i + 2, i + 3), (i + 3, i + 2, i + 4)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(v, [], f)
    me.materials.append(m)
    return me


T = [tufts("t%d" % i, grass[i % 3], 44, 0.14, 0.14, 0.035, 0.105, 0.0045) for i in range(9)]
R = [tufts("r%d" % i, rice, 1, 0.012, 0.012, 0.14, 0.24, 0.010) for i in range(6)]
HA = [tufts("g%d" % i, grass[i % 3], 7, 0.11, 0.11, 0.12, 0.22, 0.0055) for i in range(4)]


def place(me, x, y, z, s=1.0, r=None):
    o = bpy.data.objects.new("x", me)
    o.location = (x, y, z)
    o.rotation_euler = (0, 0, random.uniform(0, 6.28) if r is None else r)
    o.scale = (s, s, s)
    sc.collection.objects.link(o)


C, L = 7, 7
pw, ph = 3.2, 1.8
jx, jy = 0.42, 0.42
ci, cj = 3, 3
PX, PY = pw + jx, ph + jy
k = 1


def border(i, j, x, y):
    """deforms the grid: curved bunds; the central plot stays straight"""
    cx, cy = (ci + 0.5) * PX, (cj + 0.5) * PY
    d = max(abs(x - cx) / (pw * 0.62), abs(y - cy) / (ph * 0.66))
    q = min(1.0, max(0.0, d - 1.0) / 0.9)
    v = Vector((x * 0.22, y * 0.30, 3.0))
    return x + q * 0.75 * noise.noise(v), y + q * (0.95 * noise.noise(v + Vector((9, 4, 0))) + 0.38 * math.sin(x * 0.33 + 1.0))


ground = bpy.data.meshes.new("s")
n = 150
V = []
F = []
for j in range(n + 1):
    for i in range(n + 1):
        V.append((-14 + i * (C * PX + 28) / n, -14 + j * (L * PY + 40) / n, -0.085 + 0.03 * noise.noise(Vector((i * 0.3, j * 0.3, 0)))))
F = [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i) for j in range(n) for i in range(n)]
ground.from_pydata(V, [], F)
ground.materials.append(soil)
sc.collection.objects.link(bpy.data.objects.new("s", ground))
CENTRE = None
for j in range(L):
    for i in range(C):
        ce = (i, j) == (ci, cj)
        planted = not ce and (i * 3 + j * 5) % 4 == 1 or i in (0, C - 1) and (i + j) % 2 == 0
        x0, y0 = i * PX + jx / 2, j * PY + jy / 2
        n = 24
        V, U = [], []
        for v_ in range(n + 1):
            for u in range(n + 1):
                x, y = border(i, j, x0 + pw * u / n, y0 + ph * v_ / n)
                V.append((x, y, -0.03))
                U.append((u / n, v_ / n))
        F = [(v_ * (n + 1) + u, v_ * (n + 1) + u + 1, (v_ + 1) * (n + 1) + u + 1, (v_ + 1) * (n + 1) + u) for v_ in range(n) for u in range(n)]
        me = bpy.data.meshes.new("p")
        me.from_pydata(V, [], F)
        if planted:
            m, im, b = water()
        else:
            img = PH[0] if ce else PH[1 + (k - 1) % (len(PH) - 1)]
            k += 0 if ce else 1
            m, im, b = water(img)
            uv = me.uv_layers.new()
            r = (im.size[0] / im.size[1]) / (pw / ph)
            [
                setattr(uv.data[l.index], "uv", ((U[l.vertex_index][0] - 0.5) * min(1, 1 / r) + 0.5, (U[l.vertex_index][1] - 0.5) * min(1, r) + 0.5))
                for l in me.loops
            ]
        if ce:
            CENTRE = b
        me.materials.append(m)
        sc.collection.objects.link(bpy.data.objects.new("p", me))
        if planted:
            for v_ in range(13):
                for u in range(24):
                    x, y = border(i, j, x0 + pw * (u + 0.5) / 24, y0 + ph * (v_ + 0.5) / 13)
                    place(random.choice(R), x + random.uniform(-0.015, 0.015), y + random.uniform(-0.015, 0.015), -0.04, random.uniform(0.8, 1.15))


def dyke(i, j, x, y, ha):
    x, y = border(i, j, x, y)
    c = noise.noise(Vector((x * 0.8, y * 0.8, 5)))
    place(random.choice(T), x, y, -0.05, random.uniform(0.75, 1.15) * (1 + 0.35 * c))
    if random.random() < ha:
        place(random.choice(HA), x, y, -0.05, random.uniform(0.6, 1.1))


# bunds: grassy ridge of earth, higher at the water's edge
for j in range(-2, L + 6):
    for s in range(int((C * PX + 10) / 0.125)):
        for d in (-0.13, 0.0, 0.13):
            x = -5 + s * 0.125 + random.uniform(-0.05, 0.05)
            dyke(0, 0, x, j * PY + d + random.uniform(-0.03, 0.03), 0.04 if 0 <= j <= L else 0.10)
for i in range(C + 1):
    for s in range(int(L * PY / 0.125)):
        for d in (-0.13, 0.0, 0.13):
            dyke(0, 0, i * PX + d + random.uniform(-0.03, 0.03), s * 0.125 + random.uniform(-0.05, 0.05), 0.04)
so = bpy.data.lights.new("s", "SUN")
so.energy = 7.5
so.color = (1.0, 0.74, 0.42)
so.angle = 0.03
o = bpy.data.objects.new("s", so)
o.rotation_euler = (math.radians(66), 0, math.radians(-128))
sc.collection.objects.link(o)
ca = bpy.data.cameras.new("c")
ca.lens = 30
co = bpy.data.objects.new("c", ca)
sc.collection.objects.link(co)
sc.camera = co
target = Vector(((ci + 0.5) * PX, (cj + 0.5) * PY, -0.03))
end_distance = pw * 0.93 * 30 / 36  # at this distance the plot slightly overflows the screen
li = lambda u: u * u * u * (u * (u * 6 - 15) + 10)
for f in range(D0, min(D1, N)):
    ch = f"{OUT}/{f:04d}.jpg"
    if os.path.exists(ch) and os.path.getsize(ch) > 9000:
        continue
    u = f / (N - 1)
    s = li(min(1.0, u / 0.93)) * 0.94 + 0.06 * u
    s = min(1.0, s / (0.94 + 0.06))
    tan = math.radians(60) * (1 - s) ** 0.85 if s < 1 else 0.0
    yaw = math.radians(-24) * (1 - s) ** 1.2
    dist = end_distance * (4.6 / end_distance) ** ((1 - s) ** 0.8) * (1 + 0.75 * math.sin(math.pi * s) ** 2)
    aim = target + Vector((-1.8, -2.3, 0.1)) * (1 - s) ** 1.3
    dr = Vector((math.sin(tan) * math.sin(yaw), -math.sin(tan) * math.cos(yaw), math.cos(tan)))
    co.location = aim + dr * dist
    co.rotation_euler = (tan, 0, yaw)
    for no, b, bu in LEAF_NODES:
        no.inputs["W"].default_value = f / 30 * 0.45
    for nz, s2 in RIPPLES:
        nz.inputs["W"].default_value = f / 30 * 0.5
    q = li(max(0.0, (s - 0.55) / 0.45))
    CENTRE.inputs["Emission Strength"].default_value = 0.92 + 0.08 * q
    CENTRE.inputs["Specular IOR Level"].default_value = 0.30 * (1 - q)
    RIPPLES[CENTRE["ripple"]][1].inputs["Scale"].default_value = 0.030 * (1 - q)
    bpy.context.view_layer.update()
    sc.render.filepath = ch
    bpy.ops.render.render(write_still=True)
