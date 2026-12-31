"""savanna.py: 3D savanna at sunrise, tracking shot at grass level up to the title. No scenario file.
Usage: blender -b -P savanna.py -- W H i0 i1 out_dir [step]   (frames i0 to i1 included, one every `step`)"""

import bpy, math, random, sys, os
from mathutils import Vector, noise

a = sys.argv[sys.argv.index("--") + 1 :]
W, H, I0, I1 = map(int, a[:4])
OUT = a[4]
STEP = int(a[5]) if len(a) > 5 else 1
FOLDER = os.path.dirname(os.path.abspath(__file__))
NB = 420
random.seed(7)
bpy.ops.wm.read_factory_settings(use_empty=True)
S = bpy.context.scene
C = S.collection
S.render.resolution_x, S.render.resolution_y = W, H
S.render.fps = 30
S.frame_start, S.frame_end = 1, NB
S.view_settings.view_transform = "Standard"
HAZE = (1.0, 0.46, 0.17)
FAR = 210.0


def node(nt, t, **k):
    n = nt.nodes.new(t)
    for x, v in k.items():
        setattr(n, x, v)
    return n


def material(name, colour, trans=0.0, image=None, haze=1.0):
    """matte material + light shining through + golden haze with distance"""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    L = nt.links
    o = node(nt, "ShaderNodeOutputMaterial")
    if image:
        tx = node(nt, "ShaderNodeTexImage")
        tx.image = bpy.data.images.load(image)
        d = node(nt, "ShaderNodeEmission")
        mx = node(nt, "ShaderNodeMix", data_type="RGBA")
        mx.blend_type = "MULTIPLY"
        mx.inputs[0].default_value = 1
        L.new(tx.outputs[0], mx.inputs[6])
        mx.inputs[7].default_value = (*colour, 1)
        L.new(mx.outputs[2], d.inputs[0])
    else:
        d = node(nt, "ShaderNodeBsdfDiffuse")
        d.inputs[0].default_value = (*colour, 1)
    s = d.outputs[0]
    if trans:
        t = node(nt, "ShaderNodeBsdfTranslucent")
        t.inputs[0].default_value = (colour[0] * 2.2, colour[1] * 1.7, colour[2], 1)
        x = node(nt, "ShaderNodeMixShader")
        x.inputs[0].default_value = trans
        L.new(s, x.inputs[1])
        L.new(t.outputs[0], x.inputs[2])
        s = x.outputs[0]
    c = node(nt, "ShaderNodeCameraData")
    dv = node(nt, "ShaderNodeMath", operation="DIVIDE")
    dv.inputs[1].default_value = -FAR / haze
    ex = node(nt, "ShaderNodeMath", operation="EXPONENT")
    L.new(c.outputs["View Distance"], dv.inputs[0])
    L.new(dv.outputs[0], ex.inputs[0])
    f = node(nt, "ShaderNodeMath", operation="SUBTRACT")
    f.inputs[0].default_value = 1
    L.new(ex.outputs[0], f.inputs[1])
    em = node(nt, "ShaderNodeEmission")
    em.inputs[0].default_value = (*HAZE, 1)
    em.inputs[1].default_value = 0.92
    x = node(nt, "ShaderNodeMixShader")
    L.new(f.outputs[0], x.inputs[0])
    L.new(s, x.inputs[1])
    L.new(em.outputs[0], x.inputs[2])
    s = x.outputs[0]
    if image:
        tr = node(nt, "ShaderNodeBsdfTransparent")
        x = node(nt, "ShaderNodeMixShader")
        L.new(tx.outputs[1], x.inputs[0])
        L.new(tr.outputs[0], x.inputs[1])
        L.new(s, x.inputs[2])
        s = x.outputs[0]
    L.new(s, o.inputs[0])
    return m


def make_object(name, v, f, m, link=True):
    me = bpy.data.meshes.new(name)
    me.from_pydata(v, [], f)
    me.materials.append(m)
    ob = bpy.data.objects.new(name, me)
    if link:
        C.objects.link(ob)
    return ob


ground = lambda x, y: 0.9 * noise.noise(Vector((x * 0.03, y * 0.03, 0))) + 0.22 * noise.noise(Vector((x * 0.13, y * 0.13, 5)))
# sky: painted gradient + sun disc
w = bpy.data.worlds.new("sky")
S.world = w
w.use_nodes = True
nt = w.node_tree
nt.nodes.clear()
g = node(nt, "ShaderNodeNewGeometry") if False else node(nt, "ShaderNodeTexCoord")
sp = node(nt, "ShaderNodeSeparateXYZ")
cr = node(nt, "ShaderNodeValToRGB")
bg = node(nt, "ShaderNodeBackground")
ow = node(nt, "ShaderNodeOutputWorld")
nt.links.new(g.outputs["Generated"], sp.inputs[0])
nt.links.new(sp.outputs[2], cr.inputs[0])
nt.links.new(cr.outputs[0], bg.inputs[0])
nt.links.new(bg.outputs[0], ow.inputs[0])
e = cr.color_ramp.elements
e[0].position = 0.0
e[0].color = (1.0, 0.47, 0.16, 1)
e[1].position = 0.75
e[1].color = (0.10, 0.09, 0.22, 1)
for p, c in ((0.07, (1.0, 0.36, 0.10, 1)), (0.17, (0.88, 0.21, 0.08, 1)), (0.33, (0.45, 0.11, 0.13, 1))):
    x = e.new(p)
    x.color = c


def disc(name, r, y, z, colour, strength, halo=False):
    n = 96
    ob = make_object(
        name,
        [(0, y, z)] + [(r * math.cos(6.28318 * i / n), y, z + r * math.sin(6.28318 * i / n)) for i in range(n)],
        [(0, i + 1, (i + 1) % n + 1) for i in range(n)],
        bpy.data.materials.new(name),
    )
    m = ob.data.materials[0]
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    em = node(nt, "ShaderNodeEmission")
    em.inputs[0].default_value = (*colour, 1)
    em.inputs[1].default_value = strength
    o = node(nt, "ShaderNodeOutputMaterial")
    if halo:
        tc = node(nt, "ShaderNodeNewGeometry")
        vm = node(nt, "ShaderNodeVectorMath", operation="DISTANCE")
        vm.inputs[1].default_value = (0, y, z)
        mr = node(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHERSTEP")
        mr.inputs[1].default_value = r * 0.12
        mr.inputs[2].default_value = r * 0.98
        mr.inputs[3].default_value = 0.62
        mr.inputs[4].default_value = 0
        tr = node(nt, "ShaderNodeBsdfTransparent")
        x = node(nt, "ShaderNodeMixShader")
        nt.links.new(tc.outputs["Position"], vm.inputs[0])
        nt.links.new(vm.outputs["Value"], mr.inputs[0])
        nt.links.new(mr.outputs[0], x.inputs[0])
        nt.links.new(tr.outputs[0], x.inputs[1])
        nt.links.new(em.outputs[0], x.inputs[2])
        nt.links.new(x.outputs[0], o.inputs[0])
        m.surface_render_method = "BLENDED"
    else:
        nt.links.new(em.outputs[0], o.inputs[0])
    ob.visible_shadow = False
    return ob


sun = disc("sun", 62, 900, 34, (1.0, 0.82, 0.42), 1.25)
halo = disc("halo", 330, 880, 40, (1.0, 0.55, 0.16), 1.0, True)
# distant hills
for k, (y, h, c) in enumerate(((620, 34, 1.0), (430, 20, 1.0), (300, 10, 1.0))):
    n = 160
    v = []
    f = []
    for i in range(n + 1):
        x = (i / n - 0.5) * y * 2.6
        z = h * (0.55 + 0.8 * noise.noise(Vector((x * 0.0045, k * 9.1, 2))) + 0.16 * noise.noise(Vector((x * 0.021, k * 3.0, 7))))
        v += [(x, y, -6), (x, y, max(-2, z))]
    f = [(2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1) for i in range(n)]
    make_object(f"colline{k}", v, f, material(f"mcol{k}", (0.10, 0.035, 0.03), haze=(0.20, 0.22, 0.26)[k]))
# ground
n = 150
v = [((i / n - 0.5) * 420, -20 + 380 * (j / n) ** 1.6, 0) for j in range(n + 1) for i in range(n + 1)]
v = [(x, y, ground(x, y)) for x, y, _ in v]
make_object(
    "ground",
    v,
    [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i) for j in range(n) for i in range(n)],
    material("terre", (0.30, 0.085, 0.03)),
)
# grasses: modeled tufts, scattered by the thousands
mh = [material(f"herbe{k}", c, 0.55) for k, c in enumerate(((0.34, 0.20, 0.065), (0.40, 0.26, 0.09), (0.24, 0.13, 0.045)))]


def tuft(k):
    v, f = [], []
    for _ in range(26):
        an = random.uniform(0, 6.283)
        r = random.uniform(0, 0.16)
        h = random.uniform(0.35, 1.0) * (1.1 if k % 3 else 0.7)
        pl = random.uniform(0.08, 0.5) * h
        l = random.uniform(0.006, 0.013)
        x, y = r * math.cos(an), r * math.sin(an)
        dx, dy = math.cos(an), math.sin(an)
        q = random.uniform(0, 3.14)
        lx, ly = l * math.cos(q), l * math.sin(q)
        b = len(v)
        for s in range(5):
            u = s / 4
            c = 1 - u * 0.92
            X, Y, Z = x + dx * pl * u * u, y + dy * pl * u * u, h * (u - 0.12 * u * u)
            v += [(X - lx * c, Y - ly * c, Z), (X + lx * c, Y + ly * c, Z)]
        f += [(b + 2 * s, b + 2 * s + 1, b + 2 * s + 3, b + 2 * s + 2) for s in range(4)]
        if random.random() < 0.45:  # seed head
            t = v[-1]
            b = len(v)
            z = random.uniform(0.07, 0.15)
            v += [
                (t[0], t[1], t[2] - z),
                (t[0] + 0.0065, t[1], t[2] - z * 0.62),
                (t[0] + 0.004, t[1], t[2] - z * 0.2),
                (t[0], t[1], t[2] + 0.025),
                (t[0] - 0.004, t[1], t[2] - z * 0.2),
                (t[0] - 0.0065, t[1], t[2] - z * 0.62),
            ]
            f += [(b, b + 1, b + 2, b + 3, b + 4, b + 5)]
    return make_object(f"touffe{k}", v, f, mh[k % 3], False)


T = [tuft(k) for k in range(9)]
nbh = 0
while nbh < 21000:
    y = -6 + 125 * random.random() ** 1.7
    x = random.uniform(-1, 1) * (7 + y * 0.72)
    if abs(x - 0.8 * math.sin(y * 0.05)) < 1.05 and random.random() < 0.93:
        continue  # the dirt track
    o = bpy.data.objects.new("h", random.choice(T).data)
    s = random.uniform(0.55, 1.25) * (1 + 0.003 * y)
    o.location = (x, y, ground(x, y) - 0.03)
    o.scale = (s * 1.2, s * 1.2, s)
    o.rotation_euler = (random.uniform(-0.12, 0.12), random.uniform(-0.05, 0.2), random.uniform(0, 6.28))
    C.objects.link(o)
    nbh += 1
# umbrella acacias: trunk and branches that fork, flat crown of small leaves
mb, mf = material("wood", (0.035, 0.016, 0.011)), material("leaf", (0.045, 0.034, 0.010), 0.40)


def acacia(g):
    R = random.Random(g)
    v, f, tips = [], [], []
    HT = 7.2

    def tube(p, q, r0, r1):
        d = (q - p).normalized()
        u = d.orthogonal().normalized()
        t = d.cross(u)
        b = len(v)
        for c, r in ((p, r0), (q, r1)):
            v.extend([tuple(c + (u * math.cos(k * 1.0472) + t * math.sin(k * 1.0472)) * r) for k in range(6)])
        f.extend([(b + k, b + (k + 1) % 6, b + 6 + (k + 1) % 6, b + 6 + k) for k in range(6)])

    def branch(p, d, l, r, n):
        for _ in range(3):
            d = (d + Vector((R.uniform(-0.2, 0.2), R.uniform(-0.2, 0.2), 0.03))).normalized()
            q = p + d * l / 3
            tube(p, q, r, r * 0.87)
            p = q
            r *= 0.87
        if n == 0 or p.z > HT * 0.93:
            tips.append(p)
            return
        k = R.choice((2, 3, 3)) if n > 1 else 3
        a0 = R.uniform(0, 6.28)
        for i in range(k):
            an = a0 + i * 6.283 / k + R.uniform(-0.4, 0.4)
            o = R.uniform(0.55, 0.95)
            nd = (d * 0.55 + Vector((math.cos(an) * o, math.sin(an) * o, 0.34 if p.z < HT * 0.75 else 0.05))).normalized()
            branch(p, nd, l * R.uniform(0.68, 0.86), r * 0.66, n - 1)

    branch(Vector((0, 0, -0.2)), Vector((R.uniform(-0.25, 0.25), R.uniform(-0.2, 0.2), 1)).normalized(), 2.7, 0.21, 4)
    nb = len(f)
    fe = []
    for p in tips:
        for _ in range(170):
            an, rr = R.uniform(0, 6.283), math.sqrt(R.random()) * 1.25
            q = Vector((p.x + rr * math.cos(an), p.y + rr * math.sin(an), p.z * 0.35 + HT * 0.65 + R.gauss(0.12, 0.16) - rr * 0.08))
            s = R.uniform(0.035, 0.085)
            u = Vector((R.uniform(-1, 1), R.uniform(-1, 1), R.uniform(-0.5, 0.5))).normalized()
            t = u.orthogonal().normalized()
            b = len(v)
            v.extend([tuple(q - u * s), tuple(q + t * s * 0.5), tuple(q + u * s), tuple(q - t * s * 0.5)])
            f.append((b, b + 1, b + 2, b + 3))
    ob = make_object(f"acacia{g}", v, f, mb, False)
    ob.data.materials.append(mf)
    for i, p in enumerate(ob.data.polygons):
        p.material_index = int(i >= nb)
    return ob


A = [acacia(g) for g in (3, 8, 21, 34)]
for x, y, s, k in (
    (-9.5, 24, 1.05, 0),
    (12.5, 33, 1.2, 1),
    (-21, 52, 1.25, 2),
    (27, 66, 1.3, 3),
    (-37, 88, 1.35, 1),
    (46, 112, 1.5, 0),
    (-60, 135, 1.6, 3),
    (19, 150, 1.5, 2),
    (-26, 170, 1.7, 0),
    (75, 165, 1.7, 1),
    (-95, 190, 1.8, 2),
    (110, 215, 1.8, 3),
    (52, 230, 1.7, 2),
):
    o = bpy.data.objects.new("tree", A[k].data)
    o.location = (x, y, ground(x, y))
    o.scale = (s * 1.12, s * 1.12, s)
    o.rotation_euler = (0, 0, random.uniform(0, 6.28))
    C.objects.link(o)
# bushes
for _ in range(60):
    y = random.uniform(30, 230)
    x = random.uniform(-1, 1) * (12 + y * 0.7)
    if abs(x) < 6 + y * 0.10:
        continue
    o = bpy.data.objects.new("bush", random.choice(T).data)
    s = random.uniform(1.4, 3.2)
    o.location = (x, y, ground(x, y) - 0.1)
    o.scale = (s * 2, s * 2, s * 0.9)
    C.objects.link(o)


# the animals photographed by the author, cut out, walking in front of the sun
def animal(name, x, y, h, vx, mirror=False):
    im = f"{FOLDER}/tex/{name}.png"
    m = material(name, (0.075, 0.038, 0.026), image=im, haze=0.75)
    i = next(n for n in m.node_tree.nodes if n.type == "TEX_IMAGE").image
    l = h * i.size[0] / i.size[1]
    ob = make_object(name, [(-l / 2, 0, 0), (l / 2, 0, 0), (l / 2, 0, h), (-l / 2, 0, h)], [(0, 1, 2, 3)], m)
    uv = ob.data.uv_layers.new()
    c = [(0, 0), (1, 0), (1, 1), (0, 1)]
    for k in range(4):
        uv.data[k].uv = (1 - c[k][0], c[k][1]) if mirror else c[k]
    for fr in (1, NB):
        t = (fr - 1) / 30
        ob.location = (x + vx * t, y, ground(x + vx * t, y) - 0.25)
        ob.keyframe_insert("location", frame=fr)


animal("mere_petit", 8.2, 78, 5.6, -0.62)
animal("giraffe", -21.0, 92, 8.8, 0.42)
animal("elephant", 27, 118, 6.0, 0.3)
animal("giraffe2", 40, 140, 9.0, -0.1)
# low-angle sunlight
s = bpy.data.lights.new("s", "SUN")
s.energy = 4.2
s.color = (1, 0.52, 0.22)
s.angle = 0.03
o = bpy.data.objects.new("s", s)
o.rotation_euler = (math.radians(-84), 0, math.radians(2))
C.objects.link(o)
# camera: at grass level, it moves forward, rises and reveals the horizon
cd = bpy.data.cameras.new("c")
cd.lens = 30
cd.dof.use_dof = True
cd.dof.aperture_fstop = 1.1
cam = bpy.data.objects.new("c", cd)
C.objects.link(cam)
S.camera = cam
dc = lambda x: x * x * (3 - 2 * x)
for i in range(0, NB + 1, 6):
    u = i / NB
    e = 1 - (1 - u) ** 1.8
    y = -5 + 40 * e
    x = 1.5 * math.sin(u * 2.4) * (1 - u * 0.6)
    z = ground(x, y) + 0.42 + 2.5 * dc(u) ** 1.3
    cam.location = (x, y, z)
    cam.rotation_euler = (math.radians(90 + 5.2 - 1.2 * u), math.radians(1.3 * math.sin(u * 4)), math.radians(0.8 * math.sin(u * 3.1)))
    cd.dof.focus_distance = 5 + 95 * dc(min(1, u * 1.7))
    for q, c in ((cam, "location"), (cam, "rotation_euler"), (cd, "dof.focus_distance")):
        q.keyframe_insert(c, frame=i + 1)
for fr, z in ((1, 14), (NB, 50)):
    sun.location.z = z - 34
    halo.location.z = z - 34
    sun.keyframe_insert("location", frame=fr)
    halo.keyframe_insert("location", frame=fr)
S.render.engine = "BLENDER_EEVEE"
ee = S.eevee
ee.taa_render_samples = 24
S.render.use_motion_blur = True
S.render.motion_blur_shutter = 0.4
S.render.image_settings.file_format = "JPEG"
S.render.image_settings.quality = 96
os.makedirs(OUT, exist_ok=True)
for i in range(I0, I1 + 1, STEP):
    S.frame_set(i)
    S.render.filepath = f"{OUT}/{i:04d}.jpg"
    bpy.ops.render.render(write_still=True)
