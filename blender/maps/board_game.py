"""board_game.py: the game of the goose as a real object: painted board laid on a table, pawns with conical hats, a die. Fixed view.
Usage: blender -b -P board_game.py -- game.json out_dir width height first last [samples]
game.json (made by painted_poster.game): {"board": prefix of the board pictures, "W","H", "n", "pawns": [[[x, y, z, lean, heading, squash] per pawn] per frame], "die": [[x, y, z, w, i, j, k] or null per frame], "rank": [squares lit per frame]}; x, y in board pixels.
Writes out_dir/NNNN.jpg; frames already rendered are kept (the job can be resumed)."""

import bpy, sys, json, math, os
from mathutils import Vector, Quaternion

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../lib")
from bl_setup import script_args, cycles_scene, every_device

a = script_args()
J = json.load(open(a[0]))
OUT, W, H, F0, F1 = a[1], int(a[2]), int(a[3]), int(a[4]), int(a[5])
SAMPLES = int(a[6]) if len(a) > 6 else 32
os.makedirs(OUT, exist_ok=True)
sc, pr = cycles_scene(every_device)[:2]
sc.cycles.samples = SAMPLES
sc.cycles.use_denoising = True
sc.render.resolution_x, sc.render.resolution_y = W, H
sc.render.use_persistent_data = True
sc.view_settings.view_transform = "Standard"
sc.cycles.max_bounces = 5
U = 200.0
X = lambda x: (x - J["W"] / 2) / U
Y = lambda y: (J["H"] / 2 - y) / U
LX, LY = J["W"] / U / 2, J["H"] / U / 2
w = bpy.data.worlds.new("w")
sc.world = w
w.use_nodes = True
bg = next(x for x in w.node_tree.nodes if x.type == "BACKGROUND")
bg.inputs[0].default_value = (0.85, 0.8, 0.72, 1)
bg.inputs[1].default_value = 0.22


def mat(name, c, roughness=0.4, varnish=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = next(x for x in m.node_tree.nodes if x.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value = (*c, 1)
    b.inputs["Roughness"].default_value = roughness
    if "Coat Weight" in b.inputs:
        b.inputs["Coat Weight"].default_value = varnish
        b.inputs["Coat Roughness"].default_value = 0.12
    return m, b


def lathe(profile, m, n=48, smooth=True):
    """solid of revolution: profile = [(radius, z)]"""
    v = [(r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n), z) for r, z in profile for i in range(n)]
    f = [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(len(profile) - 1) for i in range(n)]
    me = bpy.data.meshes.new("t")
    me.from_pydata(v, [], f)
    me.materials.append(m)
    me.polygons.foreach_set("use_smooth", [smooth] * len(f))
    o = bpy.data.objects.new("t", me)
    sc.collection.objects.link(o)
    return o


def box(cx, cy, cz, dx, dy, dz, m, bi=0.0):
    bpy.ops.mesh.primitive_cube_add(size=1, location=(cx, cy, cz))
    o = bpy.context.object
    o.scale = (dx, dy, dz)
    bpy.ops.object.transform_apply(scale=True, location=False)
    o.data.materials.append(m)
    if bi:
        k = o.modifiers.new("b", "BEVEL")
        k.width = bi
        k.segments = 5
        k.limit_method = "NONE"
        bpy.ops.object.shade_smooth()
    return o


# the board: two paintings (pale squares, colored squares), blended according to the rank reached
m, b = mat("board", (1, 1, 1), 0.75)
nt = m.node_tree
b.inputs["Specular IOR Level"].default_value = 0.12


def tex(f, raw=False, near=False):
    t = nt.nodes.new("ShaderNodeTexImage")
    t.image = bpy.data.images.load(f)
    t.interpolation = "Closest" if near else "Cubic"
    t.extension = "EXTEND"
    t.image.colorspace_settings.name = "Non-Color" if raw else "sRGB"
    return t


P = J["board"]
tv, tp, tr = tex(P + "_vivid.png"), tex(P + "_pale.png"), tex(P + "_rank.png", True, True)
mu = nt.nodes.new("ShaderNodeMath")
mu.operation = "MULTIPLY"
mu.inputs[1].default_value = 65535 / 900
cp = nt.nodes.new("ShaderNodeMath")
cp.operation = "LESS_THAN"
THRESHOLD = cp.inputs[1]
mx = nt.nodes.new("ShaderNodeMix")
mx.data_type = "RGBA"
nt.links.new(tr.outputs[0], mu.inputs[0])
nt.links.new(mu.outputs[0], cp.inputs[0])
nt.links.new(cp.outputs[0], mx.inputs[0])
ci = [i for i in mx.inputs if i.type == "RGBA"]
nt.links.new(tp.outputs[0], ci[0])
nt.links.new(tv.outputs[0], ci[1])
nt.links.new(next(o for o in mx.outputs if o.type == "RGBA"), b.inputs["Base Color"])
me = bpy.data.meshes.new("p")
me.from_pydata([(-LX, -LY, 0), (LX, -LY, 0), (LX, LY, 0), (-LX, LY, 0)], [], [(0, 1, 2, 3)])
uv = me.uv_layers.new()
for i, c in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
    uv.data[i].uv = c
me.materials.append(m)
o = bpy.data.objects.new("p", me)
sc.collection.objects.link(o)
wood, _ = mat("wood", (0.16, 0.045, 0.02), 0.35, 0.4)
for x, y, dx, dy in ((0, LY + 0.13, 2 * LX + 0.52, 0.26), (0, -LY - 0.13, 2 * LX + 0.52, 0.26), (LX + 0.13, 0, 0.26, 2 * LY), (-LX - 0.13, 0, 0.26, 2 * LY)):
    box(x, y, -0.08, dx, dy, 0.42, wood, 0.05)
tab, b = mat("table", (0.05, 0.02, 0.012), 0.45, 0.2)
n2 = tab.node_tree
no = n2.nodes.new("ShaderNodeTexNoise")
no.inputs["Scale"].default_value = 1.4
no.inputs["Detail"].default_value = 9
mp = n2.nodes.new("ShaderNodeMapping")
mp.inputs["Scale"].default_value = (0.25, 6, 1)
tc = n2.nodes.new("ShaderNodeTexCoord")
cr = n2.nodes.new("ShaderNodeValToRGB")
cr.color_ramp.elements[0].color = (0.022, 0.008, 0.005, 1)
cr.color_ramp.elements[1].color = (0.13, 0.045, 0.02, 1)
n2.links.new(tc.outputs["Object"], mp.inputs[0])
n2.links.new(mp.outputs[0], no.inputs[0])
n2.links.new(no.outputs[0], cr.inputs[0])
n2.links.new(cr.outputs[0], b.inputs["Base Color"])
box(0, 0, -0.4, 60, 60, 0.3, tab)
# the pawns: lacquered turned body, conical straw hat
S = 0.92
straw, pb = mat("straw", (0.80, 0.55, 0.24), 0.6)
np_ = straw.node_tree
wv = np_.nodes.new("ShaderNodeTexWave")
wv.bands_direction = "Z"
wv.inputs["Scale"].default_value = 26
wv.inputs["Distortion"].default_value = 0.4
bu = np_.nodes.new("ShaderNodeBump")
bu.inputs["Strength"].default_value = 0.35
bu.inputs["Distance"].default_value = 0.01
tcp = np_.nodes.new("ShaderNodeTexCoord")
np_.links.new(tcp.outputs["Object"], wv.inputs[0])
np_.links.new(wv.outputs[0], bu.inputs["Height"])
np_.links.new(bu.outputs[0], pb.inputs["Normal"])
PAWNS = []
for i, c in enumerate(((0.55, 0.035, 0.025), (0.02, 0.24, 0.26), (0.80, 0.32, 0.02), (0.75, 0.62, 0.42), (0.03, 0.05, 0.16))[: len(J["pawns"][0])]):
    e = bpy.data.objects.new("pawn", None)
    sc.collection.objects.link(e)
    lacquer, _ = mat(f"l{i}", c, 0.22, 1.0)
    co = lathe([(0, 0), (0.205, 0), (0.215, 0.03), (0.205, 0.07), (0.15, 0.11), (0.10, 0.20), (0.085, 0.30), (0.10, 0.36), (0.0, 0.36)], lacquer)
    t = lathe([(0.0, 0.335)] + [(0.125 * math.sin(k / 12 * math.pi), 0.455 - 0.125 * math.cos(k / 12 * math.pi)) for k in range(1, 12)] + [(0, 0.58)], lacquer)
    ch = lathe([(0, 0.80), (0.012, 0.792), (0.232, 0.50), (0.228, 0.486), (0, 0.62)], straw)
    ba = lathe([(0.205, 0.535), (0.236, 0.497), (0.234, 0.478), (0.222, 0.484)], lacquer)
    for q in (co, t, ch, ba):
        q.parent = e
    PAWNS.append(e)
# the die
ivory, _ = mat("ivory", (0.86, 0.78, 0.62), 0.3, 0.6)
poi, _ = mat("point", (0.02, 0.015, 0.02), 0.4)
red, _ = mat("red", (0.6, 0.03, 0.02), 0.4)
DE = box(0, 0, 0, 0.62, 0.62, 0.62, ivory, 0.075)
DE.rotation_mode = "QUATERNION"
r = 0.31
e = 0.155
F = {
    1: [(0, 0)],
    2: [(-e, -e), (e, e)],
    3: [(-e, -e), (0, 0), (e, e)],
    4: [(-e, -e), (e, e), (-e, e), (e, -e)],
    5: [(-e, -e), (e, e), (-e, e), (e, -e), (0, 0)],
    6: [(-e, -e), (-e, 0), (-e, e), (e, -e), (e, 0), (e, e)],
}
AX = {1: (0, 0, 1), 6: (0, 0, -1), 2: (0, 1, 0), 5: (0, -1, 0), 3: (1, 0, 0), 4: (-1, 0, 0)}
for k, pts in F.items():
    nrm = Vector(AX[k])
    u = Vector((nrm.y, nrm.z, nrm.x))
    v = nrm.cross(u)
    for p, q in pts:
        bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=12, radius=0.058 if k > 1 else 0.085, location=nrm * (r - 0.008) + u * p + v * q)
        s = bpy.context.object
        s.scale = [0.25 if abs(c) > 0.5 else 1 for c in nrm]
        bpy.ops.object.shade_smooth()
        s.data.materials.append(red if k in (1, 4) else poi)
        s.parent = DE


def area(p, target, t, e, c):
    l = bpy.data.lights.new("a", "AREA")
    l.shape = "DISK"
    l.size = t
    l.energy = e
    l.color = c
    o = bpy.data.objects.new("a", l)
    o.location = p
    o.rotation_euler = (Vector(target) - Vector(p)).to_track_quat("-Z", "Y").to_euler()
    sc.collection.objects.link(o)


area((-9, 8, 9), (0, 0, 0), 2.6, 1900, (1, 0.87, 0.70))
area((10, -5, 12), (1, 0, 0), 9, 380, (0.8, 0.9, 1))
ca = bpy.data.cameras.new("c")
ca.lens = 50
ca.sensor_width = 36
co = bpy.data.objects.new("c", ca)
sc.collection.objects.link(co)
sc.camera = co
co.location = (0, -11.4, 19.9)
co.rotation_euler = (Vector((0, -0.30, 0)) - co.location).to_track_quat("-Z", "Y").to_euler()
im = sc.render.image_settings
im.file_format = "JPEG"
im.quality = 95
for f in range(F0, min(F1, J["n"])):
    d = f"{OUT}/{f:04d}.jpg"
    if os.path.exists(d):
        continue
    THRESHOLD.default_value = J["rank"][f] + 0.5
    for e, (x, y, z, pe, heading, ec) in zip(PAWNS, J["pawns"][f]):
        e.location = (X(x), Y(y), z)
        e.rotation_euler = (pe, 0, heading)
        e.scale = (S * (2 - ec) ** 0.5, S * (2 - ec) ** 0.5, S * ec)
    q = J["die"][f]
    DE.hide_render = q is None
    for s in DE.children:
        s.hide_render = q is None
    if q:
        DE.location = (X(q[0]), Y(q[1]), q[2])
        DE.rotation_quaternion = Quaternion(q[3:])
    sc.render.filepath = d
    bpy.ops.render.render(write_still=True)
