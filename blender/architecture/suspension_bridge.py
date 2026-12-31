"""suspension_bridge.py: a Nepalese suspension bridge (planks, cables, hangers, prayer flags, stone piers) on a transparent
background; the photo prints hop across it.

Units: 1 unit = 1 m; the bridge runs along x, the camera stands on the -y side.

Usage:
    blender -b -P suspension_bridge.py -- scenario.json out/ start end W H samples [frame_step]
Frames are written to out/i0000.png (RGBA) and "IMAGE n seconds" is printed after each one. Run it from the film folder:
the prints are read from work/scenes/tx_<name>.jpg. Heavy GPU render: launch it through the project's queue guard so
that only one runs at a time.

Scenario keys:
    "x"         [x, ...]: abscissa of each span of the deck
    "z"         [[z, ...], ...]: for each frame, the height of the deck at each x (the bridge sags under the prints)
    "images"    names of the prints; "width", "top": their width and height in metres
    "prints"   for each frame, one [x, z, tilt_degrees, turn_radians] per print: where it stands on the deck
    "entree", "sortie"  the first print is hidden before frame "entree", the last one after frame "sortie"
    "camera"    one [frame, x, y, z, tx, ty, tz, focal] per frame: position, target point, focal length
    "soleil"    [azimuth, elevation, strength]
    "exposition"  exposure  [0.35]
    "images_essai"  explicit list of frames to render, instead of start/end
"""

import bpy, sys, json, os, math, random, time, numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../lib")
from bl_setup import frame_range_args, metal_devices, only_metal
from bl_camera import new_camera

A, S, OUT, I0, I1, W, H, N, STEP = frame_range_args()
R = random.Random(5)
MA = os.path.dirname(os.path.abspath(__file__)) + "/../../data/materials/"
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
X = np.array(S["x"])
Z = np.array(S["z"])
LA = 0.78
RH = 1.08


def nd(nt, t, **k):
    n = nt.nodes.new(t)
    [setattr(n, a, b) for a, b in k.items()]
    return n


def mat(name, c=(0.5, 0.5, 0.5), roughness=0.6, metal=0, src=None, size=1.0, jitter=0.0, val=1.0, sat=1.0, axis=(1, 1, 1)):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    L = nt.links.new
    b = next(x for x in nt.nodes if x.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value = (*c, 1)
    b.inputs["Roughness"].default_value = roughness
    b.inputs["Metallic"].default_value = metal
    if src:
        tc = nd(nt, "ShaderNodeTexCoord")
        oi = nd(nt, "ShaderNodeObjectInfo")
        de = nd(nt, "ShaderNodeVectorMath", operation="SCALE")
        co = nd(nt, "ShaderNodeCombineXYZ")
        [L(oi.outputs["Random"], co.inputs[i]) for i in range(3)]
        L(co.outputs[0], de.inputs[0])
        de.inputs["Scale"].default_value = 7.0
        ad = nd(nt, "ShaderNodeVectorMath")
        L(tc.outputs["Object"], ad.inputs[0])
        L(de.outputs[0], ad.inputs[1])
        mp = nd(nt, "ShaderNodeMapping")
        mp.inputs["Scale"].default_value = [a / size for a in axis]
        L(ad.outputs[0], mp.inputs[0])

        def tex(f, non_colour):
            t = nd(nt, "ShaderNodeTexImage")
            t.image = bpy.data.images.load(f"{MA}{src}/{f}.jpg", check_existing=True)
            t.projection = "BOX"
            t.projection_blend = 0.2
            if non_colour:
                t.image.colorspace_settings.name = "Non-Color"
            L(mp.outputs[0], t.inputs[0])
            return t.outputs[0]

        h = nd(nt, "ShaderNodeHueSaturation")
        h.inputs["Saturation"].default_value = sat
        L(tex("colour", False), h.inputs["Color"])
        v = nd(nt, "ShaderNodeMapRange")
        v.inputs[3].default_value = val * (1 - jitter)
        v.inputs[4].default_value = val * (1 + jitter)
        L(oi.outputs["Random"], v.inputs[0])
        L(v.outputs[0], h.inputs["Value"])
        L(h.outputs[0], b.inputs["Base Color"])
        L(tex("roughness", True), b.inputs["Roughness"])
        bu = nd(nt, "ShaderNodeBump")
        bu.inputs["Strength"].default_value = 0.7
        bu.inputs["Distance"].default_value = 0.02
        L(h.outputs[0], bu.inputs["Height"])
        L(bu.outputs[0], b.inputs["Normal"])
    return m


WOOD = mat("wood", src="medieval_wood", size=1.3, jitter=0.32, val=1.15, sat=0.75)
STONE = mat("stone", src="japanese_stone_wall", size=2.0, val=0.85, sat=0.8)
CABLE = mat("cable", (0.10, 0.075, 0.06), 0.55, 0.7)
IRON = mat("fer", (0.22, 0.21, 0.20), 0.5, 0.8)


def cube(l, p, h, m, bevel=0.012):
    bpy.ops.mesh.primitive_cube_add(size=1)
    o = bpy.context.object
    o.scale = (l, p, h)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    q = o.modifiers.new("b", "BEVEL")
    q.width = bevel
    q.segments = 2
    o.data.materials.append(m)
    return o


PL = []
for i in range(len(X)):
    for k in range(2):  # two planks per span, slightly uneven
        o = cube(0.185 + R.uniform(-0.015, 0.01), 2 * LA + R.uniform(-0.10, 0.12), 0.045 + R.uniform(0, 0.012), WOOD)
        PL.append((o, X[i] + (k - 0.5) * 0.212, R.uniform(-0.03, 0.03), R.uniform(-0.025, 0.025), R.uniform(-0.008, 0.008)))


def curves(name, n, pts, ep, m):
    c = bpy.data.curves.new(name, "CURVE")
    c.dimensions = "3D"
    c.bevel_depth = ep
    c.bevel_resolution = 2
    for _ in range(n):
        s = c.splines.new("POLY")
        s.points.add(pts - 1)
    o = bpy.data.objects.new(name, c)
    sc.collection.objects.link(o)
    c.materials.append(m)
    return c


CB = curves("cables", 4, len(X), 0.021, CABLE)
SU = curves("suspentes", 2 * len(X), 2, 0.0065, IRON)
CR = curves("croisillons", 2 * (len(X) - 1), 2, 0.004, IRON)
BA = curves("bottom", 2, len(X), 0.03, WOOD)
for s in (-1, 1):  # stone piers and gate posts
    x = X[0] - 1.2 if s < 0 else X[-1] + 1.2
    z = float(Z[0][0])
    o = cube(2.5, 3.1, 7.0, STONE, 0.10)
    o.location = (x, 0.0, z - 3.55)
    for y in (-1, 1):
        o = cube(0.62, 0.62, 1.75, STONE, 0.06)
        o.location = (x - s * 0.75, y * (LA + 0.42), z + 0.8)
        o = cube(0.72, 0.72, 0.14, STONE, 0.04)
        o.location = (x - s * 0.75, y * (LA + 0.42), z + 1.72)
COLOURS = [(0.02, 0.09, 0.42), (0.82, 0.80, 0.76), (0.55, 0.02, 0.02), (0.02, 0.24, 0.07), (0.86, 0.50, 0.02)]
MF = [mat(f"dr{i}", c, 0.85) for i, c in enumerate(COLOURS)]
DR = []
for m in MF:
    nt = m.node_tree
    b = next(x for x in nt.nodes if x.type == "BSDF_PRINCIPLED")
    if "Transmission Weight" in b.inputs:
        b.inputs["Transmission Weight"].default_value = 0.12
NF = 58
GX = np.linspace(X[0] - 0.4, X[-1] + 0.4, NF)
for i, x in enumerate(GX):
    n = 5
    V = [(u / (n - 1) * 0.30 - 0.15, 0, -v / (n - 1) * 0.36) for v in range(n) for u in range(n)]
    F = [(a * n + b, a * n + b + 1, a * n + n + b + 1, a * n + n + b) for a in range(n - 1) for b in range(n - 1)]
    me = bpy.data.meshes.new("d")
    me.from_pydata(V, [], F)
    me.materials.append(MF[i % 5])
    [setattr(p, "use_smooth", True) for p in me.polygons]
    o = bpy.data.objects.new("d", me)
    sc.collection.objects.link(o)
    DR.append((o, me, np.array(V), x, R.uniform(0, 6)))
FC = curves("ficelle", 1, NF, 0.006, mat("fic", (0.6, 0.55, 0.45), 0.9))
TI = []
l, h = S["width"], S["height"]
b = l * 13 / 1280
for i, name in enumerate(S["images"]):
    me = bpy.data.meshes.new("t")
    e = 0.014
    P = [(-l / 2 - b, 0, -h / 2 - b), (l / 2 + b, 0, -h / 2 - b), (l / 2 + b, 0, h / 2 + b), (-l / 2 - b, 0, h / 2 + b)]
    P += [(x, e, z) for x, _, z in P]
    me.from_pydata(P, [], [(0, 1, 2, 3), (5, 4, 7, 6), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)])
    uv = me.uv_layers.new()
    [setattr(uv.data[k], "uv", q) for k, q in enumerate(((0, 0), (1, 0), (1, 1), (0, 1)))]
    m = bpy.data.materials.new("ph")
    m.use_nodes = True
    nt = m.node_tree
    p = next(x for x in nt.nodes if x.type == "BSDF_PRINCIPLED")
    t = nd(nt, "ShaderNodeTexImage")
    t.image = bpy.data.images.load(os.path.abspath(f"work/scenes/tx_{name}.jpg"))
    nt.links.new(t.outputs[0], p.inputs["Base Color"])
    nt.links.new(t.outputs[0], p.inputs["Emission Color"])
    p.inputs["Emission Strength"].default_value = 0.30
    p.inputs["Roughness"].default_value = 0.45
    me.materials.append(m)
    me.materials.append(mat("dos", (0.8, 0.79, 0.76), 0.8))
    [setattr(q, "material_index", 0 if k == 0 else 1) for k, q in enumerate(me.polygons)]
    o = bpy.data.objects.new("t", me)
    sc.collection.objects.link(o)
    o.rotation_mode = "ZXY"
    TI.append(o)
w = bpy.data.worlds.new("w")
sc.world = w
w.use_nodes = True
nt = w.node_tree
bg = next(x for x in nt.nodes if x.type == "BACKGROUND")
t = nd(nt, "ShaderNodeTexEnvironment")
t.image = bpy.data.images.load(MA + "../skies/kloppenheim_06_puresky.hdr")
nt.links.new(t.outputs[0], bg.inputs[0])
bg.inputs[1].default_value = 0.75
a, e, f = S["sun"]
a, e = math.radians(a), math.radians(e)
di = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
su = bpy.data.lights.new("s", "SUN")
su.energy = f
su.angle = 0.012
su.color = (1, 0.94, 0.85)
so = bpy.data.objects.new("s", su)
so.rotation_euler = di.to_track_quat("Z", "Y").to_euler()
sc.collection.objects.link(so)
cam, co = new_camera(sc, "c")
cam.clip_start = 0.05
r = sc.render
r.engine = "CYCLES"
c = sc.cycles
pr = metal_devices(only_metal)
c.device = "GPU"
c.samples = N
c.use_denoising = True
c.max_bounces = 6
c.use_adaptive_sampling = True
c.adaptive_threshold = 0.03
r.film_transparent = True
r.resolution_x, r.resolution_y = W, H
r.image_settings.file_format = "PNG"
r.image_settings.color_mode = "RGBA"
r.image_settings.compression = 30
sc.view_settings.view_transform = "AgX"
try:
    sc.view_settings.look = "AgX - Medium High Contrast"
except TypeError:
    pass
sc.view_settings.exposure = S.get("exposure", 0.35)


def pts(c, k, P):
    s = c.splines[k]
    s.points.foreach_set("co", np.c_[P, np.ones(len(P))].astype(np.float32).ravel())


for n in S["trial_frames"] if S.get("trial_frames") else range(I0, I1, STEP):
    t0 = time.time()
    z = Z[n]
    ti = n / 30
    zi = lambda x: np.interp(x, X, z)
    for o, x, rx, rz, dz in PL:
        p = math.atan((zi(x + 0.2) - zi(x - 0.2)) / 0.4)
        o.location = (x, 0, zi(x) - 0.03 + dz)
        o.rotation_euler = (rx * 0.6, -p, rz)
    u = (X - X[0]) / (X[-1] - X[0])
    ha = z + RH + 0.62 * (2 * u - 1) ** 2  # the handrail rises towards the gate posts
    for k, y in enumerate((-LA - 0.04, LA + 0.04)):
        yy = np.full(len(X), y)
        ye = yy + np.sign(y) * (0.10 + 0.32 * (2 * u - 1) ** 4)
        pts(CB, k, np.c_[X, ye, ha])
        pts(CB, k + 2, np.c_[X, yy, z - 0.075])
        pts(BA, k, np.c_[X, yy * 0.8, z - 0.075])
        for i in range(len(X)):
            pts(SU, k * len(X) + i, np.array([[X[i], ye[i], ha[i]], [X[i], yy[i], z[i] - 0.07]]))
            if i < len(X) - 1:
                j = i + (i % 2)
                j2 = i + 1 - (i % 2)
                pts(CR, k * (len(X) - 1) + i, np.array([[X[j], ye[j], ha[j]], [X[j2], yy[j2], z[j2] - 0.07]]))
    CB.update_tag()
    u = (GX - GX[0]) / (GX[-1] - GX[0])
    fz = np.interp(GX, X, ha) * 0.35 + Z[0][0] * 0.65 + 2.35 - 1.15 * (1 - (2 * u - 1) ** 2) + 0.03 * np.sin(GX * 1.3 + ti * 2.1)
    fy = LA + 0.55 + 0.05 * np.sin(GX * 0.8 + ti * 1.7)
    pts(FC, 0, np.c_[GX, fy, fz])
    for i, (o, me, V, x, ph) in enumerate(DR):
        q = -V[:, 2] / 0.36
        v = V.copy()
        v[:, 1] += q * (0.09 + 0.10 * np.sin(ti * 5.2 + ph * 0.3 + x * 1.1 + q * 2.6) + 0.05 * np.sin(ti * 8.1 + ph))
        v[:, 0] += q * 0.05 * np.sin(ti * 3.3 + ph)
        v[:, 2] += q * np.abs(v[:, 1]) * 0.35
        me.vertices.foreach_set("co", v.ravel())
        me.update()
        o.location = (GX[i], fy[i], fz[i])
    for i, o in enumerate(TI):
        x, zz, an, ya = S["prints"][n][i]
        o.location = (x, 0, zz + h / 2)
        o.rotation_euler = (0, math.radians(an), ya)
        o.hide_render = (i == 0 and n < S["entry"]) or (i == len(TI) - 1 and n > S["exit"])
    q = S["camera"][n][1:]
    co.location = q[:3]
    co.rotation_euler = (Vector(q[3:6]) - Vector(q[:3])).to_track_quat("-Z", "Y").to_euler()
    cam.lens = q[6]
    r.filepath = f"{OUT}/i{n:04d}.png"
    bpy.ops.render.render(write_still=True)
    print("IMAGE", n, f"{time.time() - t0:.1f} s", flush=True)
