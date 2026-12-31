"""temple.py: the temple in the sky (stylised version; temple_realistic.py is the realistic one). A stone staircase
climbs above a sea of clouds, between prayer wheels a hundred metres tall where the photos are set in gold; kilometres of
prayer flags; at the end, a monumental door opens onto the photo of the mountain.

Units: 1 unit = 10 m.

Usage:
    blender -b -P temple.py -- scenario.json out/ start end W H samples [frame_step]
Frames are written to out/i0000.jpg and "IMAGE n" is printed after each one. Heavy GPU render: launch it through
the project's queue guard so that only one runs at a time.

Scenario keys (default in brackets):
    "photos"    [paths]: the photos set in the prayer wheels
    "montagne"  path of the photo of the mountain, behind the door; "montagne_h" height [150], "montagne_d" distance [150],
                "montagne_z" [-52], "force_montagne" brightness [1.25]
    "camera"    [[frame, x, y, z, tx, ty, tz, focal], ...]: position and target point, focal length; smooth interpolation
    "porte"     [first frame, last frame] of the opening of the door; "porte_l", "porte_h": its width and height  [13, 22]
    "moulins"   number of prayer wheels per side  [6]; "ecart" spacing [13], "x_moulin" distance from the axis [8.3],
                "rayon" radius [2.6], "haut_moulin" height [8.4], "tour" rotation per frame [0.0075]
    "marches"   number of steps  [280]
    "lueur_photos"  glow of the photos  [0.35]
    "nuages_z"  altitude of the sea of clouds  [-3]; "nuages_pente": how much it follows the slope of the staircase  [0.55];
                "ombre_nuages": [r, g, b] of its shadows
    "ciel"      [r, g, b] colours of the sky, from the horizon up; "force_ciel"  [0.75]
    "brume"     distance of the haze  [260]; "couleur_brume": [r, g, b]
    "soleil"    [azimuth, elevation, strength]  [245, 17, 4.2]
    "exposition"  exposure  [0.35]
"""

import bpy, sys, json, os, math, random, numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../lib")
from bl_setup import frame_range_args, metal_devices, only_metal
from bl_camera import new_camera, hermite_curve as courbe

A, S, OUT, I0, I1, W, H, N, SAUT = frame_range_args()
random.seed(3)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
PH = [os.path.abspath(p) for p in S["photos"]]


def mat(nom, c, metal=0, rug=0.5, e=0, bosse=None):
    m = bpy.data.materials.new(nom)
    m.use_nodes = True
    nt = m.node_tree
    b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value = (*c, 1)
    b.inputs["Metallic"].default_value = metal
    b.inputs["Roughness"].default_value = rug
    if e:
        b.inputs["Emission Color"].default_value = (*c, 1)
        b.inputs["Emission Strength"].default_value = e
    if bosse:
        t = nt.nodes.new("ShaderNodeTexNoise")
        t.inputs["Scale"].default_value = bosse[0]
        t.inputs["Detail"].default_value = 6
        tc = nt.nodes.new("ShaderNodeTexCoord")
        nt.links.new(tc.outputs["Object"], t.inputs["Vector"])
        q = nt.nodes.new("ShaderNodeBump")
        q.inputs["Strength"].default_value = bosse[1]
        q.inputs["Distance"].default_value = bosse[2]
        nt.links.new(t.outputs[0], q.inputs["Height"])
        nt.links.new(q.outputs[0], b.inputs["Normal"])
    return m


IM = {}


def mat_photo(p, e=0.55, rug=0.6):
    m = mat("ph", (1, 1, 1), 0, rug)
    nt = m.node_tree
    b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    t = nt.nodes.new("ShaderNodeTexImage")
    IM.setdefault(p, bpy.data.images.load(p, check_existing=True))
    t.image = IM[p]
    nt.links.new(t.outputs[0], b.inputs["Base Color"])
    nt.links.new(t.outputs[0], b.inputs["Emission Color"])
    b.inputs["Emission Strength"].default_value = e
    return m


OR = mat("or", (0.95, 0.60, 0.19), 1, 0.27, bosse=(3, 0.25, 0.02))
ORS = mat("or sombre", (0.42, 0.22, 0.07), 1, 0.42, bosse=(6, 0.5, 0.03))
PI = mat("pierre", (0.36, 0.31, 0.27), 0, 0.85, bosse=(1.6, 0.7, 0.05))
RG = mat("laque", (0.36, 0.018, 0.012), 0, 0.32)
BO = mat("bois", (0.09, 0.035, 0.018), 0, 0.55, bosse=(4, 0.6, 0.03))


def pose(me, nom, loc=(0, 0, 0), rot=(0, 0, 0), ech=(1, 1, 1), m=None):
    o = bpy.data.objects.new(nom, me)
    sc.collection.objects.link(o)
    o.location = loc
    o.rotation_euler = rot
    o.scale = ech
    if m and not me.materials:
        me.materials.append(m)
    return o


def boite(l, p, h):
    me = bpy.data.meshes.new("b")
    x, y = l / 2, p / 2
    me.from_pydata(
        [(-x, -y, 0), (x, -y, 0), (x, y, 0), (-x, y, 0), (-x, -y, h), (x, -y, h), (x, y, h), (-x, y, h)],
        [],
        [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)],
    )
    return me


def tourne(prof, n=64):  # solid of revolution from a profile of (radius, z) points
    V = [(r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n), z) for r, z in prof for k in range(n)]
    F = [(j * n + k, j * n + (k + 1) % n, (j + 1) * n + (k + 1) % n, (j + 1) * n + k) for j in range(len(prof) - 1) for k in range(n)]
    me = bpy.data.meshes.new("t")
    me.from_pydata(V, [], F)
    for q in me.polygons:
        q.use_smooth = True
    return me


# the staircase: slope 0.5, steps 6 m deep and 3 m high, 64 m wide
NM = S.get("marches", 280)
PR, MH = 0.60, 0.30
ma = boite(6.4, PR * 1.02, MH * 6)
ma.materials.append(PI)
SO = mat("contremarche", (0.10, 0.055, 0.045), 0, 0.9)
ma.materials.append(SO)
ma.polygons[2].material_index = 1
nez = boite(6.4, 0.07, 0.05)
nez.materials.append(OR)
for n in range(NM):
    pose(ma, "m", (0, n * PR, n * MH - MH * 5))
    pose(nez, "nz", (0, (n - 0.5) * PR, (n + 1) * MH - 0.045))
pente = MH / PR
mu = boite(0.7, 1.2, 1.5)
mu.materials.append(PI)
bo = tourne([(0, 0), (0.3, 0), (0.33, 0.08), (0.2, 0.16), (0.17, 0.3), (0.27, 0.42), (0.27, 0.55), (0.1, 0.72), (0.03, 0.95), (0, 1)], 24)
bo.materials.append(OR)
for n in range(int(NM * PR / 1.2)):
    y = n * 1.2
    for sx in (-1, 1):
        pose(mu, "mu", (sx * 3.55, y, y * pente - 0.55))
        if n % 5 == 0:
            pose(bo, "bo", (sx * 3.55, y, y * pente + 0.95))
# the prayer wheels: a drum 52 m across and 84 m tall by default ("rayon", "haut_moulin"), photos set between gold hoops
Rm, Hm = S.get("rayon", 2.6), S.get("haut_moulin", 8.4)
KR = Rm / 1.75
XM = S.get("x_moulin", 8.3)
MO = []
cad = boite(1, 1, 1)
corps = tourne(
    [
        (0, 0),
        (Rm * 0.9, 0),
        (Rm * 1.08, 0.12),
        (Rm * 1.08, 0.35),
        (Rm, 0.45),
        (Rm, Hm - 0.45),
        (Rm * 1.08, Hm - 0.35),
        (Rm * 1.08, Hm - 0.12),
        (Rm * 0.9, Hm),
        (0, Hm),
    ],
    96,
)
corps.materials.append(ORS)
cer = tourne([(Rm * 1.0, -0.09), (Rm * 1.075, -0.06), (Rm * 1.09, 0), (Rm * 1.075, 0.06), (Rm * 1.0, 0.09)], 96)
cer.materials.append(OR)


def panneau(a0, a1, z0, z1, r, n=16):
    V = []
    UV = []
    F = []
    for k in range(n + 1):
        a = a0 + (a1 - a0) * k / n
        for j, z in enumerate((z0, z1)):
            V.append((r * math.cos(a), r * math.sin(a), z))
            UV.append((k / n, j))
    for k in range(n):
        F.append((2 * k, 2 * k + 2, 2 * k + 3, 2 * k + 1))
    me = bpy.data.meshes.new("pan")
    me.from_pydata(V, [], F)
    u = me.uv_layers.new()
    for q in me.polygons:
        q.use_smooth = True
        for li in q.loop_indices:
            u.data[li].uv = UV[me.loops[li].vertex_index]
    return me


npan = 3
zh = Hm - 1.15
larg = 2 * math.pi / npan * 0.86
NB = S.get("moulins", 6)
ESP = S.get("ecart", 13.0)
ip = 0
toit = tourne([(0, 1.9), (0.12, 1.75), (0.2, 1.3), (0.5, 1.05), (1.4, 0.7), (3.1, 0.12), (3.15, 0), (0, 0)], 4)
toit.materials.append(RG)
fait = tourne([(0, 0), (0.28, 0), (0.34, 0.12), (0.14, 0.25), (0.22, 0.45), (0.05, 0.8), (0, 1.1)], 24)
fait.materials.append(OR)
bor = tourne([(3.0, 0), (3.28, 0), (3.28, 0.16), (3.0, 0.16), (3.0, 0)], 4)
bor.materials.append(OR)
pil = boite(0.34, 0.34, Hm + 1.4)
pil.materials.append(BO)
soc = boite(5.0 * KR * 0.92, 5.0 * KR, 14)
soc.materials.append(PI)
axe = tourne([(0.16, -1), (0.16, Hm + 1.5)], 16)
axe.materials.append(BO)
hpan = larg * Rm * 1.0 / 1.5
nr = max(1, int(zh // hpan))
gap = (zh - nr * hpan) / (nr + 1)
for n in range(NB):
    for sx in (-1, 1):
        y = 9 + n * ESP + (ESP / 2 if sx > 0 else 0)
        z = y * pente + 0.2
        x = sx * XM
        pose(soc, "so", (x, y, z - 14.4))
        e = bpy.data.objects.new("e", None)
        sc.collection.objects.link(e)
        e.location = (x, y, z)
        MO.append((e, random.uniform(0, 6), 1 if sx > 0 else -1))
        pose(corps, "co").parent = e
        pose(axe, "ax").parent = e
        for j in range(nr):
            z0 = 0.575 + gap + j * (hpan + gap)
            for k in range(npan):
                a0 = 2 * math.pi * k / npan + (math.pi / npan) * j
                me = panneau(a0, a0 + larg, z0, z0 + hpan, Rm * 1.02)
                me.materials.append(mat_photo(PH[ip % len(PH)], S.get("lueur_photos", 0.35)))
                ip += 1
                pose(me, "ph").parent = e
                for c0, c1, b0, b1 in (
                    (a0 - 0.035, a0, z0 - 0.06, z0 + hpan + 0.06),
                    (a0 + larg, a0 + larg + 0.035, z0 - 0.06, z0 + hpan + 0.06),
                    (a0 - 0.035, a0 + larg + 0.035, z0 - 0.07, z0),
                    (a0 - 0.035, a0 + larg + 0.035, z0 + hpan, z0 + hpan + 0.07),
                ):
                    q = panneau(c0, c1, b0, b1, Rm * 1.045, 12)
                    q.materials.append(OR)
                    pose(q, "cd").parent = e
        for zc in (0.5, Hm - 0.5):
            pose(cer, "ce", (0, 0, zc)).parent = e
        for b in (1, -1):
            pose(pil, "pi", (x + sx * 2.1 * KR, y + b * 2.1 * KR, z - 0.4))
        for et, (zz, ec) in enumerate(((Hm + 0.9, 1.0), (Hm + 2.1, 0.66))):
            pose(toit, "to", (x, y, z + zz), (0, 0, math.pi / 4), (ec * KR, ec * KR, ec * 1.15))
            pose(bor, "bd", (x, y, z + zz - 0.05), (0, 0, math.pi / 4), (ec * KR, ec * KR, ec))
        pose(fait, "fa", (x, y, z + Hm + 3.2), ech=(1.1, 1.1, 1.1))
# the door and, behind it, the mountain
yp = NM * PR
zp = yp * pente
PO = []
Lp, Hp = S.get("porte_l", 13), S.get("porte_h", 22)
pose(boite(60, 8, 16), "pal", (0, yp + 4, zp - 16), m=PI)
py = boite(2.6, 2.8, Hp + 2)
py.materials.append(RG)
an = boite(3.0, 3.2, 0.7)
an.materials.append(OR)
for sx in (-1, 1):
    pose(py, "py", (sx * (Lp / 2 + 1.3), yp + 4, zp))
    for q in range(6):
        pose(an, "an", (sx * (Lp / 2 + 1.3), yp + 4, zp + q * (Hp / 5) - 0.1))
    b = boite(Lp / 2, 0.5, Hp)
    b.materials.append(BO)
    e = bpy.data.objects.new("g", None)
    sc.collection.objects.link(e)
    e.location = (sx * Lp / 2, yp + 3, zp)
    v = pose(b, "va", (-sx * Lp / 4, 0, 0))
    v.parent = e
    PO.append((e, sx))
    cl = tourne([(0, 0), (0.32, 0), (0.2, 0.2), (0, 0.3)], 16)
    cl.materials.append(OR)
    for i in range(5):
        for j in range(8):
            pose(cl, "cl", (-sx * (Lp / 4) + (i - 2) * 1.25, -0.25, 1.6 + j * (Hp - 3) / 7), (math.pi / 2, 0, 0)).parent = e
for et, (zz, ec) in enumerate(((Hp + 1.5, 4.6), (Hp + 6.5, 3.3), (Hp + 10.5, 2.0))):
    pose(toit, "t", (0, yp + 4, zp + zz), (0, 0, math.pi / 4), (ec * 1.05, ec * 0.62, ec * 1.1) if 0 else (ec, ec, ec * 0.9))
    pose(bor, "tb", (0, yp + 4, zp + zz - 0.2), (0, 0, math.pi / 4), (ec, ec, ec))
pose(fait, "tf", (0, yp + 4, zp + Hp + 14), ech=(4, 4, 5))
mm = S["montagne"]
im = bpy.data.images.load(os.path.abspath(mm))
ra = im.size[0] / im.size[1]
Hg = S.get("montagne_h", 150)
D = S.get("montagne_d", 150)
me = bpy.data.meshes.new("mt")
l = Hg * ra / 2
me.from_pydata([(-l, 0, 0), (l, 0, 0), (l, 0, Hg), (-l, 0, Hg)], [], [(0, 1, 2, 3)])
u = me.uv_layers.new()
for i, c in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
    u.data[i].uv = c
m = bpy.data.materials.new("mt")
m.use_nodes = True
nt = m.node_tree
nt.nodes.clear()
t = nt.nodes.new("ShaderNodeTexImage")
t.image = im
im.alpha_mode = "CHANNEL_PACKED"
e = nt.nodes.new("ShaderNodeEmission")
e.inputs[1].default_value = S.get("force_montagne", 1.25)
nt.links.new(t.outputs[0], e.inputs[0])
ou = nt.nodes.new("ShaderNodeOutputMaterial")
tp = nt.nodes.new("ShaderNodeBsdfTransparent")
VM = nt.nodes.new("ShaderNodeMath")
VM.operation = "MULTIPLY"
nt.links.new(t.outputs["Alpha"], VM.inputs[0])
mz = nt.nodes.new("ShaderNodeMixShader")
nt.links.new(VM.outputs[0], mz.inputs[0])
nt.links.new(tp.outputs[0], mz.inputs[1])
nt.links.new(e.outputs[0], mz.inputs[2])
nt.links.new(mz.outputs[0], ou.inputs[0])
me.materials.append(m)
mg = pose(me, "mt", (0, yp + D, zp + S.get("montagne_z", -52)))
# prayer flags: garlands a kilometre long between the roof tops
CO = [(0.02, 0.10, 0.55), (0.9, 0.9, 0.88), (0.72, 0.02, 0.02), (0.01, 0.33, 0.09), (0.92, 0.58, 0.02)]
MF = []
for c in CO:
    m = mat("dr", c, 0, 0.8)
    b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Emission Color"].default_value = (*c, 1)
    b.inputs["Emission Strength"].default_value = 0.10
    MF.append(m)
DR = []


def guirlande(a, b, creux, taille):
    a, b = Vector(a), Vector(b)
    n = int((b - a).length / (taille * 1.12))
    V = []
    F = []
    M = []
    base = []
    d = (b - a).normalized()
    for k in range(n):
        u = (k + 0.5) / n
        c = a.lerp(b, u) - Vector((0, 0, creux * 4 * u * (1 - u)))
        for j in range(4):
            for i in range(4):
                base.append((*(c + d * ((i / 3 - 0.5) * taille) - Vector((0, 0, j / 3 * taille * 1.15))), j / 3, k * 0.7 + i * 0.5))
        for j in range(3):
            for i in range(3):
                q = k * 16 + j * 4 + i
                F.append((q, q + 1, q + 5, q + 4))
                M.append(k % 5)
    base = np.array(base, np.float32)
    me = bpy.data.meshes.new("dr")
    me.from_pydata(base[:, :3].tolist(), [], F)
    for m in MF:
        me.materials.append(m)
    me.polygons.foreach_set("material_index", M)
    for q in me.polygons:
        q.use_smooth = True
    pose(me, "dr")
    DR.append((me, base, Vector((d.y, -d.x, 0)).normalized() if abs(d.x) + abs(d.y) > 0 else Vector((1, 0, 0))))


faites = [(m[0].location.x, m[0].location.y, m[0].location.z + Hm + 4.1) for m in MO]
for k in range(len(faites) - 1):
    guirlande(faites[k], faites[k + 1], 2.2, 0.62)
for k in range(0, len(faites) - 2, 2):
    guirlande(faites[k], (faites[k][0] * 9, faites[k][1] + 30, faites[k][2] + 18), 9, 0.9)
for k in range(1, len(faites) - 2, 2):
    guirlande(faites[k], (faites[k][0] * 9, faites[k][1] + 30, faites[k][2] + 18), 9, 0.9)
for sx in (-1, 1):
    guirlande((sx * 2, yp + 4, zp + Hp + 17), (sx * 70, yp - 60, zp - 8), 14, 1.3)
# sea of clouds: bumpy, luminous sheets
nz = S.get("nuages_z", -3)
gx = np.linspace(-420, 420, 420)
gy = np.linspace(-160, 460, 320)
X, Y = np.meshgrid(gx, gy)
Z = np.zeros_like(X)
rng = np.random.default_rng(5)
for o_ in range(6):
    f = 0.02 * 1.9**o_
    for _ in range(5):
        a = rng.uniform(0, 6.28)
        Z += (
            np.abs(np.sin((X * math.cos(a) + Y * math.sin(a)) * f + rng.uniform(0, 6.28) + 1.3 * np.sin((X * math.sin(a) - Y * math.cos(a)) * f * 0.7)))
            * (5.5 / 1.9**o_)
            / 2.2
        )
Z = Z - Z.mean() + nz + np.clip(Y, 0, yp) * pente * S.get("nuages_pente", 0.55)
me = bpy.data.meshes.new("nu")
I = np.arange(X.size).reshape(X.shape)
me.from_pydata(np.stack([X, Y, Z], -1).reshape(-1, 3).tolist(), [], np.stack([I[:-1, :-1], I[:-1, 1:], I[1:, 1:], I[1:, :-1]], -1).reshape(-1, 4).tolist())
me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
m = mat("nu", (0.92, 0.9, 0.95), 0, 1)
b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
b.inputs["Subsurface Weight"].default_value = 0
b.inputs["Emission Color"].default_value = (*S.get("ombre_nuages", [0.42, 0.40, 0.66]), 1)
b.inputs["Emission Strength"].default_value = 0.22
pose(me, "nu", m=m)
# sky, mist, light
w = bpy.data.worlds.new("w")
sc.world = w
w.use_nodes = True
nt = w.node_tree
bg = next(n for n in nt.nodes if n.type == "BACKGROUND")
tc = nt.nodes.new("ShaderNodeTexCoord")
sp = nt.nodes.new("ShaderNodeSeparateXYZ")
nt.links.new(tc.outputs["Generated"], sp.inputs[0])
r = nt.nodes.new("ShaderNodeValToRGB")
nt.links.new(sp.outputs["Z"], r.inputs[0])
nt.links.new(r.outputs[0], bg.inputs[0])
E = r.color_ramp.elements
cs = S.get("ciel", [[1, 0.55, 0.25], [0.42, 0.30, 0.55], [0.03, 0.07, 0.26]])
E[0].color = (*cs[0], 1)
E[1].color = (*cs[2], 1)
E[1].position = 0.95
q = E.new(0.42)
q.color = (*cs[1], 1)
bg.inputs[1].default_value = S.get("force_ciel", 0.75)
az, el, fo = S.get("soleil", [245, 17, 4.2])
s = bpy.data.lights.new("s", "SUN")
s.energy = fo
s.angle = 0.02
s.color = (1, 0.72, 0.42)
so = bpy.data.objects.new("s", s)
sc.collection.objects.link(so)
a, e = math.radians(az), math.radians(el)
so.rotation_euler = Vector((math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e))).to_track_quat("Z", "Y").to_euler()
for m in bpy.data.materials:  # distance haze over everything, except the mountain
    if m.name.startswith("mt"):
        continue
    nt = m.node_tree
    ou = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    su = ou.inputs[0].links[0].from_socket
    cd = nt.nodes.new("ShaderNodeCameraData")
    d = nt.nodes.new("ShaderNodeMath")
    d.operation = "DIVIDE"
    d.inputs[1].default_value = -S.get("brume", 260)
    nt.links.new(cd.outputs["View Distance"], d.inputs[0])
    x = nt.nodes.new("ShaderNodeMath")
    x.operation = "EXPONENT"
    nt.links.new(d.outputs[0], x.inputs[0])
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs[0].default_value = (*S.get("couleur_brume", [0.86, 0.55, 0.42]), 1)
    mx = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(x.outputs[0], mx.inputs[0])
    nt.links.new(em.outputs[0], mx.inputs[1])
    nt.links.new(su, mx.inputs[2])
    nt.links.new(mx.outputs[0], ou.inputs[0])
cam, co = new_camera(sc, "c")
cam.clip_end = 2000
cam.clip_start = 0.02
r = sc.render
r.engine = "CYCLES"
c = sc.cycles
pr = metal_devices(only_metal)
c.device = "GPU"
c.samples = N
c.use_denoising = True
c.max_bounces = 4
r.resolution_x, r.resolution_y = W, H
r.image_settings.file_format = "JPEG"
r.image_settings.quality = 94
sc.view_settings.view_transform = "AgX"
sc.view_settings.exposure = S.get("exposition", 0.35)
try:
    sc.view_settings.look = "AgX - Medium High Contrast"
except TypeError:
    pass
for n in range(I0, I1, SAUT):
    q = courbe(S["camera"], n)
    co.location = q[:3]
    co.rotation_euler = (Vector(q[3:6]) - Vector(q[:3])).to_track_quat("-Z", "Y").to_euler()
    cam.lens = q[6]
    for e, ph, se in MO:
        e.rotation_euler.z = ph + se * n * S.get("tour", 0.0075)
    u = min(max((n - S["porte"][0]) / (S["porte"][1] - S["porte"][0]), 0), 1)
    u = u * u * (3 - 2 * u)
    VM.inputs[1].default_value = min(1, u * 2.5)
    for e, sx in PO:
        e.rotation_euler.z = -sx * u * math.radians(102) * (-1)
    for me, b, no in DR:
        a = (np.sin(n * 0.21 + b[:, 4]) * 0.22 + np.sin(n * 0.13 + b[:, 4] * 2.1) * 0.12) * b[:, 3] * 0.8
        v = b[:, :3] + np.outer(a, np.array(no, np.float32))
        me.vertices.foreach_set("co", v.astype(np.float32).ravel())
        me.update()
    r.filepath = f"{OUT}/i{n:04d}.jpg"
    bpy.ops.render.render(write_still=True)
    print("IMAGE", n, flush=True)
