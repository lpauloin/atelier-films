"""lava_pit.py: a dive into a pit crater, down to its lake of lava (1 unit = 1 m, origin on the axis of the crater at the height of its rim).

The crater is a profile turned around its axis, then carved: strata on the steep walls, gullies, scree, a ragged rim,
real rock materials. At the bottom a lake of lava boils (swell, bursts, a dark crust in drifting plates), throws drops,
lights the walls from below and feeds a column of gas. The camera starts on the rim and tips into the pit.

Usage:
    blender -b -P lava_pit.py -- scenario.json out/ start end W H samples [frame_step]
Frames are written to out/i0000.jpg and "FRAME n" is printed after each one; a frame that exists is not rendered again.
Heavy GPU render: launch it through the job queue (`atelier queue …`), one at a time.

Data is read under data/ at the root of the repository, or under ATELIER_DATA:
    materials/NAME/colour.jpg, height.jpg   rock materials; skies/NAME.hdr   a photographed sky

Scenario keys (only "profile" and "camera" are required; default in brackets):
    "profile"     [[radius, height], ...] in metres, from far outside the crater to the bottom of the pit: the section
                  that is turned around the axis. Height 0 is the rim; the walls may overhang.
    "rim_radius"  radius of the rim in m [265]: where the ragged rim, the carved inside and the outer slopes are
    "far_hills"   [{"azimuth": degrees, "width": radians, "height": m, "radius": m [1250], "spread": m [520]}, ...]:
                  hills beyond the rim, on chosen bearings (azimuth counted from +x towards +y)
    "materials"   [[name, tile in m, strength on the colour, relief in m], ...], from the widest to the finest
                  [rock_face_03, dark_rock_02, aerial_rocks_02]
    "lake"        {"level": height of the lava in m [10 m above the lowest point of the profile],
                   "half_size": half the side of the lake in m [92]; the lamps, the drops and the gas follow it}
    "sky"         {"name": file of skies/, "turn": degrees [200], "strength": [0.5]}; without it, a dark evening blue
    "camera"      [[frame, x, y, z, tx, ty, tz, focal, roll in degrees], ...]: position and target in m; the speed of
                  the last span is kept until the end, and the horizon tips over smoothly when the camera looks down
    "end"         number of frames of the dive [frame of the last camera key + 1]
    "quality"     0-1: density of the meshes [1]; "shutter" [0.45]; "look" ["AgX - Punchy"]; "exposure" [1.2]
"""

import bpy, sys, os, math, json, numpy as np
from mathutils import Vector, Matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../lib")
from bl_camera import hermite_curve
from bl_materials import new_node as nd
from bl_terrain import data_root

A = sys.argv[sys.argv.index("--") + 1 :]
S = json.load(open(A[0]))
OUT = A[1]
I0, I1, W, H, NS = map(int, A[2:7])
STEP = int(A[7]) if len(A) > 7 else 1
Q = float(S.get("quality", 1.0))
os.makedirs(OUT, exist_ok=True)
for k_ in ("profile", "camera"):
    if k_ not in S:
        sys.exit(f'the scenario must say "{k_}"')
D = data_root()
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
K = np.array(S["camera"], float)
END = int(S.get("end", K[-1, 0] + 1))
P = np.array(S["profile"], np.float32)
RS = S.get("rim_radius", 265.0) / 265.0
LK = S.get("lake", {})
ZL = float(LK.get("level", float(P[:, 1].min()) + 10.0))
HS = float(LK.get("half_size", 92.0))
LS = HS / 92.0


def fractal(nt, ns, ct, cs, octaves, g, lake=2.0, gain=0.52, ridged=False):
    """fractal noise on a grid (around, down), periodic around the axis; ct x cs = number of cells of the first octave"""
    r = np.random.default_rng(g)
    o = np.zeros((ns, nt), np.float32)
    k = 1.0
    s = 0.0
    for _ in range(octaves):
        a, b = max(2, int(round(ct))), max(2, int(round(cs)))
        if a > nt / 2:
            break
        q = r.random((b + 3, a), np.float32)
        q = np.concatenate([q[:, -2:], q, q[:, :3]], 1)
        xs = np.linspace(0, a, nt, endpoint=False) + 2
        ys = np.linspace(0, b, ns) + 1

        def weights(t):
            i = np.floor(t).astype(int)
            f = (t - i).astype(np.float32)
            return i, np.stack([((-f + 2) * f - 1) * f / 2, ((3 * f - 5) * f * f + 2) / 2, ((-3 * f + 4) * f + 1) * f / 2, (f - 1) * f * f / 2], 0)

        ix, wx = weights(xs)
        iy, wy = weights(ys)
        t = sum(q[:, ix - 1 + j] * wx[j] for j in range(4))
        v = sum(t[np.clip(iy - 1 + j, 0, b + 2)] * wy[j][:, None] for j in range(4))
        if ridged:
            v = 1 - np.abs(2 * v - 1)
        o += k * v
        s += k
        k *= gain
        ct *= lake
        cs *= lake
    return o / s


# ---- the crater: a profile turned around its axis, carved with strata, gullies and scree
NT, NS_ = int(2600 * Q) + 400, int(1500 * Q) + 200
l = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
po = np.where(P[1:, 0] > 420 * RS, 0.10, np.where(P[1:, 0] > 300 * RS, 0.6, 1.0))
lp = np.r_[0, np.cumsum(np.diff(l) * po)]
u = np.linspace(0, lp[-1], NS_)
R0 = np.interp(u, lp, P[:, 0]).astype(np.float32)
Z0 = np.interp(u, lp, P[:, 1]).astype(np.float32)
k = np.hanning(int(22 * Q) * 2 + 3)
k /= k.sum()
pad = len(k) // 2
R0 = np.convolve(np.pad(R0, pad, "edge"), k, "valid")
Z0 = np.convolve(np.pad(Z0, pad, "edge"), k, "valid")
th = np.linspace(0, 2 * math.pi, NT, endpoint=False).astype(np.float32)
Rn = R0 / RS  # the radius counted as if the rim were at 265 m
pr, pz = np.gradient(R0), np.gradient(Z0)
n_ = np.hypot(pr, pz) + 1e-6
nr, nz = -pz / n_ * -1, pr / n_ * -1  # normal of the profile, towards the inside of the crater
nr, nz = np.where(nz < 0, -nr, nr), np.abs(nz)
steep = np.clip((np.abs(pz) / n_ - 0.55) / 0.3, 0, 1)
inside = np.clip((300 - Rn) / 40, 0, 1)
outline = 1 + 0.13 * (fractal(NT, NS_, 3, 2, 2, 1) - 0.5) * 2 + 0.06 * (fractal(NT, NS_, 9, 3, 3, 2) - 0.5) * 2
R = R0[:, None] * (1 + (outline - 1) * np.clip((Rn - 60) / 90, 0.25, 1)[:, None] * np.clip(900 / Rn, 0, 1)[:, None])
Z = np.repeat(Z0[:, None], NT, 1)
rim = (fractal(NT, 3, 7, 2, 4, 3)[1] - 0.5) * 34 * np.exp(-(((Rn - 265) / 110) ** 2))[:, None] + 18 * (fractal(NT, NS_, 14, 6, 4, 4) - 0.5) * np.clip(
    (Rn - 250) / 200, 0, 1
)[:, None]
Z += rim * np.where(Rn[:, None] > 150, 1, np.clip((Rn[:, None] - 90) / 60, 0, 1))
for hl in S.get("far_hills", []):  # hills beyond the rim, on chosen bearings
    bearing = np.arctan2(np.sin(th - math.radians(hl["azimuth"])), np.cos(th - math.radians(hl["azimuth"])))
    Z += (
        np.where(Rn > 420, 1, 0)[:, None]
        * np.clip((Rn - 420) / 500, 0, 1)[:, None]
        * (hl["height"] * np.exp(-((bearing / hl["width"]) ** 2)))[None]
        * np.exp(-(((Rn - hl.get("radius", 1250.0)) / hl.get("spread", 520.0)) ** 2))[:, None]
    )
wz = Z + 9 * (fractal(NT, NS_, 16, 8, 4, 5) - 0.5)
r_ = np.random.default_rng(8)
zt = np.arange(-300, 60, 0.25)
hs = np.interp(zt, np.arange(-300, 60, 3.7), r_.random(98)[: len(np.arange(-300, 60, 3.7))])
hs = 0.65 * hs + 0.35 * np.interp(zt, np.arange(-300, 60, 1.1), r_.random(400)[: len(np.arange(-300, 60, 1.1))])
strata = np.interp(wz.ravel(), zt, hs).reshape(wz.shape).astype(np.float32)
gullies = fractal(NT, NS_, 46, 3.5, 5, 6, ridged=True)
rocks = fractal(NT, NS_, 60, 40, 6, 7, ridged=True)
coarse = fractal(NT, NS_, 18, 12, 5, 9)
d = (
    steep[:, None] * (8.5 * (strata - 0.5) + 11 * (gullies - 0.62) + 9 * (coarse - 0.5) + 4.2 * (rocks - 0.6))
    + (1 - steep[:, None]) * (3.0 * (coarse - 0.5) + 1.6 * (rocks - 0.6) + 3.2 * (gullies - 0.6))
) * np.clip(inside + 0.25, 0, 1)[:, None]
co, si = np.cos(th), np.sin(th)
R2 = R + d * nr[:, None] * -1
Z2 = Z + d * nz[:, None] * 0.6
V = np.stack([R2 * co, R2 * si, Z2], -1).reshape(-1, 3).astype(np.float32)
ii = np.arange(NT * NS_).reshape(NS_, NT)
jj = np.roll(ii, -1, 1)
F = np.stack([ii[:-1], ii[1:], jj[1:], jj[:-1]], -1).reshape(-1, 4).astype(np.int32)


def mesh(name, V, F):
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", V.ravel())
    me.loops.add(F.size)
    me.loops.foreach_set("vertex_index", F.ravel())
    me.polygons.add(len(F))
    me.polygons.foreach_set("loop_start", np.arange(0, F.size, 4, dtype=np.int32))
    me.polygons.foreach_set("use_smooth", np.ones(len(F), bool))
    me.update()
    o = bpy.data.objects.new(name, me)
    sc.collection.objects.link(o)
    return o


cr = mesh("crater", V, F)
if cr.data.polygons[(NS_ // 2) * NT + 7].normal.dot(Vector((-float(V[(NS_ // 2) * NT + 7][0]), -float(V[(NS_ // 2) * NT + 7][1]), 0)).normalized()) < 0:
    cr.data.flip_normals()
band = np.interp((wz * 1.0 + 260).ravel() % 61, np.arange(0, 61, 4.36), r_.random(14)).reshape(wz.shape)
c0 = np.float32([0.115, 0.092, 0.078])
c1 = np.float32([0.20, 0.105, 0.066])
c2 = np.float32([0.235, 0.205, 0.17])
c3 = np.float32([0.060, 0.054, 0.052])
q = lambda x, a, b: np.clip((x - a) / (b - a), 0, 1)[..., None]
C = c0 + (c1 - c0) * q(band, 0.55, 0.8) + (c2 - c0) * q(strata, 0.72, 0.95) * 0.7
C = C * (1 - q(strata, 0.0, 0.0001) * 0)
C = C + (c3 - C) * (1 - steep[:, None, None]) * 0.72 + (c3 - C) * q(0.42 - gullies, 0, 0.2) * 0.5
C = C * (0.75 + 0.5 * coarse[..., None])
at = cr.data.color_attributes.new("tint", "FLOAT_COLOR", "POINT")
at.data.foreach_set("color", np.concatenate([C.reshape(-1, 3), np.ones((NT * NS_, 1))], 1).astype(np.float32).ravel())
del C, wz, strata, rocks, coarse


def val(nt, op, a, b=None, c=None):
    n = nd(nt, "ShaderNodeMath", operation=op)
    for i, x in enumerate((a, b, c)):
        if x is None:
            continue
        if isinstance(x, (int, float)):
            n.inputs[i].default_value = x
        else:
            nt.links.new(x, n.inputs[i])
    return n.outputs[0]


m = bpy.data.materials.new("rock")
m.use_nodes = True
nt = m.node_tree
L = nt.links.new
bs = nt.nodes["Principled BSDF"]
geo = nd(nt, "ShaderNodeNewGeometry")
ca = nd(nt, "ShaderNodeVertexColor", layer_name="tint")
base = ca.outputs[0]
bump = None
for name, tile, amount, relief in S.get(
    "materials", [["rock_face_03", 46.0, 0.75, 2.6], ["dark_rock_02", 13.0, 0.6, 0.9], ["aerial_rocks_02", 3.6, 0.5, 0.26]]
):
    mp = nd(nt, "ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1 / tile,) * 3
    mp.inputs["Rotation"].default_value = (0.2, 0.1, tile)
    L(geo.outputs["Position"], mp.inputs[0])
    S_ = []
    for f in ("colour", "height"):
        t = nd(nt, "ShaderNodeTexImage", projection="BOX", projection_blend=0.35)
        t.image = bpy.data.images.load(D + f"materials/{name}/{f}.jpg")
        L(mp.outputs[0], t.inputs[0])
        S_.append(t)
    S_[1].image.colorspace_settings.name = "Non-Color"
    g = nd(nt, "ShaderNodeRGBToBW")
    L(S_[0].outputs[0], g.inputs[0])
    mo = float(np.mean(np.array(S_[0].image.pixels[:40000:4])))
    ga = val(nt, "DIVIDE", g.outputs[0], max(0.05, mo))
    ga = val(nt, "POWER", ga, 1.25)
    mx = nd(nt, "ShaderNodeMixRGB", blend_type="MULTIPLY")
    mx.inputs[0].default_value = amount
    L(base, mx.inputs[1])
    L(ga, mx.inputs[2])
    base = mx.outputs[0]
    b = nd(nt, "ShaderNodeBump")
    b.inputs["Strength"].default_value = 0.85
    b.inputs["Distance"].default_value = relief
    L(S_[1].outputs[0], b.inputs["Height"])
    if bump:
        L(bump, b.inputs["Normal"])
    bump = b.outputs[0]
L(base, bs.inputs["Base Color"])
if bump:
    L(bump, bs.inputs["Normal"])
bs.inputs["Roughness"].default_value = 0.92
bs.inputs["Specular IOR Level"].default_value = 0.25
cr.data.materials.append(m)
# ---- the lava lake: it boils; a dark crust in drifting plates, yellow seams, eddies
n = int(500 * Q) + 100
xs = np.linspace(-HS, HS, n, dtype=np.float32)
X, Y = np.meshgrid(xs, xs)
ii = np.arange(n * n).reshape(n, n)
lake = mesh(
    "lava",
    np.stack([X, Y, np.full_like(X, ZL)], -1).reshape(-1, 3),
    np.stack([ii[:-1, :-1], ii[:-1, 1:], ii[1:, 1:], ii[1:, :-1]], -1).reshape(-1, 4).astype(np.int32),
)


def swell(t):
    z = np.zeros_like(X)
    r = np.random.default_rng(4)
    for k in range(26):
        a = r.uniform(0, 6.28)
        lo = float(r.uniform(5, 30))
        z += lo * 0.028 * np.sin((X * math.cos(a) + Y * math.sin(a)) * 6.283 / lo + t * math.sqrt(9.8 * 6.283 / lo) * 0.55 + r.uniform(0, 6.28))
    for k in range(7):  # bursts: the lava heaves here and there
        T0 = k * 1.05 - 1.0
        e = (t - T0) % 7.35
        x0, y0 = r.uniform(-34, 34, 2) * LS
        z += 9.0 * np.exp(-((X - x0) ** 2 + (Y - y0) ** 2) / (90 * LS * LS)) * math.exp(-e * 1.4) * math.sin(min(3.14, e * 2.6))
    v = np.stack([X, Y, ZL + z], -1).astype(np.float32)
    lake.data.vertices.foreach_set("co", v.ravel())
    lake.data.update()


m = bpy.data.materials.new("lava")
m.use_nodes = True
nt = m.node_tree
L = nt.links.new
nt.nodes.clear()
em = nd(nt, "ShaderNodeEmission")
ou = nd(nt, "ShaderNodeOutputMaterial")
L(em.outputs[0], ou.inputs[0])
geo = nd(nt, "ShaderNodeNewGeometry")
TW = []


def noise(scale, detail, speed, dist=0.0, roughness=0.55, vec=None):
    q = nd(nt, "ShaderNodeTexNoise", noise_dimensions="4D")
    q.inputs["Scale"].default_value = scale
    q.inputs["Detail"].default_value = detail
    q.inputs["Distortion"].default_value = dist
    q.inputs["Roughness"].default_value = roughness
    L(vec or geo.outputs["Position"], q.inputs["Vector"])
    TW.append((q.inputs["W"], speed))
    return q


warp = noise(0.030, 3, 0.16)
dv = nd(nt, "ShaderNodeVectorMath", operation="MULTIPLY_ADD")
L(warp.outputs["Color"], dv.inputs[0])
dv.inputs[1].default_value = (46, 46, 0)
L(geo.outputs["Position"], dv.inputs[2])
w = dv.outputs[0]
n1 = noise(0.052, 9, 0.22, 0.9, 0.62, w).outputs[0]
n2 = noise(0.021, 3, 0.13, 0.4, 0.5, w).outputs[0]
n3 = noise(0.34, 6, 0.5, 1.2, 0.65, w).outputs[0]
seams = val(nt, "SUBTRACT", 1.0, val(nt, "MULTIPLY", val(nt, "ABSOLUTE", val(nt, "SUBTRACT", n1, 0.5)), 9.0))
seams = val(nt, "MAXIMUM", seams, 0.0)
hot = nd(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
L(n2, hot.inputs[0])
hot.inputs[1].default_value = 0.44
hot.inputs[2].default_value = 0.62
T_ = val(nt, "ADD", val(nt, "MULTIPLY", seams, 0.62), val(nt, "MULTIPLY", hot.outputs[0], 0.55))
T_ = val(nt, "ADD", T_, val(nt, "MULTIPLY", val(nt, "SUBTRACT", n3, 0.5), 0.55))
T_ = val(nt, "ADD", T_, 0.12)
ra = nd(nt, "ShaderNodeValToRGB")
E = ra.color_ramp.elements
E[0].position = 0.0
E[0].color = (0.020, 0.0035, 0.0015, 1)
E[1].position = 1.0
E[1].color = (1.0, 0.62, 0.10, 1)
for p, c in ((0.22, (0.16, 0.012, 0.002, 1)), (0.42, (0.75, 0.055, 0.004, 1)), (0.66, (1.0, 0.21, 0.012, 1)), (0.84, (1.0, 0.40, 0.03, 1))):
    e = E.new(p)
    e.color = c
L(T_, ra.inputs[0])
L(ra.outputs[0], em.inputs[0])
amount = nd(nt, "ShaderNodeMapRange")
L(T_, amount.inputs[0])
amount.inputs[1].default_value = 0.1
amount.inputs[2].default_value = 1.0
amount.inputs[3].default_value = 0.7
amount.inputs[4].default_value = 6.5
L(amount.outputs[0], em.inputs[1])
lake.data.materials.append(m)
lake.visible_diffuse = False
lake.visible_volume_scatter = False


# ---- the lava lights the walls and the gas
def lamp(name, x, y, z, rad, en, c):
    la = bpy.data.lights.new(name, "AREA")
    la.shape = "DISK"
    la.size = rad * 2
    la.energy = en
    la.color = c
    o = bpy.data.objects.new(name, la)
    sc.collection.objects.link(o)
    o.location = (x, y, z)
    o.rotation_euler = (math.pi, 0, 0)
    o.visible_camera = False
    return la


G1 = lamp("lake", 0, 0, ZL + 7, 46 * LS, 2.3e6 * LS * LS, (1.0, 0.155, 0.012))
G2 = lamp("core", 14 * LS, 9 * LS, ZL + 10, 16 * LS, 1.2e6 * LS * LS, (1.0, 0.30, 0.03))
# ---- drops of lava
sm = bpy.data.materials.new("drop")
sm.use_nodes = True
nt2 = sm.node_tree
nt2.nodes.clear()
e2 = nd(nt2, "ShaderNodeEmission")
e2.inputs[0].default_value = (1.0, 0.30, 0.02, 1)
e2.inputs[1].default_value = 7.0
o2 = nd(nt2, "ShaderNodeOutputMaterial")
nt2.links.new(e2.outputs[0], o2.inputs[0])
bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=1)
go = bpy.context.object.data
go.materials.append(sm)
bpy.data.objects.remove(bpy.context.object)
GO = []
r = np.random.default_rng(14)
for k in range(420):
    sa = k // 30
    t0 = sa * 0.52 - 1.2 + r.uniform(0, 0.25)
    x0, y0 = np.random.default_rng(100 + sa).uniform(-36, 36, 2) * LS
    a = r.uniform(0, 6.28)
    v = r.uniform(0, 7)
    o = bpy.data.objects.new("drop", go)
    sc.collection.objects.link(o)
    o.visible_diffuse = False
    s = float(r.lognormal(-1.25, 0.5))
    GO.append((o, t0, x0 + r.normal(0, 2), y0 + r.normal(0, 2), v * math.cos(a), v * math.sin(a), r.uniform(9, 25), s))


def drops(t):
    for o, t0, x, y, vx, vy, vz, s in GO:
        e = t - t0
        z = ZL + vz * e - 4.9 * e * e
        v = e > 0 and z > ZL - 1
        o.hide_render = not v
        o.location = (x + vx * e, y + vy * e, z)
        f = vz - 9.8 * e
        o.scale = (s, s, s * (1 + abs(f) * 0.02))


# ---- the gas: a column rising from the pit, red below, grey above
bpy.ops.mesh.primitive_cone_add(vertices=64, radius1=76 * LS, radius2=235 * LS, depth=430, location=(0, 18 * LS, ZL + 6 + 215))
gz = bpy.context.object
gz.data.materials.clear()
mg = bpy.data.materials.new("gas")
mg.use_nodes = True
nt = mg.node_tree
L = nt.links.new
nt.nodes.clear()
geo = nd(nt, "ShaderNodeNewGeometry")
xyz = nd(nt, "ShaderNodeSeparateXYZ")
L(geo.outputs["Position"], xyz.inputs[0])
mpg = nd(nt, "ShaderNodeMapping")
L(geo.outputs["Position"], mpg.inputs[0])
mpg.inputs["Scale"].default_value = (1, 1, 0.55)
q = nd(nt, "ShaderNodeTexNoise", noise_dimensions="4D")
q.inputs["Scale"].default_value = 0.017
q.inputs["Detail"].default_value = 7
q.inputs["Roughness"].default_value = 0.56
q.inputs["Distortion"].default_value = 0.5
L(mpg.outputs[0], q.inputs["Vector"])
ax = val(
    nt,
    "SQRT",
    val(
        nt, "ADD", val(nt, "POWER", val(nt, "SUBTRACT", xyz.outputs[0], -10.0 * LS), 2.0), val(nt, "POWER", val(nt, "SUBTRACT", xyz.outputs[1], 22.0 * LS), 2.0)
    ),
)
width = val(nt, "MULTIPLY_ADD", val(nt, "SUBTRACT", xyz.outputs[2], ZL), 0.36 * LS, 42.0 * LS)
ra_ = val(nt, "SUBTRACT", 1.0, val(nt, "DIVIDE", ax, width))
ra_ = val(nt, "MAXIMUM", ra_, 0.0)
de = val(nt, "SUBTRACT", val(nt, "ADD", q.outputs[0], val(nt, "MULTIPLY", ra_, 0.42)), 0.60)
de = val(nt, "MAXIMUM", de, 0.0)
hh = nd(nt, "ShaderNodeMapRange")
L(xyz.outputs[2], hh.inputs[0])
hh.inputs[1].default_value = ZL
hh.inputs[2].default_value = 150
hh.inputs[3].default_value = 1.2
hh.inputs[4].default_value = 0.35
DG = nd(nt, "ShaderNodeValue")
DG.outputs[0].default_value = 0.075
de = val(nt, "MULTIPLY", val(nt, "MULTIPLY", de, hh.outputs[0]), DG.outputs[0])
pv = nd(nt, "ShaderNodeVolumePrincipled")
pv.inputs["Color"].default_value = (0.86, 0.82, 0.84, 1)
pv.inputs["Anisotropy"].default_value = 0.35
L(de, pv.inputs["Density"])
ou = nd(nt, "ShaderNodeOutputMaterial")
L(pv.outputs[0], ou.inputs["Volume"])
gz.data.materials.append(mg)
# ---- the sky
SK = S.get("sky")
w = bpy.data.worlds.new("sky")
sc.world = w
w.use_nodes = True
nt = w.node_tree
bg = nt.nodes["Background"]
if SK:
    en = nd(nt, "ShaderNodeTexEnvironment")
    en.image = bpy.data.images.load(D + "skies/" + SK["name"])
    tc = nd(nt, "ShaderNodeTexCoord")
    mw = nd(nt, "ShaderNodeMapping")
    mw.inputs["Rotation"].default_value = (0, 0, math.radians(float(SK.get("turn", 200.0))))
    nt.links.new(tc.outputs["Generated"], mw.inputs[0])
    nt.links.new(mw.outputs[0], en.inputs[0])
    nt.links.new(en.outputs[0], bg.inputs[0])
    bg.inputs[1].default_value = float(SK.get("strength", 0.5))
else:
    bg.inputs[0].default_value = (0.02, 0.03, 0.06, 1)
    bg.inputs[1].default_value = 0.5


# ---- camera
def curve(t):
    return hermite_curve(K, t, "weighted", "end")  # the dive keeps its speed until the last frame


ca = bpy.data.cameras.new("cam")
co_ = bpy.data.objects.new("cam", ca)
sc.collection.objects.link(co_)
sc.camera = co_
ca.clip_start = 0.5
ca.clip_end = 9000
ca.sensor_width = 36
for f in range(END + 2):
    k = curve(f)
    p = Vector(k[:3])
    v = Vector(k[3:6]) - p
    z = -v.normalized()
    up = Vector((0, 0, 1)) * (1 - min(1, max(0, (-v.normalized().z - 0.80) / 0.19))) + Vector((0, 1, 0)) * min(1, max(0, (-v.normalized().z - 0.80) / 0.19))
    x_ = up.cross(z).normalized()
    y_ = z.cross(x_)
    from_ = Matrix((x_, y_, z)).transposed()
    ro = Matrix.Rotation(math.radians(k[7]), 3, "Z")
    co_.location = p
    co_.rotation_mode = "QUATERNION"
    qn = (from_ @ ro).to_quaternion()
    if f and qn.dot(co_.rotation_quaternion) < 0:
        qn.negate()
    co_.rotation_quaternion = qn
    ca.lens = k[6]
    co_.keyframe_insert("location", frame=f)
    co_.keyframe_insert("rotation_quaternion", frame=f)
    ca.keyframe_insert("lens", frame=f)
sc.render.engine = "CYCLES"
pf = bpy.context.preferences.addons["cycles"].preferences
pf.compute_device_type = "METAL"
pf.get_devices()
for d_ in pf.devices:
    d_.use = d_.type == "METAL"
cy = sc.cycles
cy.device = "GPU"
cy.samples = NS
cy.use_adaptive_sampling = False
cy.use_denoising = True
cy.denoiser = "OPENIMAGEDENOISE"
cy.denoising_use_gpu = True
cy.max_bounces = 6
cy.diffuse_bounces = 3
cy.volume_bounces = 1
cy.sample_clamp_indirect = 4
cy.volume_step_rate = 2.0
cy.volume_max_steps = 160
sc.render.resolution_x, sc.render.resolution_y = W, H
sc.render.use_motion_blur = True
sc.render.motion_blur_shutter = S.get("shutter", 0.45)
sc.view_settings.view_transform = "AgX"
sc.view_settings.look = S.get("look", "AgX - Punchy")
sc.view_settings.exposure = float(S.get("exposure", 1.2))
sc.render.image_settings.file_format = "JPEG"
sc.render.image_settings.quality = 95
sc.render.fps = 30
for i in range(I0, min(I1, END), STEP):
    f = OUT + "/i%04d.jpg" % i
    if os.path.exists(f):
        continue
    t = i / 30.0
    swell(t)
    drops(t)
    for e, v in TW:
        e.default_value = t * v * 2.2
    q.inputs["W"].default_value = t * 0.10
    mpg.inputs["Location"].default_value = (0, 0, -t * 9.0)
    fl = 1 + 0.10 * math.sin(t * 7.1) + 0.07 * math.sin(t * 12.7 + 1)
    G1.energy = 2.3e6 * LS * LS * fl
    G2.energy = 1.2e6 * LS * LS * (2 - fl)
    sc.frame_set(i)
    sc.render.filepath = f
    bpy.ops.render.render(write_still=True)
    print("FRAME", i, flush=True)
