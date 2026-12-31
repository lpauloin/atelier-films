"""scale_model.py: the white scale model. The real range as stacked cardboard sheets, one every 100 m, rising one by one;
a red trail; Eiffel towers stacked against the wall to give the scale.

Units: 1 unit = 1 km, same frame of reference as real_terrain.py (origin at base camp, y to the north).
Elevation data and trail: data/annapurna/ (haut.npy, cadre.json, trace.json).

Usage:
    blender -b -P scale_model.py -- scenario.json out/ start end W H samples [frame_step]
Frames are written to out/i0000.jpg and "IMAGE n" is printed after each one. Heavy GPU render: launch it through
the project's queue guard so that only one runs at a time.

Scenario keys (default in brackets):
    "cadre"     [x0, x1, y0, y1] in km: the part of the range that is shown
    "niveau"    [[frame, altitude_km], ...]: the altitude reached by the sheets over time
    "camera"    [[frame, x, y, z, tx, ty, tz, focal], ...]: position and target point in km, focal length; smooth interpolation
    "monotone"  true = camera interpolation without overshoot
    "images"    explicit list of frames to render, instead of start/end
    "fil"       [[frame, share], ...]: share of the trail that is drawn, 0 to 1 (absent = no trail)
    "jours"     days of the trek whose trail is drawn  ["J2" ... "J7"]
    "largeur"   radius of the trail in km  [0.03]
    "tours"     [x, y, base_km, count, first_frame, frames_between]: stacked Eiffel towers, 330 m each
    "gras", "grossir"  thickness factor of the tower bars, horizontal widening of the towers  [1, 1]
    "textes"    [[text, x, y, z, height_km, facing_azimuth, frame], ...]: standing red words; "police": font file; "aligne": alignment
    "palier"    height of one sheet in km  [0.1]
    "raideur", "centre"  shape of the step between two sheets  [0.10, 1]
    "base"      altitude of the bottom of the model in km  [0.9]
    "maille"    keep one elevation point out of n  [1]
    "fin"       above 1: a mesh twice as fine, for crisp sheet edges  [1]
    "lisse"     smoothing radius of the terrain, in grid cells; the summits keep their height  [0]
    "casse"     random roughness added to the terrain below the summits  [0.035]
    "ardoise"   1 = photographed rock and snow materials tinted by altitude, 0 = plain cardboard  [1]
    "etages_roche", "etages_dessus"  [(altitude_km, (r, g, b)), ...]: tints of the rock faces and of the tops, by altitude
    "neige_claire"  brightness of the snow  [1.7]
    "carton", "tranche", "rouge"  [r, g, b]: cardboard, sheet edges, red (trail, towers, words)
    "grain"     depth of the cardboard grain  [0.012]
    "soleil"    [azimuth, elevation, strength]  [235, 24, 3.2]; "couleur_soleil": [r, g, b]
    "ciel_physique"  1 = computed atmosphere as sky and light ("force_atmosphere" [0.10]); 0 = the plain "fond" [r, g, b]
                background, lit by a pale sky ("force_ciel" [0.45])  [1]
    "exposition"  exposure  [0.3]
    "brume_basse"  low mist, see mist.py
"""

import bpy, sys, json, os, math, numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../lib")
from bl_setup import frame_range_args, metal_devices, only_metal
from bl_camera import new_camera, motion_blur as _ob

A, S, OUT, I0, I1, W, H, N, SAUT = frame_range_args()
D = os.path.dirname(os.path.abspath(__file__)) + "/../../data/annapurna/"
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
C = json.load(open(D + "cadre.json"))
T = json.load(open(D + "trace.json"))
h = np.load(D + "haut.npy") / 1000
P = C["PAS"] / 1000
X0, Y1 = C["X0"] / 1000, C["Y1"] / 1000
x0, x1, y0, y1 = S["cadre"]
k = S.get("maille", 1)
h = h[int((Y1 - y1) / P) : int((Y1 - y0) / P) : k, int((x0 - X0) / P) : int((x1 - X0) / P) : k]
p = P * k
h = h + (8.091 - 7.96) * np.clip((h - 7.6) / 0.36, 0, 1)
LI = S.get("lisse", 0)
if LI:  # smooths the terrain for clean sheets, without lowering the summits
    g = np.exp(-0.5 * (np.arange(-3 * LI, 3 * LI + 1) / LI) ** 2)
    g /= g.sum()
    q = np.pad(h, 3 * LI, mode="edge")
    q = np.apply_along_axis(np.convolve, 0, q, g, "valid")
    q = np.apply_along_axis(np.convolve, 1, q, g, "valid")
    w_ = np.clip((h - 7.7) / 0.25, 0, 1)
    h = q * (1 - w_) + h * w_
if S.get("fin", 1) > 1:  # a mesh twice as fine: crisp sheet edges
    q = np.empty((h.shape[0] * 2 - 1, h.shape[1] * 2 - 1))
    q[::2, ::2] = h
    q[1::2, ::2] = (h[1:] + h[:-1]) / 2
    q[:, 1::2] = (q[:, :-1:2] + q[:, 2::2]) / 2
    h = q
    p = p / 2
if S.get("casse", 0.035):
    rg = np.random.default_rng(8)
    bz = np.zeros_like(h)
    for pas, am in ((14, 1.0), (6, 0.7), (3, 0.45)):
        a_ = rg.random((h.shape[0] // pas + 2, h.shape[1] // pas + 2))
        yy = np.arange(h.shape[0]) / pas
        xx = np.arange(h.shape[1]) / pas
        y0_ = yy.astype(int)
        x0_ = xx.astype(int)
        fy = (yy - y0_)[:, None]
        fx = (xx - x0_)[None]
        bz += am * (
            (a_[y0_][:, x0_] * (1 - fx) + a_[y0_][:, x0_ + 1] * fx) * (1 - fy) + (a_[y0_ + 1][:, x0_] * (1 - fx) + a_[y0_ + 1][:, x0_ + 1] * fx) * fy - 0.5
        )
    h = h + bz * S.get("casse", 0.035) * 2 * np.clip((7.9 - h) / 0.3, 0, 1)
PAL = S.get("palier", 0.1)
q0 = np.floor(h / PAL)
fr = h / PAL - q0
m_ = np.clip(fr / S.get("raideur", 0.10), 0, 1)
h2 = (q0 - 1 + m_) * PAL + PAL / 2 * S.get("centre", 1) + (1 - S.get("centre", 1)) * PAL
base = S.get("base", 0.9)


def courbe(K, t):
    K = np.array(K, float)
    x, y = K[:, 0], K[:, 1:]
    if len(x) == 1 or t <= x[0]:
        return y[0]
    if t >= x[-1]:
        return y[-1]
    d = np.diff(y, axis=0) / np.diff(x)[:, None]
    m = np.zeros_like(y)
    m[1:-1] = (d[:-1] + d[1:]) / 2
    m[1:-1] = np.where(d[:-1] * d[1:] <= 0, 0, m[1:-1]) if S.get("monotone") else m[1:-1]
    i = int(np.searchsorted(x, t)) - 1
    hh = x[i + 1] - x[i]
    u = (t - x[i]) / hh
    return (2 * u**3 - 3 * u * u + 1) * y[i] + (u**3 - 2 * u * u + u) * hh * m[i] + (3 * u * u - 2 * u**3) * y[i + 1] + (u**3 - u * u) * hh * m[i + 1]


def mat(nom, c, e=0, r=0.75):
    m = bpy.data.materials.new(nom)
    m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value = (*c, 1)
    b.inputs["Roughness"].default_value = r
    if e:
        b.inputs["Emission Color"].default_value = (*c, 1)
        b.inputs["Emission Strength"].default_value = e
    return m


H_, W_ = h.shape
me = bpy.data.meshes.new("plaques")
v = np.empty((H_ * W_, 3), np.float32)
v[:, 0] = np.tile(x0 + np.arange(W_) * p, H_)
v[:, 1] = np.repeat(y1 - np.arange(H_) * p, W_)
v[:, 2] = base
i = np.arange(H_ * W_).reshape(H_, W_)
f = np.stack([i[1:, :-1], i[1:, 1:], i[:-1, 1:], i[:-1, :-1]], -1).reshape(-1, 4).astype(np.int32)
me.vertices.add(len(v))
me.vertices.foreach_set("co", v.ravel())
me.loops.add(f.size)
me.loops.foreach_set("vertex_index", f.ravel())
me.polygons.add(len(f))
me.polygons.foreach_set("loop_start", np.arange(0, f.size, 4, dtype=np.int32))
me.update()
o = bpy.data.objects.new("plaques", me)
sc.collection.objects.link(o)
m = mat("carton", S.get("carton", [0.86, 0.85, 0.82]))
nt = m.node_tree
L = nt.links.new
b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
g = nt.nodes.new("ShaderNodeNewGeometry")
sp = nt.nodes.new("ShaderNodeSeparateXYZ")
L(g.outputs["Normal"], sp.inputs[0])
r = nt.nodes.new("ShaderNodeValToRGB")
L(sp.outputs["Z"], r.inputs[0])
ca = S.get("carton", [0.86, 0.85, 0.82])
r.color_ramp.elements[0].color = (*S.get("tranche", [0.30, 0.29, 0.28]), 1)
r.color_ramp.elements[0].position = 0.55
r.color_ramp.elements[1].color = (*ca, 1)
r.color_ramp.elements[1].position = 0.93
L(r.outputs[0], b.inputs["Base Color"])
me.materials.append(m)
tx = nt.nodes.new("ShaderNodeTexImage")
tx.image = bpy.data.images.load(D + "../matieres/white_plaster_rough_01/hauteur.jpg")
tx.image.colorspace_settings.name = "Non-Color"
tx.projection = "BOX"
tx.projection_blend = 0.3
mp = nt.nodes.new("ShaderNodeMapping")
mp.inputs["Scale"].default_value = (0.8, 0.8, 0.8)
L(g.outputs["Position"], mp.inputs[0])
L(mp.outputs[0], tx.inputs[0])
bu = nt.nodes.new("ShaderNodeBump")
bu.inputs["Distance"].default_value = S.get("grain", 0.012)
L(tx.outputs[0], bu.inputs["Height"])
L(bu.outputs[0], b.inputs["Normal"])
if S.get("ardoise", 1):
    MA = D + "../matieres/"
    m = mat("ardoise", (0.5, 0.5, 0.5), 0, 0.8)
    nt = m.node_tree
    L = nt.links.new
    b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    N_ = nt.nodes.new
    g = N_("ShaderNodeNewGeometry")

    def tx(src, f, t, nc):
        a = N_("ShaderNodeMapping")
        a.inputs["Scale"].default_value = (1 / t,) * 3
        L(g.outputs["Position"], a.inputs[0])
        q = N_("ShaderNodeTexImage")
        q.image = bpy.data.images.load(f"{MA}{src}/{f}.jpg", check_existing=True)
        q.projection = "BOX"
        q.projection_blend = 0.3
        if nc:
            q.image.colorspace_settings.name = "Non-Color"
        L(a.outputs[0], q.inputs[0])
        return q.outputs[0]

    def br(e, d, x, y):
        q = N_("ShaderNodeTexNoise")
        q.inputs["Scale"].default_value = e
        q.inputs["Detail"].default_value = d
        L(g.outputs["Position"], q.inputs["Vector"])
        k = N_("ShaderNodeMapRange")
        k.interpolation_type = "SMOOTHSTEP"
        k.inputs[1].default_value = x
        k.inputs[2].default_value = y
        L(q.outputs[0], k.inputs[0])
        return k.outputs[0]

    sp = N_("ShaderNodeSeparateXYZ")
    L(g.outputs["Normal"], sp.inputs[0])
    mr = N_("ShaderNodeMapRange")
    mr.inputs[1].default_value = 0.70
    mr.inputs[2].default_value = 0.95
    L(sp.outputs["Z"], mr.inputs[0])
    tr = br(1.5, 9, 0.30, 0.42)
    mu = N_("ShaderNodeMath")
    mu.operation = "MULTIPLY"
    L(mr.outputs[0], mu.inputs[0])
    L(tr, mu.inputs[1])
    hs = N_("ShaderNodeHueSaturation")
    hs.inputs["Saturation"].default_value = 0.55
    hs.inputs["Value"].default_value = 1.7
    L(tx("rabdentse_ruins_wall", "couleur", 0.75, False), hs.inputs["Color"])
    ne = N_("ShaderNodeMix")
    ne.data_type = "RGBA"
    I = [q for q in ne.inputs if q.type == "RGBA"]
    L(mu.outputs[0], ne.inputs[0])
    L(hs.outputs[0], I[0])
    sn = N_("ShaderNodeHueSaturation")
    sn.inputs["Value"].default_value = S.get("neige_claire", 1.7)
    sn.inputs["Saturation"].default_value = 0.35
    L(tx("snow_02", "couleur", 1.3, False), sn.inputs["Color"])
    L(sn.outputs[0], I[1])
    # altitude bands of the mountain: altitude + irregularity
    zp = N_("ShaderNodeSeparateXYZ")
    L(g.outputs["Position"], zp.inputs[0])
    nz_ = N_("ShaderNodeTexNoise")
    nz_.inputs["Scale"].default_value = 0.9
    nz_.inputs["Detail"].default_value = 7
    L(g.outputs["Position"], nz_.inputs["Vector"])
    za = N_("ShaderNodeMath")
    za.operation = "MULTIPLY_ADD"
    za.inputs[1].default_value = 1.5
    L(nz_.outputs[0], za.inputs[0])
    zb_ = N_("ShaderNodeMath")
    zb_.operation = "SUBTRACT"
    zb_.inputs[1].default_value = 0.75
    L(zp.outputs["Z"], za.inputs[2])
    L(za.outputs[0], zb_.inputs[0])

    def etage(cles, src):
        k = N_("ShaderNodeMapRange")
        k.inputs[1].default_value = 2.4
        k.inputs[2].default_value = 8.2
        L(zb_.outputs[0], k.inputs[0])
        rp = N_("ShaderNodeValToRGB")
        el_ = rp.color_ramp.elements
        while len(el_) < len(cles):
            el_.new(0.5)
        for e_, (z_, c_) in zip(el_, cles):
            e_.position = (z_ - 2.4) / 5.8
            e_.color = (*c_, 1)
        L(k.outputs[0], rp.inputs[0])
        x_ = N_("ShaderNodeMix")
        x_.data_type = "RGBA"
        x_.blend_type = "MULTIPLY"
        x_.inputs[0].default_value = 1
        J = [q for q in x_.inputs if q.type == "RGBA"]
        L(src, J[0])
        L(rp.outputs[0], J[1])
        return [q for q in x_.outputs if q.type == "RGBA"][0]

    L(
        etage(
            S.get(
                "etages_roche",
                [(2.6, (0.42, 0.50, 0.30)), (3.5, (0.95, 0.55, 0.30)), (4.5, (1.1, 0.72, 0.48)), (5.8, (0.72, 0.66, 0.66)), (7.6, (0.50, 0.52, 0.62))],
            ),
            hs.outputs[0],
        ),
        I[0],
    )
    L(
        etage(
            S.get(
                "etages_dessus",
                [(2.6, (0.10, 0.17, 0.06)), (3.3, (0.20, 0.22, 0.08)), (3.9, (0.52, 0.27, 0.11)), (4.5, (0.95, 0.90, 0.86)), (5.2, (1.0, 1.0, 1.0))],
            ),
            sn.outputs[0],
        ),
        I[1],
    )
    L([q for q in ne.outputs if q.type == "RGBA"][0], b.inputs["Base Color"])
    b1 = N_("ShaderNodeBump")
    b1.inputs["Distance"].default_value = 0.035
    L(tx("rabdentse_ruins_wall", "hauteur", 0.75, True), b1.inputs["Height"])
    b2 = N_("ShaderNodeBump")
    b2.inputs["Distance"].default_value = 0.03
    L(tx("snow_02", "hauteur", 1.3, True), b2.inputs["Height"])
    L(b1.outputs[0], b2.inputs["Normal"])
    L(b2.outputs[0], b.inputs["Normal"])
    me.materials[0] = m
ro = mat("rouge", S.get("rouge", [0.85, 0.035, 0.02]), 0.35, 0.4)


def alt(x, y):
    a, b = min(max(int((y1 - y) / p), 0), H_ - 1), min(max(int((x - x0) / p), 0), W_ - 1)
    return float(h2[a, b])


fil = None
if S.get("fil"):
    pts = [q for j in T["jours"] if j["j"] in S.get("jours", ["J2", "J3", "J4", "J5", "J6", "J7"]) for q in j["trace"]]
    pts = [(a / 1000, b / 1000) for a, b, _ in pts if x0 < a / 1000 < x1 and y0 < b / 1000 < y1]
    cu = bpy.data.curves.new("fil", "CURVE")
    cu.dimensions = "3D"
    s = cu.splines.new("POLY")
    s.points.add(len(pts) - 1)
    zz = np.array([alt(*q) for q in pts])
    zz = np.array([zz[max(0, n - 3) : n + 4].max() for n in range(len(zz))])
    for q, (x, y), z in zip(s.points, pts, zz):
        q.co = (x, y, z + S.get("largeur", 0.03), 1)
    cu.bevel_depth = S.get("largeur", 0.03)
    cu.bevel_resolution = 3
    cu.materials.append(ro)
    fil = bpy.data.objects.new("fil", cu)
    sc.collection.objects.link(fil)
TO = []
if S.get("tours"):  # simplified tower: four legs that meet, three floors, lattice; 330 m
    prof = [
        (0, 0.0625),
        (0.03, 0.053),
        (0.0575, 0.0355),
        (0.09, 0.0245),
        (0.1157, 0.0185),
        (0.16, 0.0125),
        (0.22, 0.0075),
        (0.2761, 0.0045),
        (0.30, 0.003),
        (0.33, 0.0008),
    ]
    V = []
    F = []
    Ar = []

    def barre(a, b, e):
        e *= S.get("gras", 1)
        a, b = Vector(a), Vector(b)
        d = (b - a).normalized()
        u = d.orthogonal().normalized()
        w = d.cross(u)
        n = len(V)
        for c in (a, b):
            for s1, s2 in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
                V.append(c + u * e * s1 + w * e * s2)
        for q in range(4):
            F.append((n + q, n + (q + 1) % 4, n + 4 + (q + 1) % 4, n + 4 + q))
        F.extend([(n, n + 1, n + 2, n + 3), (n + 4, n + 5, n + 6, n + 7)])

    def demi(z):
        return float(np.interp(z, [a for a, _ in prof], [b for _, b in prof]))

    zs = list(np.linspace(0, 0.30, 25))
    for a, b in zip(zs, zs[1:]):
        for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
            da, db = demi(a), demi(b)
            ep = max(0.0011, 0.0034 * (1 - a / 0.3))
            barre((sx * da, sy * da, a), (sx * db, sy * db, b), ep)
            ia, ib = da * (0.55 if a < 0.115 else 0), db * (0.55 if b < 0.115 else 0)
            for p1, p2 in (
                ((sx * da, sy * ia, a), (sx * ib, sy * db, b)),
                ((sx * ia, sy * da, a), (sx * db, sy * ib, b)),
                ((sx * da, sy * ia, a), (sx * db, sy * db, b)),
                ((sx * ia, sy * da, a), (sx * db, sy * db, b)),
            ):
                barre(p1, p2, 0.0008)
    for z, d in ((0.0575, 0.0385), (0.1157, 0.0205), (0.2761, 0.0062)):
        for a, b in (((1, 1), (-1, 1)), ((-1, 1), (-1, -1)), ((-1, -1), (1, -1)), ((1, -1), (1, 1))):
            barre((a[0] * d, a[1] * d, z), (b[0] * d, b[1] * d, z), 0.0028)
    barre((0, 0, 0.30), (0, 0, 0.33), 0.0009)
    mt = bpy.data.meshes.new("tour")
    mt.from_pydata([tuple(a) for a in V], [], F)
    mt.materials.append(ro)
    tx, ty, tb, nb, t0, dt = S["tours"]
    for n in range(nb):
        q = bpy.data.objects.new(f"tour{n}", mt)
        sc.collection.objects.link(q)
        q.location = (tx, ty, tb + n * 0.33)
        gr = S.get("grossir", 1)
        q.scale = (gr, gr, 1)
        TO.append((q, tb + n * 0.33, t0 + n * dt))
for tx_ in S.get("textes", []):  # [text, x, y, z, height_km, facing_azimuth, frame]: standing, red
    t, x, y, z, ht, azi, t0 = tx_
    cu = bpy.data.curves.new(t, "FONT")
    cu.body = t
    cu.size = ht / 0.7
    cu.extrude = ht * 0.05
    cu.align_x = S.get("aligne", "CENTER")
    cu.font = bpy.data.fonts.load(S.get("police", "/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf"))
    q = bpy.data.objects.new(t, cu)
    sc.collection.objects.link(q)
    q.location = (x, y, z)
    q.rotation_euler = (math.pi / 2, 0, math.radians(180 - azi))
    cu.materials.append(ro)
    TO.append((q, z, t0))
w = bpy.data.worlds.new("w")
sc.world = w
w.use_nodes = True
bg = next(n for n in w.node_tree.nodes if n.type == "BACKGROUND")
nt = w.node_tree
lp = nt.nodes.new("ShaderNodeLightPath")
mx = nt.nodes.new("ShaderNodeMix")
mx.data_type = "RGBA"
ci = [q for q in mx.inputs if q.type == "RGBA"]
ci[0].default_value = (0.8, 0.87, 1, 1)
ci[1].default_value = (*S.get("fond", [0.015, 0.03, 0.075]), 1)
nt.links.new(lp.outputs["Is Camera Ray"], mx.inputs[0])
nt.links.new([q for q in mx.outputs if q.type == "RGBA"][0], bg.inputs[0])
bg.inputs[1].default_value = S.get("force_ciel", 0.45)
if S.get("ciel_physique", 1):
    _a, _e = S.get("soleil", [235, 24])[:2]
    nt = w.node_tree
    sk = nt.nodes.new("ShaderNodeTexSky")
    sk.sky_type = "MULTIPLE_SCATTERING"
    sk.sun_disc = False
    sk.sun_elevation = math.radians(_e)
    sk.sun_rotation = math.radians(_a)
    sk.altitude = 6000
    sk.aerosol_density = 0.6
    sk.ozone_density = 1.8
    nt.links.new(sk.outputs[0], bg.inputs[0])
    bg.inputs[1].default_value = S.get("force_atmosphere", 0.10)
az, el, fo = S.get("soleil", [235, 24, 3.2])
s = bpy.data.lights.new("s", "SUN")
s.energy = fo
s.angle = 0.02
s.color = S.get("couleur_soleil", [1, 0.93, 0.84])
so = bpy.data.objects.new("s", s)
sc.collection.objects.link(so)
a, e = math.radians(az), math.radians(el)
so.rotation_euler = Vector((math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e))).to_track_quat("Z", "Y").to_euler()
cam, co = new_camera(sc, "c")
cam.clip_end = 300
cam.clip_start = 0.005
r = sc.render
r.engine = "CYCLES"
c = sc.cycles
pr = metal_devices(only_metal)
c.device = "GPU"
c.samples = N
c.use_denoising = True
c.max_bounces = 3
r.resolution_x, r.resolution_y = W, H
r.image_settings.file_format = "JPEG"
r.image_settings.quality = 94
sc.view_settings.view_transform = "AgX"
sc.view_settings.exposure = S.get("exposition", 0.3)
try:
    sc.view_settings.look = "AgX - Medium High Contrast"
except TypeError:
    pass
prec = None
import sys as _s

_s.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mist import brume as _b

BR = _b(S)


def _pose(n):
    q = courbe(S["camera"], n)
    co.location = q[:3]
    co.rotation_euler = (Vector(q[3:6]) - Vector(q[:3])).to_track_quat("-Z", "Y").to_euler()
    cam.lens = q[6]


for n in S["images"] if S.get("images") else range(I0, I1, SAUT):
    BR(n)
    nv = float(courbe(S["niveau"], n)[0])
    if prec is None or abs(nv - prec) > 1e-5:  # the current sheet rises and settles
        z = np.minimum(h2, nv)
        z = np.maximum(z, base)
        v[:, 2] = z.ravel()
        me.vertices.foreach_set("co", v.ravel())
        me.update()
        prec = nv
    _ob(sc, co, cam, _pose, n)
    if fil:
        u = float(courbe(S["fil"], n)[0])
        fil.data.bevel_factor_end = min(max(u, 0), 1)
        fil.hide_render = u <= 0
    for q, z0, t0 in TO:
        u = min(max((n - t0) / 10, 0), 1)
        q.hide_render = n < t0
        q.location.z = z0 + 1.2 * (1 - u) ** 3
    r.filepath = f"{OUT}/i{n:04d}.jpg"
    bpy.ops.render.render(write_still=True)
    print("IMAGE", n, flush=True)
