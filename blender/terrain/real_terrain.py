"""real_terrain.py: the real Annapurna range in Blender (1 unit = 1 km, origin at base camp, y to the north).

The terrain is built from elevation data and a satellite photo (data/<region>/: haut.npy, cadre.json, sat.jpg, and
trace.json for the trail). The camera flies over it. The scenario can add the trail, mist, clouds, contour lines, a
draped map, photos spread over the slopes, standing letters, light beams, stacked Eiffel towers, a road and a bus.

Usage:
    blender -b -P real_terrain.py -- scenario.json out/ start end W H samples [frame_step]
Frames are written to out/i0000.jpg (.png with "passe_lettres") and "IMAGE n" is printed after each one. Run it from
the film folder: projected photos are read from work/vues3d/. Heavy GPU render: launch it through the project's queue
guard so that only one runs at a time.

Scenario keys (only "camera" is required; default in brackets):
  Camera and frames
    "camera"     [[frame, x, y, z, tx, ty, tz, focal], ...]: position and target point in km, focal length; smooth interpolation
    "monotone"   true = interpolation without overshoot; "elan": true = keep the speed at both ends of the path
    "roulis"     [[frame, degrees], ...]: camera roll
    "garde"      minimum height of the camera above the ground, in km  [0.03]
    "obturateur" shutter, for motion blur  [0.4]
    "images"     explicit list of frames to render, instead of start/end
    "zones"      {frame: [x_min, x_max, y_min, y_max]}: render only a part of the frame (pasted back by poser_bus.py)
  Terrain
    "donnees"    region folder under data/  ["annapurna"]
    "maille"     keep one elevation point out of n  [2]
    "pres"       fine terrain within this many km of the camera path, 4 times coarser beyond
    "sat"        satellite image  ["sat.jpg"]; its correction: "saturation" [0.85], "valeur" [1.35], "teinte" [1, 1, 1]
    "grain"      strength of the fine rock and snow bumps  [0.8]
    "etages"     {"force": 0.75, "vert": [z0, z1], "roche": [z0, z1], "neige": [z0, z1], "pente", "desordre", "grain",
                 "neige_force", "c_vert", "c_vert2", "c_rouge", "c_rouge2", "c_roche", "c_neige"}: green valleys, red
                 slopes, rock, snow, by altitude in km
    "eau"        true = rivers and lakes from eau.png
    "topo"       {"onde": [[frame, x, y, radius], ...], "reel", "clair", "anneau"}: the topographic map draped over the
                 terrain; inside the wave, the real mountain
    "niveau"     [[frame, altitude_km], ...]: a lit contour line at that altitude and a thin line every "pas_niveau" km
                 below it [0.5]; "epais_niveau", "force_lignes", "couleur_niveau", "lueur_niveau"
    "photos"     [{"nom": PHOTO, "cles": [[frame, opacity 0-1], ...]}, ...]: a photo spread over what the camera saw
  Light and air
    "soleil"     [azimuth, elevation, strength]  [110, 12, 4]; "couleur_soleil": [r, g, b]
    "ciel"       [[r, g, b] horizon, [r, g, b] zenith]; "force_ciel" [0.8]
    "ciel_physique"  {"force": 0.12, "altitude": 3500, "brume": 0.7, "ozone": 1.6}: computed atmosphere instead of the
                 two-colour sky, with cirrus ("cirrus" amount [0.75], "couleur_cirrus", "force_cirrus")
    "brume"      [distance_km, [r, g, b]]: aerial perspective, distance turns blue  [60, [0.55, 0.65, 0.85]]
    "brume_basse"  low mist in the valleys, see mist.py
    "nuages"     [altitude_km, thickness_km, density] or null: a layer of clouds; "ech_nuages", "plein", "rebonds_nuages"
    "vue", "look", "exposition"  view transform ["AgX"], look ["AgX - Medium High Contrast"], exposure [0]
    "persistant" keep the render data between frames  [true]
  Things placed in the landscape
    "fil"        [[frame, share of the route 0-1], ...]: the trail, drawn progressively (absent = no trail)
    "jours"      days of the trek whose trail is drawn  ["J2" ... "J7"]
    "largeur"    radius of the trail in km  [0.02]; "dessus": its height above the ground [0.02]; "couleur_fil", "force_fil"
    "faisceaux"  [[place, height_km, radius_km, frame it lights up], ...]: light beams on places named in trace.json;
                 "force_faisceau", "opacite_faisceau"
    "lettres"    [[text, x, y, z (null = on the ground), height_km, facing_azimuth, [first frame, end of the rise] or null], ...];
                 "police": font file; "couleur_lettres", "lueur_lettres", "lueur_couleur"
    "efface_lettres"  [start, end]: the letters dissolve before the camera flies through them
    "passe_lettres"   true = render only the mask of the title, gilded later in 2D (channels described in the code)
    "tours"      [x, y, base_km, count, first_frame, frames_between]: stacked Eiffel towers; "couleur_tours", "gras"
    "chaussee"   true = the road at the scale of the bus (large.json, made by route_large.py)
    "bus"        {"taille": km, "pos": [[x, y, z, heading, pitch, roll, wheel_turn], ...] one per frame, "couleurs"}
"""

import bpy, sys, json, os, math, numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../lib")
from bl_setup import frame_range_args, metal_devices, only_metal
from bl_materials import new_node as noeud
from bl_camera import new_camera, motion_blur as _ob

A, S, OUT, I0, I1, W, H, N, SAUT = frame_range_args()
D = os.path.dirname(os.path.abspath(__file__)) + "/../../data/" + S.get("donnees", "annapurna") + "/"
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
C = json.load(open(D + "cadre.json"))
T = json.load(open(D + "trace.json")) if os.path.exists(D + "trace.json") else None
h = np.load(D + "haut.npy") / 1000
P = C["PAS"] / 1000
X0, Y1 = C["X0"] / 1000, C["Y1"] / 1000


def alt(x, y):
    u = min(max((x - X0) / P, 0), h.shape[1] - 1.001)
    v = min(max((Y1 - y) / P, 0), h.shape[0] - 1.001)
    i, j = int(v), int(u)
    a, b = v - i, u - j
    return float(h[i, j] * (1 - a) * (1 - b) + h[i + 1, j] * a * (1 - b) + h[i, j + 1] * (1 - a) * b + h[i + 1, j + 1] * a * b)


def grille(nom, g, x0, y1, p):
    H_, W_ = g.shape
    me = bpy.data.meshes.new(nom)
    v = np.empty((H_ * W_, 3), np.float32)
    v[:, 0] = np.tile(x0 + np.arange(W_) * p, H_)
    v[:, 1] = np.repeat(y1 - np.arange(H_) * p, W_)
    v[:, 2] = g.ravel()
    i = np.arange(H_ * W_).reshape(H_, W_)
    f = np.stack([i[1:, :-1], i[1:, 1:], i[:-1, 1:], i[:-1, :-1]], -1).reshape(-1, 4).astype(np.int32)
    me.vertices.add(len(v))
    me.vertices.foreach_set("co", v.ravel())
    me.loops.add(f.size)
    me.loops.foreach_set("vertex_index", f.ravel())
    me.polygons.add(len(f))
    me.polygons.foreach_set("loop_start", np.arange(0, f.size, 4, dtype=np.int32))
    me.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
    me.update()
    o = bpy.data.objects.new(nom, me)
    sc.collection.objects.link(o)
    return o


k = S.get("maille", 2)
# fine terrain within `pres` km of the camera, 4 times coarser far away (slightly lower, so that it never sticks out)
if S.get("pres"):
    KC = 4
    g_ = h[::KC, ::KC]
    Hc, Wc = g_.shape
    cx_ = X0 + np.arange(Wc) * P * KC
    cy_ = Y1 - np.arange(Hc) * P * KC
    dm = np.full((Hc, Wc), 1e9, np.float32)
    for q_ in S["camera"][::6]:
        for ex_, ey_ in ((q_[1], q_[2]), (q_[4], q_[5])):
            dm = np.minimum(dm, np.hypot(cx_[None] - ex_, cy_[:, None] - ey_))
    pr = dm < S["pres"]

    def garder(ob, m):  # keeps only the faces selected by m (one value per face)
        import bmesh

        me = ob.data
        n = len(me.vertices)
        v = np.empty(n * 3, np.float32)
        me.vertices.foreach_get("co", v)
        l = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", l)
        l = l.reshape(-1, 4)[m.ravel()]
        u, inv = np.unique(l, return_inverse=True)
        mx = bpy.data.meshes.new(me.name + "_")
        mx.vertices.add(len(u))
        mx.vertices.foreach_set("co", v.reshape(-1, 3)[u].ravel())
        mx.loops.add(l.size)
        mx.loops.foreach_set("vertex_index", inv.astype(np.int32).ravel())
        mx.polygons.add(len(l))
        mx.polygons.foreach_set("loop_start", np.arange(0, l.size, 4, dtype=np.int32))
        mx.polygons.foreach_set("use_smooth", np.ones(len(l), bool))
        mx.update()
        ob.data = mx
        bpy.data.meshes.remove(me)
        return len(l)

    o = grille("massif", h, X0, Y1, P)
    F_ = np.repeat(np.repeat(pr, KC, 0), KC, 1)[: h.shape[0] - 1, : h.shape[1] - 1]
    nf = garder(o, F_)
    ol = grille("loin", g_ - 0.012, X0, Y1, P * KC)
    co_ = pr[:-1, :-1]
    e_ = co_.copy()
    e_[1:-1, 1:-1] = co_[1:-1, 1:-1] & co_[:-2, 1:-1] & co_[2:, 1:-1] & co_[1:-1, :-2] & co_[1:-1, 2:]
    nl = garder(ol, ~e_)
    print("faces", nf, nl, flush=True)
else:
    o = grille("massif", h[::k, ::k], X0, Y1, P * k)
    ol = None
bc, (br, bv, bb) = S.get("brume", [60, [0.55, 0.65, 0.85]])
m = bpy.data.materials.new("roche")
m.use_nodes = True
nt = m.node_tree
L = nt.links.new
nt.nodes.clear()
sor = noeud(nt, "ShaderNodeOutputMaterial")
bs = noeud(nt, "ShaderNodeBsdfPrincipled")
bs.inputs["Roughness"].default_value = 0.85
g = noeud(nt, "ShaderNodeNewGeometry")
mp = noeud(nt, "ShaderNodeMapping")
sx, sy = (C["X1"] - C["X0"]) / 1000, (C["Y1"] - C["Y0"]) / 1000
mp.inputs["Scale"].default_value = (1 / sx, 1 / sy, 0)
mp.inputs["Location"].default_value = (-X0 / sx, -(C["Y0"] / 1000) / sy, 0)
L(g.outputs["Position"], mp.inputs["Vector"])
im = noeud(nt, "ShaderNodeTexImage")
im.image = bpy.data.images.load(D + S.get("sat", "sat.jpg"))
im.interpolation = "Cubic"
im.extension = "EXTEND"
L(mp.outputs[0], im.inputs[0])
hs = noeud(nt, "ShaderNodeHueSaturation")
hs.inputs["Saturation"].default_value = S.get("saturation", 0.85)
hs.inputs["Value"].default_value = S.get("valeur", 1.35)
L(im.outputs[0], hs.inputs["Color"])
te = noeud(nt, "ShaderNodeVectorMath", operation="MULTIPLY")
te.inputs[1].default_value = S.get("teinte", [1, 1, 1])
L(hs.outputs[0], te.inputs[0])
nd = noeud(nt, "ShaderNodeTexNoise")
nd.inputs["Scale"].default_value = 22
nd.inputs["Detail"].default_value = 8
nd.inputs["Roughness"].default_value = 0.7
L(g.outputs["Position"], nd.inputs["Vector"])
md = noeud(nt, "ShaderNodeMapRange")
md.inputs[1].default_value = 0.3
md.inputs[2].default_value = 0.7
md.inputs[3].default_value = 0.72
md.inputs[4].default_value = 1.22
L(nd.outputs[0], md.inputs[0])
ts = noeud(nt, "ShaderNodeVectorMath", operation="SCALE")
L(te.outputs[0], ts.inputs[0])
L(md.outputs[0], ts.inputs["Scale"])
L(ts.outputs[0], bs.inputs["Base Color"])
# {"force":.75,"vert":[z0,z1],"neige":[z0,z1]}: green valleys, red slopes, snow; irregular limits, the satellite photo keeps its grain
if S.get("etages"):
    EG = S["etages"]

    def ma(op, a, b=0.0, c=None):
        q = noeud(nt, "ShaderNodeMath", operation=op)
        for i_, v_ in enumerate((a, b) if c is None else (a, b, c)):
            if hasattr(v_, "links"):
                L(v_, q.inputs[i_])
            else:
                q.inputs[i_].default_value = v_
        return q.outputs[0]

    def pal(x, a, b):
        q = noeud(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        L(x, q.inputs[0])
        q.inputs[1].default_value, q.inputs[2].default_value = a, b
        return q.outputs[0]

    def mel(f, a, b, mode="MIX"):
        q = noeud(nt, "ShaderNodeMix", data_type="RGBA", blend_type=mode)
        L(f, q.inputs[0]) if hasattr(f, "links") else setattr(q.inputs[0], "default_value", f)
        for v_, i_ in ((a, 6), (b, 7)):
            if hasattr(v_, "links"):
                L(v_, q.inputs[i_])
            else:
                q.inputs[i_].default_value = (*v_, 1)
        return q.outputs[2]

    zs = noeud(nt, "ShaderNodeSeparateXYZ")
    L(g.outputs["Position"], zs.inputs[0])
    ns = noeud(nt, "ShaderNodeSeparateXYZ")
    L(g.outputs["Normal"], ns.inputs[0])
    n1 = noeud(nt, "ShaderNodeTexNoise")
    n1.inputs["Scale"].default_value = 1.1
    n1.inputs["Detail"].default_value = 9
    n1.inputs["Roughness"].default_value = 0.68
    L(g.outputs["Position"], n1.inputs["Vector"])
    z_ = ma("ADD", zs.outputs["Z"], ma("MULTIPLY", ma("SUBTRACT", n1.outputs[0], 0.5), EG.get("desordre", 1.5)))
    n2 = noeud(nt, "ShaderNodeTexNoise")
    n2.inputs["Scale"].default_value = 3.7
    n2.inputs["Detail"].default_value = 6
    L(g.outputs["Position"], n2.inputs["Vector"])
    bw = noeud(nt, "ShaderNodeRGBToBW")
    L(ts.outputs[0], bw.inputs[0])
    lu = ma("MINIMUM", ma("ADD", ma("MULTIPLY", bw.outputs[0], EG.get("grain", 3.6)), 0.38), 1.9)
    ve = mel(pal(n2.outputs[0], 0.38, 0.62), EG.get("c_vert", [0.050, 0.135, 0.022]), EG.get("c_vert2", [0.135, 0.190, 0.040]))
    ro = mel(pal(n2.outputs[0], 0.40, 0.60), EG.get("c_rouge", [0.36, 0.085, 0.030]), EG.get("c_rouge2", [0.30, 0.150, 0.070]))
    v0, v1 = EG.get("vert", [2.5, 3.3])
    t0 = mel(pal(z_, v0, v1), ve, ro)
    r0 = EG.get("roche", [4.0, 4.9])
    t1 = mel(pal(z_, *r0), t0, EG.get("c_roche", [0.17, 0.125, 0.115]))
    sc_ = noeud(nt, "ShaderNodeVectorMath", operation="SCALE")
    L(t1, sc_.inputs[0])
    L(lu, sc_.inputs["Scale"])
    e1 = mel(EG.get("force", 0.75), ts.outputs[0], sc_.outputs[0])
    nz = ma(
        "MULTIPLY",
        pal(z_, *EG.get("neige", [4.3, 5.2])),
        pal(ma("ADD", ns.outputs["Z"], ma("MULTIPLY", ma("SUBTRACT", n2.outputs[0], 0.5), 0.35)), *EG.get("pente", [0.40, 0.62])),
    )
    e2 = mel(ma("MULTIPLY", nz, EG.get("neige_force", 1.0)), e1, EG.get("c_neige", [0.80, 0.84, 0.90]))
    L(e2, bs.inputs["Base Color"])
# rivers and lakes (eau.png, same extent as the map): glacial water, smooth, a little foam
if S.get("eau"):
    X_ = json.load(open(D + "topo.json"))
    ei = noeud(nt, "ShaderNodeTexImage")
    ei.image = bpy.data.images.load(D + "eau.png")
    ei.image.colorspace_settings.name = "Non-Color"
    ei.extension = "CLIP"
    em_ = noeud(nt, "ShaderNodeMapping")
    tx, ty = X_[1] - X_[0], X_[3] - X_[2]
    em_.inputs["Scale"].default_value = (1 / tx, 1 / ty, 0)
    em_.inputs["Location"].default_value = (-X_[0] / tx, -X_[2] / ty, 0)
    L(g.outputs["Position"], em_.inputs[0])
    L(em_.outputs[0], ei.inputs[0])
    en = noeud(nt, "ShaderNodeTexNoise")
    en.inputs["Scale"].default_value = 70
    en.inputs["Detail"].default_value = 7
    L(g.outputs["Position"], en.inputs["Vector"])
    ec_ = mel(pal(en.outputs[0], 0.56, 0.74), (0.055, 0.175, 0.185), (0.42, 0.52, 0.50))
    fe = pal(ei.outputs[0], 0.35, 0.65)
    be = pal(ei.outputs[0], 0.02, 0.35)
    so = bs.inputs["Base Color"].links[0].from_socket
    e1_ = mel(ma("MULTIPLY", be, 0.7), so, (0.30, 0.27, 0.22))
    L(mel(fe, e1_, ec_), bs.inputs["Base Color"])
    L(ma("SUBTRACT", 0.85, ma("MULTIPLY", fe, 0.60)), bs.inputs["Roughness"])
TOPO = None
# {"onde":[[frame,x,y,radius],...]}: the topographic map draped over the terrain; inside the wave, the real mountain
if S.get("topo"):
    X_ = json.load(open(D + "topo.json"))
    ti = noeud(nt, "ShaderNodeTexImage")
    ti.image = bpy.data.images.load(D + "topo.jpg")
    ti.interpolation = "Linear"
    ti.extension = "EXTEND"
    tm = noeud(nt, "ShaderNodeMapping")
    tx, ty = X_[1] - X_[0], X_[3] - X_[2]
    tm.inputs["Scale"].default_value = (1 / tx, 1 / ty, 0)
    tm.inputs["Location"].default_value = (-X_[0] / tx, -X_[2] / ty, 0)
    L(g.outputs["Position"], tm.inputs[0])
    L(tm.outputs[0], ti.inputs[0])
    xyz = noeud(nt, "ShaderNodeSeparateXYZ")
    L(g.outputs["Position"], xyz.inputs[0])
    TOPO = [noeud(nt, "ShaderNodeValue") for _ in range(3)]
    M2 = lambda op, a, b: (
        lambda q: ([L(v, q.inputs[i]) if hasattr(v, "links") else setattr(q.inputs[i], "default_value", v) for i, v in enumerate((a, b))], q.outputs[0])[1]
    )(noeud(nt, "ShaderNodeMath", operation=op))

    def PA(x, a, b):
        q = noeud(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        L(x, q.inputs[0])
        q.inputs[1].default_value, q.inputs[2].default_value = a, b
        return q.outputs[0]

    dx, dy = M2("SUBTRACT", xyz.outputs["X"], TOPO[0].outputs[0]), M2("SUBTRACT", xyz.outputs["Y"], TOPO[1].outputs[0])
    di = M2("SQRT", M2("ADD", M2("MULTIPLY", dx, dx), M2("MULTIPLY", dy, dy)), 0.0)
    nn = noeud(nt, "ShaderNodeTexNoise")
    nn.inputs["Scale"].default_value = 1.3
    nn.inputs["Detail"].default_value = 7
    L(g.outputs["Position"], nn.inputs["Vector"])
    ec = M2("SUBTRACT", M2("ADD", di, M2("MULTIPLY", M2("SUBTRACT", nn.outputs[0], 0.5), 1.1)), TOPO[2].outputs[0])
    bo = M2(
        "MULTIPLY",
        M2("MULTIPLY", PA(xyz.outputs["X"], X_[0] + 0.2, X_[0] + 2.5), M2("SUBTRACT", 1.0, PA(xyz.outputs["X"], X_[1] - 2.5, X_[1] - 0.2))),
        M2("MULTIPLY", PA(xyz.outputs["Y"], X_[2] + 0.1, X_[2] + 1.0), M2("SUBTRACT", 1.0, PA(xyz.outputs["Z"], *S["topo"].get("reel", (4.3, 5.2))))),
    )
    fa = M2("MULTIPLY", PA(ec, -0.10, 0.10), bo)
    an = M2("MULTIPLY", M2("MULTIPLY", PA(ec, -0.05, 0.0), M2("SUBTRACT", 1.0, PA(ec, 0.0, 0.07))), bo)
    so = bs.inputs["Base Color"].links[0].from_socket
    q = noeud(nt, "ShaderNodeMix", data_type="RGBA")
    L(fa, q.inputs[0])
    L(so, q.inputs[6])
    pv = noeud(nt, "ShaderNodeVectorMath", operation="SCALE")
    L(ti.outputs[0], pv.inputs[0])
    pv.inputs["Scale"].default_value = S["topo"].get("clair", 0.62)
    L(pv.outputs[0], q.inputs[7])
    L(q.outputs[2], bs.inputs["Base Color"])
    bs.inputs["Emission Color"].default_value = (1, 0.55, 0.12, 1)
    L(M2("MULTIPLY", an, S["topo"].get("anneau", 0.9)), bs.inputs["Emission Strength"])
b0 = None  # rock and snow grain, finer than the 20 m of the elevation data
for ech, force in ((9, 0.05), (40, 0.018), (170, 0.006)):
    n = noeud(nt, "ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = ech
    n.inputs["Detail"].default_value = 5
    n.inputs["Roughness"].default_value = 0.62
    L(g.outputs["Position"], n.inputs["Vector"])
    b = noeud(nt, "ShaderNodeBump")
    b.inputs["Distance"].default_value = force
    b.inputs["Strength"].default_value = S.get("grain", 0.8)
    L(n.outputs[0], b.inputs["Height"])
    if b0:
        L(b0.outputs[0], b.inputs["Normal"])
    b0 = b
L(b0.outputs[0], bs.inputs["Normal"])
surface = bs.outputs[0]
# {"nom":PHOTO, "cles":[[frame, opacity 0-1], ...]}: the photo spread over what the camera saw
for ph in S.get("photos", []):
    v = json.load(open(f"work/vues3d/{ph['nom']}.json"))
    em = bpy.data.objects.new("proj", None)
    sc.collection.objects.link(em)
    em.location = (v["x"], v["y"], v["z"])
    a_, t_, r_ = math.radians(v["azimut"]), math.radians(v["hauteur"]), math.radians(v["roulis"])
    from mathutils import Matrix

    em.matrix_world = Matrix.Translation(em.location) @ Matrix.Rotation(-a_, 4, "Z") @ Matrix.Rotation(math.pi / 2 + t_, 4, "X") @ Matrix.Rotation(-r_, 4, "Z")
    im2 = bpy.data.images.load(os.path.abspath(f"work/vues3d/{ph['nom']}.png"))
    im2.alpha_mode = "CHANNEL_PACKED"
    rap = im2.size[0] / im2.size[1]
    fo = v["focale"] / 36
    tc = noeud(nt, "ShaderNodeTexCoord")
    tc.object = em
    s3 = noeud(nt, "ShaderNodeSeparateXYZ")
    L(tc.outputs["Object"], s3.inputs[0])
    uv = noeud(nt, "ShaderNodeCombineXYZ")
    for ax, kk in (("X", fo), ("Y", fo * rap)):
        q = noeud(nt, "ShaderNodeMath", operation="DIVIDE")
        L(s3.outputs[ax], q.inputs[0])
        L(s3.outputs["Z"], q.inputs[1])
        q2 = noeud(nt, "ShaderNodeMath", operation="MULTIPLY_ADD")
        q2.inputs[1].default_value = -kk
        q2.inputs[2].default_value = 0.5
        L(q.outputs[0], q2.inputs[0])
        L(q2.outputs[0], uv.inputs[ax])
    ti = noeud(nt, "ShaderNodeTexImage")
    ti.image = im2
    ti.interpolation = "Cubic"
    ti.extension = "CLIP"
    L(uv.outputs[0], ti.inputs[0])
    at = o.data.attributes.new("vu_" + ph["nom"], "FLOAT", "POINT")
    at.data.foreach_set("value", np.load(f"work/vues3d/{ph['nom']}_vu.npy")[::k, ::k].ravel().astype(np.float32))
    av = noeud(nt, "ShaderNodeAttribute")
    av.attribute_name = "vu_" + ph["nom"]
    dv = noeud(nt, "ShaderNodeMath", operation="LESS_THAN")
    dv.inputs[1].default_value = 0
    L(s3.outputs["Z"], dv.inputs[0])
    m1 = noeud(nt, "ShaderNodeMath", operation="MULTIPLY")
    L(ti.outputs["Alpha"], m1.inputs[0])
    L(av.outputs["Fac"], m1.inputs[1])
    m2 = noeud(nt, "ShaderNodeMath", operation="MULTIPLY")
    L(m1.outputs[0], m2.inputs[0])
    L(dv.outputs[0], m2.inputs[1])
    m3 = noeud(nt, "ShaderNodeMath", operation="MULTIPLY")
    L(m2.outputs[0], m3.inputs[0])
    m3.inputs[1].default_value = 1
    ph["_n"] = m3
    e2 = noeud(nt, "ShaderNodeEmission")
    L(ti.outputs["Color"], e2.inputs[0])
    mm = noeud(nt, "ShaderNodeMixShader")
    L(m3.outputs[0], mm.inputs[0])
    L(surface, mm.inputs[1])
    L(e2.outputs[0], mm.inputs[2])
    surface = mm.outputs[0]
LIG = None
# "niveau":[[frame, altitude_km],...]: the current line, lit, and a thin line every "pas_niveau" km below it
if S.get("niveau"):
    sp = noeud(nt, "ShaderNodeSeparateXYZ")
    L(g.outputs["Position"], sp.inputs[0])
    cd = noeud(nt, "ShaderNodeCameraData")
    sn = noeud(nt, "ShaderNodeSeparateXYZ")
    L(g.outputs["True Normal"], sn.inputs[0])

    def ma(op, a, b=None, c=None):
        q = noeud(nt, "ShaderNodeMath", operation=op)
        for i_, v in enumerate((a, b, c)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                q.inputs[i_].default_value = v
            else:
                L(v, q.inputs[i_])
        return q.outputs[0]

    pe = ma("SQRT", ma("SUBTRACT", 1.0001, ma("MULTIPLY", sn.outputs["Z"], sn.outputs["Z"])))
    ep = ma("MULTIPLY", ma("MULTIPLY", cd.outputs["View Distance"], S.get("epais_niveau", 0.0011)), ma("MAXIMUM", pe, 0.2))
    LIG = noeud(nt, "ShaderNodeValue")
    vif = ma("LESS_THAN", ma("ABSOLUTE", ma("SUBTRACT", sp.outputs["Z"], LIG.outputs[0])), ma("MULTIPLY", ep, 1.6))
    pn = S.get("pas_niveau", 0.5)
    dz = ma("MULTIPLY", ma("ABSOLUTE", ma("SUBTRACT", ma("FRACT", ma("ADD", ma("DIVIDE", sp.outputs["Z"], pn), 0.5)), 0.5)), pn)
    fin = ma(
        "MULTIPLY", ma("MULTIPLY", ma("LESS_THAN", dz, ma("MULTIPLY", ep, 0.55)), ma("LESS_THAN", sp.outputs["Z"], LIG.outputs[0])), S.get("force_lignes", 0.55)
    )
    e3 = noeud(nt, "ShaderNodeEmission")
    e3.inputs[0].default_value = (*S.get("couleur_niveau", [1, 0.16, 0.05]), 1)
    e3.inputs[1].default_value = S.get("lueur_niveau", 1.6)
    m4 = noeud(nt, "ShaderNodeMixShader")
    L(ma("MAXIMUM", vif, fin), m4.inputs[0])
    L(surface, m4.inputs[1])
    L(e3.outputs[0], m4.inputs[2])
    surface = m4.outputs[0]


def voile(nt, shader):  # aerial perspective: distance turns blue
    cd = noeud(nt, "ShaderNodeCameraData")
    e = noeud(nt, "ShaderNodeEmission")
    e.inputs[0].default_value = (br, bv, bb, 1)
    q = noeud(nt, "ShaderNodeMath", operation="DIVIDE")
    q.inputs[1].default_value = -bc
    nt.links.new(cd.outputs["View Distance"], q.inputs[0])
    x = noeud(nt, "ShaderNodeMath", operation="EXPONENT")
    nt.links.new(q.outputs[0], x.inputs[0])
    mx = noeud(nt, "ShaderNodeMixShader")
    nt.links.new(x.outputs[0], mx.inputs[0])
    nt.links.new(e.outputs[0], mx.inputs[1])
    nt.links.new(shader, mx.inputs[2])
    lp = noeud(nt, "ShaderNodeLightPath")
    m2 = noeud(nt, "ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Camera Ray"], m2.inputs[0])
    nt.links.new(shader, m2.inputs[1])
    nt.links.new(mx.outputs[0], m2.inputs[2])
    return m2.outputs[0]


L(voile(nt, surface), sor.inputs[0])
o.data.materials.append(m)
ol and ol.data.materials.append(m)
w = bpy.data.worlds.new("ciel")
sc.world = w
w.use_nodes = True
nt = w.node_tree
L = nt.links.new
bg = next(n for n in nt.nodes if n.type == "BACKGROUND")
tc = noeud(nt, "ShaderNodeTexCoord")
sp = noeud(nt, "ShaderNodeSeparateXYZ")
L(tc.outputs["Generated"], sp.inputs[0])
r = noeud(nt, "ShaderNodeValToRGB")
L(sp.outputs["Z"], r.inputs[0])
L(r.outputs[0], bg.inputs[0])
ho, ze = S.get("ciel", [[0.75, 0.82, 0.95], [0.08, 0.2, 0.5]])
r.color_ramp.elements[0].color = (*ho, 1)
r.color_ramp.elements[1].color = (*ze, 1)
r.color_ramp.elements[1].position = 0.55
bg.inputs[1].default_value = S.get("force_ciel", 0.8)

# computed atmosphere (multiple scattering) and cirrus, as in temple_realistic.py; {"force":.12,"altitude":3500,"brume":.7,"ozone":1.6}
if S.get("ciel_physique"):
    cp = S["ciel_physique"]
    _az, _el = S["soleil"][:2]
    nt = w.node_tree
    sk = nt.nodes.new("ShaderNodeTexSky")
    sk.sky_type = "MULTIPLE_SCATTERING"
    sk.sun_disc = False
    sk.sun_elevation = math.radians(_el)
    sk.sun_rotation = math.radians(_az)
    sk.altitude = cp.get("altitude", 3500)
    sk.aerosol_density = cp.get("brume", 0.7)
    sk.ozone_density = cp.get("ozone", 1.6)
    nt.links.new(sk.outputs[0], bg.inputs[0])
    # below the horizon: the pale mist, never a blue "sea"
    _t = nt.nodes.new("ShaderNodeTexCoord")
    _s = nt.nodes.new("ShaderNodeSeparateXYZ")
    _m = nt.nodes.new("ShaderNodeMath")
    _m.operation = "MAXIMUM"
    _m.inputs[1].default_value = 0.012
    _c = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(_t.outputs["Generated"], _s.inputs[0])
    nt.links.new(_s.outputs["Z"], _m.inputs[0])
    nt.links.new(_s.outputs["X"], _c.inputs["X"])
    nt.links.new(_s.outputs["Y"], _c.inputs["Y"])
    nt.links.new(_m.outputs[0], _c.inputs["Z"])
    nt.links.new(_c.outputs[0], sk.inputs[0])
    for l_ in list(bg.inputs[1].links):
        nt.links.remove(l_)
    bg.inputs[1].default_value = cp.get("force", 0.12)

    def nd(nt, t, **k):
        n = nt.nodes.new(t)
        [setattr(n, a, b) for a, b in k.items()]
        return n

    def pose(me, nom, loc):
        o_ = bpy.data.objects.new(nom, me)
        sc.collection.objects.link(o_)
        o_.location = loc
        return o_

    if S.get("cirrus", 0.75):
        z0 = 95
        me = bpy.data.meshes.new("cirrus")
        q = 950
        me.from_pydata([(-q, -q, 0), (q, -q, 0), (q, q, 0), (-q, q, 0)], [], [(0, 1, 2, 3)])
        m = bpy.data.materials.new("nu_cirrus")
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        L = nt.links.new
        tc = nd(nt, "ShaderNodeTexCoord")
        CIR = nd(nt, "ShaderNodeMapping")
        CIR.inputs["Rotation"].default_value[2] = 0.55
        L(tc.outputs["Object"], CIR.inputs[0])

        def no(ech, det, ex, src, rug=0.6):
            a = nd(nt, "ShaderNodeMapping")
            a.inputs["Scale"].default_value = ex
            L(src, a.inputs[0])
            t = nd(nt, "ShaderNodeTexNoise")
            t.inputs["Scale"].default_value = ech
            t.inputs["Detail"].default_value = det
            t.inputs["Roughness"].default_value = rug
            L(a.outputs[0], t.inputs["Vector"])
            return t

        wa = no(0.0105, 3, (1, 1, 1), CIR.outputs[0])
        wv = nd(nt, "ShaderNodeVectorMath", operation="MULTIPLY_ADD")
        L(wa.outputs[1], wv.inputs[0])
        wv.inputs[1].default_value = (94, 94, 0)
        L(CIR.outputs[0], wv.inputs[2])
        fi = no(0.071, 11, (0.16, 1, 1), wv.outputs[0], 0.66)
        ma = no(0.0095, 4, (0.6, 1, 1), CIR.outputs[0])

        def mr(x, a, b, c=0.0, d=1.0):
            q = nd(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
            L(x, q.inputs[0])
            [setattr(q.inputs[i_ + 1], "default_value", v) for i_, v in enumerate((a, b, c, d))]
            return q.outputs[0]

        def mu(a, b):
            q = nd(nt, "ShaderNodeMath", operation="MULTIPLY")
            L(a, q.inputs[0])
            L(b, q.inputs[1]) if not isinstance(b, (int, float)) else setattr(q.inputs[1], "default_value", b)
            return q.outputs[0]

        cd = nd(nt, "ShaderNodeCameraData")
        al = mu(mu(mr(fi.outputs[0], 0.44, 0.80), mr(ma.outputs[0], 0.44, 0.62)), mu(mr(cd.outputs["View Distance"], 270, 800, 1, 0), S.get("cirrus", 0.75)))
        e = nd(nt, "ShaderNodeEmission")
        e.inputs[0].default_value = (*S.get("couleur_cirrus", [1, 0.90, 0.82]), 1)
        e.inputs[1].default_value = S.get("force_cirrus", 1.0)
        tr = nd(nt, "ShaderNodeBsdfTransparent")
        mx = nd(nt, "ShaderNodeMixShader")
        L(al, mx.inputs[0])
        L(tr.outputs[0], mx.inputs[1])
        L(e.outputs[0], mx.inputs[2])
        ou = nd(nt, "ShaderNodeOutputMaterial")
        L(mx.outputs[0], ou.inputs[0])
        me.materials.append(m)
        ci = pose(me, "cirrus", (0, 0, z0))
        for kk in ("visible_diffuse", "visible_shadow", "visible_volume_scatter"):
            setattr(ci, kk, False)


az, el, f = S.get("soleil", [110, 12, 4])
s = bpy.data.lights.new("soleil", "SUN")
s.energy = f
s.angle = 0.009
s.color = S.get("couleur_soleil", [1, 0.8, 0.55])
so = bpy.data.objects.new("soleil", s)
sc.collection.objects.link(so)
a, e = math.radians(az), math.radians(el)
so.rotation_euler = Vector((math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e))).to_track_quat("Z", "Y").to_euler()
if S.get("nuages"):
    z, ep, de = S["nuages"]
    bpy.ops.mesh.primitive_cube_add(size=1, location=((X0 + C["X1"] / 1000) / 2, (Y1 + C["Y0"] / 1000) / 2, z))
    cu = bpy.context.object
    cu.scale = (sx * 1.6, sy * 1.6, ep)
    m = bpy.data.materials.new("nuages")
    m.use_nodes = True
    nt = m.node_tree
    L = nt.links.new
    nt.nodes.clear()
    sor = noeud(nt, "ShaderNodeOutputMaterial")
    v = noeud(nt, "ShaderNodeVolumePrincipled")
    v.inputs["Anisotropy"].default_value = 0.35
    v.inputs["Color"].default_value = (1, 1, 1, 1)
    L(v.outputs[0], sor.inputs["Volume"])
    g = noeud(nt, "ShaderNodeNewGeometry")
    n = noeud(nt, "ShaderNodeTexNoise", noise_dimensions="4D")
    n.name = "N"
    n.inputs["Scale"].default_value = S.get("ech_nuages", 0.55)
    n.inputs["Detail"].default_value = 5
    L(g.outputs["Position"], n.inputs["Vector"])
    sp = noeud(nt, "ShaderNodeSeparateXYZ")
    L(g.outputs["Position"], sp.inputs[0])
    mr = noeud(nt, "ShaderNodeMapRange")
    mr.inputs[1].default_value = z - ep / 2
    mr.inputs[2].default_value = z + ep / 2
    mr.inputs[3].default_value = S.get("plein", 0.62)
    mr.inputs[4].default_value = -0.25
    L(sp.outputs["Z"], mr.inputs[0])
    ad = noeud(nt, "ShaderNodeMath", operation="ADD")
    L(n.outputs[0], ad.inputs[0])
    L(mr.outputs[0], ad.inputs[1])
    m3 = noeud(nt, "ShaderNodeMapRange")
    m3.inputs[1].default_value = 0.62
    m3.inputs[2].default_value = 0.82
    m3.inputs[4].default_value = de
    L(ad.outputs[0], m3.inputs[0])
    L(m3.outputs[0], v.inputs["Density"])
    cu.data.materials.append(m)
fil = None
if S.get("fil"):
    pts = [p for j in T["jours"] if j["j"] in S.get("jours", ["J2", "J3", "J4", "J5", "J6", "J7"]) for p in j["trace"]]
    cu = bpy.data.curves.new("fil", "CURVE")
    cu.dimensions = "3D"
    sp = cu.splines.new("POLY")
    sp.points.add(len(pts) - 1)
    la = S.get("largeur", 0.02)
    dz = S.get("dessus", 0.02)
    for q, (x, y, z) in zip(sp.points, pts):
        x, y = x / 1000, y / 1000
        q.co = (x, y, alt(x, y) + dz, 1)
    cu.bevel_depth = la
    cu.bevel_resolution = 3
    fil = bpy.data.objects.new("fil", cu)
    sc.collection.objects.link(fil)
    m = bpy.data.materials.new("or")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    sor = noeud(nt, "ShaderNodeOutputMaterial")
    e = noeud(nt, "ShaderNodeEmission")
    e.inputs[0].default_value = (*S.get("couleur_fil", [1, 0.42, 0.06]), 1)
    e.inputs[1].default_value = S.get("force_fil", 9)
    nt.links.new(e.outputs[0], sor.inputs[0])
    cu.materials.append(m)


def matiere(nom, c, f=0, metal=0, rug=0.4):
    m = bpy.data.materials.new(nom)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    sor = noeud(nt, "ShaderNodeOutputMaterial")
    if f:
        e = noeud(nt, "ShaderNodeEmission")
        e.inputs[0].default_value = (*c, 1)
        e.inputs[1].default_value = f
    else:
        e = noeud(nt, "ShaderNodeBsdfPrincipled")
        e.inputs["Base Color"].default_value = (*c, 1)
        e.inputs["Metallic"].default_value = metal
        e.inputs["Roughness"].default_value = rug
    nt.links.new(voile(nt, e.outputs[0]) if not f else e.outputs[0], sor.inputs[0])
    return m


if S.get("faisceaux"):  # [place, height_km, radius_km, frame it lights up]
    mf = matiere("faisceau", S.get("couleur_fil", [1, 0.42, 0.06]), S.get("force_faisceau", 3))
    F = []
    nt = mf.node_tree
    e_ = next(n for n in nt.nodes if n.type == "EMISSION")
    tr = noeud(nt, "ShaderNodeBsdfTransparent")
    mx = noeud(nt, "ShaderNodeMixShader")
    tc = noeud(nt, "ShaderNodeTexCoord")
    sz = noeud(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sz.inputs[0])
    lw = noeud(nt, "ShaderNodeLayerWeight")
    fa = noeud(nt, "ShaderNodeMath", operation="SUBTRACT")
    fa.inputs[0].default_value = 1
    nt.links.new(lw.outputs["Facing"], fa.inputs[1])
    iv = noeud(nt, "ShaderNodeMath", operation="SUBTRACT")
    iv.inputs[0].default_value = 1
    nt.links.new(sz.outputs["Z"], iv.inputs[1])
    pr = noeud(nt, "ShaderNodeMath", operation="MULTIPLY")
    nt.links.new(fa.outputs[0], pr.inputs[0])
    nt.links.new(iv.outputs[0], pr.inputs[1])
    p2 = noeud(nt, "ShaderNodeMath", operation="MULTIPLY")
    nt.links.new(pr.outputs[0], p2.inputs[0])
    p2.inputs[1].default_value = S.get("opacite_faisceau", 0.75)
    nt.links.new(p2.outputs[0], mx.inputs[0])
    nt.links.new(tr.outputs[0], mx.inputs[1])
    nt.links.new(e_.outputs[0], mx.inputs[2])
    nt.links.new(mx.outputs[0], next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL").inputs[0])
    for n, ht, ra, t0 in S["faisceaux"]:
        x, y, _ = T["lieux"][n]
        x, y = x / 1000, y / 1000
        bpy.ops.mesh.primitive_cylinder_add(radius=ra, depth=1, vertices=12, location=(x, y, alt(x, y)))
        q = bpy.context.object
        q.data.transform(__import__("mathutils").Matrix.Translation((0, 0, 0.5)))
        q.data.materials.append(mf)
        F.append((q, ht, t0))
# [text, x,y,z (z null = on the ground), height_km, facing_azimuth, [first frame, end of the rise] or null]
if S.get("lettres"):
    ml = matiere("lettres", S.get("couleur_lettres", [0.95, 0.72, 0.35]), 0, 1, 0.28)
    q = next(n for n in ml.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    q.inputs["Emission Color"].default_value = (*S.get("lueur_couleur", [1, 0.8, 0.5]), 1)
    q.inputs["Emission Strength"].default_value = S.get("lueur_lettres", 0.45)
    LE = []
    for t, x, y, z, ht, azi, lv in S["lettres"]:
        cu = bpy.data.curves.new(t, "FONT")
        cu.body = t
        cu.align_x = "CENTER"
        cu.size = ht / 0.7
        cu.extrude = ht * 0.09
        cu.bevel_depth = ht * 0.012
        cu.space_character = 1.12
        if S.get("police"):
            cu.font = bpy.data.fonts.load(os.path.abspath(S["police"]))
        q = bpy.data.objects.new(t, cu)
        sc.collection.objects.link(q)
        q.rotation_euler = (math.pi / 2, 0, math.radians(180 - azi))
        q.location = (x, y, alt(x, y) - 0.02 if z is None else z)
        cu.materials.append(ml)
        LE.append((q, q.location.z, ht, lv))
    if S.get("efface_lettres"):  # [start, end]: the letters dissolve before the camera flies through them
        nt = ml.node_tree
        ou = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
        su = ou.inputs[0].links[0].from_socket
        tr = noeud(nt, "ShaderNodeBsdfTransparent")
        EFF = noeud(nt, "ShaderNodeMixShader")
        nt.links.new(su, EFF.inputs[1])
        nt.links.new(tr.outputs[0], EFF.inputs[2])
        nt.links.new(EFF.outputs[0], ou.inputs[0])
TO = []
if S.get("tours"):  # [x,y,base_km,count,first_frame,frames_between]: stacked Eiffel towers
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from tower_stack import tour

    me = tour(matiere("fer", S.get("couleur_tours", [0.75, 0.03, 0.015]), 0, 0.1, 0.5), S.get("gras", 1))
    tx, ty, tb, nb, t0, dt = S["tours"]
    for n in range(nb):
        q = bpy.data.objects.new(f"tour{n}", me)
        sc.collection.objects.link(q)
        q.location = (tx, ty, tb + n * 0.33)
        TO.append((q, tb + n * 0.33, t0 + n * dt))
cam, co = new_camera(sc, "cam")
cam.clip_end = 1600
cam.clip_start = 0.002
cam.sensor_width = 36


def courbe(K, t):  # monotone Hermite curve through the given frames
    K = np.array(K, float)
    x, y = K[:, 0], K[:, 1:]
    if len(x) == 1 or t <= x[0]:
        return y[0]
    if t >= x[-1]:
        return y[-1]
    d = np.diff(y, axis=0) / np.diff(x)[:, None]
    m = np.zeros_like(y)
    m[1:-1] = np.where(d[:-1] * d[1:] > 0, 2 * d[:-1] * d[1:] / (d[:-1] + d[1:] + 1e-12), 0) if S.get("monotone") else (d[:-1] + d[1:]) / 2
    if S.get("elan"):
        m[0] = d[0]
        m[-1] = d[-1]
    i = int(np.searchsorted(x, t)) - 1
    hh = x[i + 1] - x[i]
    u = (t - x[i]) / hh
    return (2 * u**3 - 3 * u * u + 1) * y[i] + (u**3 - 2 * u * u + u) * hh * m[i] + (3 * u * u - 2 * u**3) * y[i + 1] + (u**3 - u * u) * hh * m[i + 1]


r = sc.render
r.engine = "CYCLES"
c = sc.cycles
p = metal_devices(only_metal)
c.device = "GPU"
c.samples = N
c.use_denoising = True
c.max_bounces = 4
c.volume_bounces = S.get("rebonds_nuages", 1)
c.use_adaptive_sampling = True
r.resolution_x, r.resolution_y, r.resolution_percentage = W, H, 100
r.image_settings.file_format = "JPEG"
r.image_settings.quality = 94
sc.view_settings.view_transform = S.get("vue", "AgX")
sc.view_settings.exposure = S.get("exposition", 0)
r.film_transparent = False
if S.get("persistant", True):
    r.use_persistent_data = True
try:
    sc.view_settings.look = S.get("look", "AgX - Medium High Contrast")
except TypeError:
    pass
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mist import brume as _b

BR = _b(S)


def _pose(i):
    q = courbe(S["camera"], i)
    co.location = q[:3]
    co.rotation_euler = (Vector(q[3:6]) - Vector(q[:3])).to_track_quat("-Z", "Y").to_euler()
    co.rotation_euler.rotate_axis("Z", math.radians(float(courbe(S["roulis"], i)[0])) if S.get("roulis") else 0)
    cam.lens = q[6]
    sol = alt(q[0], q[1])
    if q[2] < sol + S.get("garde", 0.03):
        co.location.z = sol + S.get("garde", 0.03)


EXT = "jpg"
# mask of the title alone: alpha = letters, R = lighting of the face, G = height within the letter, B = position within the word -> gilded later in 2D
if S.get("passe_lettres"):
    for o_ in sc.objects:
        if o_.type in ("MESH", "CURVE", "FONT", "VOLUME", "LIGHT") and o_ not in [q[0] for q in LE]:
            o_.hide_render = True
    BR = lambda n: None
    fil = None
    sc.world = None
    r.film_transparent = True
    sc.view_settings.view_transform = "Raw"
    sc.view_settings.look = "None"
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGBA"
    c.use_denoising = False
    EXT = "png"
    nt = ml.node_tree
    ou = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    tc = noeud(nt, "ShaderNodeTexCoord")
    s1 = noeud(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], s1.inputs[0])
    ge = noeud(nt, "ShaderNodeNewGeometry")
    do = noeud(nt, "ShaderNodeVectorMath", operation="DOT_PRODUCT")
    nt.links.new(ge.outputs["Normal"], do.inputs[0])
    do.inputs[1].default_value = Vector((0.35, -0.75, 0.56)).normalized()
    cc = noeud(nt, "ShaderNodeCombineColor")
    nt.links.new(do.outputs["Value"], cc.inputs[0])
    nt.links.new(s1.outputs["Y"], cc.inputs[1])
    nt.links.new(s1.outputs["X"], cc.inputs[2])
    em = noeud(nt, "ShaderNodeEmission")
    nt.links.new(cc.outputs[0], em.inputs[0])
    if S.get("efface_lettres"):
        nt.links.new(em.outputs[0], EFF.inputs[1])
    else:
        nt.links.new(em.outputs[0], ou.inputs[0])
if S.get("chaussee"):  # the road at the scale of the bus: a ribbon laid on its roadbed (route_large.py)
    G_ = json.load(open(D + "large.json"))
    q = np.array(G_["pts"])[G_["debut"] :]
    k_ = np.arange(0, len(q) - 1, 0.25)
    j_ = np.arange(len(q))
    q = np.stack([np.interp(k_, j_, q[:, i]) for i in range(3)], 1)
    t_ = np.gradient(q[:, :2], axis=0)
    t_ = np.stack([np.convolve(np.pad(t_[:, i], 6, mode="edge"), np.ones(13) / 13, "valid") for i in (0, 1)], 1)
    t_ /= np.linalg.norm(t_, axis=1)[:, None] + 1e-9
    n_ = np.stack([-t_[:, 1], t_[:, 0]], 1)
    U_ = np.linspace(-1, 1, 9)
    n0 = len(q)
    vv = np.zeros((n0, 9, 3), np.float32)
    for a, u in enumerate(U_):
        vv[:, a, :2] = q[:, :2] + n_ * u * G_["larg"] / 2
        vv[:, a, 2] = [max(z + 0.002, alt(x, y)) + 0.005 * (1 - abs(u) ** 6) for (x, y), z in zip(vv[:, a, :2], q[:, 2])]
    me = bpy.data.meshes.new("route")
    i_ = np.arange(n0 * 9).reshape(n0, 9)
    fa_ = np.stack([i_[:-1, :-1], i_[1:, :-1], i_[1:, 1:], i_[:-1, 1:]], -1).reshape(-1, 4)[:, ::-1]
    me.from_pydata(vv.reshape(-1, 3).tolist(), [], fa_.tolist())
    uv = me.uv_layers.new(name="uv")
    s_ = np.repeat(np.arange(n0) * 0.025, 9)
    w_ = np.tile(U_, n0)
    li = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", li)
    uv.data.foreach_set("uv", np.stack([w_[li], s_[li]], 1).ravel())
    me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    ob = bpy.data.objects.new("route", me)
    sc.collection.objects.link(ob)
    mr = bpy.data.materials.new("chaussee")
    mr.use_nodes = True
    ntr = mr.node_tree
    b_ = next(n for n in ntr.nodes if n.type == "BSDF_PRINCIPLED")
    b_.inputs["Roughness"].default_value = 0.9
    l_ = ntr.links.new
    at = noeud(ntr, "ShaderNodeUVMap")
    at.uv_map = "uv"
    sx_ = noeud(ntr, "ShaderNodeSeparateXYZ")
    l_(at.outputs[0], sx_.inputs[0])

    def ma(op, a, b=None, c=None):
        n = noeud(ntr, "ShaderNodeMath", operation=op)
        for i, v in enumerate((a, b, c)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                l_(v, n.inputs[i])
        return n.outputs[0]

    def bande(x, a, b):
        n = noeud(ntr, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        l_(x, n.inputs[0])
        n.inputs[1].default_value = a
        n.inputs[2].default_value = b
        return n.outputs[0]

    def melange(f, a, b):
        n = noeud(ntr, "ShaderNodeMix", data_type="RGBA")
        l_(f, n.inputs[0])
        for i, v in ((6, a), (7, b)):
            if isinstance(v, tuple):
                n.inputs[i].default_value = (*v, 1)
            else:
                l_(v, n.inputs[i])
        return n.outputs[2]

    au = ma("ABSOLUTE", sx_.outputs[0])
    ge_ = noeud(ntr, "ShaderNodeNewGeometry")
    no = noeud(ntr, "ShaderNodeTexNoise")
    no.inputs["Scale"].default_value = 15.0
    no.inputs["Detail"].default_value = 8
    l_(ge_.outputs["Position"], no.inputs["Vector"])
    no2 = noeud(ntr, "ShaderNodeTexNoise")
    no2.inputs["Scale"].default_value = 115.0
    no2.inputs["Detail"].default_value = 6
    l_(ge_.outputs["Position"], no2.inputs["Vector"])
    # worn, patched, dusty tarmac
    c_ = melange(bande(no.outputs[0], 0.35, 0.68), (0.105, 0.100, 0.098), (0.175, 0.160, 0.140))
    c_ = melange(ma("MULTIPLY", bande(no2.outputs[0], 0.52, 0.72), 0.55), c_, (0.24, 0.21, 0.17))
    # white lines worn away in places, dirt verges
    bo_ = ma("ADD", au, ma("MULTIPLY", ma("SUBTRACT", no2.outputs[0], 0.5), 0.16))
    tr = ma("MULTIPLY", ma("MULTIPLY", bande(au, 0.70, 0.73), ma("SUBTRACT", 1.0, bande(au, 0.78, 0.81))), bande(no2.outputs[0], 0.34, 0.46))
    c_ = melange(tr, c_, (0.80, 0.78, 0.72))
    c_ = melange(bande(bo_, 0.84, 0.96), c_, (0.36, 0.28, 0.19))
    l_(c_, b_.inputs["Base Color"])
    me.materials.append(mr)
BUS = None
# {"taille":km, "pos":[[x,y,z,heading,pitch,roll,wheel_turn], ...] one per frame}
if S.get("bus"):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../vehicles")
    from bus import bus as _bus

    BUS, ROU_, BAG = _bus(bpy, sc, S["bus"].get("couleurs"))
    BUS.scale = (S["bus"]["taille"],) * 3
    BUS.rotation_mode = "ZYX"
    PB = S["bus"]["pos"]
    BZ = [b.location.z for b in BAG]

    def _pb(i):
        x, y, z, a, t, ro, w = PB[min(max(int(i), 0), len(PB) - 1)]
        BUS.location = (x, y, z)
        BUS.rotation_euler = (ro, -t, a)
        for q in ROU_:
            q.rotation_euler = (math.pi / 2, w, 0)
        for j, b in enumerate(BAG):
            b.location.z = BZ[j] + 0.012 * max(0, math.sin(i * 0.9 + j * 1.7))

    _pc = _pose

    def _pose(i):
        _pc(i)
        _pb(i)
        BUS.keyframe_insert("location", frame=int(i) + 1)
        BUS.keyframe_insert("rotation_euler", frame=int(i) + 1)


for i in S["images"] if S.get("images") else range(I0, I1, SAUT):
    BR(i)
    _ob(sc, co, cam, _pose, i, S.get("obturateur", 0.4))
    if TOPO:
        for q_, v_ in zip(TOPO, courbe(S["topo"]["onde"], i)):
            q_.outputs[0].default_value = float(v_)
    if fil:
        fil.data.bevel_factor_end = float(courbe(S["fil"], i)[0])
    for q, ht, t0 in F if S.get("faisceaux") else []:
        u = min(max((i - t0) / 18, 0), 1)
        q.scale.z = max(ht * (1 - (1 - u) ** 3), 1e-4)
        q.hide_render = i < t0
    for q, z0, ht, lv in LE if S.get("lettres") else []:
        if lv:
            u = min(max((i - lv[0]) / (lv[1] - lv[0]), 0), 1)
            q.location.z = z0 - (ht * 1.3) * (1 - u * u * (3 - 2 * u))
    if LIG:
        LIG.outputs[0].default_value = float(courbe(S["niveau"], i)[0])
    if S.get("efface_lettres"):
        a_, b_ = S["efface_lettres"]
        u = min(max((i - a_) / (b_ - a_), 0), 1)
        EFF.inputs[0].default_value = u * u * (3 - 2 * u)
        for q, *_ in LE:
            q.hide_render = u >= 1
    for q, z0, t0 in TO:
        u = min(max((i - t0) / 10, 0), 1)
        q.hide_render = i < t0
        q.location.z = z0 + 1.2 * (1 - u) ** 3
    for ph in S.get("photos", []):
        ph["_n"].inputs[1].default_value = float(courbe(ph["cles"], i)[0])
    # redo only a part of the frame (pasted back by poser_bus.py)
    if S.get("zones"):
        r.use_border = True
        r.use_crop_to_border = False
        r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y = S["zones"][str(i)]
    r.filepath = f"{OUT}/i{i:04d}.{EXT}"
    bpy.ops.render.render(write_still=True)
    print("IMAGE", i, flush=True)
