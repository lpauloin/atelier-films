"""prints_on_sand.py: photo prints thrown on the black sand of a volcano, under a low sun; a crack of lava runs between them and
lights them from below. Everything is at real scale (1 unit = 1 m).

The sand is a real relief (displaced, with a photographed grain). The prints fall, bounce, settle with a little dust, and
gather a veil of dust; one of them may catch fire: the paper scorches, blackens, an edge of embers advances, flames follow.

Usage:
    blender -b -P prints_on_sand.py -- scenario.json out/ start end W H samples [frame_step]
Frames are written to out/i0000.jpg and "FRAME n" is printed after each one; a frame that exists is not rendered again.
Heavy GPU render: launch it through the job queue (`atelier queue …`), one at a time.

Data is read under data/ at the root of the repository, or under ATELIER_DATA:
    materials/NAME/colour.jpg, height.jpg, normal.jpg, roughness.jpg   the sand; skies/NAME.hdr   a photographed sky

Scenario keys (only "hdri" and "camera" are required; default in brackets):
    "hdri"        {"name": file of skies/ without .hdr, "turn": degrees [0], "strength": [1]}
    "sun"         [azimuth, elevation, strength]: a sun lamp added to the sky (absent = the sky alone); "sun_colour"; "disc": its size in degrees [2]
    "sand"        [{"name": material, "tile": m, "turn", "saturation", "value", "relief", "depth": m of displacement, "strength",
                   "gain", "gain_saturation"}, ...]  [burned_ground_01 on 0.9 m]
    "size"        side of the ground in m [4]; "mesh": vertices per side [700]; "furrow": depth of the bed of the lava, m [0.008]
    "prints"      [{"image": path of the picture (already upright), "pos": [x, y], "angle": degrees, "size": width in m [0.15],
                    "lands": frame at which it touches the sand [-1 = already there], "from": [dx, dy, dz] where it falls from,
                    "duration": frames of the fall [16], "spin" [1.6], "tilt": [x, y] degrees, "curl": m [0.004],
                    "border": white border as a share of the width [0.045], "gloss" [0.38], "dust": share of the veil of dust [1],
                    "clean": [i0, i1] frames over which its dust blows away (the camera arrives on the real photo),
                    "fire": {"image": frame at which it ignites, "point": [u, v] 0-1 over the print, "speed": m per frame [0.0014],
                             "flame": size [1]}}, ...]
    "fire_cache"  folder of a fire simulation (simulation/gas_simulation.py, mode "fire"): needed when a print burns;
                  "fire_smoke" [18], "fire_strength" [34]
    "lava"        {"path": [[x, y], ...], "width": m [0.018], "strength" [40], "advance": [[frame, share], ...], "kelvin" [1800],
                   "crack" [1], "plates" [190], "crust" [42], "threshold" [0.665], "teeth" [48],
                   "lamp": W, it really lights the sand and the underside of the prints; "lamp_height" [0.03], "lamp_step" [0.06]}
    "dust"        false = no dust raised by the landings; "dust_colour", "dust_density" [60]; "print_dust" [0.42], "print_dust_colour"
    "camera"      [[frame, x, y, z, tx, ty, tz, focal, roll in degrees], ...]; "up": the top of the picture in a plunging view [[0, 1, 0]]
    "aperture"    f-number: depth of field, focused on the target point (absent = everything sharp); "shutter" [0.4]
    "view" ["AgX"], "look" ["None"], "exposure" [0]
"""

import bpy, sys, json, os, math, numpy as np
from mathutils import Vector, Matrix, Euler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../lib")
from bl_camera import hermite_curve
from bl_materials import new_node as nd
from bl_terrain import data_root

A = sys.argv[sys.argv.index("--") + 1 :]
S = json.load(open(A[0]))
OUT = A[1]
I0, I1, W, H, N = map(int, A[2:7])
FRAME_STEP = int(A[7]) if len(A) > 7 else 1
os.makedirs(OUT, exist_ok=True)
for k_ in ("hdri", "camera"):
    if k_ not in S:
        sys.exit(f'the scenario must say "{k_}"')
DATA = data_root()
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
SIZE = S.get("size", 4.0)
found = lambda p: p if os.path.exists(p) else DATA + p  # a path as it is given if it exists, else under the data folder


def curve(K, t):
    return hermite_curve(K, t, "harmonic")


# ---- the sand: a real relief (displacement), a photographed grain
n = S.get("mesh", 700)
me = bpy.data.meshes.new("sand")
xs = np.linspace(-SIZE / 2, SIZE / 2, n, dtype=np.float32)
v = np.zeros((n * n, 3), np.float32)
v[:, 0] = np.tile(xs, n)
v[:, 1] = np.repeat(xs[::-1], n)
LV = S.get("lava")
q = 2048
T = np.zeros((q, q), np.float32)
Dm = np.full((q, q), 2.0, np.float32)
if LV:
    pts = np.array(LV["path"], float)
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    ptsL, dL = pts, d
    r = np.random.default_rng(4)
    w0 = LV.get("width", 0.018) / SIZE * q
    for u in np.linspace(0, 1, int(d[-1] / SIZE * q * 2)):
        x = np.interp(u * d[-1], d, pts[:, 0]) + 0.004 * math.sin(u * 210.0) + 0.0025 * math.sin(u * 517.0 + 2.0)
        y = np.interp(u * d[-1], d, pts[:, 1]) + 0.004 * math.cos(u * 173.0) + 0.0025 * math.sin(u * 449.0)
        i = int((x + SIZE / 2) / SIZE * q)
        j = int((SIZE / 2 - y) / SIZE * q)
        w = max(2, int(w0 * (0.45 + 1.1 * abs(math.sin(u * 37.0) + 0.6 * math.sin(u * 91.0 + 1.0)))))
        if w < i < q - w and w < j < q - w:
            yy, xx = np.mgrid[j - w : j + w + 1, i - w : i + w + 1]
            f = np.clip(1 - np.hypot(xx - i, yy - j) / w, 0, 1) ** 0.8
            s_ = T[j - w : j + w + 1, i - w : i + w + 1]
            ms = f > s_
            s_[ms] = f[ms]
            Dm[j - w : j + w + 1, i - w : i + w + 1][ms] = u
import numpy as _n


def field(a):  # samples a q x q map at the vertices of the ground
    return a[np.clip(((SIZE / 2 - v[:, 1]) / SIZE * (q - 1)).astype(int), 0, q - 1), np.clip(((v[:, 0] + SIZE / 2) / SIZE * (q - 1)).astype(int), 0, q - 1)]


SA = S.get("sand", [{"name": "burned_ground_01", "tile": 0.9}])
hz = np.zeros(n * n, np.float32)
for m_ in SA:
    im = bpy.data.images.load(DATA + "materials/" + m_["name"] + "/height.jpg")
    hw, hh_ = im.size
    px = np.empty(hw * hh_ * 4, np.float32)
    im.pixels.foreach_get(px)
    px = px.reshape(hh_, hw, 4)[..., 0]
    ang = m_.get("turn", 0.4)
    c_, s_ = math.cos(ang), math.sin(ang)
    u_ = ((v[:, 0] * c_ - v[:, 1] * s_) / m_["tile"]) % 1
    w_ = ((v[:, 0] * s_ + v[:, 1] * c_) / m_["tile"]) % 1
    hz += (px[(w_ * (hh_ - 1)).astype(int), (u_ * (hw - 1)).astype(int)] - 0.5) * m_.get("depth", 0.012)
hz -= field(T) * S.get("furrow", 0.008)
v[:, 2] = hz
i = np.arange(n * n).reshape(n, n)
f = np.stack([i[1:, :-1], i[1:, 1:], i[:-1, 1:], i[:-1, :-1]], -1).reshape(-1, 4).astype(np.int32)
me.vertices.add(len(v))
me.vertices.foreach_set("co", v.ravel())
me.loops.add(f.size)
me.loops.foreach_set("vertex_index", f.ravel())
me.polygons.add(len(f))
me.polygons.foreach_set("loop_start", np.arange(0, f.size, 4, dtype=np.int32))
me.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
me.update()
ground = bpy.data.objects.new("sand", me)
sc.collection.objects.link(ground)


def ground_height(x, y, r=0.05):
    a = int(np.clip((SIZE / 2 - y) / SIZE * (n - 1), 0, n - 1))
    b = int(np.clip((x + SIZE / 2) / SIZE * (n - 1), 0, n - 1))
    k = max(6, int(r / SIZE * n))
    return float(hz.reshape(n, n)[max(0, a - k) : a + k + 1, max(0, b - k) : b + k + 1].max())


m = bpy.data.materials.new("sand")
m.use_nodes = True
nt = m.node_tree
L = nt.links.new
bs = nt.nodes["Principled BSDF"]
g = nd(nt, "ShaderNodeNewGeometry")
base = None
nor = None
for k_, m_ in enumerate(SA):
    mq = nd(nt, "ShaderNodeMapping")
    mq.inputs["Scale"].default_value = (1 / m_["tile"], 1 / m_["tile"], 1)
    mq.inputs["Rotation"].default_value = (0, 0, -m_.get("turn", 0.4))
    L(g.outputs["Position"], mq.inputs[0])
    tc = nd(nt, "ShaderNodeTexImage")
    tc.image = bpy.data.images.load(DATA + "materials/" + m_["name"] + "/colour.jpg")
    L(mq.outputs[0], tc.inputs[0])
    hv = nd(nt, "ShaderNodeHueSaturation")
    hv.inputs["Saturation"].default_value = m_.get("saturation", 0.5)
    hv.inputs["Value"].default_value = m_.get("value", 0.35)
    L(tc.outputs[0], hv.inputs["Color"])
    if base is None:
        base = hv.outputs[0]
    else:
        mx = nd(nt, "ShaderNodeMixRGB")
        mx.blend_type = "MULTIPLY"
        mx.inputs[0].default_value = m_.get("strength", 0.6)
        L(base, mx.inputs[1])
        ga = nd(nt, "ShaderNodeHueSaturation")
        ga.inputs["Value"].default_value = m_.get("gain", 2.6)
        ga.inputs["Saturation"].default_value = m_.get("gain_saturation", 1.0)
        L(tc.outputs[0], ga.inputs["Color"])
        L(ga.outputs[0], mx.inputs[2])
        base = mx.outputs[0]
    tn = nd(nt, "ShaderNodeTexImage")
    tn.image = bpy.data.images.load(DATA + "materials/" + m_["name"] + "/normal.jpg")
    tn.image.colorspace_settings.name = "Non-Color"
    L(mq.outputs[0], tn.inputs[0])
    nm = nd(nt, "ShaderNodeNormalMap")
    nm.inputs["Strength"].default_value = m_.get("relief", 1.2)
    L(tn.outputs[0], nm.inputs["Color"])
    if nor is None:
        nor = nm.outputs[0]
        tr = nd(nt, "ShaderNodeTexImage")
        tr.image = bpy.data.images.load(DATA + "materials/" + m_["name"] + "/roughness.jpg")
        tr.image.colorspace_settings.name = "Non-Color"
        L(mq.outputs[0], tr.inputs[0])
        L(tr.outputs[0], bs.inputs["Roughness"])
    else:
        bu = nd(nt, "ShaderNodeBump")
        bu.inputs["Strength"].default_value = 0.6
        bu.inputs["Distance"].default_value = 0.002
        bw = nd(nt, "ShaderNodeRGBToBW")
        L(tc.outputs[0], bw.inputs[0])
        L(bw.outputs[0], bu.inputs["Height"])
        L(nor, bu.inputs["Normal"])
        nor = bu.outputs[0]
L(nor, bs.inputs["Normal"])
av = None
mv = None
if LV:
    img = bpy.data.images.new("lava", q, q, alpha=False, float_buffer=True)
    p4 = np.zeros((q, q, 4), np.float32)
    p4[..., 0] = T[::-1]
    p4[..., 1] = Dm[::-1]
    p4[..., 3] = 1
    img.pixels.foreach_set(p4.ravel())
    img.filepath_raw = OUT + "/_lave.exr"
    img.file_format = "OPEN_EXR"
    img.save()
    img = bpy.data.images.load(OUT + "/_lave.exr")
    img.colorspace_settings.name = "Non-Color"
    mp = nd(nt, "ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1 / SIZE, 1 / SIZE, 0)
    mp.inputs["Location"].default_value = (0.5, 0.5, 0)
    L(g.outputs["Position"], mp.inputs[0])
    il = nd(nt, "ShaderNodeTexImage")
    il.image = img
    il.interpolation = "Cubic"
    il.extension = "EXTEND"
    L(mp.outputs[0], il.inputs[0])
    sp = nd(nt, "ShaderNodeSeparateColor")
    L(il.outputs[0], sp.inputs[0])
    av = nd(nt, "ShaderNodeValue")
    av.outputs[0].default_value = 1.0
    fr = nd(nt, "ShaderNodeMath", operation="LESS_THAN")
    L(sp.outputs[1], fr.inputs[0])
    L(av.outputs[0], fr.inputs[1])
    te = nd(nt, "ShaderNodeMath", operation="MULTIPLY")
    L(sp.outputs[0], te.inputs[0])
    L(fr.outputs[0], te.inputs[1])
    mv = nd(nt, "ShaderNodeMapping")
    L(g.outputs["Position"], mv.inputs[0])
    no = nd(nt, "ShaderNodeTexNoise")
    no.inputs["Scale"].default_value = 140
    no.inputs["Detail"].default_value = 6
    L(mv.outputs[0], no.inputs["Vector"])
    rg = nd(nt, "ShaderNodeMapRange")
    rg.inputs[1].default_value = 0.3
    rg.inputs[2].default_value = 0.7
    rg.inputs[3].default_value = 0.35
    rg.inputs[4].default_value = 1.0
    L(no.outputs[0], rg.inputs[0])
    vo = nd(nt, "ShaderNodeTexVoronoi", feature="DISTANCE_TO_EDGE")
    vo.inputs["Scale"].default_value = LV.get("plates", 190)
    L(mv.outputs[0], vo.inputs["Vector"])
    fi = nd(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    fi.inputs[1].default_value = 0
    fi.inputs[2].default_value = 0.10
    fi.inputs[3].default_value = 1.0
    fi.inputs[4].default_value = 0.10
    L(vo.outputs["Distance"], fi.inputs[0])  # plates of crust: dark, the live lava in the seams
    n4 = nd(nt, "ShaderNodeTexNoise")
    n4.inputs["Scale"].default_value = 26
    n4.inputs["Detail"].default_value = 5
    L(mv.outputs[0], n4.inputs["Vector"])
    r4 = nd(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    r4.inputs[1].default_value = 0.40
    r4.inputs[2].default_value = 0.62
    r4.inputs[3].default_value = 0.0
    r4.inputs[4].default_value = 1.0
    L(n4.outputs[0], r4.inputs[0])  # in places the crust has given way: the lava is bare
    cr_ = nd(nt, "ShaderNodeMath", operation="MAXIMUM")
    L(fi.outputs[0], cr_.inputs[0])
    L(r4.outputs[0], cr_.inputs[1])
    te_ = nd(nt, "ShaderNodeMath", operation="MULTIPLY")
    L(te.outputs[0], te_.inputs[0])
    L(cr_.outputs[0], te_.inputs[1])
    if LV.get(
        "crack", 1
    ):  # a crack, not a net of cells: yellow core, red edges, islands of black crust of free shapes (warped noise), more of them towards the edges
        n5 = nd(nt, "ShaderNodeTexNoise")
        n5.inputs["Scale"].default_value = LV.get("crust", 42)
        n5.inputs["Detail"].default_value = 7
        n5.inputs["Roughness"].default_value = 0.6
        n5.inputs["Distortion"].default_value = 0.7
        L(mv.outputs[0], n5.inputs["Vector"])
        e1 = nd(nt, "ShaderNodeMath", operation="MULTIPLY_ADD")
        L(te.outputs[0], e1.inputs[0])
        e1.inputs[1].default_value = 0.42
        L(n5.outputs[0], e1.inputs[2])
        r5 = nd(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        r5.inputs[1].default_value = LV.get("threshold", 0.665)
        r5.inputs[2].default_value = LV.get("threshold", 0.665) + 0.10
        r5.inputs[3].default_value = 0.03
        r5.inputs[4].default_value = 1.0
        L(e1.outputs[0], r5.inputs[0])
        n6 = nd(nt, "ShaderNodeTexNoise")
        n6.inputs["Scale"].default_value = LV.get("teeth", 48)
        n6.inputs["Detail"].default_value = 6
        n6.inputs["Roughness"].default_value = 0.65
        L(mv.outputs[0], n6.inputs["Vector"])
        e3 = nd(nt, "ShaderNodeMath", operation="MULTIPLY_ADD")
        L(n6.outputs[0], e3.inputs[0])
        e3.inputs[1].default_value = 0.7
        L(te.outputs[0], e3.inputs[2])
        r6 = nd(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        r6.inputs[1].default_value = 0.46
        r6.inputs[2].default_value = 0.60
        L(e3.outputs[0], r6.inputs[0])
        e4 = nd(nt, "ShaderNodeMath", operation="MULTIPLY")
        L(te.outputs[0], e4.inputs[0])
        L(r6.outputs[0], e4.inputs[1])
        te = e4  # ragged edges
        L(te.outputs[0], e1.inputs[0])
        e1.inputs[1].default_value = 0.30
        e2 = nd(nt, "ShaderNodeMath", operation="POWER")
        L(te.outputs[0], e2.inputs[0])
        e2.inputs[1].default_value = 0.8
        te_ = nd(nt, "ShaderNodeMath", operation="MULTIPLY")
        L(e2.outputs[0], te_.inputs[0])
        L(r5.outputs[0], te_.inputs[1])
    t2 = nd(nt, "ShaderNodeMath", operation="MULTIPLY")
    L(te_.outputs[0], t2.inputs[0])
    L(rg.outputs[0], t2.inputs[1])
    kelvin_ = nd(nt, "ShaderNodeMapRange")
    kelvin_.inputs[1].default_value = 0
    kelvin_.inputs[2].default_value = 0.8
    kelvin_.inputs[3].default_value = 900
    kelvin_.inputs[4].default_value = LV.get("kelvin", 1800)
    L(t2.outputs[0], kelvin_.inputs[0])
    bb = nd(nt, "ShaderNodeValToRGB")
    Eb = bb.color_ramp.elements
    Eb[0].position = 0.0
    Eb[0].color = (0.10, 0.004, 0, 1)
    Eb[1].position = 0.85
    Eb[1].color = (1.0, 0.42, 0.06, 1)  # saturated colours: a black body pushed too far turns pink
    for p_, c_ in ((0.22, (0.55, 0.025, 0.001, 1)), (0.5, (1.0, 0.13, 0.006, 1))):
        e_ = Eb.new(p_)
        e_.color = c_
    L(t2.outputs[0], bb.inputs[0])
    p2 = nd(nt, "ShaderNodeMath", operation="POWER")
    L(t2.outputs[0], p2.inputs[0])
    p2.inputs[1].default_value = 1.6
    fo = nd(nt, "ShaderNodeMath", operation="MULTIPLY")
    L(p2.outputs[0], fo.inputs[0])
    fo.inputs[1].default_value = LV.get("strength", 40.0)
    L(bb.outputs[0], bs.inputs["Emission Color"])
    L(fo.outputs[0], bs.inputs["Emission Strength"])
    no2 = nd(nt, "ShaderNodeMixRGB")
    no2.inputs[2].default_value = (0.01, 0.008, 0.008, 1)
    L(base, no2.inputs[1])
    L(te.outputs[0], no2.inputs[0])
    base = no2.outputs[0]
L(base, bs.inputs["Base Color"])
ground.data.materials.append(m)
# ---- the prints: paper slightly curled, white border, matt back
FIRES = []
_MF = []
DUST = []


def fire_material():
    if _MF:
        return _MF[0]
    mm = bpy.data.materials.new("fire")
    mm.use_nodes = True
    nt = mm.node_tree
    nt.nodes.clear()
    L = nt.links.new
    af = nd(nt, "ShaderNodeAttribute")
    af.attribute_name = "flame_noise"
    ad = nd(nt, "ShaderNodeAttribute")
    ad.attribute_name = "density_noise"
    pv = nd(nt, "ShaderNodeVolumePrincipled")
    pv.inputs["Color"].default_value = (0.05, 0.045, 0.04, 1)
    pv.inputs["Blackbody Intensity"].default_value = 0.0
    de = nd(nt, "ShaderNodeMath", operation="MULTIPLY")
    L(ad.outputs["Fac"], de.inputs[0])
    de.inputs[1].default_value = S.get("fire_smoke", 18.0)
    L(de.outputs[0], pv.inputs["Density"])
    cr = nd(nt, "ShaderNodeValToRGB")
    E = cr.color_ramp.elements
    E[0].position = 0.02
    E[0].color = (0, 0, 0, 1)
    E[1].position = 1.0
    E[1].color = (1.0, 0.62, 0.20, 1)
    for p_, c_ in ((0.12, (0.75, 0.05, 0.004, 1)), (0.38, (1.0, 0.26, 0.02, 1)), (0.72, (1.0, 0.42, 0.07, 1))):
        e = E.new(p_)
        e.color = c_
    tcf = nd(nt, "ShaderNodeTexCoord")
    vs_ = nd(nt, "ShaderNodeVectorMath", operation="MULTIPLY_ADD")
    L(tcf.outputs["Object"], vs_.inputs[0])
    vs_.inputs[1].default_value = (1, 1, 0)
    vs_.inputs[2].default_value = (-1.2, -1.2, 0)
    ln_ = nd(nt, "ShaderNodeVectorMath", operation="LENGTH")
    L(vs_.outputs[0], ln_.inputs[0])
    mr_ = nd(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    L(ln_.outputs["Value"], mr_.inputs[0])
    mr_.inputs[1].default_value = 0.18
    mr_.inputs[2].default_value = 0.62
    mr_.inputs[3].default_value = 1.0
    mr_.inputs[4].default_value = 0.0
    fa_ = nd(nt, "ShaderNodeMath", operation="MULTIPLY")
    L(af.outputs["Fac"], fa_.inputs[0])
    L(mr_.outputs[0], fa_.inputs[1])  # a round hearth: the simulated source is a rectangular plate, its corners are erased
    L(fa_.outputs[0], cr.inputs[0])
    L(cr.outputs[0], pv.inputs["Emission Color"])
    st = nd(nt, "ShaderNodeMath", operation="MULTIPLY")
    L(fa_.outputs[0], st.inputs[0])
    st.inputs[1].default_value = S.get("fire_strength", 34.0)
    L(st.outputs[0], pv.inputs["Emission Strength"])
    ou = nd(nt, "ShaderNodeOutputMaterial")
    L(pv.outputs[0], ou.inputs["Volume"])
    _MF.append(mm)
    return mm


def deposit(n_):
    for n0, qp, bp, pr in DUST:
        g = 0.0 if not pr else min(1.0, max(0.0, (n_ - pr[0]) / (pr[1] - pr[0])))
        g = g * g * (3 - 2 * g)  # "clean": [i0, i1]: the dust blows away and the reflection fades as the camera comes closer, and it arrives on the real photo
        qp.outputs[0].default_value = S.get("print_dust", 0.42) * (1.0 if n0 < 0 else min(1.0, max(0.0, (n_ - n0 - 4) / 45.0))) * (1 - g)
        if pr:
            bp.inputs["Specular IOR Level"].default_value = 0.5 * (1 - g)


NVF = 7
_VF = []


def fire_volumes():
    """seven copies of the fire simulation, shifted in time: neighbouring hearths do not dance together"""
    if not _VF:
        if "fire_cache" not in S:
            sys.exit('a print burns: the scenario must say "fire_cache", the folder of a fire simulation')
        FDf = os.path.join(found(S["fire_cache"]), "noise", "")
        fsq = sorted(q_ for q_ in os.listdir(FDf) if q_.endswith(".vdb"))
        for k_ in range(NVF):
            vv = bpy.data.volumes.new("fire%d" % k_)
            vv.filepath = FDf + fsq[0]
            vv.is_sequence = True
            vv.frame_duration = len(fsq)
            vv.frame_start = 1
            vv.sequence_mode = "REPEAT"
            vv.materials.append(fire_material())
            _VF.append((vv, len(fsq)))
    return [v_[0] for v_ in _VF]


def fires(n_):
    for k_, (vv, nf) in enumerate(_VF):
        vv.frame_offset = 20 + ((n_ + k_ * 19) % (nf - 24)) - n_  # stay in the settled part of the fire
    for Fq, rv, obs, rm in FIRES:
        x = n_ - Fq["image"]
        v_ = Fq.get("speed", 0.0014)
        r_ = -1.0 if x < 0 else v_ * x
        rv.outputs[0].default_value = r_
        for vo, px_, py_, T_, ta_, la_ in obs:
            u_ = (r_ - T_) / 0.017  # 0 when the front reaches the hearth, 1 when nothing is left to burn there
            env = max(0.0, min(1.0, (u_ + 0.22) / 0.35)) * max(0.0, min(1.0, (1.12 - u_) / 0.5))
            vo.hide_render = env <= 0.02
            if env > 0.02:
                k = 0.030 * ta_ * Fq.get("flame", 1.0) / 1.2 * (0.55 + 0.45 * env)
                vo.scale = (k, k, k * 1.25 * env)
                vo.rotation_euler = (0, 0, la_)
                vo.location = Vector((px_, py_, ground_height(px_, py_, 0.02) + 0.001)) + Matrix.Rotation(la_, 3, "Z") @ Vector((-1.2 * k, -1.2 * k, 0))


PRINTS = []
for k_, t in enumerate(S.get("prints", [])):
    im = bpy.data.images.load(os.path.abspath(t["image"]))
    w = t.get("size", 0.15)
    ra = im.size[1] / im.size[0]
    hh = w * ra
    bo = t.get("border", 0.045) * w
    nx, ny = 16, 12
    me = bpy.data.meshes.new("print")
    V = []
    UV = []
    cb = t.get("curl", 0.004)
    r_ = np.random.default_rng(k_ + 3)
    ph = r_.uniform(0, 6)
    cz = lambda u, v_: cb * ((2 * u - 1) ** 2 * math.cos(ph) + (2 * v_ - 1) ** 2 * math.sin(ph) * 0.7 + 0.4 * (2 * u - 1) * (2 * v_ - 1))
    z0 = min(cz(i_ / nx, j / ny) for j in range(ny + 1) for i_ in range(nx + 1))  # the paper only curls upwards: never under the sand
    for j in range(ny + 1):
        for i_ in range(nx + 1):
            u, v_ = i_ / nx, j / ny
            x = (u - 0.5) * (w + 2 * bo)
            y = (v_ - 0.5) * (hh + 2 * bo)
            V.append((x, y, cz(u, v_) - z0))
            UV.append((u, v_))
    F = [(j * (nx + 1) + i_, j * (nx + 1) + i_ + 1, (j + 1) * (nx + 1) + i_ + 1, (j + 1) * (nx + 1) + i_) for j in range(ny) for i_ in range(nx)]
    me.from_pydata(V, [], F)
    uvl = me.uv_layers.new(name="uv")
    for lp in me.loops:
        uvl.data[lp.index].uv = UV[lp.vertex_index]
    me.polygons.foreach_set("use_smooth", np.ones(len(F), bool))
    me.update()
    ob = bpy.data.objects.new("print", me)
    sc.collection.objects.link(ob)
    mm = bpy.data.materials.new("print")
    mm.use_nodes = True
    nt = mm.node_tree
    L = nt.links.new
    b_ = nt.nodes["Principled BSDF"]
    b_.inputs["Roughness"].default_value = t.get("gloss", 0.38)
    uvn = nd(nt, "ShaderNodeUVMap")
    fx, fy = bo / (w + 2 * bo), bo / (hh + 2 * bo)
    mpp = nd(nt, "ShaderNodeMapping")
    mpp.inputs["Location"].default_value = (-fx / (1 - 2 * fx), -fy / (1 - 2 * fy), 0)
    mpp.inputs["Scale"].default_value = (1 / (1 - 2 * fx), 1 / (1 - 2 * fy), 1)
    L(uvn.outputs[0], mpp.inputs[0])
    ti = nd(nt, "ShaderNodeTexImage")
    ti.image = im
    ti.extension = "CLIP"
    L(mpp.outputs[0], ti.inputs[0])
    sx = nd(nt, "ShaderNodeSeparateXYZ")
    L(mpp.outputs[0], sx.inputs[0])

    def inside(o_):
        a = nd(nt, "ShaderNodeMath", operation="GREATER_THAN")
        L(o_, a.inputs[0])
        a.inputs[1].default_value = 0.0
        b = nd(nt, "ShaderNodeMath", operation="LESS_THAN")
        L(o_, b.inputs[0])
        b.inputs[1].default_value = 1.0
        c = nd(nt, "ShaderNodeMath", operation="MULTIPLY")
        L(a.outputs[0], c.inputs[0])
        L(b.outputs[0], c.inputs[1])
        return c.outputs[0]

    mk = nd(nt, "ShaderNodeMath", operation="MULTIPLY")
    L(inside(sx.outputs["X"]), mk.inputs[0])
    L(inside(sx.outputs["Y"]), mk.inputs[1])
    mxc = nd(nt, "ShaderNodeMixRGB")
    mxc.inputs[1].default_value = (0.93, 0.92, 0.89, 1)
    L(mk.outputs[0], mxc.inputs[0])
    L(ti.outputs[0], mxc.inputs[2])
    bf = nd(nt, "ShaderNodeNewGeometry")
    back = nd(nt, "ShaderNodeMixRGB")
    back.inputs[2].default_value = (0.80, 0.79, 0.76, 1)
    L(bf.outputs["Backfacing"], back.inputs[0])
    L(mxc.outputs[0], back.inputs[1])
    colour = back.outputs[0]
    x, y = t["pos"]
    if S.get(
        "print_dust", 0.42
    ):  # the dust settles on the paper: a matt veil, thicker towards the edges, and scattered grains of sand; the print belongs to the scene

        def Mp(op, a_, b_=0.0):
            q_ = nd(nt, "ShaderNodeMath", operation=op)
            for i_, v_ in enumerate((a_, b_)):
                if hasattr(v_, "links"):
                    L(v_, q_.inputs[i_])
                else:
                    q_.inputs[i_].default_value = v_
            return q_.outputs[0]

        sp = nd(nt, "ShaderNodeSeparateXYZ")
        L(uvn.outputs[0], sp.inputs[0])
        bd = Mp(
            "MINIMUM",
            Mp("MINIMUM", sp.outputs["X"], Mp("SUBTRACT", 1.0, sp.outputs["X"])),
            Mp("MINIMUM", sp.outputs["Y"], Mp("SUBTRACT", 1.0, sp.outputs["Y"])),
        )
        eb = nd(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        eb.inputs[1].default_value = 0.0
        eb.inputs[2].default_value = 0.22
        eb.inputs[3].default_value = 1.0
        eb.inputs[4].default_value = 0.0
        L(bd, eb.inputs[0])
        nv = nd(nt, "ShaderNodeTexNoise")
        nv.inputs["Scale"].default_value = 5.0 + k_
        nv.inputs["Detail"].default_value = 6
        nv.inputs["Roughness"].default_value = 0.7
        L(uvn.outputs[0], nv.inputs["Vector"])
        ng = nd(nt, "ShaderNodeTexNoise")
        ng.inputs["Scale"].default_value = 420.0
        ng.inputs["Detail"].default_value = 2
        L(uvn.outputs[0], ng.inputs["Vector"])
        vo_ = nd(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        vo_.inputs[1].default_value = 0.38
        vo_.inputs[2].default_value = 0.78
        L(nv.outputs[0], vo_.inputs[0])
        gr_ = nd(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        gr_.inputs[1].default_value = 0.70
        gr_.inputs[2].default_value = 0.76
        L(ng.outputs[0], gr_.inputs[0])
        qp = nd(nt, "ShaderNodeValue")
        qp.outputs[0].default_value = 0.0
        ms = Mp(
            "MULTIPLY",
            qp.outputs[0],
            Mp(
                "MINIMUM",
                Mp(
                    "ADD",
                    Mp("MULTIPLY", vo_.outputs[0], Mp("MULTIPLY_ADD", eb.outputs[0], 0.55)),
                    Mp("MULTIPLY", gr_.outputs[0], Mp("MULTIPLY", Mp("ADD", eb.outputs[0], 0.35), Mp("ADD", vo_.outputs[0], 0.25))),
                ),
                1.0,
            ),
        )
        Mp_ = nt.nodes[-1] if False else None
        mxp = nd(nt, "ShaderNodeMixRGB")
        mxp.inputs[2].default_value = (*S.get("print_dust_colour", [0.115, 0.105, 0.095]), 1)
        L(ms, mxp.inputs[0])
        L(colour, mxp.inputs[1])
        colour = mxp.outputs[0]
        L(Mp("MULTIPLY_ADD", ms, 0.55), b_.inputs["Roughness"])
        nt.nodes[-1].inputs[2].default_value = t.get("gloss", 0.38)
        DUST.append((t.get("lands", -1), qp, b_, t.get("clean")))
    if t.get(
        "fire"
    ):  # the print catches fire: {"image": frame at which it ignites, "point": [u, v] (0-1 over the print, border included), "speed": m per frame, "flame": size}. The paper scorches, blackens, an edge of embers advances, then nothing is left; real flames (the "fire_cache" simulation) follow the front.
        Fq = t["fire"]
        Wt, Ht = w + 2 * bo, hh + 2 * bo
        u0, v0 = Fq["point"]

        def Mq(op, a_, b_=0.0):
            q_ = nd(nt, "ShaderNodeMath", operation=op)
            for i_, v_ in enumerate((a_, b_)):
                if hasattr(v_, "links"):
                    L(v_, q_.inputs[i_])
                else:
                    q_.inputs[i_].default_value = v_
            return q_.outputs[0]

        def step_(x_, a_, b_, v0_=0.0, v1_=1.0):
            q_ = nd(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
            L(x_, q_.inputs[0])
            q_.inputs[1].default_value = a_
            q_.inputs[2].default_value = b_
            q_.inputs[3].default_value = v0_
            q_.inputs[4].default_value = v1_
            return q_.outputs[0]

        nU, nV = 192, 144
        gu, gv = np.meshgrid((np.arange(nU) + 0.5) / nU, (np.arange(nV) + 0.5) / nV)
        rb_ = np.random.default_rng(40 + k_)
        noise_ = np.zeros(
            (nV, nU), np.float32
        )  # map: the distance (m) the fire has to travel to reach each point, crumpled by a noise; the front leaves the ignition point as a circle and bites unevenly
        for ce_, am_ in ((40, 1.0), (18, 0.5), (8, 0.28), (4, 0.14)):
            G_ = rb_.random((nV // ce_ + 3, nU // ce_ + 3))
            yy_, xx_ = np.arange(nV) / ce_, np.arange(nU) / ce_
            iy_, ix_ = yy_.astype(int), xx_.astype(int)
            fy_, fx_ = (yy_ - iy_)[:, None], (xx_ - ix_)[None]
            fy_, fx_ = fy_ * fy_ * (3 - 2 * fy_), fx_ * fx_ * (3 - 2 * fx_)
            noise_ += am_ * (
                G_[iy_][:, ix_] * (1 - fy_) * (1 - fx_)
                + G_[iy_ + 1][:, ix_] * fy_ * (1 - fx_)
                + G_[iy_][:, ix_ + 1] * (1 - fy_) * fx_
                + G_[iy_ + 1][:, ix_ + 1] * fy_ * fx_
                - 0.5
            )
        dist_ = np.hypot((gu - u0) * Wt, (gv - v0) * Ht)
        field = np.maximum(dist_ + noise_ * 0.022 * np.clip(dist_ / 0.03, 0, 1), 0).astype(np.float32)
        ib = bpy.data.images.new("brule%d" % k_, nU, nV, alpha=False, float_buffer=True, is_data=True)
        p4_ = np.ones((nV, nU, 4), np.float32)
        p4_[..., :3] = field[..., None]
        ib.pixels.foreach_set(p4_.ravel())
        ib.filepath_raw = OUT + "/_brule%d.exr" % k_
        ib.file_format = "OPEN_EXR"
        ib.save()
        ib = bpy.data.images.load(OUT + "/_brule%d.exr" % k_)
        ib.colorspace_settings.name = "Non-Color"
        tb = nd(nt, "ShaderNodeTexImage")
        tb.image = ib
        tb.interpolation = "Cubic"
        tb.extension = "EXTEND"
        L(uvn.outputs[0], tb.inputs[0])
        rv = nd(nt, "ShaderNodeValue")
        rv.outputs[0].default_value = -1.0
        nf_ = nd(nt, "ShaderNodeTexNoise")
        nf_.inputs["Scale"].default_value = 38.0
        nf_.inputs["Detail"].default_value = 6
        L(uvn.outputs[0], nf_.inputs["Vector"])
        xq = Mq("SUBTRACT", Mq("ADD", tb.outputs[0], Mq("MULTIPLY", Mq("SUBTRACT", nf_.outputs[0], 0.5), 0.007)), rv.outputs[0])
        c1, c2 = 0.016, 0.005
        alpha = step_(xq, -c1 - 0.003, -c1)
        char = step_(xq, -c2 - 0.004, -c2 + 0.002, 1.0, 0.0)
        scorch = step_(xq, -c2, 0.032, 1.0, 0.0)
        ember = Mq("MULTIPLY", step_(xq, -c1 - 0.002, -c1 + 0.002), step_(xq, -c1 + 0.002, -c1 + 0.011, 1.0, 0.0))
        m1 = nd(nt, "ShaderNodeMixRGB")
        m1.inputs[2].default_value = (0.17, 0.075, 0.03, 1)
        L(Mq("MULTIPLY", scorch, 0.88), m1.inputs[0])
        L(colour, m1.inputs[1])
        m2 = nd(nt, "ShaderNodeMixRGB")
        m2.inputs[2].default_value = (0.012, 0.010, 0.010, 1)
        L(char, m2.inputs[0])
        L(m1.outputs[0], m2.inputs[1])
        colour = m2.outputs[0]
        n8 = nd(nt, "ShaderNodeTexNoise")
        n8.inputs["Scale"].default_value = 55.0
        L(uvn.outputs[0], n8.inputs["Vector"])
        b_.inputs["Emission Color"].default_value = (1.0, 0.30, 0.045, 1)
        L(Mq("MULTIPLY", ember, Mq("MULTIPLY_ADD", n8.outputs[0], 26.0)), b_.inputs["Emission Strength"])
        n9 = nd(nt, "ShaderNodeTexNoise")
        n9.inputs["Scale"].default_value = 9.0
        n9.inputs["Detail"].default_value = 9
        n9.inputs["Roughness"].default_value = 0.62
        n9.inputs["Distortion"].default_value = 0.8
        L(uvn.outputs[0], n9.inputs["Vector"])
        threshold = nd(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        L(Mq("MULTIPLY", xq, -1.0), threshold.inputs[0])
        threshold.inputs[1].default_value = c1
        threshold.inputs[2].default_value = c1 + 0.11
        threshold.inputs[3].default_value = 0.40
        threshold.inputs[4].default_value = 0.545
        ash = step_(Mq("SUBTRACT", n9.outputs[0], threshold.outputs[0]), 0.0, 0.012)
        alpha = Mq("MAXIMUM", alpha, ash)  # the sheet does not vanish: shreds of ash are left and crumble
        n10 = nd(nt, "ShaderNodeTexNoise")
        n10.inputs["Scale"].default_value = 30.0
        n10.inputs["Detail"].default_value = 8
        L(uvn.outputs[0], n10.inputs["Vector"])
        m3 = nd(nt, "ShaderNodeMixRGB")
        m3.inputs[2].default_value = (0.115, 0.108, 0.104, 1)
        L(Mq("MULTIPLY", step_(xq, -c1 - 0.05, -c1, 1.0, 0.0), step_(n10.outputs[0], 0.42, 0.66)), m3.inputs[0])
        L(colour, m3.inputs[1])
        colour = m3.outputs[0]
        L(alpha, b_.inputs["Alpha"])
        an_ = math.radians(t.get("angle", 0))
        lx, ly = (u0 - 0.5) * Wt, (v0 - 0.5) * Ht
        pi_ = Vector((x + lx * math.cos(an_) - ly * math.sin(an_), y + lx * math.sin(an_) + ly * math.cos(an_), 0))
        rm = max(math.hypot((cu_ - u0) * Wt, (cv_ - v0) * Ht) for cu_ in (0, 1) for cv_ in (0, 1))
        hearth = []
        for e_ in range(900):  # hearths spread without touching (at least 14 mm apart)
            a_, b2_ = rb_.uniform(0.03, 0.97), rb_.uniform(0.04, 0.96)
            if all(math.hypot((a_ - q_[0]) * Wt, (b2_ - q_[1]) * Ht) > 0.014 for q_ in hearth):
                hearth.append((a_, b2_, float(field[int(b2_ * nV), int(a_ * nU)]), rb_.uniform(0.75, 1.25), rb_.uniform(0, 6.28), int(rb_.integers(0, NVF))))
        obs = []
        for a_, b2_, T_, ta_, la_, iv_ in hearth:
            lx, ly = (a_ - 0.5) * Wt, (b2_ - 0.5) * Ht
            vo = bpy.data.objects.new("fire", fire_volumes()[iv_])
            sc.collection.objects.link(vo)
            vo.hide_render = True
            obs.append((vo, x + lx * math.cos(an_) - ly * math.sin(an_), y + lx * math.sin(an_) + ly * math.cos(an_), T_, ta_, la_))
        FIRES.append((Fq, rv, obs, rm))
    L(colour, b_.inputs["Base Color"])
    ob.data.materials.append(mm)
    z = ground_height(x, y, w * 0.8) + 0.0012 + k_ * 0.0005
    PRINTS.append((t, ob, Vector((x, y, z))))
PU = []
for k_, (t, ob, p) in enumerate(PRINTS):
    if t.get("lands", -1) < 0 or not S.get("dust", True):
        continue
    w = t.get("size", 0.15)
    bpy.ops.mesh.primitive_cube_add(size=1, location=(p.x, p.y, p.z + 0.045))
    pu = bpy.context.object
    pu.name = "dust"
    pu.scale = (w * 3.2, w * 3.2, 0.09)
    mm = bpy.data.materials.new("dust")
    mm.use_nodes = True
    nt = mm.node_tree
    nt.nodes.clear()
    L = nt.links.new
    tc = nd(nt, "ShaderNodeTexCoord")
    sx = nd(nt, "ShaderNodeSeparateXYZ")
    L(tc.outputs["Object"], sx.inputs[0])
    rad = nd(nt, "ShaderNodeValue")
    amp = nd(nt, "ShaderNodeValue")
    rad.outputs[0].default_value = 0.2
    amp.outputs[0].default_value = 0.0

    def Mq(op, a_, b_=0.0):
        q_ = nd(nt, "ShaderNodeMath", operation=op)
        for i_, v_ in enumerate((a_, b_)):
            if hasattr(v_, "links"):
                L(v_, q_.inputs[i_])
            else:
                q_.inputs[i_].default_value = v_
        return q_.outputs[0]

    im_ = bpy.data.images.load(os.path.abspath(t["image"]), check_existing=True)
    rt = im_.size[1] / im_.size[0]
    nl = nd(nt, "ShaderNodeTexNoise")
    nl.inputs["Scale"].default_value = 5.0
    nl.inputs["Detail"].default_value = 2
    L(tc.outputs["Object"], nl.inputs["Vector"])
    rr = Mq(
        "POWER",
        Mq(
            "ADD",
            Mq("POWER", Mq("DIVIDE", Mq("ABSOLUTE", sx.outputs["X"]), 0.156), 3.0),
            Mq("POWER", Mq("DIVIDE", Mq("ABSOLUTE", sx.outputs["Y"]), 0.156 * rt), 3.0),
        ),
        1 / 3.0,
    )
    rr = Mq("ADD", rr, Mq("MULTIPLY", Mq("SUBTRACT", nl.outputs[0], 0.5), 1.7))
    an = Mq(
        "SUBTRACT", 1.0, Mq("ABSOLUTE", Mq("DIVIDE", Mq("SUBTRACT", rr, rad.outputs[0]), 0.34))
    )  # the dust comes out from under the edges of the paper (distance to the rectangle of the print) and spreads
    pu.rotation_euler = (0, 0, math.radians(t.get("angle", 0)))
    no = nd(nt, "ShaderNodeTexNoise")
    no.inputs["Scale"].default_value = 13.0
    no.inputs["Detail"].default_value = 6
    no.inputs["Roughness"].default_value = 0.7
    no.inputs["Distortion"].default_value = 1.0
    mpn = nd(nt, "ShaderNodeMapping")
    L(tc.outputs["Object"], mpn.inputs[0])
    L(mpn.outputs[0], no.inputs["Vector"])
    under = Mq("SUBTRACT", 1.0, Mq("MULTIPLY", Mq("ADD", sx.outputs["Z"], 0.5), 1.0))
    de = Mq(
        "MULTIPLY",
        Mq("MULTIPLY", Mq("MAXIMUM", an, 0.0), Mq("MAXIMUM", Mq("MULTIPLY", Mq("SUBTRACT", no.outputs[0], 0.47), 6.0), 0.0)),
        Mq("MULTIPLY", Mq("POWER", Mq("MAXIMUM", under, 0.0), 1.6), amp.outputs[0]),
    )
    pv = nd(nt, "ShaderNodeVolumePrincipled")
    pv.inputs["Color"].default_value = (*S.get("dust_colour", [0.42, 0.38, 0.34]), 1)
    pv.inputs["Anisotropy"].default_value = 0.3
    L(de, pv.inputs["Density"])
    ou = nd(nt, "ShaderNodeOutputMaterial")
    L(pv.outputs[0], ou.inputs["Volume"])
    pu.data.materials.append(mm)
    PU.append((t["lands"], rad, amp, mpn, pu, t.get("dust", 1.0)))


def dust(n_):
    for n0, rad, amp, mpn, pu, f in PU:
        x = n_ - n0
        pu.hide_render = x < 0 or x > 40
        if x >= 0:
            rad.outputs[0].default_value = 1.0 + 0.55 * (1 - math.exp(-x / 7.0))
            amp.outputs[0].default_value = S.get("dust_density", 60.0) * f * min(1.0, x / 2.0) * math.exp(-x / 8.0)
            mpn.inputs["Location"].default_value = (x * 0.004, 0, -x * 0.02)


def prints(n_):
    for t, ob, p in PRINTS:
        n0 = t.get("lands", -1)
        an = math.radians(t.get("angle", 0))
        if n_ >= n0:
            u = min(1.0, (n_ - n0) / 5.0)
            ob.location = p + Vector((0, 0, 0.004 * math.sin(u * math.pi) * (1 - u)))
            ob.rotation_euler = (
                math.radians(t.get("tilt", [0, 0])[0]) * (1 - u),
                math.radians(t.get("tilt", [0, 0])[1]) * (1 - u),
                an,
            )  # a small bounce on landing
        else:
            d = (n0 - n_) / float(t.get("duration", 16))
            dv = Vector(t.get("from", [0.25, -0.2, 0.6]))
            if d > 1:
                ob.location = (0, 0, -50)
                continue
            e = d * d
            ob.location = p + dv * e + Vector((0, 0, 0.05 * d))
            ob.rotation_euler = (d * 1.1 + math.radians(t.get("tilt", [0, 0])[0]), d * -0.8, an + d * t.get("spin", 1.6))


# ---- sky, camera, render
w = bpy.data.worlds.new("sky")
sc.world = w
w.use_nodes = True
nt = w.node_tree
bg = nt.nodes["Background"]
Hh = S["hdri"]
en = nt.nodes.new("ShaderNodeTexEnvironment")
en.image = bpy.data.images.load(DATA + "skies/" + Hh["name"] + ".hdr")
tcw = nt.nodes.new("ShaderNodeTexCoord")
mw = nt.nodes.new("ShaderNodeMapping")
mw.inputs["Rotation"].default_value = (0, 0, math.radians(Hh.get("turn", 0)))
nt.links.new(tcw.outputs["Generated"], mw.inputs[0])
nt.links.new(mw.outputs[0], en.inputs[0])
nt.links.new(en.outputs[0], bg.inputs[0])
bg.inputs[1].default_value = Hh.get("strength", 1.0)
if S.get("sun"):
    az, el, fs = S["sun"]
    so = bpy.data.lights.new("sun", "SUN")
    so.energy = fs
    so.angle = math.radians(S.get("disc", 2.0))
    so.color = S.get("sun_colour", [1, 0.78, 0.55])
    ob = bpy.data.objects.new("sun", so)
    sc.collection.objects.link(ob)
    a_, e_ = math.radians(az), math.radians(el)
    d = Vector((math.sin(a_) * math.cos(e_), math.cos(a_) * math.cos(e_), math.sin(e_)))
    ob.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
cam = bpy.data.cameras.new("cam")
co = bpy.data.objects.new("cam", cam)
sc.collection.objects.link(co)
sc.camera = co
cam.sensor_width = 36
cam.clip_start = 0.01
cam.clip_end = 100
K = [k + [0.0] * (9 - len(k)) for k in S["camera"]]
if S.get("aperture"):
    cam.dof.use_dof = True
    cam.dof.aperture_fstop = S["aperture"]


def place(n_):
    q = curve(K, n_)
    p = Vector(q[:3])
    c = Vector(q[3:6])
    d = (c - p).normalized()
    co.location = p
    top = Vector(S.get("up", [0, 1, 0]))  # plunging view: the "top" of the picture = +y, turned by the roll
    top = Matrix.Rotation(math.radians(q[7]), 3, Vector((0, 0, 1))) @ top
    x_ = d.cross(top).normalized()
    y_ = x_.cross(d).normalized()
    co.rotation_euler = Matrix((x_, y_, -d)).transposed().to_euler()
    cam.lens = q[6]
    cam.dof.focus_distance = (c - p).length


LAMPS = []
if LV and LV.get("lamp"):  # "lamp": W: the crack really lights the sand and the underside of the prints (a small lamp every 6 cm, lit when the lava reaches it)
    for u_ in np.linspace(0.01, 0.99, int(dL[-1] / LV.get("lamp_step", 0.06))):
        l_ = bpy.data.lights.new("glow", "POINT")
        l_.color = (1.0, 0.30, 0.06)
        l_.shadow_soft_size = 0.03
        l_.energy = 0
        l_.specular_factor = 0.0
        ol = bpy.data.objects.new("glow", l_)
        sc.collection.objects.link(ol)
        ol.location = (float(np.interp(u_ * dL[-1], dL, ptsL[:, 0])), float(np.interp(u_ * dL[-1], dL, ptsL[:, 1])), LV.get("lamp_height", 0.03))
        LAMPS.append((u_, l_))
r = sc.render
r.engine = "CYCLES"
c = sc.cycles
p = bpy.context.preferences.addons["cycles"].preferences
p.compute_device_type = "METAL"
p.get_devices()
for d in p.devices:
    d.use = d.type == "METAL"
c.device = "GPU"
c.samples = N
c.use_denoising = True
c.max_bounces = 5
c.volume_bounces = 2
c.volume_step_rate = 1.0
c.use_adaptive_sampling = True
c.adaptive_threshold = 0.02
r.use_motion_blur = bool(S.get("shutter"))
r.motion_blur_shutter = S.get("shutter", 0.4) or 0.4
r.resolution_x, r.resolution_y, r.resolution_percentage = W, H, 100
r.image_settings.file_format = "JPEG"
r.image_settings.quality = 95
sc.view_settings.view_transform = S.get("view", "AgX")
sc.view_settings.look = S.get("look", "None")
sc.view_settings.exposure = S.get("exposure", 0)
r.fps = 30
for i in range(I0, I1, FRAME_STEP):
    f = f"{OUT}/i{i:04d}.jpg"
    if os.path.exists(f) and os.path.getsize(f) > 2000:
        continue
    fires(i)
    deposit(i)
    sc.frame_set(i)
    place(i)
    prints(i)
    dust(i)
    fires(i)
    deposit(i)
    if av is not None and LV.get("advance"):
        av.outputs[0].default_value = float(curve(LV["advance"], i)[0])
    if LAMPS:
        a_ = av.outputs[0].default_value
        for u_, l_ in LAMPS:
            l_.energy = LV["lamp"] * min(1.0, max(0.0, (a_ - u_) / 0.03))
    if mv is not None:
        mv.inputs["Location"].default_value = (0, 0, i * 0.0009)
    r.filepath = f
    bpy.ops.render.render(write_still=True)
    print("FRAME", i, flush=True)
