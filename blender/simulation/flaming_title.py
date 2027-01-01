"""flaming_title.py: a title in flames: a real fire simulation (Mantaflow), rendered by Cycles on a black background, to be added over another picture.

1 unit = the height of a letter. The text stands in the xz plane, facing -y. The letters heat up (veins of embers), catch
fire all at once from the centre outwards, then the crust forms again and the lava glows in the hollows. Chosen letters can be
drawn as volcano cones whose crater spits fire.

Usage, in two steps (the second one as often as needed):
    blender -b -P flaming_title.py -- bake   CACHE TITLE [SUBTITLE] [options]
    blender -b -P flaming_title.py -- render CACHE out/ start end W H samples TITLE [SUBTITLE] [options]
`bake` runs the simulation once and keeps it as OpenVDB files in CACHE (data/, noise/): minutes to hours with the resolution.
`render` writes out/i0000.jpg… and prints "FRAME n" after each one; a frame that exists is not rendered again. Give both steps
the same title and options. Heavy GPU work: launch them through the job queue (`atelier queue …`), one at a time.

Options (after the other arguments, each followed by its value):
    --frames N       length of the simulation, and of the camera move  [230]
    --resolution N   cells along the longest side of the simulation (bake)  [256]
    --cones LETTERS  the letters drawn as volcano cones, for instance A  [none]
    --font FILE      font of the letters  [the Cinzel of atelier/fonts]
    --ignite N       frame of the explosion  [30]
    --style NAME     sun: a surface that boils like the Sun's; rock: dark rock veined with live lava  [sun]

The rock style reads materials/lava_001/ (colour, emission, roughness, normal, height .jpg) under data/ at the root of the
repository, or under ATELIER_DATA.
"""

import bpy, sys, os, math, random
from mathutils import Vector, Matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../lib")
from bl_materials import new_node as nd
from bl_terrain import data_root

A, O, _it = [], {}, iter(sys.argv[sys.argv.index("--") + 1 :])
for _a in _it:
    if _a.startswith("--"):
        O[_a[2:]] = next(_it)
    else:
        A.append(_a)
MODE = A[0]
CACHE = os.path.abspath(A[1])
BAKE = MODE == "bake"
NF = int(O.get("frames", 230))
if BAKE:
    RES = int(O.get("resolution", 256))
    TXT = A[2:]
else:
    OUT = A[2]
    I0, I1, W, H, N = map(int, A[3:8])
    TXT = A[8:]
if MODE not in ("bake", "render") or not TXT:
    sys.exit("flaming_title.py -- bake CACHE TITLE [SUBTITLE] [options]  |  render CACHE out/ start end W H samples TITLE [SUBTITLE] [options]")
GLOW = 7.0  # glow of the lava once the title has settled
IGNITE = int(O.get("ignite", 30))  # frame of the explosion
TITLE = TXT[0]
SUBTITLE = TXT[1] if len(TXT) > 1 else ""
CONES = O.get("cones", "")
THICK = 0.16
FONT = os.path.abspath(O["font"]) if O.get("font") else os.path.dirname(os.path.abspath(__file__)) + "/../../atelier/fonts/Cinzel.ttf"
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.frame_start = 1
sc.frame_end = NF
font = bpy.data.fonts.load(FONT)


def letter(c, height=1.0, thick=THICK):
    """a letter of the font, standing, `height` high, set on z=0, left corner at x=0 -> (object, width)"""
    cu = bpy.data.curves.new("t", "FONT")
    cu.body = c
    cu.font = font
    cu.extrude = 0.05
    cu.bevel_depth = 0.006
    cu.bevel_resolution = 3
    cu.resolution_u = 24
    o = bpy.data.objects.new("l_" + c, cu)
    sc.collection.objects.link(o)
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(o.evaluated_get(dg))
    bpy.data.objects.remove(o)
    xs = [v.co.x for v in me.vertices]
    ys = [v.co.y for v in me.vertices]
    zs = [v.co.z for v in me.vertices]
    k = height / (max(ys) - min(ys))
    kz = thick / (max(zs) - min(zs))
    me.transform(Matrix(((k, 0, 0, -min(xs) * k), (0, 0, -kz, 0), (0, k, 0, -min(ys) * k), (0, 0, 0, 1))))
    o = bpy.data.objects.new("l_" + c, me)
    sc.collection.objects.link(o)
    return o, (max(xs) - min(xs)) * k


def cone_letter(width=0.92, thick=THICK, rc=0.085):
    """a letter drawn as a volcano cone (hollowed flanks, a chipped crater), with a notch at the bottom that keeps the two legs of an A"""
    fl = lambda t: width / 2 - (width / 2 - rc) * (0.42 * t + 0.58 * (1 - (1 - t) ** 1.8))
    n = 18
    P = (
        [(-width / 2, 0), (-0.15, 0), (-0.05, 0.20), (0, 0.245), (0.05, 0.20), (0.15, 0), (width / 2, 0)]
        + [(fl(k / n), k / n) for k in range(1, n)]
        + [(rc + 0.012, 0.965), (rc - 0.02, 0.975), (0.03, 0.915), (-0.02, 0.90), (-rc + 0.015, 0.985), (-rc - 0.012, 1.0)]
        + [(-fl(k / n), k / n) for k in range(n - 1, 0, -1)]
    )
    m = len(P)
    V = [(x + width / 2, -thick / 2, z) for x, z in P] + [(x + width / 2, thick / 2, z) for x, z in P]
    F = [list(range(m)), list(range(2 * m - 1, m - 1, -1))] + [[k, (k + 1) % m, m + (k + 1) % m, m + k][::-1] for k in range(m)]
    me = bpy.data.meshes.new("cone")
    me.from_pydata(V, [], F)
    me.update()
    o = bpy.data.objects.new("cone", me)
    sc.collection.objects.link(o)
    return o, width


LE, VO, x = [], [], 0.0
for c in TITLE:
    if c == " ":
        x += 0.35
        continue
    o, w = cone_letter() if c in CONES else letter(c)
    o.location.x = x
    (VO if c in CONES else LE).append(o)
    x += w + (0.075 if c not in CONES else 0.03)
WIDTH = x - 0.075
for o in LE + VO:
    o.location.x -= WIDTH / 2
# ---- materials: dark rock veined with embers that light up; on the cones, the lava runs down from the crater
MA = data_root() + "materials/lava_001/"  # real lava (ambientCG Lava001, CC0): a crust of ropy basalt, live lava in the hollows


def rock(name, lava):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    L = nt.links.new
    b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    tc = nd(nt, "ShaderNodeTexCoord")
    mp = nd(nt, "ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (0.62, 0.62, 0.62)
    mp.inputs["Location"].default_value = (random.uniform(0, 3), 0, random.uniform(0, 3))
    L(tc.outputs["Object"], mp.inputs[0])

    def tex(n, data=False):
        t = nd(nt, "ShaderNodeTexImage")
        t.image = bpy.data.images.load(MA + n, check_existing=True)
        t.projection = "BOX"
        t.projection_blend = 0.25
        L(mp.outputs[0], t.inputs[0])
        if data:
            t.image.colorspace_settings.name = "Non-Color"
        return t

    co = tex("colour.jpg")
    em = tex("emission.jpg")
    ru = tex("roughness.jpg", True)
    no = tex("normal.jpg", True)
    ha = tex("height.jpg", True)
    L(co.outputs[0], b.inputs["Base Color"])
    L(ru.outputs[0], b.inputs["Roughness"])
    nm = nd(nt, "ShaderNodeNormalMap")
    nm.inputs["Strength"].default_value = 1.2
    L(no.outputs[0], nm.inputs["Color"])
    bu = nd(nt, "ShaderNodeBump")
    bu.inputs["Strength"].default_value = 0.8
    bu.inputs["Distance"].default_value = 0.03
    L(ha.outputs[0], bu.inputs["Height"])
    L(nm.outputs[0], bu.inputs["Normal"])
    L(bu.outputs[0], b.inputs["Normal"])
    fo = nd(nt, "ShaderNodeValue")
    fo.label = "strength"
    bw = nd(nt, "ShaderNodeRGBToBW")
    L(em.outputs[0], bw.inputs[0])
    hot = bw.outputs[0]
    flows = em.outputs[0]
    if lava:  # on the cones, flows run down from the crater: bright threads, brighter towards the top
        sx = nd(nt, "ShaderNodeSeparateXYZ")
        L(tc.outputs["Object"], sx.inputs[0])
        hz = nd(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        hz.inputs[1].default_value = 0.25
        hz.inputs[2].default_value = 0.98
        L(sx.outputs["Z"], hz.inputs[0])
        m2 = nd(nt, "ShaderNodeMapping")
        m2.inputs["Scale"].default_value = (9.0, 9.0, 1.0)
        L(tc.outputs["Object"], m2.inputs[0])
        n3 = nd(nt, "ShaderNodeTexNoise")
        n3.inputs["Scale"].default_value = 1.6
        n3.inputs["Detail"].default_value = 5
        n3.inputs["Distortion"].default_value = 0.7
        L(m2.outputs[0], n3.inputs["Vector"])
        fi = nd(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        fi.inputs[1].default_value = 0.50
        fi.inputs[2].default_value = 0.66
        L(n3.outputs[0], fi.inputs[0])
        la = nd(nt, "ShaderNodeMath", operation="MULTIPLY")
        L(hz.outputs[0], la.inputs[0])
        L(fi.outputs[0], la.inputs[1])
        p3 = nd(nt, "ShaderNodeMath", operation="POWER")
        L(hz.outputs[0], p3.inputs[0])
        p3.inputs[1].default_value = 6.0
        a2 = nd(nt, "ShaderNodeMath", operation="MAXIMUM")
        L(la.outputs[0], a2.inputs[0])
        L(p3.outputs[0], a2.inputs[1])
        ke = nd(nt, "ShaderNodeMapRange")
        ke.inputs[3].default_value = 1100
        ke.inputs[4].default_value = 1950
        L(a2.outputs[0], ke.inputs[0])
        bb = nd(nt, "ShaderNodeBlackbody")
        L(ke.outputs[0], bb.inputs[0])
        mx = nd(nt, "ShaderNodeMixRGB")
        L(a2.outputs[0], mx.inputs[0])
        L(em.outputs[0], mx.inputs[1])
        L(bb.outputs[0], mx.inputs[2])
        flows = mx.outputs[0]
        a3 = nd(nt, "ShaderNodeMath", operation="MAXIMUM")
        L(bw.outputs[0], a3.inputs[0])
        L(a2.outputs[0], a3.inputs[1])
        hot = a3.outputs[0]
    bl = nd(nt, "ShaderNodeValue")
    bl.label = "white"
    mb = nd(nt, "ShaderNodeMixRGB")
    mb.inputs[2].default_value = (1.0, 0.62, 0.28, 1)
    L(bl.outputs[0], mb.inputs[0])
    L(flows, mb.inputs[1])
    L(mb.outputs[0], b.inputs["Emission Color"])  # at the explosion, the whole letter is white-hot
    ch2 = nd(nt, "ShaderNodeMath", operation="MAXIMUM")
    L(hot, ch2.inputs[0])
    L(bl.outputs[0], ch2.inputs[1])
    st = nd(nt, "ShaderNodeMath", operation="MULTIPLY")
    L(ch2.outputs[0], st.inputs[0])
    L(fo.outputs[0], st.inputs[1])
    L(st.outputs[0], b.inputs["Emission Strength"])
    return m, fo, bl


def sun_surface(name, lava):
    """a material inspired by photos of the surface of the Sun: a boiling granulation (cells bright in the centre, dark furrows), wider marbling, a few plates of cooled lava crust; black-body colours"""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    L = nt.links.new
    b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    tc = nd(nt, "ShaderNodeTexCoord")
    clock = nd(nt, "ShaderNodeValue")
    clock.label = "time"
    CLOCKS.append(clock)

    def M(op, a_, b_=0.0, c_=None):
        q = nd(nt, "ShaderNodeMath", operation=op)
        for i_, v_ in enumerate((a_, b_) if c_ is None else (a_, b_, c_)):
            if hasattr(v_, "links"):
                L(v_, q.inputs[i_])
            else:
                q.inputs[i_].default_value = v_
        return q.outputs[0]

    def step(x_, a_, b_, v0=0.0, v1=1.0):
        q = nd(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        L(x_, q.inputs[0])
        q.inputs[1].default_value = a_
        q.inputs[2].default_value = b_
        q.inputs[3].default_value = v0
        q.inputs[4].default_value = v1
        return q.outputs[0]

    nw = nd(nt, "ShaderNodeTexNoise", noise_dimensions="4D")
    nw.inputs["Scale"].default_value = 3.2
    nw.inputs["Detail"].default_value = 4
    L(tc.outputs["Object"], nw.inputs["Vector"])
    L(M("MULTIPLY", clock.outputs[0], 0.35), nw.inputs["W"])
    mx = nd(nt, "ShaderNodeMixRGB")
    mx.inputs[0].default_value = 0.10
    L(tc.outputs["Object"], mx.inputs[1])
    L(nw.outputs["Color"], mx.inputs[2])  # the cells warp slowly
    vo = nd(nt, "ShaderNodeTexVoronoi", voronoi_dimensions="4D", feature="DISTANCE_TO_EDGE")
    vo.inputs["Scale"].default_value = 21.0
    L(mx.outputs[0], vo.inputs["Vector"])
    L(clock.outputs[0], vo.inputs["W"])
    v2 = nd(nt, "ShaderNodeTexVoronoi", voronoi_dimensions="4D", feature="F1")
    v2.inputs["Scale"].default_value = 21.0
    L(mx.outputs[0], v2.inputs["Vector"])
    L(clock.outputs[0], v2.inputs["W"])
    sc_ = nd(nt, "ShaderNodeSeparateColor")
    L(v2.outputs["Color"], sc_.inputs[0])
    gr = M(
        "MULTIPLY",
        M("ADD", M("MULTIPLY", step(vo.outputs["Distance"], 0.0, 0.085), 0.62), M("MULTIPLY", step(vo.outputs["Distance"], 0.05, 0.42), 0.38)),
        M("MULTIPLY_ADD", sc_.outputs[0], 0.45, 0.62),
    )  # granules: full and bright, separated by thin dark furrows; each granule has its own glow
    nf = nd(nt, "ShaderNodeTexNoise", noise_dimensions="4D")
    nf.inputs["Scale"].default_value = 70.0
    nf.inputs["Detail"].default_value = 5
    nf.inputs["Roughness"].default_value = 0.7
    L(mx.outputs[0], nf.inputs["Vector"])
    L(M("MULTIPLY", clock.outputs[0], 2.0), nf.inputs["W"])
    nl = nd(nt, "ShaderNodeTexNoise", noise_dimensions="4D")
    nl.inputs["Scale"].default_value = 2.1
    nl.inputs["Detail"].default_value = 3
    L(tc.outputs["Object"], nl.inputs["Vector"])
    L(M("MULTIPLY", clock.outputs[0], 0.2), nl.inputs["W"])
    marbling = step(nl.outputs[0], 0.30, 0.72, 0.55, 1.15)
    heat = M("MULTIPLY", M("ADD", M("MULTIPLY_ADD", gr, 0.62, 0.26), M("MULTIPLY", M("SUBTRACT", nf.outputs[0], 0.5), 0.22)), marbling)
    nc = nd(nt, "ShaderNodeTexNoise")
    nc.inputs["Scale"].default_value = 1.7
    nc.inputs["Detail"].default_value = 6
    nc.inputs["Distortion"].default_value = 1.2
    L(tc.outputs["Object"], nc.inputs["Vector"])
    crust = step(nc.outputs[0], 0.68, 0.76)  # plates of dark crust (like sunspots), crackled
    heat = M("MULTIPLY", heat, M("MULTIPLY_ADD", crust, -0.86, 1.0))
    if lava:  # cones: the material is brighter towards the crater and runs in threads
        sx = nd(nt, "ShaderNodeSeparateXYZ")
        L(tc.outputs["Object"], sx.inputs[0])
        hz = step(sx.outputs["Z"], 0.2, 0.98)
        m2 = nd(nt, "ShaderNodeMapping")
        m2.inputs["Scale"].default_value = (9.0, 9.0, 1.0)
        L(tc.outputs["Object"], m2.inputs[0])
        n3 = nd(nt, "ShaderNodeTexNoise", noise_dimensions="4D")
        n3.inputs["Scale"].default_value = 1.6
        n3.inputs["Detail"].default_value = 5
        n3.inputs["Distortion"].default_value = 0.7
        L(m2.outputs[0], n3.inputs["Vector"])
        L(M("MULTIPLY", clock.outputs[0], 0.5), n3.inputs["W"])
        heat = M("ADD", heat, M("MULTIPLY", M("ADD", M("MULTIPLY", hz, step(n3.outputs[0], 0.5, 0.66)), M("POWER", hz, 6.0)), 0.65))
    bl = nd(nt, "ShaderNodeValue")
    bl.label = "white"
    heat = M("MAXIMUM", heat, M("MULTIPLY", bl.outputs[0], 1.15))
    ke = nd(nt, "ShaderNodeMapRange")
    ke.inputs[1].default_value = 0.0
    ke.inputs[2].default_value = 1.1
    ke.inputs[3].default_value = 1000
    ke.inputs[4].default_value = 2500
    L(heat, ke.inputs[0])
    bb = nd(nt, "ShaderNodeBlackbody")
    L(ke.outputs[0], bb.inputs[0])
    L(bb.outputs[0], b.inputs["Emission Color"])
    fo = nd(nt, "ShaderNodeValue")
    fo.label = "strength"
    L(M("MULTIPLY", M("ADD", M("POWER", M("MAXIMUM", heat, 0.0), 1.7), 0.015), fo.outputs[0]), b.inputs["Emission Strength"])
    b.inputs["Base Color"].default_value = (0.02, 0.015, 0.012, 1)
    b.inputs["Roughness"].default_value = 0.7
    bu = nd(nt, "ShaderNodeBump")
    bu.inputs["Strength"].default_value = 0.5
    bu.inputs["Distance"].default_value = 0.02
    L(heat, bu.inputs["Height"])
    L(bu.outputs[0], b.inputs["Normal"])
    return m, fo, bl


CLOCKS = []
STYLE = O.get("style", "sun")
if STYLE == "sun":
    rock = sun_surface
    GLOW = 5.0
MATS = []
for k, o in enumerate(sorted(LE + VO, key=lambda o: o.location.x)):
    m, fo, bl = rock("rock%d" % k, o in VO)
    o.data.materials.append(m)
    t0 = IGNITE + int(
        abs(o.location.x + 0.3) * 2.2
    )  # everything catches fire at once, from the centre to the edges: white-hot, then the crust forms again and the lava glows in the hollows
    for fr, v in ((1, 0.0), (t0, 0.0), (t0 + 3, 1.0), (t0 + 8, 0.55), (t0 + 34, 0.0)):
        bl.outputs[0].default_value = v
        bl.outputs[0].keyframe_insert("default_value", frame=fr)
    for fr, v in ((1, 0.0), (t0, 0.0), (t0 + 2, 40.0), (t0 + 10, 14.0), (t0 + 45, GLOW)):
        fo.outputs[0].default_value = v
        fo.outputs[0].keyframe_insert("default_value", frame=fr)
    MATS.append((o, t0))
if SUBTITLE:
    s2 = []
    x2 = 0.0
    for c in SUBTITLE:
        o, w = letter(c, 0.30, 0.04)
        o.location.x = x2
        x2 += w + 0.06
        s2.append(o)
    for o in s2:
        o.location.x -= (x2 - 0.06) / 2
        o.location.z = -0.62
        m = bpy.data.materials.new("subtitle")
        m.use_nodes = True
        b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        b.inputs["Base Color"].default_value = (0.02, 0.015, 0.01, 1)
        b.inputs["Emission Color"].default_value = (1.0, 0.50, 0.16, 1)
        o.data.materials.append(m)
        for fr, v in ((1, 0.0), (IGNITE + 30, 0.0), (IGNITE + 55, 3.2)):
            b.inputs["Emission Strength"].default_value = v
            b.inputs["Emission Strength"].keyframe_insert("default_value", frame=fr)
DOM = Vector((WIDTH + 3.0, 2.8, 4.4))
DC = Vector((0, 0, DOM.z / 2 - 0.8))
if BAKE:
    os.makedirs(CACHE, exist_ok=True)
    bpy.ops.mesh.primitive_cube_add(size=1, location=DC)
    dom = bpy.context.object
    dom.name = "domain"
    dom.scale = DOM
    m = dom.modifiers.new("Fluid", "FLUID")
    m.fluid_type = "DOMAIN"
    d = m.domain_settings
    d.domain_type = "GAS"
    d.resolution_max = RES
    d.use_adaptive_domain = False
    d.vorticity = 0.32
    d.alpha = 0.6
    d.beta = 1.6
    d.time_scale = 0.75
    d.burning_rate = 0.72
    d.flame_smoke = 0.25
    d.flame_vorticity = 0.65
    d.flame_ignition = 1.5
    d.flame_max_temp = 3.0
    d.use_noise = True
    d.noise_scale = 2
    d.noise_strength = 1.1
    d.noise_pos_scale = 2.5
    d.noise_time_anim = 0.25
    d.use_dissolve_smoke = True
    d.dissolve_speed = 18
    d.use_dissolve_smoke_log = True
    d.cache_type = "ALL"
    d.cache_data_format = "OPENVDB"
    d.cache_noise_format = "OPENVDB"
    d.cache_directory = CACHE
    d.cache_frame_start = 1
    d.cache_frame_end = NF
    d.openvdb_cache_compress_type = "BLOSC"
    tx = bpy.data.textures.new("noise", "CLOUDS")
    tx.noise_scale = 0.16
    tx.noise_depth = 2
    random.seed(5)

    def source(o, t0, fuel, vz, dist):
        mf = o.modifiers.new("Fluid", "FLUID")
        mf.fluid_type = "FLOW"
        f = mf.flow_settings
        f.flow_type = "FIRE"
        f.flow_behavior = "INFLOW"
        f.surface_distance = dist
        f.subframes = 1
        f.use_texture = True
        f.noise_texture = tx
        f.texture_size = 0.6
        f.use_initial_velocity = True
        f.velocity_coord = (0, 0, vz)
        for fr, v in ((1, 0.0), (t0, 0.0), (t0 + 2, fuel * 5.0), (t0 + 10, fuel)):
            f.fuel_amount = v
            f.keyframe_insert("fuel_amount", frame=fr)  # a blast, then the fire settles
        for fr, v in ((1, 3.2), (t0 + 3, 3.2), (t0 + 11, 0.05)):
            f.velocity_normal = v
            f.keyframe_insert("velocity_normal", frame=fr)
        for fr in range(t0 + 19, NF, 9):
            f.fuel_amount = fuel * random.uniform(0.55, 1.0)
            f.keyframe_insert("fuel_amount", frame=fr)
            f.texture_offset = fr * 0.04
            f.keyframe_insert("texture_offset", frame=fr)  # the fire breathes

    for o, t0 in MATS:
        if o in VO:  # the crater spits: a small strong source at the top, thrown upwards; the cone itself burns little
            bpy.ops.mesh.primitive_uv_sphere_add(radius=0.075, location=(o.location.x + 0.46, 0, 0.93), segments=16, ring_count=8)
            s = bpy.context.object
            s.name = "crater"
            s.hide_render = True
            source(s, t0 + 4, 3.2, 2.4, 0.6)
            source(o, t0, 0.30, 0.2, 0.25)
        else:
            source(o, t0, 0.85, 0.4, 0.35)
    bpy.context.view_layer.objects.active = dom
    for o in bpy.context.selected_objects:
        o.select_set(False)
    dom.select_set(True)
    print("fire simulation", RES, NF, "width", round(WIDTH, 2), flush=True)
    bpy.ops.fluid.bake_all()
    v = bpy.data.volumes.new("v")
    v.filepath = sorted(os.path.join(CACHE, "noise", f) for f in os.listdir(os.path.join(CACHE, "noise")))[len(os.listdir(os.path.join(CACHE, "noise"))) // 2]
    v.grids.load()
    print("DONE grids", [g.name for g in v.grids], flush=True)
else:
    os.makedirs(OUT, exist_ok=True)
    FD = os.path.join(CACHE, "noise")
    fs = sorted(f for f in os.listdir(FD) if f.endswith(".vdb"))
    vv = bpy.data.volumes.new("fire")
    vv.filepath = os.path.join(FD, fs[0])
    vv.is_sequence = True
    vv.frame_duration = len(fs)
    vv.frame_start = 1
    vv.sequence_mode = "EXTEND"
    vo = bpy.data.objects.new("fire", vv)
    sc.collection.objects.link(vo)
    vo.location = DC - DOM / 2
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
    pv.inputs["Color"].default_value = (0.03, 0.025, 0.02, 1)
    pv.inputs["Blackbody Intensity"].default_value = 0.0
    de = nd(nt, "ShaderNodeMath", operation="MULTIPLY")
    L(ad.outputs["Fac"], de.inputs[0])
    de.inputs[1].default_value = 1.2
    L(de.outputs[0], pv.inputs["Density"])
    cr = nd(nt, "ShaderNodeValToRGB")
    E = cr.color_ramp.elements
    E[0].position = 0.02
    E[0].color = (0, 0, 0, 1)
    E[1].position = 1.0
    E[1].color = (1.0, 0.93, 0.72, 1)
    for p, c in ((0.12, (0.75, 0.05, 0.004, 1)), (0.38, (1.0, 0.26, 0.02, 1)), (0.72, (1.0, 0.62, 0.16, 1))):
        e = E.new(p)
        e.color = c
    L(af.outputs["Fac"], cr.inputs[0])
    L(cr.outputs[0], pv.inputs["Emission Color"])
    st = nd(nt, "ShaderNodeMath", operation="MULTIPLY")
    L(af.outputs["Fac"], st.inputs[0])
    st.inputs[1].default_value = 26.0
    L(st.outputs[0], pv.inputs["Emission Strength"])
    ou = nd(nt, "ShaderNodeOutputMaterial")
    L(pv.outputs[0], ou.inputs["Volume"])
    vv.materials.append(mm)
    cam = bpy.data.cameras.new("cam")
    co = bpy.data.objects.new("cam", cam)
    sc.collection.objects.link(co)
    sc.camera = co
    cam.sensor_width = 36
    dist = 10.0
    cam.lens = 18 / ((WIDTH / 0.70) / 2 / dist)
    cam.clip_end = 100
    wo = bpy.data.worlds.new("black")
    wo.use_nodes = True
    next(n for n in wo.node_tree.nodes if n.type == "BACKGROUND").inputs[0].default_value = (0, 0, 0, 1)
    sc.world = wo
    r = sc.render
    r.engine = "CYCLES"
    c = sc.cycles
    p = bpy.context.preferences.addons["cycles"].preferences
    p.compute_device_type = "METAL"
    p.get_devices()
    for dv in p.devices:
        dv.use = dv.type == "METAL"
    c.device = "GPU"
    c.samples = N
    c.use_denoising = True
    c.max_bounces = 4
    c.volume_bounces = 1
    c.use_adaptive_sampling = True
    c.adaptive_threshold = 0.02
    r.resolution_x, r.resolution_y, r.resolution_percentage = W, H, 100
    r.image_settings.file_format = "JPEG"
    r.image_settings.quality = 96
    r.fps = 30
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.look = "None"
    for i in range(I0, I1):
        f = f"{OUT}/i{i:04d}.jpg"
        if os.path.exists(f) and os.path.getsize(f) > 2000:
            continue
        sc.frame_set(i + 1)
        k = i / max(1, NF - 1)
        for tp in CLOCKS:
            tp.outputs[0].default_value = i * 0.012
        co.location = (0.25 - 0.5 * k, -dist + 0.7 * k, 0.62 + 0.05 * k)
        co.rotation_euler = (Vector((0, 0, 0.68)) - co.location).to_track_quat("-Z", "Y").to_euler()
        r.filepath = f
        bpy.ops.render.render(write_still=True)
        print("FRAME", i, flush=True)
