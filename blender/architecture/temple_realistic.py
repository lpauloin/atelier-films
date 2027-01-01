"""temple_realistic.py: the temple in the sky, realistic version (Poly Haven materials, computed dawn sky, Nepalese roofs,
a wall in the manner of the Potala, real volumetric clouds).

A stone staircase climbs a rocky ridge above a sea of clouds, between giant prayer wheels that carry the photos; at the
top, a monumental door opens onto the photo of the mountain.

Units: 1 unit = 10 m; +y = towards the mountain.

Usage:
    blender -b -P temple_realistic.py -- scenario.json out/ start end W H samples [frame_step]
Frames are written to out/i0000.jpg and "FRAME n seconds" is printed after each one. Materials: data/materials/,
clouds: data/clouds/. Heavy GPU render: launch it through the project's queue guard so that only one runs at a time.

Scenario keys (default in brackets):
    "photos"     [paths]: the photos set in the prayer wheels, in order
    "wheel_photos"  {panel number: path}: a given photo for a given panel; "aspect": width / height of the panels  [1.5]
    "glow_photos" glow of the photos  [0.22]
    "mountain"   PNG of the mountain with a transparent sky, standing behind the door; "mountain_h" height [190],
                 "mountain_d" distance behind the door [190], "mountain_z" [-75], "mountain_strength" [1], "mountain_tint",
                 "mountain_from": first frame where it is shown [0]
    "window"     {"image", "d", "top", "side", "tint", "strength"}: through the open door one already sees the first frame
                 of the next flight, exactly in place
    "camera"     [[frame, x, y, z, tx, ty, tz, focal], ...]: position and target point; "smoothing": smoothing of the path, in frames  [20]
    "door"      [first frame, last frame] of the opening of the door; "door_w", "door_h": its width and height  [15, 27]
    "prayer_wheels"    number of prayer wheels per side  [7]; "gap" spacing [19], "x_prayer_wheel" distance from the axis [8.6],
                 "radius" radius [2.6], "turn" rotation per frame [0.006]
    "wheels"      {wheel number: [angle for each frame]}: imposed angle for the prayer wheel that carries the photo the film comes out of
    "wall_l"      length of each half of the great wall  [70]
    "flames"    brightness of the lamp flames  [14]
    "snow"      snow line on the cliff  [0.98]; "rock_mesh": resolution of the cliff mesh  [520]
    "sun"     [azimuth, elevation, strength]  [248, 11, 5]; "sun_colour": [r, g, b]
    "altitude", "sky_air", "sky_mist", "sky_ozone", "sky_strength"  the computed sky  [5000, 1, 0.7, 1.6, 0.12]
    "cirrus"     amount of cirrus  [0.75]; "cirrus_colour", "cirrus_strength"
    "mist"      distance of the veil of air over distant materials  [620]; "mist_colour": [r, g, b]
    "air"        density of the slightly misty air in which the light draws rays, 0 = none  [0.0016]
    "clouds"     0 = no sea of clouds  [1]; "clouds_file" volume file [sea], "clouds_z" altitude [4], "density" [0.8],
                 "wind" drift per frame [0.012], "cloud_bounces" [12], "vdb_after": rebuild the .vdb if older than this time
    "shadows"     cloud shadows, 0 = none  [0.8]; "shadows_size" [0.030], "shadows_speed" [0.05]
    "exposure", "fast_volume", "volume_step", "max_steps"  exposure and volume render settings
    "images"     explicit list of frames to render, instead of start/end
    "benchmark"       a frame number: stopwatch mode, that frame is rendered several times with one element hidden each time
                 ("masks": names of the elements) and "BENCH name seconds" is printed
"""

import bpy, bmesh, sys, json, os, math, random, numpy as np
from mathutils import Vector, noise as NO

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../lib")
from bl_setup import frame_range_args, metal_devices, only_metal
from bl_materials import new_node as nd
from bl_camera import new_camera, hermite_curve as curve, motion_blur as _ob

A, S, OUT, I0, I1, W, H, N, FRAME_STEP = frame_range_args()
random.seed(3)
MA = os.path.dirname(os.path.abspath(__file__)) + "/../../data/materials/"
CI = MA + "../skies/"
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
PH = [os.path.abspath(p) for p in S["photos"]]


WHEELS = S.get("wheels", {})  # imposed angle, frame by frame, for the prayer wheel that carries the photo the film comes out of
JR = lambda a: random.uniform(-a, a)


# ---- materials
def img(p, non_colour=False):
    i = bpy.data.images.load(p, check_existing=True)
    if non_colour:
        i.colorspace_settings.name = "Non-Color"
    return i


def material(
    name,
    src,
    size,
    tint=(1, 1, 1),
    bump=0.03,
    space="world",
    metal=0,
    roughness=None,
    wear=0.35,
    sat=1,
    val=1,
    uv=False,
    jitter=0,
    dirt=0.6,
    flaking=None,
    edges=0.35,
    snow=0,
):
    """photographed material: colour, roughness, bump; large-scale variation against repetition; worn edges"""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    L = nt.links.new
    b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    if uv:
        v = nd(nt, "ShaderNodeTexCoord").outputs["UV"]
    elif space == "world":
        v = nd(nt, "ShaderNodeNewGeometry").outputs["Position"]
    else:
        v = nd(nt, "ShaderNodeTexCoord").outputs["Object"]
    mp = nd(nt, "ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1 / size,) * 3
    L(v, mp.inputs[0])

    def tex(f, non_colour):
        t = nd(nt, "ShaderNodeTexImage")
        t.image = img(f"{MA}{src}/{f}.jpg", non_colour)
        if not uv:
            t.projection = "BOX"
            t.projection_blend = 0.25
        L(mp.outputs[0], t.inputs[0])
        return t.outputs[0]

    n = nd(nt, "ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = 0.35 if space == "world" else 1.2
    n.inputs["Detail"].default_value = 5
    L(v, n.inputs["Vector"])
    r = nd(nt, "ShaderNodeMapRange")
    r.inputs[1].default_value = 0.3
    r.inputs[2].default_value = 0.7
    r.inputs[3].default_value = 1 - wear
    r.inputs[4].default_value = 1 + wear * 0.4
    L(n.outputs[0], r.inputs[0])
    if metal < 1:
        h = nd(nt, "ShaderNodeHueSaturation")
        h.inputs["Saturation"].default_value = sat
        h.inputs["Value"].default_value = val
        L(tex("colour", False), h.inputs["Color"])
        t = nd(nt, "ShaderNodeVectorMath", operation="MULTIPLY")
        t.inputs[1].default_value = tint
        L(h.outputs[0], t.inputs[0])
        co = t.outputs[0]
    else:
        t = nd(nt, "ShaderNodeRGB")
        t.outputs[0].default_value = (*tint, 1)
        co = t.outputs[0]
    s = nd(nt, "ShaderNodeVectorMath", operation="SCALE")
    L(co, s.inputs[0])
    L(r.outputs[0], s.inputs["Scale"])
    L(s.outputs[0], b.inputs["Base Color"])
    b.inputs["Metallic"].default_value = metal
    if roughness is None:
        L(tex("roughness", True), b.inputs["Roughness"])
    else:
        q = nd(nt, "ShaderNodeMapRange")
        q.inputs[1].default_value = 0.3
        q.inputs[2].default_value = 0.7
        q.inputs[3].default_value = roughness * 1.5
        q.inputs[4].default_value = roughness * 0.75
        L(n.outputs[0], q.inputs[0])
        L(q.outputs[0], b.inputs["Roughness"])
    if jitter:  # each slab has its own tint
        oi = nd(nt, "ShaderNodeObjectInfo")
        q = nd(nt, "ShaderNodeMapRange")
        q.inputs[3].default_value = 1 - jitter
        q.inputs[4].default_value = 1 + jitter
        L(oi.outputs["Random"], q.inputs[0])
        s2 = nd(nt, "ShaderNodeVectorMath", operation="SCALE")
        L(s.outputs[0], s2.inputs[0])
        L(q.outputs[0], s2.inputs["Scale"])
        L(s2.outputs[0], b.inputs["Base Color"])

    def mix(a, c2, f, mode="MIX"):  # colour mix
        k = nd(nt, "ShaderNodeMix", data_type="RGBA", blend_type=mode)
        I = [q for q in k.inputs if q.type == "RGBA"]
        L(f, k.inputs[0])
        L(a, I[0])
        I[1].default_value = (*c2, 1)
        return [q for q in k.outputs if q.type == "RGBA"][0]

    def noise(scale, det, a, z, ex=(1, 1, 1), offset=0):  # blotch: 0 below a, 1 above z
        m2 = nd(nt, "ShaderNodeMapping")
        m2.inputs["Scale"].default_value = ex
        m2.inputs["Location"].default_value = (offset, offset * 0.7, offset * 1.3)
        L(v, m2.inputs[0])
        t = nd(nt, "ShaderNodeTexNoise")
        t.inputs["Scale"].default_value = scale
        t.inputs["Detail"].default_value = det
        t.inputs["Roughness"].default_value = 0.62
        L(m2.outputs[0], t.inputs["Vector"])
        q = nd(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        q.inputs[1].default_value = a
        q.inputs[2].default_value = z
        L(t.outputs[0], q.inputs[0])
        return q.outputs[0]

    def times(a, k):
        q = nd(nt, "ShaderNodeMath", operation="MULTIPLY")
        L(a, q.inputs[0])
        if isinstance(k, (int, float)):
            q.inputs[1].default_value = k
        else:
            L(k, q.inputs[1])
        return q.outputs[0]

    top_ = None
    co = b.inputs["Base Color"].links[0].from_socket
    if flaking:  # paint or limewash fallen off in patches: the earth underneath
        e1 = noise(flaking[0], 9, flaking[1], flaking[1] + 0.018, offset=7)
        co = mix(co, flaking[2], e1)
        top_ = e1
    if dirt:
        # rain streaks
        co = mix(co, (0.20, 0.155, 0.12) if metal < 1 else (0.10, 0.075, 0.05), times(noise(1.1, 6, 0.47, 0.74, (1, 1, 0.07), 3), dirt))
        # large stains
        co = mix(co, (0.30, 0.24, 0.19) if metal < 1 else (0.16, 0.13, 0.07), times(noise(0.45, 8, 0.50, 0.72, offset=11), dirt * 0.7))
        # grime creeping up from the foot (no Ambient Occlusion: Metal takes more than 5 min to prepare it)
        ge = nd(nt, "ShaderNodeSeparateXYZ")
        L(nd(nt, "ShaderNodeTexCoord").outputs["Generated"], ge.inputs[0])
        iv = nd(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        iv.inputs[1].default_value = 0
        iv.inputs[2].default_value = 0.42
        iv.inputs[3].default_value = 1
        iv.inputs[4].default_value = 0
        L(ge.outputs["Z"], iv.inputs[0])
        co = mix(co, (0.085, 0.065, 0.05), times(times(iv.outputs[0], noise(0.9, 7, 0.36, 0.60, (1, 1, 0.35), 17)), min(1, dirt * 1.1)))
    if edges:  # rubbed edges
        # pale chips in patches
        co = mix(
            co,
            (0.58, 0.50, 0.42) if metal < 1 else (1, 0.78, 0.42),
            times(times(noise(9, 6, 0.56, 0.63, offset=5), noise(1.7, 5, 0.45, 0.65, offset=21)), edges * 0.8),
        )
    if snow:  # snow left in patches on whatever faces the sky
        g = nd(nt, "ShaderNodeNewGeometry")
        z_ = nd(nt, "ShaderNodeSeparateXYZ")
        L(g.outputs["Normal"], z_.inputs[0])
        q = nd(nt, "ShaderNodeMapRange")
        q.inputs[1].default_value = 0.72
        q.inputs[2].default_value = 0.86
        L(z_.outputs["Z"], q.inputs[0])
        co = mix(co, (0.86, 0.89, 0.94), times(times(q.outputs[0], noise(0.9, 8, 1.02 - snow, 1.10 - snow, offset=2)), 0.95))
    L(co, b.inputs["Base Color"])
    if metal == 1:  # gold tarnishes: more matt where it is dark
        rr = b.inputs["Roughness"].links[0].from_socket
        q = nd(nt, "ShaderNodeMath", operation="ADD", use_clamp=True)
        L(rr, q.inputs[0])
        L(times(noise(1.6, 8, 0.45, 0.66, offset=4), 0.38), q.inputs[1])
        L(q.outputs[0], b.inputs["Roughness"])
    bu = nd(nt, "ShaderNodeBump")
    bu.inputs["Strength"].default_value = 1
    bu.inputs["Distance"].default_value = bump
    hz = tex("height", True)
    if top_ is not None:
        q = nd(nt, "ShaderNodeMath", operation="SUBTRACT")
        L(hz, q.inputs[0])
        L(times(top_, 0.7), q.inputs[1])
        hz = q.outputs[0]
    L(hz, bu.inputs["Height"])
    L(bu.outputs[0], b.inputs["Normal"])
    return m


SLAB = material("slabs", "monastery_stone_floor", 2.4, (1.75, 1.66, 1.55), 0.05, sat=0.6, jitter=0.38, dirt=0.55, snow=0.40)
WALL = material("wall", "japanese_stone_wall", 3.2, (1.15, 1.08, 1.0), 0.09)
ROCK = material("rock", "rabdentse_ruins_wall", 4.5, (1.6, 1.45, 1.3), 0.12)
WOOD = material("wood", "dark_wooden_planks_v", 1.8, (0.85, 0.62, 0.48), 0.03, "object")
DOOR = material("door", "medieval_wood", 3.6, (0.95, 0.62, 0.45), 0.06, "object")
RED = material("red", "red_plaster_weathered", 5, (0.62, 0.20, 0.16), 0.03, sat=1.25, dirt=0.8, flaking=(0.7, 0.63, (0.36, 0.24, 0.17)))
LIME = material(
    "limewash", "white_plaster_rough_01", 7, (1.0, 0.955, 0.89), 0.06, wear=0.22, sat=0.25, val=2.3, dirt=0.75, flaking=(0.55, 0.60, (0.33, 0.225, 0.155))
)
ROOF_TILES = material("roof_tiles", "grey_roof_tiles_02", 2.2, (1.0, 0.66, 0.52), 0.05, uv=True, dirt=0.35, edges=0, snow=0.46, wear=0.55)
LACQUER = material(
    "lacquer",
    "red_plaster_weathered",
    2.5,
    (0.46, 0.09, 0.06),
    0.012,
    "object",
    roughness=0.5,
    sat=1.2,
    dirt=0.7,
    flaking=(2.6, 0.60, (0.17, 0.105, 0.07)),
    edges=0.6,
)


def gilded(name, t, bo, ru, c=(0.83, 0.50, 0.17)):
    return material(name, "floral_jacquard", t, c, bo, "object", 1, ru, 0.45)


GOLD = gilded("or", 1.1, 0.012, 0.30)
DARK_GOLD = gilded("engraved gold", 2.2, 0.05, 0.40, (0.62, 0.34, 0.11))
BLACK = material("matt black", "red_plaster_weathered", 3, (0.035, 0.03, 0.03), 0.01, sat=0, roughness=0.8)
BLK = material("black", "dark_wooden_planks_v", 1.5, (0.10, 0.07, 0.06), 0.02)


def photo(p, asp=1.0):
    m = bpy.data.materials.new("ph")
    m.use_nodes = True
    nt = m.node_tree
    L = nt.links.new
    b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    t = nd(nt, "ShaderNodeTexImage")
    t.image = img(p)
    ra_ = t.image.size[0] / t.image.size[1]
    ma_ = nd(nt, "ShaderNodeMapping")
    uv_ = nd(nt, "ShaderNodeTexCoord")
    k_ = min(1.0, ra_ / asp) if asp > 1.5 else 1.0
    ma_.inputs["Scale"].default_value = (1, k_, 1)
    ma_.inputs["Location"].default_value = (0, (1 - k_) * 0.5, 0)
    L(uv_.outputs["UV"], ma_.inputs[0])
    L(ma_.outputs[0], t.inputs[0])
    L(t.outputs[0], b.inputs["Base Color"])
    L(t.outputs[0], b.inputs["Emission Color"])
    b.inputs["Emission Strength"].default_value = S.get("glow_photos", 0.22)
    b.inputs["Roughness"].default_value = 0.42
    b.inputs["Coat Weight"].default_value = 0.25
    b.inputs["Coat Roughness"].default_value = 0.12
    return m


# ---- shapes
def place(me, name="o", loc=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1), m=None, par=None):
    o = bpy.data.objects.new(name, me)
    sc.collection.objects.link(o)
    o.location = loc
    o.rotation_euler = rot
    o.scale = scale
    if m and not me.materials:
        me.materials.append(m)
    if par:
        o.parent = par
    return o


def empty(loc):
    e = bpy.data.objects.new("e", None)
    sc.collection.objects.link(e)
    e.location = loc
    return e


def box(l, p, h, m, ch=0.03, top=1.0, shear=0):  # softened edges; top = narrowing of the top (batter); shear = slope along y
    x, y = l / 2, p / 2
    bm = bmesh.new()
    V = [
        bm.verts.new((sx * x * (top if z else 1), sy * y * (top if z else 1), z + shear * sy * y))
        for z in (0, h)
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))
    ]
    for f in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
        bm.faces.new([V[i] for i in f])
    if ch:
        bmesh.ops.bevel(bm, geom=bm.edges[:], offset=ch, segments=2, affect="EDGES", profile=0.6)
    me = bpy.data.meshes.new("b")
    bm.to_mesh(me)
    bm.free()
    me.materials.append(m)
    return me


def bumpy(l, p, h, m, top, amp):  # old wall: wavy faces, chipped edges
    me = box(l, p, h, m, 0, top)
    bm = bmesh.new()
    bm.from_mesh(me)
    for ax, step in ((0, 1.2), (1, 1.6), (2, 1.2)):
        t = (l, p, h)[ax]
        n = int(t / step)
        o = -t / 2 if ax < 2 else 0
        for i in range(1, n):
            c = [0, 0, 0]
            d = [0, 0, 0]
            c[ax] = o + t * i / n
            d[ax] = 1
            bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=c, plane_no=d)
    k = random.uniform(0, 50)
    for v in bm.verts:
        q = v.co * 0.16 + Vector((k, k, k))
        w = v.co * 0.8
        v.co += NO.noise_vector(q) * amp + NO.noise_vector(w) * amp * 0.22
    bm.to_mesh(me)
    bm.free()
    return me


def lathe(profile, m, n=64, smooth=True):
    V = [(r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n), z) for r, z in profile for k in range(n)]
    F = [(j * n + k, j * n + (k + 1) % n, (j + 1) * n + (k + 1) % n, (j + 1) * n + k) for j in range(len(profile) - 1) for k in range(n)]
    me = bpy.data.meshes.new("t")
    me.from_pydata(V, [], F)
    me.materials.append(m)
    me.polygons.foreach_set("use_smooth", [smooth] * len(F))
    return me


def joint(L_, name):  # joins pieces (mesh, position, z rotation) into one
    bm = bmesh.new()
    ms = []
    for me, loc, rz in L_:
        t = me.copy()
        from_ = me.materials[0]
        if from_ not in ms:
            ms.append(from_)
        k = ms.index(from_)
        t.polygons.foreach_set("material_index", [k] * len(t.polygons))
        from mathutils import Matrix

        t.transform(Matrix.Translation(loc) @ Matrix.Rotation(rz, 4, "Z"))
        bm.from_mesh(t)
        bpy.data.meshes.remove(t)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    [me.materials.append(x) for x in ms]
    return me


# Nepalese roof: half-width b at the eaves, c at the ridge, hollowed slope, upturned corners, rafters, lacquered underside, gilded edge
def roof(b, h, c, name="roof", gr=0):
    nu, nv = 29, 11
    V = []
    F = []
    U = []
    M = []
    ts = 2.2

    def pt(u, v, d=0):
        de = b * (1 - v) + c * v
        return (
            u * de,
            -de,
            h * v**1.35
            + b * 0.16 * abs(u) ** 5 * (1 - v) ** 2
            - d
            - b * 0.022 * (1 - u * u) * (1 - v)
            + (NO.noise(Vector((u * 2.3 + gr * 9, v * 2, gr * 5.1))) * 0.028 + NO.noise(Vector((u * 11 + gr * 3, v * 7, gr))) * 0.010) * b,
        )

    for s in range(4):
        a = s * math.pi / 2
        ca, sa = math.cos(a), math.sin(a)
        R = lambda p: (p[0] * ca - p[1] * sa, p[0] * sa + p[1] * ca, p[2])
        o = len(V)
        for d in (0, 0.10 * b / 3):
            for j in range(nv):
                for i in range(nu):
                    u, v = -1 + 2 * i / (nu - 1), j / (nv - 1)
                    V.append(R(pt(u, v, d)))
                    de = b * (1 - v) + c * v
                    U.append((u * de / ts, math.hypot(b - c, h) * v / ts))
        k = nu * nv
        for j in range(nv - 1):
            for i in range(nu - 1):
                q = o + j * nu + i
                F.append((q, q + 1, q + nu + 1, q + nu))
                M.append(0)
                F.append((q + k, q + k + nu, q + k + nu + 1, q + k + 1))
                M.append(1)
        for i in range(nu - 1):
            F.append((o + i + k, o + i + 1 + k, o + i + 1, o + i))
            M.append(2)
    me = bpy.data.meshes.new(name)
    me.from_pydata(V, [], F)
    [me.materials.append(x) for x in (ROOF_TILES, LACQUER, GOLD)]
    me.polygons.foreach_set("material_index", M)
    me.polygons.foreach_set("use_smooth", [True] * len(F))
    uv = me.uv_layers.new()
    ix = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", ix)
    uv.data.foreach_set("uv", np.array(U, np.float32)[ix].ravel())
    P = [(me, (0, 0, 0), 0)]
    bm = bmesh.new()
    bm.from_mesh(me)
    e = 0.045 * b / 3
    np_ = int(b * 2 / (0.34 * max(1, b / 4)))
    L2 = []
    for s in range(4):  # rafters
        a = s * math.pi / 2
        ca, sa = math.cos(a), math.sin(a)
        for i in range(np_ + 1):
            u = -1 + 2 * i / np_
            p0, p1 = [
                Vector((x * ca - y * sa, x * sa + y * ca, z - e * 2.2)) for x, y, z in (pt(u * 0.985, 0.015, 0.10 * b / 3), pt(u * 0.985, 0.6, 0.10 * b / 3))
            ]
            d = (p1 - p0).normalized()
            w = d.cross(Vector((0, 0, 1))).normalized() * e
            q = Vector((0, 0, e))
            vs = [bm.verts.new(p + w * sx + q * sz) for p in (p0, p1) for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            for f in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
                g = bm.faces.new([vs[z] for z in f])
                g.material_index = 3
    bm.to_mesh(me)
    bm.free()
    me.materials.append(WOOD)
    return me


def struts(bi, z0, be, z1, n, e, fy=1.0):  # tundal: struts slanting from the wall to the edge of the roof, n per side
    bm = bmesh.new()
    for s_ in range(4):
        a = s_ * math.pi / 2
        ca, sa = math.cos(a), math.sin(a)
        ki, ke = (bi if s_ % 2 else bi * fy), (be if s_ % 2 else be * fy)
        la = bi * fy if s_ % 2 else bi
        for i in range(n):
            u = (-1 + 2 * (i + 0.5) / n) * la
            R = lambda x, y, z: Vector((x * ca - y * sa, x * sa + y * ca, z))
            p0, p1 = R(u, -ki, z0), R(u, -ke, z1)
            d = (p1 - p0).normalized()
            w = R(1, 0, 0) * e * 0.5
            q = d.cross(w).normalized() * e * 0.9
            vs = [bm.verts.new(p + w * sx + q * sz) for p in (p0, p1) for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            for f in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
                bm.faces.new([vs[z] for z in f])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    me = bpy.data.meshes.new("struts")
    bm.to_mesh(me)
    bm.free()
    me.materials.append(LACQUER)
    return me


GAJ = lathe(
    [
        (0, 0),
        (0.36, 0),
        (0.40, 0.06),
        (0.30, 0.14),
        (0.16, 0.2),
        (0.28, 0.30),
        (0.33, 0.42),
        (0.26, 0.56),
        (0.12, 0.66),
        (0.16, 0.72),
        (0.10, 0.8),
        (0.035, 1.05),
        (0, 1.3),
    ],
    GOLD,
    48,
)
# ---- the cliff: a rocky ridge that rises under the staircase and widens under the great wall, snow on the ledges
from mathutils import noise as NO


def cliff(x, y, raw=False):
    t = min(max((y - 105) / 55, 0), 1)
    t = t * t * (3 - 2 * t)
    w = (
        15
        + (S.get("wall_l", 70) + 4) * t
        + abs(NO.noise(Vector((y * 0.035, x * 0.004, 2.0)))) * 20 * (1 - t * 0.55)
        + NO.noise(Vector((y * 0.16, x * 0.02, 5.0))) * 3
    )
    f = min(max(y, -30), 168) * 0.5
    b = f - 3.2 - (0 if y < 168 else 0) - max(0, y - 206) * 2.2 - max(0, -6 - y) * 1.6
    b -= (max(0, abs(x) - w)) * 1.75
    if raw:
        return b
    d = max(0, abs(x) - w + 1.5) + max(0, -4 - y) + max(0, y - 204)
    k = min(1, d / 16)
    v = Vector((x * 0.03, y * 0.03, b * 0.022))
    n = NO.ridged_multi_fractal(v, 0.85, 2.1, 7, 1.0, 2.0) - 1.1
    h_ = b + k * (n * 14 + NO.fractal(v * 6, 0.9, 2.1, 5) * 5)
    g_ = 5.5 + 2 * NO.noise(v * 1.5)
    p_ = h_ / g_
    i_ = math.floor(p_)
    u_ = p_ - i_
    u_ = u_ * u_ * u_ * (u_ * (u_ * 6 - 15) + 10)
    return h_ + ((i_ + u_) * g_ - h_) * k * 0.62


def terrain():
    xs = np.linspace(-190, 190, S.get("rock_mesh", 520))
    ys = np.linspace(-70, 300, S.get("rock_mesh", 520))
    V = [(x + 2.5 * NO.noise(Vector((x * 0.1, y * 0.1, 3))), y + 2.5 * NO.noise(Vector((x * 0.1, y * 0.1, 9))), cliff(x, y)) for y in ys for x in xs]
    n = len(xs)
    I = np.arange(n * len(ys)).reshape(len(ys), n)
    me = bpy.data.meshes.new("rock")
    me.from_pydata(V, [], np.stack([I[:-1, :-1], I[:-1, 1:], I[1:, 1:], I[1:, :-1]], -1).reshape(-1, 4).tolist())
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    m = material("cliff", "rock_face_03", 19, (0.70, 0.70, 0.74), 1.5, wear=0.6, sat=0.45, dirt=0, edges=0)
    nt = m.node_tree
    L = nt.links.new
    ou = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    ne = nd(nt, "ShaderNodeBsdfPrincipled")
    ne.inputs["Base Color"].default_value = (0.86, 0.89, 0.95, 1)
    ne.inputs["Roughness"].default_value = 0.55
    ne.inputs["Subsurface Weight"].default_value = 0.15
    g = nd(nt, "ShaderNodeNewGeometry")
    sp = nd(nt, "ShaderNodeSeparateXYZ")
    bn = b.inputs["Normal"].links[0].from_socket
    L(bn, sp.inputs[0])
    no = nd(nt, "ShaderNodeTexNoise")
    no.inputs["Scale"].default_value = 0.12
    no.inputs["Detail"].default_value = 8
    L(g.outputs["Position"], no.inputs["Vector"])
    ad = nd(nt, "ShaderNodeMath", operation="MULTIPLY_ADD")
    L(no.outputs[0], ad.inputs[0])
    ad.inputs[1].default_value = 0.75
    L(sp.outputs["Z"], ad.inputs[2])
    mr = nd(nt, "ShaderNodeMapRange")
    mr.inputs[1].default_value = S.get("snow", 0.98)
    mr.inputs[2].default_value = S.get("snow", 0.98) + 0.12
    L(ad.outputs[0], mr.inputs[0])
    mx = nd(nt, "ShaderNodeMixShader")
    L(mr.outputs[0], mx.inputs[0])
    L(b.outputs[0], mx.inputs[1])
    L(ne.outputs[0], mx.inputs[2])
    L(mx.outputs[0], ou.inputs[0])
    me.materials.append(m)
    place(me, "rock")


terrain()
# ---- staircase: irregular slabs, steps about one metre high
PR, MH = 0.24, 0.12
STAIR_LENGTH = 168.0
NM = int(STAIR_LENGTH / PR)
slope = MH / PR
DA = [box(l, PR * 1.18, 0.3, SLAB, 0.014) for l in (1.0, 1.25, 1.5, 1.75, 2.0)]
LA = [1.0, 1.25, 1.5, 1.75, 2.0]
for n in range(NM):
    x = -3.2 - random.uniform(0, 0.6)
    while x < 3.2:
        k = random.randrange(5)
        l = LA[k]
        x0, x1 = max(x, -3.3), min(x + l, 3.3)
        if x1 - x0 > 0.15:
            place(
                DA[k],
                "m",
                (
                    (x0 + x1) / 2,
                    n * PR + random.uniform(-0.008, 0.008),
                    n * MH - 0.3 + random.uniform(-0.012, 0.012) - (0.05 if random.random() < 0.025 else 0) - 0.022 * math.exp(-(((x0 + x1) / 2) ** 2) / 1.6),
                ),
                (random.uniform(-0.016, 0.016), random.uniform(-0.009, 0.009), random.uniform(-0.012, 0.012)),
                ((x1 - x0 - 0.012) / l, 1, 1),
            )
        x += l
place(box(8.6, STAIR_LENGTH, 90, ROCK, 0, shear=slope), "massif", (0, STAIR_LENGTH / 2, STAIR_LENGTH / 2 * slope - 90.32))
LT = 4.0
PA = box(0.62, LT - 0.015, 1.0, WALL, 0.02, shear=slope)
CO_ = box(0.82, LT - 0.01, 0.14, SLAB, 0.03, shear=slope)
BA = box(0.95, 0.95, 1.65, WALL, 0.04)
BC = box(1.15, 1.15, 0.16, SLAB, 0.04)
bowl = lathe([(0, 0), (0.17, 0), (0.13, 0.05), (0.24, 0.17), (0.26, 0.22), (0.235, 0.22), (0.2, 0.15), (0, 0.13)], GOLD, 32)
fl = bpy.data.materials.new("flame")
fl.use_nodes = True
q = next(n for n in fl.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
q.inputs["Emission Color"].default_value = (1, 0.42, 0.10, 1)
q.inputs["Emission Strength"].default_value = S.get("flames", 14)
flm = lathe([(0, 0), (0.028, 0.03), (0.035, 0.07), (0.018, 0.13), (0, 0.19)], fl, 12)
OPENINGS = {
    (int((12 + n * S.get("gap", 19.0) + (S.get("gap", 19.0) / 2 if sx > 0 else 0)) / LT), sx): 12
    + n * S.get("gap", 19.0)
    + (S.get("gap", 19.0) / 2 if sx > 0 else 0)
    for n in range(S.get("prayer_wheels", 7))
    for sx in (-1, 1)
}
STEP = box(2.4, 2.9, 3, SLAB, 0.04)
place(box(15, 9, 9, WALL, 0.08), "start", (0, -4.4, -9.0))
place(box(15.4, 9.4, 0.3, SLAB, 0.05), "start", (0, -4.4, -0.28))
for n in range(int(STAIR_LENGTH / LT)):
    y = (n + 0.5) * LT
    z = y * slope
    for sx in (-1, 1):
        if (n, sx) in OPENINGS:
            place(STEP, "step", (sx * 4.1, y, OPENINGS[(n, sx)] * slope + 0.36 - 3))
        else:
            place(PA, "pa", (sx * 3.7 + JR(0.03), y, z - 0.45), (0, JR(0.010), JR(0.006)))
            if random.random() > 0.05:
                place(CO_, "co", (sx * 3.7 + JR(0.04), y + JR(0.02), z + 0.55 + JR(0.015)), (JR(0.008), JR(0.018), JR(0.014)))
        yb = n * LT
        zb = yb * slope
        place(BA, "ba", (sx * 3.7, yb, zb - 0.55), (JR(0.012), JR(0.012), JR(0.03)))
        place(BC, "bc", (sx * 3.7 + JR(0.03), yb + JR(0.03), zb + 1.1), (JR(0.015), JR(0.015), JR(0.05)))
        place(bowl, "bo", (sx * 3.7, yb, zb + 1.26))
        place(flm, "fl", (sx * 3.7, yb, zb + 1.42))
# ---- prayer wheels
Rm, Hm = S.get("radius", 2.6), 8.4
XM = S.get("x_prayer_wheel", 8.6)
NB = S.get("prayer_wheels", 7)
SPACING = S.get("gap", 19.0)
MO = []
n_panels = 3
width = 2 * math.pi / n_panels * 0.88
ASP = S.get("aspect", 1.5)
hp = width * Rm * (1.012 if "aspect" in S else 1) / ASP
PR_ = S.get("wheel_photos", {})
zh = Hm - 1.5
nr = int(zh // hp)
gap = (zh - nr * hp) / (nr + 1)
body = lathe(
    [
        (0, 0),
        (Rm * 0.55, 0),
        (Rm * 0.62, 0.18),
        (Rm * 0.95, 0.26),
        (Rm * 1.09, 0.34),
        (Rm * 1.10, 0.44),
        (Rm * 1.04, 0.50),
        (Rm * 1.06, 0.58),
        (Rm, 0.68),
        (Rm, Hm - 0.68),
        (Rm * 1.06, Hm - 0.58),
        (Rm * 1.04, Hm - 0.50),
        (Rm * 1.10, Hm - 0.44),
        (Rm * 1.09, Hm - 0.34),
        (Rm * 0.95, Hm - 0.26),
        (Rm * 0.62, Hm - 0.18),
        (Rm * 0.55, Hm),
        (0, Hm),
    ],
    DARK_GOLD,
    128,
)
ring = lathe([(Rm * 0.99, -0.10), (Rm * 1.05, -0.08), (Rm * 1.075, -0.03), (Rm * 1.075, 0.03), (Rm * 1.05, 0.08), (Rm * 0.99, 0.10)], GOLD, 128)


def panel(a0, a1, z0, z1, r, m, n=24, ep=0):
    V = []
    UV = []
    F = []
    for k in range(n + 1):
        a = a0 + (a1 - a0) * k / n
        for r_, z, j in ((r - ep, z0, 0), (r, z0 + ep * 0.6, 0), (r, z1 - ep * 0.6, 1), (r - ep, z1, 1)):
            V.append((r_ * math.cos(a), r_ * math.sin(a), z))
            UV.append((k / n, j))
    for k in range(n):
        for j in (0, 1, 2) if ep else (1,):
            F.append((4 * k + j, 4 * k + 4 + j, 4 * k + 5 + j, 4 * k + 1 + j))
    me = bpy.data.meshes.new("pan")
    me.from_pydata(V, [], F)
    u = me.uv_layers.new()
    ix = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", ix)
    u.data.foreach_set("uv", np.array(UV, np.float32)[ix].ravel())
    me.polygons.foreach_set("use_smooth", [not ep] * len(F))
    me.materials.append(m)
    return me


b = 3.35 * 1.42
T1 = [roof(b, 1.9, b * 0.52, gr=1 + k) for k in range(4)]
T2 = [roof(b * 0.66, 2.3, 0.12, gr=6 + k) for k in range(4)]
pass
PLINTH = box(9.4, 9.4, 24, WALL, 0.06, 0.915)
PLINTH_CAP = box(8.7, 8.7, 0.34, SLAB, 0.06)
PLINTH_STEP = box(7.4, 7.4, 0.30, SLAB, 0.05)
PILLAR = box(0.40, 0.40, Hm + 1.0, LACQUER, 0.05)
ET1 = struts(3.45, Hm + 0.25, 4.35, Hm + 1.80, 4, 0.17)
ET2 = struts(2.62, Hm + 3.05, 3.0, Hm + 4.12, 3, 0.13)
CAPITAL = box(1.5, 0.6, 0.34, GOLD, 0.05)
LINTEL = box(7.6, 0.5, 0.62, LACQUER, 0.05)
GOLD_TRIM = box(7.7, 0.56, 0.12, GOLD, 0.02)
DRUM = box(5.2, 5.2, 1.7, RED, 0.05)
AXLE = lathe([(0.2, -0.5), (0.2, Hm + 1)], WOOD, 24)
PILLAR_BASE = lathe([(0.42, 0), (0.42, 0.12), (0.33, 0.2), (0.33, 0.34), (0.40, 0.42)], GOLD, 32)
ip = 0
for n in range(NB):
    for sx in (-1, 1):
        y = 12 + n * SPACING + (SPACING / 2 if sx > 0 else 0)
        z = y * slope + 0.6
        x = sx * XM
        place(PLINTH, "so", (x, y, z - 24.6))
        place(PLINTH_CAP, "sh", (x, y, z - 0.62))
        place(PLINTH_STEP, "sb", (x, y, z - 0.29))
        e = empty((x, y, z + 0.25))
        MO.append((e, random.uniform(0, 6), sx, str(len(MO))))
        place(body, "co", par=e)
        place(AXLE, "ax", par=e)
        for j in range(nr):
            z0 = 0.75 + gap + j * (hp + gap)
            for k in range(n_panels):
                a0 = 2 * math.pi * k / n_panels + (math.pi / n_panels) * j
                place(
                    panel(
                        a0,
                        a0 + width,
                        z0,
                        z0 + hp,
                        Rm * 1.012,
                        photo(os.path.abspath(PR_[str(ip)]) if str(ip) in PR_ else PH[ip % len(PH)], 1.0 if str(ip) in PR_ else ASP),
                    ),
                    "ph",
                    par=e,
                )
                ip += 1
                d = 0.11 / Rm
                for c0, c1, b0, b1 in (
                    (a0 - d, a0, z0 - 0.11, z0 + hp + 0.11),
                    (a0 + width, a0 + width + d, z0 - 0.11, z0 + hp + 0.11),
                    (a0 - d, a0 + width + d, z0 - 0.11, z0),
                    (a0 - d, a0 + width + d, z0 + hp, z0 + hp + 0.11),
                ):
                    place(panel(c0, c1, b0, b1, Rm * 1.04, GOLD, 24 if c1 - c0 > 0.3 else 2, 0.06), "cd", par=e)
        for zc in (0.78, Hm - 0.78):
            place(ring, "ce", (0, 0, zc), par=e)
        for sy in (1, -1):
            for s3 in (1, -1):
                px, py = x + s3 * 3.45, y + sy * 3.45
                place(PILLAR, "pi", (px, py, z), (JR(0.005), JR(0.005), JR(0.05)))
                place(PILLAR_BASE, "po", (px, py, z), scale=(0.85, 0.85, 1))
                place(CAPITAL, "ch", (px, py, z + Hm + 0.80), (0, 0, math.pi / 2))
            place(LINTEL, "li", (x, y + sy * 3.45, z + Hm + 1.1))
            place(GOLD_TRIM, "lo", (x, y + sy * 3.45, z + Hm + 1.72))
        for s2 in (1, -1):
            place(LINTEL, "li", (x + s2 * 3.45, y, z + Hm + 1.1), (0, 0, math.pi / 2))
            place(GOLD_TRIM, "lo", (x + s2 * 3.45, y, z + Hm + 1.72), (0, 0, math.pi / 2))
        place(LINTEL, "tr", (x, y, z + Hm + 1.1))
        place(ET1, "e1", (x, y, z))
        place(ET2, "e2", (x, y, z))
        place(random.choice(T1), "t1", (x, y, z + Hm + 1.75), (JR(0.007), JR(0.007), random.randrange(4) * math.pi / 2 + JR(0.008)))
        place(DRUM, "ta", (x, y, z + Hm + 2.6))
        place(random.choice(T2), "t2", (x, y, z + Hm + 4.1), (JR(0.010), JR(0.010), random.randrange(4) * math.pi / 2 + JR(0.012)))
        place(GAJ, "ga", (x, y, z + Hm + 6.3), rot=(JR(0.03), JR(0.03), 0), scale=(1.1, 1.1, 1.3))
# ---- the great wall and the door
yp = STAIR_LENGTH
zp = yp * slope
Lp, Hp = S.get("door_w", 15), S.get("door_h", 27)
PO = []
LM = S.get("wall_l", 70)
place(box(2 * LM + 24, 38, 30, WALL, 0.1, 0.96), "terrace", (0, yp + 15, zp - 30))
place(box(2 * LM + 23.4, 37, 0.5, SLAB, 0.1), "border", (0, yp + 15, zp - 0.42))
HM = 22
for sx in (-1, 1):
    xc = sx * (Lp / 2 + 5 + LM / 2)
    place(bumpy(LM, 9.6, HM, LIME, 0.955, 0.16), "wall", (xc, yp + 12, zp))
    place(box(LM * 0.985, 8.9, 3.6, RED, 0.06), "frieze", (xc, yp + 12, zp + HM))
    place(box(LM * 0.99, 9.7, 0.5, SLAB, 0.06), "cor", (xc, yp + 12, zp + HM + 3.6))
    place(box(LM * 0.985, 9.1, 0.3, GOLD, 0.04), "gold_line", (xc, yp + 12, zp + HM - 0.1))
    md = lathe([(0, 0.22), (0.35, 0.20), (0.5, 0.10), (0.72, 0.14), (0.9, 0.10), (0.95, 0)], GOLD, 32)
    for i in range(int(LM / 9)):
        place(md, "md", (sx * (Lp / 2 + 10 + i * 9), yp + 7.62, zp + HM + 1.8), (math.pi / 2, 0, 0))
    fe = joint(
        [
            (box(3.0, 0.42, 3.7, BLACK, 0.02, 0.80), (0, 0.12, -0.25), 0),
            (box(1.7, 0.5, 3.0, BLK, 0.02, 0.86), (0, 0.1, 0), 0),
            (box(2.5, 0.7, 0.35, LACQUER, 0.03), (0, 0, 3.0), 0),
            (box(2.2, 0.6, 0.22, SLAB, 0.03), (0, 0, -0.22), 0),
            (box(0.14, 0.62, 3.0, LACQUER, 0.01), (0, 0.02, 0), 0),
            (box(1.6, 0.62, 0.14, LACQUER, 0.01), (0, 0.02, 1.5), 0),
        ],
        "window",
    )
    for r in range(3):
        for i in range(int((LM - 6) / 5.1)):
            place(
                fe,
                "fe",
                (sx * (Lp / 2 + 9.5 + i * 5.1), yp + 7.06 + 0.07 * r, zp + 3.2 + r * 6.1 + JR(0.10)),
                (0, JR(0.012), 0),
                (1 + JR(0.05), 1, 1 + JR(0.04)),
            )
    place(bumpy(5.4, 12, Hp + 5, RED, 0.93, 0.10), "tower", (sx * (Lp / 2 + 2.7), yp + 11, zp))
    for q in range(4):
        place(box(5.6 - 0.1 * q, 12.2 - 0.1 * q, 0.55, DARK_GOLD, 0.06), "an", (sx * (Lp / 2 + 2.7), yp + 11, zp + 4 + q * (Hp - 2) / 4))
    place(box(0.9, 1.6, Hp, DARK_GOLD, 0.08), "mon", (sx * (Lp / 2 - 0.1), yp + 5.6, zp))
    e = empty((sx * (Lp / 2 - 0.55), yp + 6.2, zp))
    l = Lp / 2 - 0.6
    place(box(l, 0.6, Hp - 0.3, DOOR, 0.05), "va", (-sx * l / 2, 0, 0.1), par=e)
    PO.append((e, sx))
    cl = lathe([(0.30, 0), (0.33, 0.04), (0.25, 0.12), (0.14, 0.24), (0, 0.28)], GOLD, 24)
    for j in range(7):
        zz = 1.8 + j * (Hp - 4) / 6
        place(box(l * 0.96, 0.72, 0.5, DARK_GOLD, 0.05), "pent", (-sx * l / 2, 0, zz - 0.25), par=e)
        for i in range(6):
            place(cl, "cl", (-sx * (l * (i + 0.5) / 6), -0.36, zz), (math.pi / 2, 0, 0), par=e)
    place(
        lathe([(1.5, 0), (1.55, 0.08), (1.2, 0.2), (0.6, 0.3), (0.5, 0.7), (0.2, 0.85), (0, 0.88)], GOLD, 64),
        "knocker",
        (-sx * (l - 1.9), -0.32, Hp * 0.36),
        (math.pi / 2, 0, 0),
        par=e,
    )
place(box(Lp + 3, 3, 2.6, DARK_GOLD, 0.15), "lint", (0, yp + 6, zp + Hp - 0.2))
place(box(Lp + 12.5, 13, 3.4, RED, 0.12), "storey", (0, yp + 11, zp + Hp + 2.6))
TOR = lathe([(0, 0.35), (1.0, 0.45), (1.1, 0.6), (1.9, 0.5), (2.0, 0.7), (3.2, 0.55), (3.35, 0.75), (4.1, 0.6), (4.3, 0)], DARK_GOLD, 64)
bm = bmesh.new()
bm.from_mesh(TOR)
bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=(0, 0, 0), plane_no=(0, 1, 0), clear_inner=True)
bm.to_mesh(TOR)
bm.free()
place(TOR, "torana", (0, yp + 4.55, zp + Hp + 2.3), (math.pi / 2, 0, 0), (1.25, 0.72, 1))
z = zp + Hp + 5.4
for bi_, b_, dz, n_ in ((12.6, 16, -3.6, 9), (8.2, 11.4, 5.4 * 0.72 + 2.6 - 2.4, 7), (5.4, 7.4, (5.4 + 4.6) * 0.72 + 5.2 - 2.2, 5)):
    place(struts(bi_, dz, b_ * 0.96, dz + 2.6, n_, 0.42, 0.76), "storey_struts", (0, yp + 11, z + 0.7))
for b_, h_, c_, t_ in ((17, 5.4, 9.5, 8.2), (12.2, 4.6, 6.4, 5.4), (8.0, 6.2, 0.4, 0)):
    place(roof(b_, h_, c_), "gt", (0, yp + 11, z), scale=(1, 0.82, 1))
    z += h_ * 0.72
    if t_:
        place(box(t_ * 2, t_ * 1.6, 3.6, RED, 0.08), "et", (0, yp + 11, z))
        z += 2.6
place(GAJ, "gg", (0, yp + 11, z + 1.6), scale=(3.6, 3.6, 4.6))
# ---- the mountain: the real photo, behind the door
im = img(os.path.abspath(S["mountain"]))
im.alpha_mode = "CHANNEL_PACKED"
ra = im.size[0] / im.size[1]
Hg = S.get("mountain_h", 190)
l = Hg * ra / 2
me = bpy.data.meshes.new("mt")
me.from_pydata([(-l, 0, 0), (l, 0, 0), (l, 0, Hg), (-l, 0, Hg)], [], [(0, 1, 2, 3)])
u = me.uv_layers.new()
for i, c in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
    u.data[i].uv = c
m = bpy.data.materials.new("mt")
m.use_nodes = True
nt = m.node_tree
nt.nodes.clear()
t = nd(nt, "ShaderNodeTexImage", image=im)
e = nd(nt, "ShaderNodeEmission")
e.inputs[1].default_value = S.get("mountain_strength", 1.0)
tm = nd(nt, "ShaderNodeVectorMath", operation="MULTIPLY")
tm.inputs[1].default_value = S.get("mountain_tint", [1.10, 0.98, 0.86])
nt.links.new(t.outputs[0], tm.inputs[0])
nt.links.new(tm.outputs[0], e.inputs[0])
tp = nd(nt, "ShaderNodeBsdfTransparent")
mz = nd(nt, "ShaderNodeMixShader")
nt.links.new(t.outputs["Alpha"], mz.inputs[0])
nt.links.new(tp.outputs[0], mz.inputs[1])
nt.links.new(e.outputs[0], mz.inputs[2])
ou = nd(nt, "ShaderNodeOutputMaterial")
nt.links.new(mz.outputs[0], ou.inputs[0])
me.materials.append(m)
MT = place(me, "mt", (0, yp + S.get("mountain_d", 190), zp + S.get("mountain_z", -75)))
if S.get("window"):  # through the open door one already sees the first frame of the next flight, exactly in place
    f_ = S["window"]
    q = S["camera"][-1]
    o_ = Vector(q[1:4])
    v_ = (Vector(q[4:7]) - o_).normalized()
    r_ = v_.cross(Vector((0, 0, 1))).normalized()
    u_ = r_.cross(v_)
    k_ = f_["d"] * 36 / q[7] / 2
    l_ = k_ * (1 + 2 * f_.get("side", 0))
    c_ = o_ + v_ * f_["d"]
    b_ = -k_ * 9 / 16
    h_ = k_ * 9 / 16 * (1 + 2 * f_["top"])
    MT.location = (0, 0, 0)
    for i, (a, b) in enumerate(((-l_, b_), (l_, b_), (l_, h_), (-l_, h_))):
        me.vertices[i].co = c_ + r_ * a + u_ * b
    t.image = img(os.path.abspath(f_["image"]))
    tm.inputs[1].default_value = f_.get("tint", (1, 1, 1))
    e.inputs[1].default_value = f_.get("strength", 1.0)
# ---- prayer flags: dyed linen, light shining through
MF = []
for c in ((0.03, 0.13, 0.60), (0.92, 0.90, 0.86), (0.74, 0.035, 0.03), (0.03, 0.36, 0.12), (0.95, 0.62, 0.05)):
    m = material("dr", "rough_linen", 0.5, tuple(1.9 * x for x in c), 0.004, uv=True, sat=0, wear=0.5, dirt=0, edges=0)
    nt = m.node_tree
    ou = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    su = ou.inputs[0].links[0].from_socket
    tr = nd(nt, "ShaderNodeBsdfTranslucent")
    tr.inputs[0].default_value = (*c, 1)
    mx = nd(nt, "ShaderNodeMixShader")
    mx.inputs[0].default_value = 0.45
    nt.links.new(su, mx.inputs[1])
    nt.links.new(tr.outputs[0], mx.inputs[2])
    nt.links.new(mx.outputs[0], ou.inputs[0])
    MF.append(m)
DR = []


def garland(a, b, sag, ta):
    a, b = Vector(a), Vector(b)
    n = int((b - a).length / (ta * 1.06))
    d = (b - a).normalized()
    P = []
    U = []
    F = []
    M = []
    K = 6
    for k in range(n):
        u = (k + 0.5) / n
        c = a.lerp(b, u)
        w = ta * random.uniform(0.93, 1.0)
        ro = random.uniform(-0.05, 0.05)
        hh = ta * (random.uniform(1.0, 1.2) if random.random() > 0.10 else random.uniform(0.35, 0.8))
        for j in range(K):
            for i in range(K):
                s = u + (i / (K - 1) - 0.5) * w / (b - a).length
                q = a.lerp(b, s) - Vector((0, 0, sag * 4 * s * (1 - s) + j / (K - 1) * hh * (1 + ro * (i / (K - 1) - 0.5))))
                P.append((*q, j / (K - 1), k * 0.7 + i * 0.28, k * 1.7))
                U.append((i / (K - 1) + k * 0.37, j / (K - 1)))
        for j in range(K - 1):
            for i in range(K - 1):
                q = k * K * K + j * K + i
                F.append((q, q + 1, q + K + 1, q + K))
                M.append(k % 5)
    P = np.array(P, np.float32)
    me = bpy.data.meshes.new("dr")
    me.from_pydata(P[:, :3].tolist(), [], F)
    [me.materials.append(m) for m in MF]
    me.polygons.foreach_set("material_index", M)
    me.polygons.foreach_set("use_smooth", [True] * len(F))
    uv = me.uv_layers.new()
    ix = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", ix)
    uv.data.foreach_set("uv", np.array(U, np.float32)[ix].ravel())
    place(me, "dr")
    DR.append((me, P, np.array(Vector((d.y, -d.x, 0)).normalized(), np.float32)))
    cu = bpy.data.curves.new("rope", "CURVE")
    cu.dimensions = "3D"
    s = cu.splines.new("POLY")
    s.points.add(40)
    for i, p in enumerate(s.points):
        u = i / 40
        q = a.lerp(b, u) - Vector((0, 0, sag * 4 * u * (1 - u)))
        p.co = (*q, 1)
    cu.bevel_depth = 0.018
    cu.materials.append(WOOD)
    place(cu, "rope")


fa = [(m[0].location.x, m[0].location.y, m[0].location.z + Hm + 7.4) for m in MO]
for k in range(len(fa) - 1):
    garland(fa[k], fa[k + 1], 2.6, 0.62)
for k in range(1, len(fa) - 1, 2):
    garland(fa[k], fa[k - 1], 3.4, 0.5)
mast = lathe([(0.12, -3), (0.10, 6), (0.05, 6.2), (0, 6.3)], WOOD, 12)
for k in range(len(fa) - 1):  # anchored to poles planted in the rock
    x = math.copysign(30 + 6 * (k % 3), fa[k][0])
    y = fa[k][1] - 6
    z = cliff(x, y)
    place(mast, "mat", (x, y, z))
    garland(fa[k], (x, y, z + 6), 2.5, 0.8)
# ---- sea of clouds: a volume made once by clouds.py, stored as .vdb, lit here (Mie droplets + a soft lobe); far away, a sheet that melts into the mist
CLOUDS = []
nz = S.get("clouds_z", 4)
if S.get("clouds", 1):
    import openvdb

    F_ = os.path.abspath(MA + "../clouds/" + S.get("clouds_file", "sea"))
    Q = np.load(F_ + ".npz")
    if not os.path.exists(F_ + ".vdb") or os.path.getmtime(F_ + ".vdb") < max(os.path.getmtime(F_ + ".npz"), S.get("vdb_after", 0)):
        gd = openvdb.FloatGrid()
        gd.copyFromArray(np.ascontiguousarray(Q["d"], dtype=np.float32), tolerance=0.004)
        gd.name = "density"
        pa = float(Q["step"])
        o_ = Q["o"]
        gd.transform = openvdb.createLinearTransform([[pa, 0, 0, 0], [0, pa, 0, 0], [0, 0, pa, 0], [float(o_[0]), float(o_[1]), float(o_[2]), 1]])
        openvdb.write(F_ + ".vdb", grids=[gd])
    vo_ = bpy.data.volumes.new("sea")
    vo_.filepath = F_ + ".vdb"
    m = bpy.data.materials.new("cloud_sea")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    L = nt.links.new
    at = nd(nt, "ShaderNodeAttribute")
    at.attribute_name = "density"
    ou = nd(nt, "ShaderNodeOutputMaterial")
    ad = nd(nt, "ShaderNodeAddShader")
    al = nd(nt, "ShaderNodeMapRange")
    al.inputs[2].default_value = 0.5
    al.inputs[3].default_value = 0.975
    al.inputs[4].default_value = 0.9995
    L(at.outputs["Fac"], al.inputs[0])
    for (ph, an, pa), so_ in zip((("MIE", 0, 0.55), ("HENYEY_GREENSTEIN", 0.15, 0.45)), ad.inputs):
        q = nd(nt, "ShaderNodeMath", operation="MULTIPLY")
        L(at.outputs["Fac"], q.inputs[0])
        q.inputs[1].default_value = pa * S.get("density", 0.8)
        v = nd(nt, "ShaderNodeVolumeScatter", phase=ph)
        L(al.outputs[0], v.inputs["Color"])
        L(q.outputs[0], v.inputs["Density"])
        L(v.outputs[0], so_)
        if ph == "MIE":
            v.inputs["Diameter"].default_value = 20
        else:
            v.inputs["Anisotropy"].default_value = an
    L(ad.outputs[0], ou.inputs["Volume"])
    vo_.materials.append(m)
    CLOUD = place(vo_, "sea", (0, 0, nz - 4))
    g_ = np.concatenate([-np.geomspace(6000, 380, 90), np.linspace(-370, 370, 40), np.geomspace(380, 6000, 90)])
    V = []
    for y in g_ + 185:
        for x in g_:
            v = Vector((x * 0.006, y * 0.006, 2.0))
            d = max(abs(x) - 300, abs(y - 185) - 240, 0)
            h_ = NO.fractal(v, 0.8, 2.1, 7) * 20 + (1 - abs(NO.noise(v * 2.3))) ** 2 * 16 - 6
            V.append((x, y, nz - 14 + h_ - max(0, 1 - d / 90) * 32))
    n = len(g_)
    I = np.arange(n * n).reshape(n, n)
    me = bpy.data.meshes.new("sheet")
    me.from_pydata(V, [], np.stack([I[:-1, :-1], I[:-1, 1:], I[1:, 1:], I[1:, :-1]], -1).reshape(-1, 4).tolist())
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    m = bpy.data.materials.new("sheet")
    m.use_nodes = True
    nt = m.node_tree
    b_ = next(q for q in nt.nodes if q.type == "BSDF_PRINCIPLED")
    b_.inputs["Base Color"].default_value = (0.93, 0.93, 0.95, 1)
    b_.inputs["Roughness"].default_value = 1
    t = nd(nt, "ShaderNodeTexNoise")
    t.inputs["Scale"].default_value = 0.045
    t.inputs["Detail"].default_value = 9
    t.inputs["Roughness"].default_value = 0.6
    nt.links.new(nd(nt, "ShaderNodeNewGeometry").outputs["Position"], t.inputs["Vector"])
    u = nd(nt, "ShaderNodeBump")
    u.inputs["Distance"].default_value = 14
    nt.links.new(t.outputs[0], u.inputs["Height"])
    nt.links.new(u.outputs[0], b_.inputs["Normal"])
    cd = nd(nt, "ShaderNodeCameraData")
    fo_ = nd(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    fo_.inputs[1].default_value = 700
    fo_.inputs[2].default_value = 4600
    nt.links.new(cd.outputs["View Distance"], fo_.inputs[0])
    tr_ = nd(nt, "ShaderNodeBsdfTransparent")
    mx_ = nd(nt, "ShaderNodeMixShader")
    nt.links.new(fo_.outputs[0], mx_.inputs[0])
    nt.links.new(b_.outputs[0], mx_.inputs[1])
    nt.links.new(tr_.outputs[0], mx_.inputs[2])
    nt.links.new(mx_.outputs[0], next(q for q in nt.nodes if q.type == "OUTPUT_MATERIAL").inputs[0])
    me.materials.append(m)
    place(me, "sheet")
# ---- veil of air over distant materials
for m in bpy.data.materials:
    if m.name.startswith(("mt", "cloud")) or not m.node_tree:
        continue
    nt = m.node_tree
    ou = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
    if not ou or not ou.inputs[0].links:
        continue
    su = ou.inputs[0].links[0].from_socket
    cd = nd(nt, "ShaderNodeCameraData")
    d = nd(nt, "ShaderNodeMath", operation="DIVIDE")
    d.inputs[1].default_value = -S.get("mist", 620)
    nt.links.new(cd.outputs["View Distance"], d.inputs[0])
    x = nd(nt, "ShaderNodeMath", operation="EXPONENT")
    nt.links.new(d.outputs[0], x.inputs[0])
    lp = nd(nt, "ShaderNodeLightPath")
    k = nd(nt, "ShaderNodeMix", data_type="FLOAT")
    nt.links.new(lp.outputs["Is Camera Ray"], k.inputs[0])
    k.inputs[2].default_value = 1
    nt.links.new(x.outputs[0], k.inputs[3])
    em = nd(nt, "ShaderNodeEmission")
    em.inputs[0].default_value = (*S.get("mist_colour", [0.52, 0.42, 0.46]), 1)
    mx = nd(nt, "ShaderNodeMixShader")
    nt.links.new(k.outputs[0], mx.inputs[0])
    nt.links.new(em.outputs[0], mx.inputs[1])
    nt.links.new(su, mx.inputs[2])
    nt.links.new(mx.outputs[0], ou.inputs[0])
# ---- sky: multiple scattering of the atmosphere, seen from altitude; cirrus stretched by the wind, very high up
az, el, fo = S.get("sun", [248, 11, 5.0])
w = bpy.data.worlds.new("w")
sc.world = w
w.use_nodes = True
nt = w.node_tree
bg = next(n for n in nt.nodes if n.type == "BACKGROUND")
sk = nd(nt, "ShaderNodeTexSky")
sk.sky_type = "MULTIPLE_SCATTERING"
sk.sun_disc = False
sk.sun_elevation = math.radians(el)
sk.sun_rotation = math.radians(az)
sk.altitude = S.get("altitude", 5000)
sk.air_density = S.get("sky_air", 1.0)
sk.aerosol_density = S.get("sky_mist", 0.7)
sk.ozone_density = S.get("sky_ozone", 1.6)
nt.links.new(sk.outputs[0], bg.inputs[0])
bg.inputs[1].default_value = S.get("sky_strength", 0.12)
if S.get("cirrus", 0.75):
    z0 = 900
    me = bpy.data.meshes.new("cirrus")
    q = 9000
    me.from_pydata([(-q, -q, 0), (q, -q, 0), (q, q, 0), (-q, q, 0)], [], [(0, 1, 2, 3)])
    m = bpy.data.materials.new("cloud_cirrus")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    L = nt.links.new
    tc = nd(nt, "ShaderNodeTexCoord")
    CIR = nd(nt, "ShaderNodeMapping")
    CIR.inputs["Rotation"].default_value[2] = 0.55
    L(tc.outputs["Object"], CIR.inputs[0])

    def no(scale, det, ex, src, roughness=0.6):
        a = nd(nt, "ShaderNodeMapping")
        a.inputs["Scale"].default_value = ex
        L(src, a.inputs[0])
        t = nd(nt, "ShaderNodeTexNoise")
        t.inputs["Scale"].default_value = scale
        t.inputs["Detail"].default_value = det
        t.inputs["Roughness"].default_value = roughness
        L(a.outputs[0], t.inputs["Vector"])
        return t

    wa = no(0.0011, 3, (1, 1, 1), CIR.outputs[0])
    wv = nd(nt, "ShaderNodeVectorMath", operation="MULTIPLY_ADD")
    L(wa.outputs[1], wv.inputs[0])
    wv.inputs[1].default_value = (420, 260, 0)
    L(CIR.outputs[0], wv.inputs[2])
    fi = no(0.0075, 11, (0.10, 1, 1), wv.outputs[0], 0.66)
    ma = no(0.0010, 4, (0.6, 1, 1), CIR.outputs[0])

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
    al = mu(mu(mr(fi.outputs[0], 0.44, 0.80), mr(ma.outputs[0], 0.44, 0.62)), mu(mr(cd.outputs["View Distance"], 2600, 7500, 1, 0), S.get("cirrus", 0.75)))
    e = nd(nt, "ShaderNodeEmission")
    e.inputs[0].default_value = (*S.get("cirrus_colour", [1, 0.90, 0.82]), 1)
    e.inputs[1].default_value = S.get("cirrus_strength", 1.0)
    tr = nd(nt, "ShaderNodeBsdfTransparent")
    mx = nd(nt, "ShaderNodeMixShader")
    L(al, mx.inputs[0])
    L(tr.outputs[0], mx.inputs[1])
    L(e.outputs[0], mx.inputs[2])
    ou = nd(nt, "ShaderNodeOutputMaterial")
    L(mx.outputs[0], ou.inputs[0])
    me.materials.append(m)
    ci = place(me, "cirrus", (0, 0, z0))
    for kk in ("visible_diffuse", "visible_shadow", "visible_volume_scatter"):
        setattr(ci, kk, False)
s = bpy.data.lights.new("s", "SUN")
s.energy = fo
s.angle = math.radians(0.9)
s.color = S.get("sun_colour", (1, 0.60, 0.32))
so = bpy.data.objects.new("s", s)
sc.collection.objects.link(so)
a, e = math.radians(az), math.radians(el)
so.rotation_euler = Vector((math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e))).to_track_quat("Z", "Y").to_euler()
# ---- cloud shadows: a large veil full of holes, seen only by the sunlight, sliding slowly
SHADOW_MAPPING = None
if S.get("shadows", 0.8):
    di = Vector((math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)))
    me = bpy.data.meshes.new("gobo")
    q = 520
    me.from_pydata([(-q, -q, 0), (q, -q, 0), (q, q, 0), (-q, q, 0)], [], [(0, 1, 2, 3)])
    m = bpy.data.materials.new("cloud_gobo")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    L = nt.links.new
    ou = nd(nt, "ShaderNodeOutputMaterial")
    tr = nd(nt, "ShaderNodeBsdfTransparent")
    tc = nd(nt, "ShaderNodeTexCoord")
    SHADOW_MAPPING = nd(nt, "ShaderNodeMapping")
    L(tc.outputs["Object"], SHADOW_MAPPING.inputs[0])
    no = nd(nt, "ShaderNodeTexNoise")
    no.inputs["Scale"].default_value = S.get("shadows_size", 0.030)
    no.inputs["Detail"].default_value = 5
    no.inputs["Roughness"].default_value = 0.55
    L(SHADOW_MAPPING.outputs[0], no.inputs["Vector"])
    mr = nd(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    mr.inputs[1].default_value = 0.46
    mr.inputs[2].default_value = 0.60
    mr.inputs[3].default_value = 1
    mr.inputs[4].default_value = 1 - S.get("shadows", 0.8)
    L(no.outputs[0], mr.inputs[0])
    L(mr.outputs[0], tr.inputs[0])
    L(tr.outputs[0], ou.inputs[0])
    me.materials.append(m)
    go = place(me, "gobo", Vector((0, 90, 50)) + di * 480)
    go.rotation_euler = di.to_track_quat("Z", "Y").to_euler()
    for k in ("visible_camera", "visible_diffuse", "visible_glossy", "visible_transmission", "visible_volume_scatter"):
        setattr(go, k, False)
if S.get("air", 0.0016):  # slightly misty air: the light draws rays in it
    m = bpy.data.materials.new("cloud_air")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    ou = nd(nt, "ShaderNodeOutputMaterial")
    vo = nd(nt, "ShaderNodeVolumeScatter")
    vo.inputs["Color"].default_value = (1, 0.94, 0.86, 1)
    vo.inputs["Density"].default_value = S.get("air", 0.0016)
    vo.inputs["Anisotropy"].default_value = 0.55
    tc = nd(nt, "ShaderNodeTexCoord")
    le = nd(nt, "ShaderNodeVectorMath", operation="LENGTH")
    nt.links.new(tc.outputs["Object"], le.inputs[0])
    mr = nd(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    mr.inputs[1].default_value = 0.12
    mr.inputs[2].default_value = 0.5
    mr.inputs[3].default_value = S.get("air", 0.0016)
    mr.inputs[4].default_value = 0
    nt.links.new(le.outputs["Value"], mr.inputs[0])
    nt.links.new(mr.outputs[0], vo.inputs["Density"])
    nt.links.new(vo.outputs[0], ou.inputs["Volume"])
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1)
    me = bpy.data.meshes.new("air")
    bm.to_mesh(me)
    bm.free()
    me.materials.append(m)
    place(me, "air", (0, 85, 65), scale=(260, 420, 220))
# ---- camera: a path smoothed like a real crane move, without jerks
NT = int(S["camera"][-1][0]) + 1
C = np.array([curve(S["camera"], i) for i in range(NT)])
r_ = S.get("smoothing", 20)
g = np.exp(-0.5 * (np.arange(-3 * r_, 3 * r_ + 1) / r_) ** 2)
g /= g.sum()
E_ = np.concatenate([2 * C[0] - C[1 : 3 * r_ + 1][::-1], C, 2 * C[-1] - C[-3 * r_ - 1 : -1][::-1]])
C = np.stack([np.convolve(E_[:, k], g, "valid") for k in range(E_.shape[1])], 1)
cam, co = new_camera(sc, "c")
cam.clip_end = 20000
cam.clip_start = 0.02
r = sc.render
r.engine = "CYCLES"
c = sc.cycles
pr = metal_devices(only_metal)
c.device = "GPU"
c.samples = N
c.use_denoising = True
c.max_bounces = 16
c.diffuse_bounces = 5
c.glossy_bounces = 4
c.volume_bounces = S.get("cloud_bounces", 12)
c.transparent_max_bounces = 16
c.volume_biased = S.get("fast_volume", True)
c.volume_step_rate = S.get("volume_step", 3.0)
c.volume_max_steps = S.get("max_steps", 160)
c.use_adaptive_sampling = True
c.adaptive_threshold = 0.03
c.sample_clamp_indirect = 6
r.resolution_x, r.resolution_y = W, H
r.image_settings.file_format = "JPEG"
r.image_settings.quality = 95
sc.view_settings.view_transform = "AgX"
sc.view_settings.exposure = S.get("exposure", 0)
try:
    sc.view_settings.look = "AgX - Medium High Contrast"
except TypeError:
    pass
frame_list = S["images"] if S.get("images") else range(I0, I1, FRAME_STEP)
import time

if S.get("benchmark"):  # stopwatch: what each element costs, at small size
    n = S["benchmark"]
    q = None

    def trial(name):
        t0 = time.time()
        r.filepath = f"{OUT}/bench_{name}.jpg"
        bpy.ops.render.render(write_still=True)
        print("BENCH", name, f"{time.time() - t0:.1f} s", flush=True)

    ai = bpy.data.objects.get("air")
    me_ = bpy.data.objects.get("sea")
    frame_list = [n]


def _pose(n):
    q = C[min(n, NT - 1)]
    co.location = q[:3]
    co.rotation_euler = (Vector(q[3:6]) - Vector(q[:3])).to_track_quat("-Z", "Y").to_euler()
    cam.lens = q[6]


for n in frame_list:
    t0 = time.time()
    _ob(sc, co, cam, _pose, n)
    MT.hide_render = n < S.get("mountain_from", 0)
    for e, ph, se, k_ in MO:
        e.rotation_euler.z = float(np.interp(n, range(len(WHEELS[k_])), WHEELS[k_])) if k_ in WHEELS else ph + se * n * S.get("turn", 0.006)
    u = min(max((n - S["door"][0]) / (S["door"][1] - S["door"][0]), 0), 1)
    u = u * u * u * (u * (6 * u - 15) + 10)
    for e, sx in PO:
        e.rotation_euler.z = sx * u * math.radians(100)
    if S.get("clouds", 1):
        CLOUD.location.x = n * S.get("wind", 0.012)
    if SHADOW_MAPPING:
        SHADOW_MAPPING.inputs["Location"].default_value[0] = n * S.get("shadows_speed", 0.05)
    for me, P, no in DR:
        a = (np.sin(n * 0.19 + P[:, 4] + P[:, 5]) * 0.20 + np.sin(n * 0.11 + P[:, 4] * 1.9) * 0.13 + 0.10) * P[:, 3] ** 1.2 * 0.9
        v = P[:, :3] + a[:, None] * no
        v[:, 2] += np.abs(a) * 0.35 * P[:, 3]
        me.vertices.foreach_set("co", v.ravel())
        me.update()
    if S.get("benchmark"):
        for name in ["nothing"] + S.get("masks", ["air", "sea", "sheet", "rock"]):  # one element is hidden at a time
            q = [o_ for o_ in bpy.data.objects if o_.name.split(".")[0] == name or o_.data and o_.data.name == name]
            for o_ in q:
                o_.hide_render = True
            trial("without_" + name)
            for o_ in q:
                o_.hide_render = False
        break
    r.filepath = f"{OUT}/i{n:04d}.jpg"
    bpy.ops.render.render(write_still=True)
    print("FRAME", n, f"{time.time() - t0:.1f} s", flush=True)
