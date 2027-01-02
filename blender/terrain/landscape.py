"""landscape.py: a real landscape seen from close in Blender (1 unit = 1 km, origin at the centre of its terrain, y to the north).

Where real_terrain.py flies high over a mountain range, this scene comes down to the ground: fine relief and pebbles near
the camera, real ground materials, water with a shore and waves, trees, palms and rocks by the thousand, a town, and a
volcano that lives (lava flows that advance, a simulated plume, bombs). By day, at dusk or at night.

Usage:
    blender -b -P landscape.py -- scenario.json out/ start end W H samples [frame_step]
Frames are written to out/i0000.jpg (.png with "transparent_sky") and "FRAME n" is printed after each one; a frame that
exists is not rendered again. Heavy GPU render: launch it through the job queue (`atelier queue …`), one at a time.

Data is read under data/ at the root of the repository, or under ATELIER_DATA:
    <data>/frame.json, elevation.npy, sat.jpg   the terrain, as real_terrain.py reads it (made by `atelier elevation`)
    <data>/trees.npy                            rows x, y (km), size (m), kind: the vegetation (`atelier vegetation`)
    materials/NAME/colour.jpg, normal.jpg, height.jpg    ground materials; skies/NAME.hdr    photographed skies
    models/NAME/NAME.gltf (and light.blend), models/palms/    trees, rocks and palms (another folder: "models")
    clouds/…vdb                                 cloud volumes (clouds/cloud_models.py; another folder: "clouds_folder")
The three below are named by the scenario, as a path from the folder Blender is started from, or under data/:
    a simulation cache (its "vdb")              CACHE/noise/fluid_noise_0001.vdb … (simulation/gas_simulation.py)
    a text traced on the ground (its "image")   a PNG, white = the line (`atelier ground_writing`)
    an insert (its "folder")                    islands.npz ("h": heights in m, rows from north to south; "step": m), colour.jpg,
                                                and optionally zones.png (red = sand, green = rock), lava.jpg (red = heat,
                                                green = distance along the flow), trees.npy, rocks.npy, bed.png (shallows)
    a town (its "file", in the terrain folder)  .npz: "v" vertices in km, "n" vertices per face, "c" colour per face,
                                                "uv" roof coordinates in m, "g" kind per face (0 wall, 1 tiles, 2 metal sheet)

Scenario keys (only "camera" and "data" are required; default in brackets). The sub-keys of each are listed in the
comment that opens its section below.
  Camera and frames
    "camera"      [[frame, x, y, z, tx, ty, tz, focal], ...]: position and target in km; smooth interpolation without overshoot
    "clearance"   minimum height of the camera above the ground, km  [0.03]; "north_up": plunging view with north up
    "shutter"     motion blur shutter (absent = no blur); "exposure": number or [[frame, exposure], ...]
    "view", "look"  view transform ["AgX"], look ["None"]; "transparent_sky": true = PNG frames with a transparent sky
    "images"      explicit list of frames to render, instead of start/end
    "near"        nothing is drawn closer to the camera than this, km  [0.005]; 0.0008 behind a vehicle
    "still_materials"  true = nothing changes in the materials from one frame to the next (much faster on a whole country)
    "persistent"  keep the render data between frames [true]; "cull_margin" [0.25], "texture_limit" ["2048"]
    "volume_bounces" [3], "volume_step" [1.5]
  Terrain and ground
    "data"        folder of the terrain under data/ (required); "mesh": keep one elevation point out of n [1]
    "exaggeration"  relief multiplied  [1]
    "detail"      fine relief and pebbles around a point
    "saturation" [1], "value" [1.2], "night" 0-1: correction of the satellite image, dimmed to a night blue
    "material"    "ash" = black scoria instead of the satellite image; "materials": real materials laid over the ground
    "scoria"      a cone of fresh scoria; "ground_grain" [60], "bump" [0.35], "specular" [0.08], "rock": two colours of the pebbles
    "ground_writing"  texts traced on the ground
    "water"       level in km, or a description of the lake or sea (shore, wind, chop, simulated ocean)
    "inserts"     built pieces set on the terrain (islands with their forest, their lava, sailboats)
    "channel", "pit"  a winding arm of water, a steep crater, dug into the "detail": see hollows.py
    "town"        houses and roadways; "vegetation": the trees of trees.npy
  Volcano
    "lava"        crater and flows painted on the ground, advancing with "advance"
    "plume", "explosion"  simulated smoke above a point (or a procedural column); "bombs": glowing blocks thrown in bursts
  Light and air
    "sun"         [azimuth, elevation, strength]  [250, 8, 3]; "sun_colour"; "sun_keys": [[frame, azimuth, elevation], ...]
    "sky"         {"altitude", "haze", "strength", "disc", "size", "sun", "air", "ozone"}: computed atmosphere
    "hdri"        a photographed sky instead ("name", "turn", "strength", "saturation", "value"; "stars": strength of fine stars
                  added to it, with a "night_tint"); "fill_light": [azimuth, elevation, share of the sun]
    "air"         aerial perspective; "haze": low haze; "clouds": a layer of procedural clouds
    "cumulus", "veil"  real cloud volumes; "diffuse_colour": the light they scatter
  A way and what moves on it, at real size (see each module; atelier/terrain/follow_vehicle.py plans the shot)
    "road"        a road cut into the terrain: roadway.py
    "roadside"    dry grass, trees, hedges, rocks, a fence, a power line, mangroves: roadside.py
    "vehicles"    a bus, a pick-up, a ferry, a small boat, their lights and their wakes: ../vehicles/fleet.py
    "dust"        what the vehicles raise on a track: ../vehicles/dust_and_wake.py
  Things placed in the landscape
    "prints"      real photos standing or lying on the slope, sliding along a path; "dust_trails": simulated dust behind them
    "projectors"  spot lights that project an image; "birds": flights of birds; "signs": letters standing on posts
"""

import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../lib")
from bl_camera import hermite_curve
from bl_materials import new_node as nd
from bl_terrain import data_root, read_terrain, height_at, grid_mesh
from bl_world import starry_night

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../vehicles")

DATA = data_root()
found = lambda p: (
    p if os.path.exists(p) else DATA + p
)  # a path as it is given if it exists, else under the data folder (data/ of the repository, or ATELIER_DATA)
import bpy, sys, json, os, math, numpy as np
from mathutils import Vector

A = sys.argv[sys.argv.index("--") + 1 :]
S = json.load(open(A[0]))
OUT = A[1]
I0, I1, W, H, N = map(int, A[2:7])
FRAME_STEP = int(A[7]) if len(A) > 7 else 1
D = DATA + S["data"] + "/"
os.makedirs(OUT, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
EX = S.get("exaggeration", 1.0)
C, h, P, X0, X1, Y0, Y1 = read_terrain(D, EX)


def alt(x, y):
    return height_at(h, X0, Y1, P, x, y)  # reads the terrain as it is when called: the fine relief lowers it further down


def curve(K, t):
    return hermite_curve(K, t, "harmonic")  # smooth and without overshoot


def M(nt, op, a, b=0.0, c=None):
    q = nd(nt, "ShaderNodeMath", operation=op)
    for i, v in enumerate((a, b) if c is None else (a, b, c)):
        if hasattr(v, "links"):
            nt.links.new(v, q.inputs[i])
        else:
            q.inputs[i].default_value = v
    return q.outputs[0]


def grid(name, g, x0, y1, p):
    return grid_mesh(sc, name, g, x0, y1, p)


DT = S.get("detail")
fine = None
PEBBLES = None
WAY = None  # the road (roadway.py), its platform cut into the fine relief when there is one
CHANNEL = None  # an arm of water between its banks (hollows.py)
if S.get("road"):
    from roadway import Roadway

    WAY = Roadway(S["road"], alt)


def _noise(n, m, r, cell):
    """smooth noise n x m (values -1..1), one random value every `cell` squares, smoothly interpolated"""
    gy, gx = n // cell + 3, m // cell + 3
    g = r.random((gy, gx)).astype(np.float32) * 2 - 1
    y = np.arange(n) / cell
    x = np.arange(m) / cell
    i = y.astype(int)
    j = x.astype(int)
    fy = (y - i)[:, None]
    fx = (x - j)[None]
    fy = fy * fy * (3 - 2 * fy)
    fx = fx * fx * (3 - 2 * fx)
    return g[i][:, j] * (1 - fy) * (1 - fx) + g[i + 1][:, j] * fy * (1 - fx) + g[i][:, j + 1] * (1 - fy) * fx + g[i + 1][:, j + 1] * fy * fx


if (
    DT
):  # {"centre": [x, y] km, "radius": km, "step": m, "roughness": m, "pebbles": count, "sizes": [min, max] m}: seen from close, the slope is no longer smooth
    dx_, dy_ = DT["centre"]
    rd = DT.get("radius", 0.8)
    pf = DT.get("step", 2.0) / 1000
    nf = int(2 * rd / pf) + 1
    xs = dx_ - rd + np.arange(nf) * pf
    ys = dy_ + rd - np.arange(nf) * pf
    u = np.clip((xs - X0) / P, 0, h.shape[1] - 1.001)
    v = np.clip((Y1 - ys) / P, 0, h.shape[0] - 1.001)

    def cubic(a, t, axis):  # Catmull-Rom interpolation along one axis: no facets
        i = np.clip(t.astype(int), 1, a.shape[axis] - 3)
        f_ = (t - i).astype(np.float32)
        sh = [1, 1]
        sh[axis] = -1
        f_ = f_.reshape(sh)
        p0, p1, p2, p3 = (np.take(a, i + d_, axis=axis) for d_ in (-1, 0, 1, 2))
        return 0.5 * ((2 * p1) + (-p0 + p2) * f_ + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f_ * f_ + (-p0 + 3 * p1 - 3 * p2 + p3) * f_**3)

    hf = cubic(cubic(h, v, 0), u, 1).astype(np.float32)
    r_ = np.random.default_rng(DT.get("seed", 5))
    ru = DT.get("roughness", 1.2) / 1000
    br = sum(_noise(nf, nf, r_, c) * a_ for c, a_ in ((28, 1.0), (11, 0.55), (5, 0.3), (2, 0.16)))
    ridges = 1 - np.abs(_noise(nf, nf, r_, 16))
    br = br * 0.75 + (ridges - 0.6) * 0.8
    yy_, xx_ = np.mgrid[0:nf, 0:nf]
    rim = np.clip(np.minimum(np.minimum(xx_, nf - 1 - xx_), np.minimum(yy_, nf - 1 - yy_)) / (0.12 * nf), 0, 1).astype(np.float32)
    rim = rim * rim * (3 - 2 * rim)
    hf = hf + br * ru * rim + 0.0006 * rim
    if S.get("pit"):  # the crater that the elevation model does not show
        from hollows import dig_pit

        hf = dig_pit(S["pit"], hf, xs, ys, pf, _noise)
    if S.get("channel"):
        from hollows import dig_channel

        hf, far_ = dig_channel(S["channel"], hf, xs, ys, pf, _noise)
        CHANNEL = dict(S["channel"], distance=far_, xs=xs, ys=ys, step=pf)
    if WAY:
        hf = WAY.carve(hf, xs, ys, pf)
    fine = grid("fine", hf, xs[0], ys[0], pf)
    FINE = (hf, xs[0], ys[0], pf, nf)

    def alt(x, y, _a=alt):  # the true altitude, fine relief included
        uu = (x - FINE[1]) / FINE[3]
        vv = (FINE[2] - y) / FINE[3]
        if 1 <= uu < FINE[4] - 2 and 1 <= vv < FINE[4] - 2:
            i_, j_ = int(vv), int(uu)
            a_, b_ = vv - i_, uu - j_
            q = FINE[0]
            return float(q[i_, j_] * (1 - a_) * (1 - b_) + q[i_ + 1, j_] * a_ * (1 - b_) + q[i_, j_ + 1] * (1 - a_) * b_ + q[i_ + 1, j_ + 1] * a_ * b_)
        return _a(x, y)

    m_ = (np.abs((X0 + np.arange(h.shape[1]) * P)[None] - dx_) < rd * 0.93) & (np.abs((Y1 - np.arange(h.shape[0]) * P)[:, None] - dy_) < rd * 0.93)
    h = np.where(m_, h - 0.012, h)  # the coarse relief goes underneath
    nc = DT.get("pebbles", 0)
    if nc:
        t0, t1 = DT.get("sizes", [1.2, 7.0])
        px_ = dx_ + (r_.random(nc) * 2 - 1) * rd * 0.95
        py_ = dy_ + (r_.random(nc) * 2 - 1) * rd * 0.95
        ta = np.exp(r_.uniform(np.log(t0), np.log(t1), nc)) / 1000
        ta *= np.where(r_.random(nc) < 0.04, 2.4, 1.0)
        if WAY:
            ta = WAY.clear_of_pebbles(px_, py_, ta)
        import bmesh

        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)
        V0 = np.array([v_.co[:] for v_ in bm.verts], np.float32)
        F0 = np.array([[v_.index for v_ in f_.verts] for f_ in bm.faces], np.int32)
        bm.free()
        nv = len(V0)
        VV = np.empty((nc, nv, 3), np.float32)
        for i_ in range(nc):
            d_ = r_.normal(size=(6, 3)).astype(np.float32)
            q = V0 * (1 + 0.32 * np.tanh(V0 @ d_[0]) + 0.2 * np.tanh(2.3 * V0 @ d_[1]) + 0.12 * np.sin(5 * V0 @ d_[2]))[:, None]
            q *= np.float32((1, r_.uniform(0.6, 1.0), r_.uniform(0.45, 0.8)))
            an = r_.uniform(0, 6.283)
            c_, s_ = np.cos(an), np.sin(an)
            q = q @ np.float32([[c_, s_, 0], [-s_, c_, 0], [0, 0, 1]])
            VV[i_] = q * ta[i_] + np.float32((px_[i_], py_[i_], alt(px_[i_], py_[i_]) - ta[i_] * 0.28))
        mr = bpy.data.meshes.new("pebbles")
        FF = (F0[None] + (np.arange(nc) * nv)[:, None, None]).reshape(-1, 3)
        mr.vertices.add(nc * nv)
        mr.vertices.foreach_set("co", VV.ravel())
        mr.loops.add(FF.size)
        mr.loops.foreach_set("vertex_index", FF.ravel())
        mr.polygons.add(len(FF))
        mr.polygons.foreach_set("loop_start", np.arange(0, FF.size, 3, dtype=np.int32))
        mr.polygons.foreach_set("use_smooth", np.ones(len(FF), bool))
        mr.update()
        PEBBLES = bpy.data.objects.new("pebbles", mr)
        sc.collection.objects.link(PEBBLES)
k = S.get("mesh", 1)
o = grid("terrain", h[::k, ::k], X0, Y1, P * k)
# ---- the ground: satellite image, dimmed towards the night; the lava on top (map painted here: crater + flows)
NIGHT = S.get("night", 0.0)
m = bpy.data.materials.new("ground")
m.use_nodes = True
nt = m.node_tree
L = nt.links.new
nt.nodes.clear()
out_node = nd(nt, "ShaderNodeOutputMaterial")
bs = nd(nt, "ShaderNodeBsdfPrincipled")
bs.inputs["Roughness"].default_value = 0.92
bs.inputs["Specular IOR Level"].default_value = S.get("specular", 0.08)  # earth, ash: no varnish under a low sun
g = nd(nt, "ShaderNodeNewGeometry")
mp = nd(nt, "ShaderNodeMapping")
mp.inputs["Scale"].default_value = (1 / (X1 - X0), 1 / (Y1 - Y0), 0)
mp.inputs["Location"].default_value = (-X0 / (X1 - X0), -Y0 / (Y1 - Y0), 0)
L(g.outputs["Position"], mp.inputs[0])
if os.path.exists(D + "sat.jpg"):
    im = nd(nt, "ShaderNodeTexImage")
    im.image = bpy.data.images.load(D + "sat.jpg")
    im.interpolation = "Cubic"
    im.extension = "EXTEND"
    L(mp.outputs[0], im.inputs[0])
    col = im.outputs[0]
else:  # no image yet: dark rock and vegetation by slope and altitude
    no = nd(nt, "ShaderNodeTexNoise")
    no.inputs["Scale"].default_value = 3.0
    no.inputs["Detail"].default_value = 9
    L(g.outputs["Position"], no.inputs["Vector"])
    cr = nd(nt, "ShaderNodeValToRGB")
    cr.color_ramp.elements[0].color = (0.02, 0.035, 0.015, 1)
    cr.color_ramp.elements[1].color = (0.09, 0.075, 0.06, 1)
    L(no.outputs[0], cr.inputs[0])
    col = cr.outputs[0]
if S.get("material") == "ash":  # black scoria of a cinder cone: the satellite image is too coarse from close
    n1 = nd(nt, "ShaderNodeTexNoise")
    n1.inputs["Scale"].default_value = 9
    n1.inputs["Detail"].default_value = 12
    n1.inputs["Roughness"].default_value = 0.7
    L(g.outputs["Position"], n1.inputs["Vector"])
    n2 = nd(nt, "ShaderNodeTexNoise")
    n2.inputs["Scale"].default_value = 900
    n2.inputs["Detail"].default_value = 6
    L(g.outputs["Position"], n2.inputs["Vector"])
    mx = nd(nt, "ShaderNodeMixRGB")
    mx.blend_type = "MULTIPLY"
    mx.inputs[0].default_value = 0.8
    L(n1.outputs[0], mx.inputs[1])
    L(n2.outputs[0], mx.inputs[2])
    cr = nd(nt, "ShaderNodeValToRGB")
    cr.color_ramp.elements[0].position = 0.12
    cr.color_ramp.elements[0].color = (0.012, 0.011, 0.011, 1)
    cr.color_ramp.elements[1].position = 0.5
    cr.color_ramp.elements[1].color = (0.075, 0.066, 0.060, 1)
    L(mx.outputs[0], cr.inputs[0])
    col = cr.outputs[0]
hs = nd(nt, "ShaderNodeHueSaturation")
hs.inputs["Saturation"].default_value = S.get("saturation", 1.0) * (1 - 0.55 * NIGHT)
hs.inputs["Value"].default_value = S.get("value", 1.2) * (1 - 0.72 * NIGHT)
L(col, hs.inputs["Color"])
nu = nd(nt, "ShaderNodeMixRGB")
nu.blend_type = "MULTIPLY"
nu.inputs[0].default_value = NIGHT * 0.8
nu.inputs[2].default_value = (0.55, 0.68, 1.0, 1)
L(hs.outputs[0], nu.inputs[1])
MA = DATA + "materials/"
nor = None
base = nu.outputs[0]
for q_ in S.get(
    "materials", []
):  # [{"name": "aerial_rocks_02", "tile": km, "strength": 0-1 on the colour, "relief": strength}]: real grain, from the widest to the finest
    mq = nd(nt, "ShaderNodeMapping")
    mq.inputs["Scale"].default_value = (1 / q_["tile"], 1 / q_["tile"], 1)
    mq.inputs["Rotation"].default_value = (0, 0, q_.get("turn", 0.6))
    L(g.outputs["Position"], mq.inputs[0])
    tc = nd(nt, "ShaderNodeTexImage")
    tc.image = bpy.data.images.load(MA + q_["name"] + "/colour.jpg")
    L(mq.outputs[0], tc.inputs[0])
    bw = nd(nt, "ShaderNodeRGBToBW")
    L(tc.outputs[0], bw.inputs[0])
    ga = nd(nt, "ShaderNodeMath", operation="MULTIPLY")
    ga.inputs[1].default_value = q_.get("gain", 3.2)
    L(bw.outputs[0], ga.inputs[0])
    mm_ = nd(nt, "ShaderNodeMixRGB")
    mm_.blend_type = "MULTIPLY"
    mm_.inputs[0].default_value = q_.get("strength", 0.6)
    L(base, mm_.inputs[1])
    L(ga.outputs[0], mm_.inputs[2])
    base = mm_.outputs[0]
    if q_.get("tint"):  # the material also gives its colour (ash, burnt rock)
        mt = nd(nt, "ShaderNodeMixRGB")
        mt.inputs[0].default_value = q_["tint"]
        L(base, mt.inputs[1])
        hv = nd(nt, "ShaderNodeHueSaturation")
        hv.inputs["Value"].default_value = q_.get("value", 1.0)
        L(tc.outputs[0], hv.inputs["Color"])
        L(hv.outputs[0], mt.inputs[2])
        base = mt.outputs[0]
    tn = nd(nt, "ShaderNodeTexImage")
    tn.image = bpy.data.images.load(MA + q_["name"] + "/normal.jpg")
    tn.image.colorspace_settings.name = "Non-Color"
    L(mq.outputs[0], tn.inputs[0])
    nm = nd(nt, "ShaderNodeNormalMap")
    nm.inputs["Strength"].default_value = q_.get("relief", 1.0)
    L(tn.outputs[0], nm.inputs["Color"])
    if nor is not None:
        bu2 = nd(nt, "ShaderNodeBump")
        bu2.inputs["Strength"].default_value = q_.get("relief", 1.0) * 0.5
        bu2.inputs["Distance"].default_value = q_["tile"] * 0.02
        L(bw.outputs[0], bu2.inputs["Height"])
        L(nor, bu2.inputs["Normal"])
        nor = bu2.outputs[0]
    else:
        nor = nm.outputs[0]
if S.get("scoria"):  # cone of fresh scoria: slate grey, almost black (centre, radius and softened edge in km); the pattern of the satellite photo stays
    q_ = S["scoria"]
    gs_ = nd(nt, "ShaderNodeNewGeometry")
    vs_ = nd(nt, "ShaderNodeVectorMath", operation="SUBTRACT")
    vs_.inputs[1].default_value = (*q_["centre"], 0)
    L(gs_.outputs["Position"], vs_.inputs[0])
    vm_ = nd(nt, "ShaderNodeVectorMath", operation="MULTIPLY")
    vm_.inputs[1].default_value = (1, 1, 0)
    L(vs_.outputs[0], vm_.inputs[0])
    vl_ = nd(nt, "ShaderNodeVectorMath", operation="LENGTH")
    L(vm_.outputs[0], vl_.inputs[0])
    ns_ = nd(nt, "ShaderNodeTexNoise")
    ns_.inputs["Scale"].default_value = 5.0
    ns_.inputs["Detail"].default_value = 6
    L(gs_.outputs["Position"], ns_.inputs["Vector"])
    ds_ = nd(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    ds_.inputs[1].default_value = q_["radius"]
    ds_.inputs[2].default_value = q_["radius"] + q_.get("edge", 0.25)
    ds_.inputs[3].default_value = q_.get("strength", 0.85)
    ds_.inputs[4].default_value = 0.0
    L(M(nt, "ADD", vl_.outputs["Value"], M(nt, "MULTIPLY", M(nt, "SUBTRACT", ns_.outputs[0], 0.5), q_.get("edge", 0.25) * 2.4)), ds_.inputs[0])
    bw_ = nd(nt, "ShaderNodeRGBToBW")
    L(base, bw_.inputs[0])
    cs_ = nd(nt, "ShaderNodeVectorMath", operation="SCALE")
    cs_.inputs[0].default_value = q_.get("colour", [0.30, 0.31, 0.34])
    L(bw_.outputs[0], cs_.inputs["Scale"])
    ms_ = nd(nt, "ShaderNodeMixRGB")
    L(ds_.outputs[0], ms_.inputs[0])
    L(base, ms_.inputs[1])
    L(cs_.outputs[0], ms_.inputs[2])
    base = ms_.outputs[0]
nu = type("x", (), {"outputs": [base]})()
nb = nd(nt, "ShaderNodeTexNoise")
nb.inputs["Scale"].default_value = S.get("ground_grain", 60)
nb.inputs["Detail"].default_value = 10
nb.inputs["Roughness"].default_value = 0.65
L(g.outputs["Position"], nb.inputs["Vector"])
bu = nd(nt, "ShaderNodeBump")
bu.inputs["Strength"].default_value = S.get("bump", 0.35)
bu.inputs["Distance"].default_value = 0.02
L(nb.outputs[0], bu.inputs["Height"])
if nor is not None:
    L(nor, bu.inputs["Normal"])
L(bu.outputs[0], bs.inputs["Normal"])
for q_ in S.get(
    "ground_writing", []
):  # text traced on the ground (atelier ground_writing): {"image": PNG, a path from the film folder or under data/, "centre": [x, y] km, "width": km, "heading": degrees (0 = readable with north up), "colour": [r, g, b], "strength": 0-1}
    ig = nd(nt, "ShaderNodeTexImage")
    ig.image = bpy.data.images.load(found(q_["image"]))
    ig.image.colorspace_settings.name = "Non-Color"
    ig.interpolation = "Cubic"
    ig.extension = "CLIP"
    lw = q_["width"]
    lh = lw * ig.image.size[1] / ig.image.size[0]
    an_ = math.radians(q_.get("heading", 0))
    cg, sg_ = math.cos(an_), math.sin(an_)
    gx_, gy_ = q_["centre"]
    m1 = nd(nt, "ShaderNodeMapping", vector_type="TEXTURE")
    m1.inputs["Location"].default_value = (gx_, gy_, 0)
    m1.inputs["Rotation"].default_value = (0, 0, -an_)
    m1.inputs["Scale"].default_value = (lw, lh, 1)
    L(g.outputs["Position"], m1.inputs[0])
    m2 = nd(nt, "ShaderNodeVectorMath", operation="ADD")
    m2.inputs[1].default_value = (0.5, 0.5, 0)
    L(m1.outputs[0], m2.inputs[0])
    L(m2.outputs[0], ig.inputs[0])
    mi_ = nd(nt, "ShaderNodeMixRGB")
    mi_.inputs[2].default_value = (*q_.get("colour", [0.32, 0.29, 0.25]), 1)
    L(M(nt, "MULTIPLY", ig.outputs[0], q_.get("strength", 0.85)), mi_.inputs[0])
    L(nu.outputs[0], mi_.inputs[1])
    nu = type("x", (), {"outputs": [mi_.outputs[0]]})()
LV = S.get("lava")
av = None
if LV:
    import numpy.random as R_

    q = 2048
    T = np.zeros((q, q), np.float32)
    px = lambda x, y: (int((x - X0) / (X1 - X0) * q), int((Y1 - y) / (Y1 - Y0) * q))
    cx, cy = LV["centre"]
    r = LV.get("radius", 0.15)
    yy, xx = np.mgrid[0:q, 0:q]
    ci, cj = px(cx, cy)
    rr = np.hypot((xx - ci) * (X1 - X0) / q, (yy - cj) * (Y1 - Y0) / q)
    T = np.maximum(T, np.clip(1 - rr / r, 0, 1) ** 0.6)
    Dm = np.full((q, q), -1.0, np.float32)  # distance along each flow (0 at the crater, 1 at the end): the lava advances
    for co in LV.get("flows", []):
        cd = co if isinstance(co, dict) else {"pts": co}
        co = cd["pts"]
        lb_ = cd.get("width", LV.get("width", 0.05))
        u0_, u1_ = cd.get("share", (0.0, 1.0))
        wn_ = cd.get("width_profile")  # arm: {"pts", "width", "share": [u0, u1] on the parent flow, "width_profile": [width factors along the arm]}
        pts = np.array(co, float)
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
        n = int(d[-1] / ((X1 - X0) / q)) * 2 + 2
        for u in np.linspace(0, 1, n):
            x = np.interp(u * d[-1], d, pts[:, 0])
            y = np.interp(u * d[-1], d, pts[:, 1])
            i, j = px(x, y)
            w = max(1, int(lb_ * (1 - 0.5 * u if wn_ is None else np.interp(u, np.linspace(0, 1, len(wn_)), wn_)) / ((X1 - X0) / q)))
            um = u0_ + (u1_ - u0_) * u
            if 0 <= i < q and 0 <= j < q:
                a, b = max(0, j - w), max(0, i - w)
                s = T[a : j + w + 1, b : i + w + 1]
                yy2, xx2 = np.mgrid[a : a + s.shape[0], b : b + s.shape[1]]
                f = np.clip(1 - np.hypot(xx2 - i, yy2 - j) / w, 0, 1) ** LV.get("profile", 0.7) * (1 - 0.35 * um)
                ms = f > s
                s[ms] = f[ms]
                dd = Dm[a : j + w + 1, b : i + w + 1]
                dd[ms] = um
    Dm[Dm < 0] = 2.0
    Dm[rr < r] = 0.0
    img = bpy.data.images.new("lava", q, q, alpha=False, float_buffer=True)
    px4 = np.zeros((q, q, 4), np.float32)
    px4[..., 0] = T[::-1]
    px4[..., 1] = Dm[::-1]
    px4[..., 3] = 1
    img.pixels.foreach_set(px4.ravel())
    img.filepath_raw = OUT + "/_lava.exr"
    img.file_format = "OPEN_EXR"
    img.save()
    img = bpy.data.images.load(OUT + "/_lava.exr")
    img.colorspace_settings.name = "Non-Color"  # Cycles does not see an image that only exists in memory
    il = nd(nt, "ShaderNodeTexImage")
    il.image = img
    il.interpolation = "Cubic"
    il.extension = "EXTEND"
    L(mp.outputs[0], il.inputs[0])
    sp = nd(nt, "ShaderNodeSeparateColor")
    L(il.outputs[0], sp.inputs[0])
    av = nd(nt, "ShaderNodeValue")
    av.outputs[0].default_value = 1.0  # share of the flows already covered
    fr = nd(nt, "ShaderNodeMath", operation="LESS_THAN")
    L(sp.outputs[1], fr.inputs[0])
    L(av.outputs[0], fr.inputs[1])
    te0 = nd(nt, "ShaderNodeMath", operation="MULTIPLY")
    L(sp.outputs[0], te0.inputs[0])
    L(fr.outputs[0], te0.inputs[1])
    hot = None
    if LV.get(
        "edge"
    ):  # "edge": 0-1 lobed edges instead of a ribbon; "tongue": the front advances as a rounded tongue; "front": share of the flow, behind the front, still liquid
        nE = nd(nt, "ShaderNodeTexNoise")
        nE.inputs["Scale"].default_value = LV.get("lobes", 22)
        nE.inputs["Detail"].default_value = 5
        nE.inputs["Roughness"].default_value = 0.62
        L(g.outputs["Position"], nE.inputs["Vector"])
        a1 = nd(nt, "ShaderNodeMath", operation="MULTIPLY_ADD")
        L(nE.outputs[0], a1.inputs[0])
        a1.inputs[1].default_value = LV["edge"]
        a1.inputs[2].default_value = -LV["edge"] / 2
        a2 = nd(nt, "ShaderNodeMath", operation="ADD")
        L(sp.outputs[0], a2.inputs[0])
        L(a1.outputs[0], a2.inputs[1])
        sm = nd(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        sm.inputs[1].default_value = 0.14
        sm.inputs[2].default_value = 0.30
        L(a2.outputs[0], sm.inputs[0])
        lg = LV.get("tongue", 0.05)
        d1 = nd(nt, "ShaderNodeMath", operation="MULTIPLY_ADD")
        L(sp.outputs[0], d1.inputs[0])
        d1.inputs[1].default_value = -lg
        d1.inputs[2].default_value = lg
        d2 = nd(nt, "ShaderNodeMath", operation="ADD")
        L(sp.outputs[1], d2.inputs[0])
        L(d1.outputs[0], d2.inputs[1])
        d3 = nd(nt, "ShaderNodeMath", operation="MULTIPLY_ADD")
        L(nE.outputs[0], d3.inputs[0])
        d3.inputs[1].default_value = lg * 0.8
        L(d2.outputs[0], d3.inputs[2])
        L(d3.outputs[0], fr.inputs[0])  # distance along the flow, delayed on the edges and crumpled
        t0b = nd(nt, "ShaderNodeMath", operation="MULTIPLY")
        L(sp.outputs[0], t0b.inputs[0])
        L(sm.outputs[0], t0b.inputs[1])
        L(t0b.outputs[0], te0.inputs[0])
        fz = LV.get("front", 0.08)
        c1 = nd(nt, "ShaderNodeMath", operation="SUBTRACT")
        L(d3.outputs[0], c1.inputs[0])
        L(av.outputs[0], c1.inputs[1])
        c2 = nd(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        c2.inputs[1].default_value = -fz
        c2.inputs[2].default_value = 0.0
        L(c1.outputs[0], c2.inputs[0])
        hot = nd(nt, "ShaderNodeMath", operation="MULTIPLY")
        L(c2.outputs[0], hot.inputs[0])
        L(te0.outputs[0], hot.inputs[1])
    # crust: dark Voronoi cells, bright lava in the cracks; a drifting noise keeps it alive
    mv = nd(nt, "ShaderNodeMapping")
    L(g.outputs["Position"], mv.inputs[0])
    if LV.get("stretch"):
        mv.vector_type = "TEXTURE"
        mv.inputs["Rotation"].default_value[2] = math.radians(LV["stretch"][0])
        mv.inputs["Scale"].default_value = (LV["stretch"][1], 1, 1)  # the crust tears along the slope: [angle in degrees, elongation]
    vo = nd(nt, "ShaderNodeTexVoronoi", feature="DISTANCE_TO_EDGE")
    vo.inputs["Scale"].default_value = LV.get("grain", 90)
    L(mv.outputs[0], vo.inputs["Vector"])
    fi = nd(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    fi.inputs[1].default_value = 0
    fi.inputs[2].default_value = 0.09
    fi.inputs[3].default_value = 1
    fi.inputs[4].default_value = 0.12
    L(vo.outputs["Distance"], fi.inputs[0])
    nl = nd(nt, "ShaderNodeTexNoise")
    nl.inputs["Scale"].default_value = 14
    nl.inputs["Detail"].default_value = 6
    L(mv.outputs[0], nl.inputs["Vector"])
    cu = nd(nt, "ShaderNodeMath", operation="MULTIPLY")
    L(fi.outputs[0], cu.inputs[0])
    L(nl.outputs[0], cu.inputs[1])
    te = nd(nt, "ShaderNodeMath", operation="MULTIPLY")
    L(te0.outputs[0], te.inputs[0])
    L(cu.outputs[0], te.inputs[1])
    ch = nd(nt, "ShaderNodeMath", operation="POWER")
    L(te0.outputs[0], ch.inputs[0])
    ch.inputs[1].default_value = 3.0
    n3 = nd(nt, "ShaderNodeTexNoise")
    n3.inputs["Scale"].default_value = LV.get("grain", 90) * 0.35
    n3.inputs["Detail"].default_value = 7
    n3.inputs["Distortion"].default_value = 1.2
    L(mv.outputs[0], n3.inputs["Vector"])
    r3 = nd(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    r3.inputs[1].default_value = 0.42
    r3.inputs[2].default_value = 0.68
    r3.inputs[3].default_value = 0.08
    r3.inputs[4].default_value = 1.0
    L(n3.outputs[0], r3.inputs[0])
    c3 = nd(nt, "ShaderNodeMath", operation="MULTIPLY")
    L(ch.outputs[0], c3.inputs[0])
    L(r3.outputs[0], c3.inputs[1])
    ch = c3
    t2 = nd(nt, "ShaderNodeMath", operation="MAXIMUM")
    L(te.outputs[0], t2.inputs[0])
    L(ch.outputs[0], t2.inputs[1])  # the core stays liquid
    if hot is not None:
        t3 = nd(nt, "ShaderNodeMath", operation="MAXIMUM")
        L(t2.outputs[0], t3.inputs[0])
        cm = nd(nt, "ShaderNodeMath", operation="MULTIPLY")
        L(hot.outputs[0], cm.inputs[0])
        L(r3.outputs[0], cm.inputs[1])
        cm2 = nd(nt, "ShaderNodeMath", operation="MAXIMUM")
        L(cm.outputs[0], cm2.inputs[0])
        cx_ = nd(nt, "ShaderNodeMath", operation="MULTIPLY")
        L(hot.outputs[0], cx_.inputs[0])
        cx_.inputs[1].default_value = 0.45
        L(cx_.outputs[0], cm2.inputs[1])
        L(cm2.outputs[0], t3.inputs[1])
        t2 = t3
    if LV.get("thickness"):  # the flow has a thickness (km): a bulge on its edges, plates of crust in relief
        hc = nd(nt, "ShaderNodeMath", operation="MULTIPLY_ADD")
        L(fi.outputs[0], hc.inputs[0])
        hc.inputs[1].default_value = -0.22
        hc.inputs[2].default_value = 1.0
        he = nd(nt, "ShaderNodeMath", operation="MULTIPLY")
        sq = nd(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        sq.inputs[1].default_value = 0
        sq.inputs[2].default_value = 0.45
        L(te0.outputs[0], sq.inputs[0])
        L(sq.outputs[0], he.inputs[0])
        L(hc.outputs[0], he.inputs[1])
        bu3 = nd(nt, "ShaderNodeBump")
        bu3.inputs["Strength"].default_value = 1.0
        bu3.inputs["Distance"].default_value = LV["thickness"]
        L(he.outputs[0], bu3.inputs["Height"])
        L(bu.outputs[0], bu3.inputs["Normal"])
        L(bu3.outputs[0], bs.inputs["Normal"])
    if LV.get("crust"):  # without the net of cells: a lava lake with free-form plates of crust
        nk_ = nd(nt, "ShaderNodeTexNoise")
        nk_.inputs["Scale"].default_value = LV.get("grain", 90) * 0.12
        nk_.inputs["Detail"].default_value = 8
        nk_.inputs["Roughness"].default_value = 0.6
        nk_.inputs["Distortion"].default_value = 2.4
        L(mv.outputs[0], nk_.inputs["Vector"])
        rk_ = nd(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        L(nk_.outputs[0], rk_.inputs[0])
        rk_.inputs[1].default_value, rk_.inputs[2].default_value = LV.get("plates", [0.44, 0.60])
        rk_.inputs[3].default_value = 0.05
        rk_.inputs[4].default_value = 1.0
        be_ = nd(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        L(te0.outputs[0], be_.inputs[0])
        be_.inputs[1].default_value = 0.05
        be_.inputs[2].default_value = 0.55
        t9 = nd(nt, "ShaderNodeMath", operation="MULTIPLY")
        L(be_.outputs[0], t9.inputs[0])
        L(rk_.outputs[0], t9.inputs[1])
        t2 = t9
    kel = nd(nt, "ShaderNodeMapRange")
    kel.inputs[1].default_value = 0
    kel.inputs[2].default_value = 0.6
    kel.inputs[3].default_value = 800
    kel.inputs[4].default_value = LV.get("kelvin", 1750)
    L(t2.outputs[0], kel.inputs[0])
    bb = nd(nt, "ShaderNodeBlackbody")
    L(kel.outputs[0], bb.inputs[0])
    fo = nd(nt, "ShaderNodeMath", operation="MULTIPLY")
    L(t2.outputs[0], fo.inputs[0])
    fo.inputs[1].default_value = LV.get("strength", 60.0)
    f2 = nd(nt, "ShaderNodeMath", operation="MULTIPLY")
    L(fo.outputs[0], f2.inputs[0])
    L(t2.outputs[0], f2.inputs[1])
    ecl_ = bb.outputs[0]
    if LV.get("crust"):  # saturated colours (a black body that is too strong turns pink)
        rl_ = nd(nt, "ShaderNodeValToRGB")
        El = rl_.color_ramp.elements
        El[0].position = 0.0
        El[0].color = (0.10, 0.004, 0, 1)
        El[1].position = 1.0
        El[1].color = (1.0, 0.42, 0.06, 1)
        for p_, c_ in LV.get("tints", ((0.25, (0.55, 0.025, 0.001, 1)), (0.6, (1.0, 0.13, 0.006, 1)))):
            e_ = El.new(p_)
            e_.color = c_
        L(t2.outputs[0], rl_.inputs[0])
        ecl_ = rl_.outputs[0]
    L(ecl_, bs.inputs["Emission Color"])
    L(f2.outputs[0], bs.inputs["Emission Strength"])
    no2 = nd(nt, "ShaderNodeMixRGB")
    no2.blend_type = "MIX"
    no2.inputs[2].default_value = (0.012, 0.010, 0.010, 1)
    L(nu.outputs[0], no2.inputs[1])
    ml = nd(nt, "ShaderNodeMapRange")
    ml.inputs[1].default_value = 0
    ml.inputs[2].default_value = 0.25
    L(te0.outputs[0], ml.inputs[0])
    L(ml.outputs[0], no2.inputs[0])
    L(no2.outputs[0], bs.inputs["Base Color"])
else:
    L(nu.outputs[0], bs.inputs["Base Color"])
L(bs.outputs[0], out_node.inputs["Surface"])
o.data.materials.append(m)
if fine is not None:
    fine.data.materials.append(m)
if PEBBLES is not None:  # rock of the boulders: same tint as the ground, darker in the hollows
    mr_ = bpy.data.materials.new("rock")
    mr_.use_nodes = True
    ntr = mr_.node_tree
    br_ = ntr.nodes["Principled BSDF"]
    br_.inputs["Roughness"].default_value = 0.9
    gr = nd(ntr, "ShaderNodeNewGeometry")
    n_a = nd(ntr, "ShaderNodeTexNoise")
    n_a.inputs["Scale"].default_value = 900
    n_a.inputs["Detail"].default_value = 8
    ntr.links.new(gr.outputs["Position"], n_a.inputs["Vector"])
    cr_ = nd(ntr, "ShaderNodeValToRGB")
    c0, c1 = S.get("rock", [[0.010, 0.009, 0.009], [0.055, 0.050, 0.047]])
    cr_.color_ramp.elements[0].position = 0.3
    cr_.color_ramp.elements[0].color = (*c0, 1)
    cr_.color_ramp.elements[1].position = 0.75
    cr_.color_ramp.elements[1].color = (*c1, 1)
    ntr.links.new(n_a.outputs[0], cr_.inputs[0])
    ntr.links.new(cr_.outputs[0], br_.inputs["Base Color"])
    bu_ = nd(ntr, "ShaderNodeBump")
    bu_.inputs["Strength"].default_value = 0.9
    bu_.inputs["Distance"].default_value = 0.0006
    n_b = nd(ntr, "ShaderNodeTexNoise")
    n_b.inputs["Scale"].default_value = 2600
    n_b.inputs["Detail"].default_value = 6
    ntr.links.new(gr.outputs["Position"], n_b.inputs["Vector"])
    ntr.links.new(n_b.outputs[0], bu_.inputs["Height"])
    ntr.links.new(bu_.outputs[0], br_.inputs["Normal"])
    PEBBLES.data.materials.append(mr_)
# ---- prints: real photos standing on the slope (white border), sliding along a path; "images" may be a burst
TI = []
for t in S.get("prints", []):
    ims = [bpy.data.images.load(os.path.abspath(p)) for p in t["images"]]
    w = t.get("size", 0.3)
    ra = ims[0].size[1] / ims[0].size[0]
    bo = t.get("edge", 0.045) * w
    em = bpy.data.objects.new("print", None)
    sc.collection.objects.link(em)

    def plane(name, l, hh, y, z0):
        me = bpy.data.meshes.new(name)
        me.from_pydata([(-l / 2, y, z0), (l / 2, y, z0), (l / 2, y, z0 + hh), (-l / 2, y, z0 + hh)], [], [(0, 1, 2, 3)])
        me.uv_layers.new(name="uv")
        me.update()
        ob = bpy.data.objects.new(name, me)
        sc.collection.objects.link(ob)
        ob.parent = em
        return ob

    pb = plane("edge", w + 2 * bo, w * ra + 2 * bo, 0, 0)
    pp = plane("photo", w, w * ra, -0.0006, bo)
    mb = bpy.data.materials.new("edge")
    mb.use_nodes = True
    q = mb.node_tree.nodes["Principled BSDF"]
    q.inputs["Base Color"].default_value = (0.92 * t.get("paper", 1.0), 0.91 * t.get("paper", 1.0), 0.88 * t.get("paper", 1.0), 1)
    q.inputs["Roughness"].default_value = 0.6
    q.inputs["Emission Color"].default_value = (0.92, 0.91, 0.88, 1)
    q.inputs["Emission Strength"].default_value = t.get("glow", 0.25)
    pb.data.materials.append(mb)
    mph = bpy.data.materials.new("photo")
    mph.use_nodes = True
    nt_ = mph.node_tree
    q = nt_.nodes["Principled BSDF"]
    q.inputs["Roughness"].default_value = 0.8
    q.inputs["Specular IOR Level"].default_value = t.get("sheen", 0.5)
    ti = nt_.nodes.new("ShaderNodeTexImage")
    ti.image = ims[0]
    ti.extension = "EXTEND"
    gm_ = nt_.nodes.new("ShaderNodeGamma")
    gm_.inputs["Gamma"].default_value = t.get("contrast", 1.0)
    sa_ = nt_.nodes.new("ShaderNodeHueSaturation")
    sa_.inputs["Saturation"].default_value = t.get("saturation", 1.0)
    sa_.inputs["Value"].default_value = t.get("albedo", 1.0)
    nt_.links.new(ti.outputs[0], gm_.inputs[0])
    nt_.links.new(gm_.outputs[0], sa_.inputs["Color"])
    ti_ = sa_
    nt_.links.new(ti_.outputs[0], q.inputs["Base Color"])
    nt_.links.new(ti_.outputs[0], q.inputs["Emission Color"])
    q.inputs["Emission Strength"].default_value = t.get("glow", 0.25) * 1.6
    pp.data.materials.append(mph)
    ch = np.array(t["path"], float)
    dc = np.r_[0, np.cumsum(np.hypot(*np.diff(ch, axis=0).T))]
    TI.append((t, em, ti, ims, ch, dc))
# ---- simulated dust (simulation/gas_simulation.py, kind "dust") trailing behind a print: {"vdb": cache folder (a path, or under data/), "follows": index of the print, "scale": km per unit, "start": frame of the film where it starts, "density": …, "colour": […]}
PO = []
for q_ in S.get("dust_trails", []):
    FD = found(q_["vdb"]) + "/noise/"
    nf = len([x for x in os.listdir(FD) if x.endswith(".vdb")])
    vv = bpy.data.volumes.new("dust")
    vv.filepath = FD + "fluid_noise_0001.vdb"
    vv.is_sequence = True
    vv.frame_duration = nf
    vv.frame_start = 1
    vv.sequence_mode = "EXTEND"
    vo = bpy.data.objects.new("dust", vv)
    sc.collection.objects.link(vo)
    vo.rotation_mode = "QUATERNION"
    mm = bpy.data.materials.new("dust")
    mm.use_nodes = True
    nt_ = mm.node_tree
    nt_.nodes.clear()
    at = nd(nt_, "ShaderNodeAttribute")
    at.attribute_name = "density_noise"
    pv = nd(nt_, "ShaderNodeVolumePrincipled")
    pv.inputs["Color"].default_value = (*q_.get("colour", [0.30, 0.27, 0.25]), 1)
    pv.inputs["Anisotropy"].default_value = 0.3
    mu = nd(nt_, "ShaderNodeMath", operation="MULTIPLY")
    nt_.links.new(at.outputs["Fac"], mu.inputs[0])
    mu.inputs[1].default_value = q_.get("density", 4.0) / q_.get("scale", 0.087)
    nt_.links.new(mu.outputs[0], pv.inputs["Density"])
    if q_.get(
        "fine"
    ):  # wisps: a fine noise hollows the edges (the core stays full), and the dust fades before the edges of the simulation; "fine": {"size": …, "hollow": 0-1, "solid": density where nothing is hollowed any more, "box": [x, y, z]}
        fi = q_["fine"]
        tc_ = nd(nt_, "ShaderNodeTexCoord")
        sx_ = nd(nt_, "ShaderNodeSeparateXYZ")
        nt_.links.new(tc_.outputs["Object"], sx_.inputs[0])
        no_ = nd(nt_, "ShaderNodeTexNoise")
        no_.noise_dimensions = "4D"
        nt_.links.new(tc_.outputs["Object"], no_.inputs["Vector"])
        no_.inputs["Scale"].default_value = fi.get("size", 2.2)
        no_.inputs["Detail"].default_value = 8
        no_.inputs["Roughness"].default_value = 0.62
        no_.inputs["Distortion"].default_value = 0.35
        dr_ = no_.inputs["W"].driver_add("default_value").driver
        dr_.type = "SCRIPTED"
        dr_.expression = "frame*%g" % fi.get("life", 0.006)
        cr_ = M(
            nt_,
            "MULTIPLY",
            M(nt_, "SUBTRACT", M(nt_, "ADD", no_.outputs[0], M(nt_, "DIVIDE", at.outputs["Fac"], fi.get("solid", 1.0))), fi.get("hollow", 0.62)),
            5.0,
        )
        cr_ = M(nt_, "MINIMUM", M(nt_, "MAXIMUM", cr_, 0.0), 1.0)
        bx, by, bz = fi.get("box", [12.0, 5.0, 4.0])
        for ax_, l_, u_ in (("X", bx, 0.7), ("Y", by, 1.5)):
            for v_ in (sx_.outputs[ax_], M(nt_, "SUBTRACT", l_, sx_.outputs[ax_])):
                cr_ = M(nt_, "MULTIPLY", cr_, M(nt_, "MINIMUM", M(nt_, "MAXIMUM", M(nt_, "MULTIPLY", v_, u_), 0.0), 1.0))
        cr_ = M(nt_, "MULTIPLY", cr_, M(nt_, "MINIMUM", M(nt_, "MAXIMUM", M(nt_, "SUBTRACT", bz, sx_.outputs["Z"]), 0.0), 1.0))
        nt_.links.new(
            M(
                nt_,
                "MULTIPLY",
                M(nt_, "MULTIPLY", M(nt_, "POWER", M(nt_, "MAXIMUM", at.outputs["Fac"], 0.0), fi.get("gamma", 1.0)), mu.inputs[1].default_value),
                cr_,
            ),
            pv.inputs["Density"],
        )
    ou = nd(nt_, "ShaderNodeOutputMaterial")
    nt_.links.new(pv.outputs[0], ou.inputs["Volume"])
    vv.materials.append(mm)
    PO.append((q_, vo, vv, nf))


def dust(n):
    from mathutils import Matrix

    for q_, vo, vv, nf in PO:
        t, em, ti, ims, ch, dc = TI[q_.get("follows", 0)]
        fs = int(min(nf, max(1, (n - q_.get("start_frame", 40)) * q_.get("rate", 1.0) + 1)))
        vv.frame_offset = fs - n
        k = q_.get("scale", 0.087)
        K_ = np.array(t["keys"], float)
        u0 = float(curve(K_, n)[0]) * dc[-1]
        u1 = u0 + 0.02
        p0 = Vector((float(np.interp(u0, dc, ch[:, 0])), float(np.interp(u0, dc, ch[:, 1])), 0))
        p1 = Vector((float(np.interp(u1, dc, ch[:, 0])), float(np.interp(u1, dc, ch[:, 1])), 0))
        p0.z = alt(p0.x, p0.y)
        p1.z = alt(p1.x, p1.y)
        tx = (p1 - p0).normalized()
        ty = Vector((0, 0, 1)).cross(tx).normalized()
        tz = tx.cross(ty).normalized()
        R = Matrix((tx, ty, tz)).transposed().to_4x4()
        ex = 1.5 + 9.0 * (fs - 1) / max(1, nf - 1)  # where the source is in the simulation at this frame
        Mx = Matrix.Translation(p0) @ R @ Matrix.Scale(k, 4) @ Matrix.Translation(Vector((-ex - q_.get("lag", 1.3), -2.5, -0.1)))
        vo.matrix_world = Mx
        vo.hide_render = n < q_.get("start_frame", 40)


def prints(n, cam_p):
    for t, em, ti, ims, ch, dc in TI:
        u = float(curve(np.array(t["keys"], float), n)[0]) * dc[-1]
        x = float(np.interp(u, dc, ch[:, 0]))
        y = float(np.interp(u, dc, ch[:, 1]))
        z = alt(x, y) + (float(curve(np.array(t["hop"], float), n)[0]) if t.get("hop") else 0.0)
        d = Vector((cam_p.x - x, cam_p.y - y, 0))
        d.normalize()
        em.location = (x, y, z)
        w_ = t.get("size", 0.3)
        ro = float(curve(np.array(t["roll"], float), n)[0]) if t.get("roll") else 0.0
        if t.get("lying") is not None:  # lying on the slope, the top of the photo uphill, raised by "lying" degrees; it follows the terrain
            e_ = 0.012
            nx_ = alt(x - e_, y) - alt(x + e_, y)
            ny_ = alt(x, y - e_) - alt(x, y + e_)
            nrm = Vector((nx_, ny_, 2 * e_)).normalized()
            am = Vector((-nx_, -ny_, 0))
            am = (am - nrm * am.dot(nrm)).normalized() if am.length > 1e-6 else Vector((0, 1, 0))
            side = am.cross(nrm).normalized()
            from mathutils import Matrix

            R_ = Matrix((side, -nrm, am)).transposed()
            R_ = R_ @ Matrix.Rotation(math.radians(t["lying"]), 3, "X") @ Matrix.Rotation(math.radians(ro), 3, "Y")
            em.rotation_euler = R_.to_euler()
            em.location = Vector((x, y, z)) + nrm * (w_ * 0.03)
        else:
            em.rotation_euler = (-math.radians(t.get("lean", 12)), math.radians(ro), math.atan2(d.x, -d.y))
        if t.get("change"):
            k = 0
            for a_, b_ in t["change"]:
                if n >= a_:
                    k = b_
            ti.image = ims[min(k, len(ims) - 1)]
        v = 1.0 if not t.get("visible") else float(n >= t["visible"][0] and n < t["visible"][1])
        for c_ in em.children:
            c_.hide_render = not v


# ---- vegetation and rocks: models (coconut palms, trees and rocks, all CC0) and built bushes, placed by the thousand (instances on the faces of a mesh of small triangles); each one has its size, its orientation and its tint
import bmesh
from mathutils import Matrix

MODELS = DATA + S.get("models", "models") + "/"


def mesh_object(name, V, F, C):
    me = bpy.data.meshes.new(name)
    V = np.asarray(V, np.float32)
    F = np.asarray(F, np.int32)
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", V.ravel())
    me.loops.add(F.size)
    me.loops.foreach_set("vertex_index", F.ravel())
    me.polygons.add(len(F))
    me.polygons.foreach_set("loop_start", np.arange(0, F.size, 3, dtype=np.int32))
    me.update()
    ca = me.color_attributes.new("tint", "FLOAT_COLOR", "POINT")
    ca.data.foreach_set("color", np.concatenate([np.asarray(C, np.float32), np.ones((len(V), 1), np.float32)], 1).ravel())
    o_ = bpy.data.objects.new(name, me)
    sc.collection.objects.link(o_)
    return o_


def palm_tree(g):
    V = []
    F = []
    C = []
    co_ = g.uniform(0.05, 0.16)
    an0 = g.uniform(0, 6.28)
    ns, nr = 7, 9
    top = None
    for k_ in range(nr):  # the trunk: thin, slightly bent, thicker at the foot
        t_ = k_ / (nr - 1)
        rx = 0.010 + 0.007 * (1 - t_) ** 2
        ox, oy = co_ * t_ * t_ * math.cos(an0), co_ * t_ * t_ * math.sin(an0)
        for a_ in range(ns):
            V.append((ox + rx * math.cos(a_ * 6.283 / ns), oy + rx * math.sin(a_ * 6.283 / ns), t_ * 0.86))
            C.append((0.20, 0.16, 0.12) if (k_ % 2) else (0.15, 0.12, 0.09))
        top = (ox, oy, 0.86)
    for k_ in range(nr - 1):
        for a_ in range(ns):
            b0 = k_ * ns + a_
            b1 = k_ * ns + (a_ + 1) % ns
            F += [(b0, b1, b1 + ns), (b0, b1 + ns, b0 + ns)]
    n_fronds = 18
    for p_ in range(n_fronds):  # the fronds: young ones upright at the heart, old ones drooping; each is a rib lined with leaflets
        az = p_ * 2.39996 + g.uniform(-0.2, 0.2)
        age = p_ / (n_fronds - 1)
        e0 = math.radians(72 - 95 * age + g.uniform(-8, 8))
        droop = math.radians(55 + 45 * age)
        Lp = g.uniform(0.30, 0.40) * (0.75 + 0.35 * math.sin(math.pi * min(1.0, age * 1.3)))
        pts = []
        x_ = 0.0
        z_ = 0.0
        N_ = 14
        for k_ in range(N_ + 1):
            u = k_ / N_
            e_ = e0 - droop * u * u
            pts.append((x_, z_, e_))
            x_ += Lp / N_ * math.cos(e_)
            z_ += Lp / N_ * math.sin(e_)
        ca_, sa_ = math.cos(az), math.sin(az)
        green = (
            np.array([0.09 + 0.10 * g.random(), 0.34 + 0.16 * g.random(), 0.03 + 0.03 * g.random()]) * (1.0 - 0.45 * age**2)
            + np.array([0.10, 0.06, 0.0]) * age**3
        )
        for k_ in range(1, N_ + 1):
            u = k_ / N_
            xr_, zr_, e_ = pts[k_]
            lf = Lp * 0.34 * math.sin(math.pi * (0.06 + 0.90 * u)) ** 0.7
            base = (top[0] + xr_ * ca_, top[1] + xr_ * sa_, top[2] + zr_)
            for side in (-1, 1):  # leaflet: a narrow triangle, V-shaped downwards, lying a little towards the tip
                dx_, dy_ = -sa_ * side, ca_ * side
                av_ = 0.35 * lf
                tip = (base[0] + dx_ * lf + ca_ * av_ * math.cos(e_), base[1] + dy_ * lf + sa_ * av_ * math.cos(e_), base[2] - lf * 0.42 + av_ * math.sin(e_))
                w_ = Lp / N_ * 0.46
                b0 = len(V)
                V += [
                    (base[0] - ca_ * w_ * math.cos(e_), base[1] - sa_ * w_ * math.cos(e_), base[2] - w_ * math.sin(e_)),
                    (base[0] + ca_ * w_ * math.cos(e_), base[1] + sa_ * w_ * math.cos(e_), base[2] + w_ * math.sin(e_)),
                    tip,
                ]
                C += [tuple(green * 0.8), tuple(green * 0.8), tuple(green * 1.25)]
                F.append((b0, b0 + 1, b0 + 2) if side > 0 else (b0 + 1, b0, b0 + 2))
    return mesh_object("palm_tree", V, F, C)


def bush(g):  # undergrowth: a cloud of leaves (small triangles turned outwards) on a few masses, not smooth balls
    V = []
    F = []
    C = []
    for k_ in range(6):
        c_ = np.array([g.uniform(-0.40, 0.40), g.uniform(-0.40, 0.40), g.uniform(0.28, 0.58)]) if k_ else np.array([0, 0, 0.52])
        r_ = g.uniform(0.26, 0.44)
        te = g.random()
        n_ = 150
        d_ = g.normal(size=(n_, 3))
        d_[:, 2] = np.abs(d_[:, 2]) * 0.9 + 0.05 * d_[:, 2]
        d_ /= np.linalg.norm(d_, axis=1, keepdims=True)
        p_ = c_ + d_ * r_ * g.uniform(0.72, 1.05, (n_, 1)) * np.array([1, 1, 0.85])
        t1 = np.cross(d_, g.normal(size=(n_, 3)))
        t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
        t2 = np.cross(d_, t1)
        sz = r_ * g.uniform(0.22, 0.38, (n_, 1))
        tilt = d_ * g.uniform(-0.25, 0.15, (n_, 1)) * sz
        b0 = len(V)
        V += list(np.concatenate([p_ - t1 * sz * 0.5, p_ + t1 * sz * 0.5, p_ + t2 * sz * 1.1 + tilt], 0))
        F += [(b0 + i_, b0 + n_ + i_, b0 + 2 * n_ + i_) for i_ in range(n_)]
        lu = (0.35 + 0.9 * np.clip(d_[:, 2:3] * 0.6 + 0.45, 0, 1)) * g.uniform(0.75, 1.25, (n_, 1))
        cc = np.array([0.040 + 0.07 * te, 0.095 + 0.12 * te, 0.014 + 0.022 * te])[None] * lu
        C += list(np.concatenate([cc * 0.8, cc * 0.8, cc * 1.2], 0))
    return mesh_object("bush", V, F, C)


def vary(mat, ampl=0.22):
    """each instance takes a slightly different tint (random value of its own)"""
    nt = mat.node_tree
    b = next((n_ for n_ in nt.nodes if n_.type == "BSDF_PRINCIPLED"), None)
    if b is None or not b.inputs["Base Color"].is_linked:
        return
    src = b.inputs["Base Color"].links[0].from_socket
    oi = nd(nt, "ShaderNodeObjectInfo")
    hv = nd(nt, "ShaderNodeHueSaturation")
    nt.links.new(src, hv.inputs["Color"])
    nt.links.new(M(nt, "MULTIPLY_ADD", oi.outputs["Random"], 2 * ampl, 1 - ampl), hv.inputs["Value"])
    nt.links.new(M(nt, "MULTIPLY_ADD", M(nt, "FRACT", M(nt, "MULTIPLY", oi.outputs["Random"], 7.13)), 0.05, 0.475), hv.inputs["Hue"])
    nt.links.new(hv.outputs[0], b.inputs["Base Color"])


def model(name, tree=True):
    """a glTF model merged into one object, brought to size 1 (height of a tree, width of a rock), standing on its foot"""
    before = set(bpy.data.objects)
    light_file = (
        MODELS + name + "/light.blend"
    )  # light version (simulation/lighten_model.py) if it exists: seen from a plane, 20,000 triangles are worth 2 million
    if os.path.exists(light_file):
        with bpy.data.libraries.load(light_file, link=False) as (src, dst):
            dst.objects = list(src.objects)
        for o_ in dst.objects:
            sc.collection.objects.link(o_)
    else:
        bpy.ops.import_scene.gltf(filepath=MODELS + name + "/" + name + ".gltf")
    L_ = [o_ for o_ in bpy.data.objects if o_ not in before and o_.type == "MESH"]
    for o_ in bpy.data.objects:
        o_.select_set(o_ in L_)
    bpy.context.view_layer.objects.active = L_[0]
    if len(L_) > 1:
        bpy.ops.object.join()
    o_ = L_[0]
    o_.parent = None
    me_ = o_.data
    bpy.context.view_layer.update()
    me_.transform(o_.matrix_world)
    o_.matrix_world = Matrix.Identity(4)
    n_ = len(me_.vertices)
    Vp = np.empty(n_ * 3, np.float32)
    me_.vertices.foreach_get("co", Vp)
    Vp = Vp.reshape(-1, 3)
    z0_ = Vp[:, 2].min()
    hh2 = Vp[:, 2].max() - z0_
    if tree:
        bs_ = Vp[Vp[:, 2] < z0_ + 0.03 * hh2]
        me_.transform(Matrix.Scale(1 / hh2, 4) @ Matrix.Translation((-float(bs_[:, 0].mean()), -float(bs_[:, 1].mean()), -float(z0_))))
    else:
        lg = max(Vp[:, 0].max() - Vp[:, 0].min(), Vp[:, 1].max() - Vp[:, 1].min())
        me_.transform(Matrix.Scale(1 / lg, 4) @ Matrix.Translation((-float(Vp[:, 0].mean()), -float(Vp[:, 1].mean()), -float(z0_ + 0.18 * hh2))))
    for m_ in me_.materials:
        if m_:
            vary(m_, 0.25 if tree else 0.15)
            m_.use_transparent_shadow = False
    for o2 in [x_ for x_ in bpy.data.objects if x_ not in before and x_ is not o_]:
        bpy.data.objects.remove(o2)
    return o_


def crown(k):
    """a tree seen from a plane: crown of rounded masses with a rough skin, dark underside, trunk; height 1. Four outlines: ball, spread like a parasol, slender, irregular"""
    import bmesh

    r = np.random.default_rng(50 + k)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=5, radius=1.0)
    me = bpy.data.meshes.new("crown")
    bm.to_mesh(me)
    bm.free()
    n = len(me.vertices)
    d = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", d)
    d = d.reshape(-1, 3)
    d /= np.linalg.norm(d, axis=1)[:, None]
    ex, ez = [(0.42, 0.40), (0.62, 0.27), (0.33, 0.46), (0.50, 0.36)][k % 4]
    K = int(r.integers(16, 26))
    c = r.normal(size=(K, 3))
    c /= np.linalg.norm(c, axis=1)[:, None]
    c[:, 2] = np.abs(c[:, 2]) * 0.9 - 0.15
    c *= r.uniform(0.45, 0.72, K)[:, None]
    rk = r.uniform(0.26, 0.46, K)
    b = d @ c.T
    q = b * b - (c * c).sum(1) + rk**2
    h = np.where(q > 0, b + np.sqrt(np.maximum(q, 0)), 0).max(1)
    h = np.maximum(h, 0.42)

    def lattice(P, f_, g_):
        t = np.random.default_rng(g_).normal(size=(24, 24, 24)).astype(np.float32)
        X = P * f_ + 40
        i = np.floor(X).astype(int)
        u = X - i
        u = u * u * (3 - 2 * u)
        o = 0
        for a in (0, 1):
            for e in (0, 1):
                for m in (0, 1):
                    o = o + t[(i[:, 0] + a) % 24, (i[:, 1] + e) % 24, (i[:, 2] + m) % 24] * (u[:, 0] if a else 1 - u[:, 0]) * (
                        u[:, 1] if e else 1 - u[:, 1]
                    ) * (u[:, 2] if m else 1 - u[:, 2])
        return o

    fine = lattice(d, 9, k) * 0.055 + lattice(d, 21, k + 9) * 0.045
    h = h + fine
    V = d * h[:, None] * np.float32((ex, ex, ez))
    low = V[:, 2] < -0.10 * ez
    V[low, 2] = -0.10 * ez + (V[low, 2] + 0.10 * ez) * 0.25
    V[:, 2] += 1 - V[:, 2].max()
    me.vertices.foreach_set("co", V.ravel().astype(np.float32))
    me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    hollow = np.clip((h - np.median(h)) / 0.16, -1, 1)
    l_ = np.clip(0.62 + 0.34 * hollow + fine * 2.6, 0.10, 1.35) * np.clip(0.35 + 0.75 * (V[:, 2] - V[:, 2].min()) / (1 - V[:, 2].min()), 0.3, 1)
    co = me.color_attributes.new("tint", "FLOAT_COLOR", "POINT")
    co.data.foreach_set("color", np.stack([l_, l_, l_, np.ones(n)], 1).astype(np.float32).ravel())
    me.update()
    o = bpy.data.objects.new("crown", me)
    sc.collection.objects.link(o)
    return o


def crown_material(q_):
    m = bpy.data.materials.new("canopy")
    m.use_nodes = True
    nt = m.node_tree
    L2 = nt.links.new
    b = nt.nodes["Principled BSDF"]
    b.inputs["Roughness"].default_value = 0.62
    b.inputs["Specular IOR Level"].default_value = 0.25
    oi = nd(nt, "ShaderNodeObjectInfo")
    ra = nd(nt, "ShaderNodeValToRGB")
    e = ra.color_ramp
    T = q_.get(
        "tints",
        [
            [0.0, 0.014, 0.034, 0.010],
            [0.30, 0.026, 0.060, 0.014],
            [0.55, 0.050, 0.105, 0.018],
            [0.80, 0.080, 0.145, 0.020],
            [0.88, 0.060, 0.070, 0.022],
            [0.95, 0.072, 0.070, 0.028],
            [1.0, 0.098, 0.096, 0.060],
        ],
    )
    while len(e.elements) < len(T):
        e.elements.new(0.5)
    for el_, t_ in zip(e.elements, T):
        el_.position = t_[0]
    for el_, t_ in zip(e.elements, T):
        el_.color = (*t_[1:], 1)
    L2(oi.outputs["Random"], ra.inputs[0])
    vc = nd(nt, "ShaderNodeVertexColor")
    vc.layer_name = "tint"
    mx = nd(nt, "ShaderNodeMixRGB")
    mx.blend_type = "MULTIPLY"
    mx.inputs[0].default_value = 1.0
    L2(ra.outputs[0], mx.inputs[1])
    L2(vc.outputs[0], mx.inputs[2])
    L2(mx.outputs[0], b.inputs["Base Color"])
    return m


PROTOS = []


def prototypes(q_={}):
    """[(kind, object, weight)]: 1 = palm trees, 0 = trees and bushes, 2 = rocks; built only once"""
    if PROTOS:
        return PROTOS
    mt_ = bpy.data.materials.new("foliage")
    mt_.use_nodes = True
    nt = mt_.node_tree
    ba_ = nt.nodes["Principled BSDF"]
    ba_.inputs["Roughness"].default_value = 0.42
    cat = nd(nt, "ShaderNodeVertexColor")
    cat.layer_name = "tint"
    nt.links.new(cat.outputs[0], ba_.inputs["Base Color"])
    tl = nd(nt, "ShaderNodeBsdfTranslucent")
    nt.links.new(cat.outputs[0], tl.inputs["Color"])
    ms_ = nd(nt, "ShaderNodeMixShader")
    ms_.inputs[0].default_value = 0.28
    nt.links.new(ba_.outputs[0], ms_.inputs[1])
    nt.links.new(tl.outputs[0], ms_.inputs[2])
    nt.links.new(ms_.outputs[0], next(n_ for n_ in nt.nodes if n_.type == "OUTPUT_MATERIAL").inputs["Surface"])
    vary(mt_)
    DP = MODELS + "palms/"
    if q_.get("palms", "models") == "models" and os.path.exists(DP + "palm_straight.obj"):  # real coconut palm models (CC0): textured fronds with transparency
        mp2 = bpy.data.materials.new("palm_tree")
        mp2.use_nodes = True
        mp2.use_transparent_shadow = False
        nt = mp2.node_tree
        L2 = nt.links.new
        bp_ = nt.nodes["Principled BSDF"]
        bp_.inputs["Roughness"].default_value = 0.5
        td = nd(nt, "ShaderNodeTexImage")
        td.image = bpy.data.images.load(DP + "diffuse.tga")
        tn = nd(nt, "ShaderNodeTexImage")
        tn.image = bpy.data.images.load(DP + "normal.tga")
        tn.image.colorspace_settings.name = "Non-Color"
        tt = nd(nt, "ShaderNodeTexImage")
        tt.image = bpy.data.images.load(DP + "translucency.tga")
        hp_ = nd(nt, "ShaderNodeHueSaturation")
        hp_.inputs["Saturation"].default_value = q_.get("palm_saturation", 1.25)
        vt_ = nd(nt, "ShaderNodeMixRGB")
        vt_.blend_type = "MULTIPLY"
        vt_.inputs[0].default_value = 1.0
        vt_.inputs[2].default_value = (*q_.get("palm_tint", [0.72, 1.0, 0.45]), 1)
        L2(td.outputs[0], vt_.inputs[1])
        L2(vt_.outputs[0], hp_.inputs["Color"])
        oi = nd(nt, "ShaderNodeObjectInfo")
        L2(M(nt, "MULTIPLY", M(nt, "MULTIPLY_ADD", oi.outputs["Random"], 0.5, 0.75), q_.get("palm_value", 3.4)), hp_.inputs["Value"])
        L2(M(nt, "MULTIPLY_ADD", M(nt, "FRACT", M(nt, "MULTIPLY", oi.outputs["Random"], 5.3)), 0.06, 0.47), hp_.inputs["Hue"])
        L2(hp_.outputs[0], bp_.inputs["Base Color"])
        nm_ = nd(nt, "ShaderNodeNormalMap")
        L2(tn.outputs[0], nm_.inputs["Color"])
        L2(nm_.outputs[0], bp_.inputs["Normal"])
        tl2 = nd(nt, "ShaderNodeBsdfTranslucent")
        mxt = nd(nt, "ShaderNodeMixRGB")
        mxt.blend_type = "MULTIPLY"
        mxt.inputs[0].default_value = 1.0
        L2(hp_.outputs[0], mxt.inputs[1])
        L2(tt.outputs[0], mxt.inputs[2])
        L2(mxt.outputs[0], tl2.inputs["Color"])
        tr2 = nd(nt, "ShaderNodeBsdfTransparent")
        m1_ = nd(nt, "ShaderNodeMixShader")
        m1_.inputs[0].default_value = 0.3
        L2(bp_.outputs[0], m1_.inputs[1])
        L2(tl2.outputs[0], m1_.inputs[2])
        m2_ = nd(nt, "ShaderNodeMixShader")
        L2(td.outputs["Alpha"], m2_.inputs[0])
        L2(tr2.outputs[0], m2_.inputs[1])
        L2(m1_.outputs[0], m2_.inputs[2])
        L2(m2_.outputs[0], next(n_ for n_ in nt.nodes if n_.type == "OUTPUT_MATERIAL").inputs["Surface"])
        for nom_, weight in (("palm_straight", 30), ("palm_bend", 30), ("palm_dual", 15), ("palm_dual_bend", 15), ("palm_trio", 10)):
            bpy.ops.wm.obj_import(filepath=DP + nom_ + ".obj")
            o_ = bpy.context.selected_objects[0]
            me_ = o_.data
            me_.transform(o_.matrix_world)
            o_.matrix_world = Matrix.Identity(4)
            Vp = np.array([v_.co[:] for v_ in me_.vertices])
            z0_ = Vp[:, 2].min()
            hh2 = Vp[:, 2].max() - z0_
            bs_ = Vp[Vp[:, 2] < z0_ + 0.02 * hh2]
            me_.transform(Matrix.Scale(1 / hh2, 4) @ Matrix.Translation((-bs_[:, 0].mean(), -bs_[:, 1].mean(), -z0_)))
            me_.materials.clear()
            me_.materials.append(mp2)
            me_.polygons.foreach_set("use_smooth", np.ones(len(me_.polygons), bool))
            PROTOS.append((1, o_, weight))
            for kv, (ex, ez, mir) in enumerate(((0.82, 1.22, -1), (1.25, 0.86, 1))):  # variants: slender and mirrored, stocky with a wide crown
                o2 = o_.copy()
                o2.data = me_.copy()
                sc.collection.objects.link(o2)
                Vq = np.empty(len(o2.data.vertices) * 3, np.float32)
                o2.data.vertices.foreach_get("co", Vq)
                Vq = Vq.reshape(-1, 3)
                hz_ = np.clip((Vq[:, 2] - 0.55) / 0.45, 0, 1)[:, None]
                Vq[:, :2] *= (1 + (ex - 1) * hz_) * np.float32((mir, 1))
                Vq[:, 2] = Vq[:, 2] ** (1.08 if ez > 1 else 0.94)
                o2.data.vertices.foreach_set("co", Vq.ravel())
                if mir < 0:
                    o2.data.flip_normals()
                o2.data.update()
                PROTOS.append((1, o2, weight * 0.6))
    else:
        for k_ in range(4):
            o_ = palm_tree(np.random.default_rng(k_))
            o_.data.materials.append(mt_)
            PROTOS.append((1, o_, 25))
    for k_ in range(3 if q_.get("bushes", 1) else 0):
        o_ = bush(np.random.default_rng(20 + k_))
        o_.data.materials.append(mt_)
        PROTOS.append((0, o_, 12))
    if q_.get("canopy"):
        mc_ = crown_material(q_)
        for k_ in range(8):
            o_ = crown(k_)
            o_.data.materials.append(mc_)
            PROTOS.append((0, o_, 12))
    for nom_ in q_.get("tree_models", ["island_tree_01", "island_tree_02", "island_tree_03"]):
        if os.path.exists(MODELS + nom_ + "/" + nom_ + ".gltf"):
            PROTOS.append((0, model(nom_), 22))
    for nom_ in q_.get("rock_models", ["coast_rocks_01", "coast_rocks_03", "coast_land_rocks_03", "boulder_01", "rock_moss_set_01", "namaqualand_boulder_03"]):
        if os.path.exists(MODELS + nom_ + "/" + nom_ + ".gltf"):
            PROTOS.append((2, model(nom_, False), 10))
    return PROTOS


def plant(P, rg, q_={}):
    """P: rows x, y, z, size (km), kind. Scatters the instances."""
    pr = prototypes(q_)
    draw = rg.random(len(P))
    ntot = 0
    for kind in (0, 1, 2):
        Lg = [(o_, p_) for g_, o_, p_ in pr if g_ == kind]
        if not Lg:
            continue
        cs = np.cumsum([p_ for _, p_ in Lg])
        ki = np.searchsorted(cs / cs[-1], draw)
        for k2, (ob_, _) in enumerate(Lg):
            Aq = P[(P[:, 4] == kind) & (ki == k2)]
            n_ = len(Aq)
            if not n_:
                continue
            if ob_.parent is not None:
                o2 = ob_.copy()
                sc.collection.objects.link(o2)
                ob_ = o2  # a prototype already scattered elsewhere: take a linked copy (same mesh)
            t_ = Aq[:, 3]
            ro = rg.uniform(0, 6.283, n_)
            R_ = t_ * 0.8774  # equilateral triangle of area t²: the instance takes the size t
            Vt = (
                np.stack([np.stack([Aq[:, 0] + R_ * np.cos(ro + k_ * 2.0944), Aq[:, 1] + R_ * np.sin(ro + k_ * 2.0944), Aq[:, 2]], -1) for k_ in range(3)], 1)
                .reshape(-1, 3)
                .astype(np.float32)
            )
            mp_ = bpy.data.meshes.new("scatter")
            mp_.vertices.add(3 * n_)
            mp_.vertices.foreach_set("co", Vt.ravel())
            mp_.loops.add(3 * n_)
            mp_.loops.foreach_set("vertex_index", np.arange(3 * n_, dtype=np.int32))
            mp_.polygons.add(n_)
            mp_.polygons.foreach_set("loop_start", np.arange(0, 3 * n_, 3, dtype=np.int32))
            mp_.update()
            ob_.cycles.use_camera_cull = True
            op_ = bpy.data.objects.new("scatter", mp_)
            sc.collection.objects.link(op_)
            ob_.parent = op_
            op_.instance_type = "FACES"
            op_.use_instance_faces_scale = True
            op_.instance_faces_scale = 1.0
            op_.show_instancer_for_render = False
            op_.show_instancer_for_viewport = False
            ntot += n_
    for g_, o_, p_ in pr:
        if o_.parent is None:
            o_.hide_render = True
    print("planted", ntot, flush=True)


# ---- inserts: built islands set on the lake, with their forest (trees as real volumes), their shallows and, on the volcano, its bright flows
# S["inserts"] = [{"folder": a path, or a folder under data/, "pos": [x, y] km of the centre, "scale": 1., "level": km, "mesh": 2, "trees": share kept 0-1, "lava": {"strength": …, "advance": [[frame, 0-1], …]}, "value": 1.}]
RP = []
RPH = None
for q_ in S.get("inserts", []):
    DR = found(q_["folder"]) + "/"
    Zn = np.load(DR + "islands.npz")
    hr = Zn["h"]
    ec = q_.get("scale", 1.0)
    pr_ = float(Zn["step"]) / 1000 * ec
    km_ = q_.get("mesh", 2)
    pxr, pyr = q_["pos"]
    zr = q_.get("level", 0.0)
    Wr, Hr = hr.shape[1] * pr_, hr.shape[0] * pr_
    xr0, yr1 = pxr - Wr / 2, pyr + Hr / 2
    orp = grid("islands", (zr + hr[::km_, ::km_] / 1000 * ec).astype(np.float32), xr0 + pr_ / 2, yr1 - pr_ / 2, pr_ * km_)
    mr_ = bpy.data.materials.new("islands")
    mr_.use_nodes = True
    nt = mr_.node_tree
    L = nt.links.new
    br = nt.nodes["Principled BSDF"]
    br.inputs["Roughness"].default_value = 0.9
    br.inputs["Specular IOR Level"].default_value = S.get("specular", 0.08)
    gr_ = nd(nt, "ShaderNodeNewGeometry")
    mpr = nd(nt, "ShaderNodeMapping")
    mpr.inputs["Scale"].default_value = (1 / Wr, 1 / Hr, 0)
    mpr.inputs["Location"].default_value = (-xr0 / Wr, -(yr1 - Hr) / Hr, 0)
    L(gr_.outputs["Position"], mpr.inputs[0])
    ic = nd(nt, "ShaderNodeTexImage")
    ic.image = bpy.data.images.load(DR + "colour.jpg")
    ic.interpolation = "Cubic"
    ic.extension = "EXTEND"
    L(mpr.outputs[0], ic.inputs[0])
    hv_ = nd(nt, "ShaderNodeHueSaturation")
    hv_.inputs["Value"].default_value = q_.get("value", 1.0)
    hv_.inputs["Saturation"].default_value = q_.get("saturation", 1.0)
    L(ic.outputs[0], hv_.inputs["Color"])
    L(hv_.outputs[0], br.inputs["Base Color"])
    nb_ = nd(nt, "ShaderNodeTexNoise")
    nb_.inputs["Scale"].default_value = 260 / ec
    nb_.inputs["Detail"].default_value = 8
    nb_.inputs["Roughness"].default_value = 0.7
    L(gr_.outputs["Position"], nb_.inputs["Vector"])
    bb_ = nd(nt, "ShaderNodeBump")
    bb_.inputs["Strength"].default_value = 0.5
    bb_.inputs["Distance"].default_value = 0.004 * ec
    L(nb_.outputs[0], bb_.inputs["Height"])
    nrm_ = bb_.outputs[0]
    cb_ = hv_.outputs[0]
    if os.path.exists(DR + "zones.png"):  # grain: real materials in relief by zone (beach sand, rock of the volcano and of the cliffs, gravel everywhere)
        iz = nd(nt, "ShaderNodeTexImage")
        iz.image = bpy.data.images.load(DR + "zones.png")
        iz.image.colorspace_settings.name = "Non-Color"
        iz.interpolation = "Cubic"
        iz.extension = "EXTEND"
        L(mpr.outputs[0], iz.inputs[0])
        sz_ = nd(nt, "ShaderNodeSeparateColor")
        L(iz.outputs[0], sz_.inputs[0])
        MAT_ = DATA + "materials/"
        for nom_, tile, mask, fo_, rel, gain_ in (
            ("coast_sand_01", 0.045, sz_.outputs[0], 0.5, 0.9, 2.6),
            ("aerial_rocks_04", 0.16, sz_.outputs[1], 0.7, 1.6, 4.2),
            ("dark_rock_02", 0.035, sz_.outputs[1], 0.45, 1.3, 5.5),
            ("gravelly_sand", 0.014, None, 0.3, 0.6, 2.6),
        ):
            mq = nd(nt, "ShaderNodeMapping")
            mq.inputs["Scale"].default_value = (1 / (tile * ec), 1 / (tile * ec), 1)
            mq.inputs["Rotation"].default_value = (0, 0, tile * 31)
            L(gr_.outputs["Position"], mq.inputs[0])
            tq = nd(nt, "ShaderNodeTexImage")
            tq.image = bpy.data.images.load(MAT_ + nom_ + "/colour.jpg", check_existing=True)
            L(mq.outputs[0], tq.inputs[0])
            bw_ = nd(nt, "ShaderNodeRGBToBW")
            L(tq.outputs[0], bw_.inputs[0])
            fac = M(nt, "MULTIPLY", mask, fo_) if mask is not None else fo_
            mm2 = nd(nt, "ShaderNodeMixRGB")
            mm2.blend_type = "MULTIPLY"
            L(cb_, mm2.inputs[1])
            L(M(nt, "MINIMUM", M(nt, "MULTIPLY", bw_.outputs[0], gain_), 1.6), mm2.inputs[2])
            if mask is not None:
                L(fac, mm2.inputs[0])
            else:
                mm2.inputs[0].default_value = fac
            cb_ = mm2.outputs[0]
            th_ = nd(nt, "ShaderNodeTexImage")
            th_.image = bpy.data.images.load(MAT_ + nom_ + "/height.jpg", check_existing=True)
            th_.image.colorspace_settings.name = "Non-Color"
            L(mq.outputs[0], th_.inputs[0])
            b2_ = nd(nt, "ShaderNodeBump")
            b2_.inputs["Distance"].default_value = tile * ec * 0.06
            if mask is not None:
                L(M(nt, "MULTIPLY", mask, rel), b2_.inputs["Strength"])
            else:
                b2_.inputs["Strength"].default_value = rel
            L(th_.outputs[0], b2_.inputs["Height"])
            L(nrm_, b2_.inputs["Normal"])
            nrm_ = b2_.outputs[0]
        L(cb_, br.inputs["Base Color"])
    L(nrm_, br.inputs["Normal"])
    avr = None
    if q_.get("lava"):
        il_ = nd(nt, "ShaderNodeTexImage")
        il_.image = bpy.data.images.load(DR + "lava.jpg")
        il_.image.colorspace_settings.name = "Non-Color"
        il_.interpolation = "Cubic"
        il_.extension = "EXTEND"
        L(mpr.outputs[0], il_.inputs[0])
        sp_ = nd(nt, "ShaderNodeSeparateColor")
        L(il_.outputs[0], sp_.inputs[0])
        avr = nd(nt, "ShaderNodeValue")
        avr.outputs[0].default_value = 0.0
        nl_ = nd(nt, "ShaderNodeTexNoise")
        nl_.inputs["Scale"].default_value = 90 / ec
        nl_.inputs["Detail"].default_value = 6
        nl_.inputs["Distortion"].default_value = 1.2
        L(gr_.outputs["Position"], nl_.inputs["Vector"])
        reached = M(nt, "LESS_THAN", M(nt, "ADD", sp_.outputs[1], M(nt, "MULTIPLY", M(nt, "SUBTRACT", nl_.outputs[0], 0.5), 0.06)), avr.outputs[0])
        ch_ = M(nt, "MULTIPLY", M(nt, "MULTIPLY", sp_.outputs[0], reached), M(nt, "MULTIPLY_ADD", nl_.outputs[0], 0.9, 0.45))
        ke_ = nd(nt, "ShaderNodeMapRange")
        ke_.inputs[2].default_value = 1.2
        ke_.inputs[3].default_value = 1000
        ke_.inputs[4].default_value = q_["lava"].get("kelvin", 1900)
        L(ch_, ke_.inputs[0])
        bk_ = nd(nt, "ShaderNodeBlackbody")
        L(ke_.outputs[0], bk_.inputs[0])
        L(bk_.outputs[0], br.inputs["Emission Color"])
        L(M(nt, "MULTIPLY", M(nt, "POWER", ch_, 1.5), q_["lava"].get("strength", 30.0)), br.inputs["Emission Strength"])
        if q_[
            "lava"
        ].get(
            "crust"
        ):  # crust: dark plates drift on the flow, tighter and tighter away from the crater; orange-yellow core, dark red edges (saturated colours: a black body that is too strong turns pink)
            mc_ = nd(nt, "ShaderNodeMapping")
            L(gr_.outputs["Position"], mc_.inputs[0])
            nc_ = nd(nt, "ShaderNodeTexNoise")
            nc_.inputs["Scale"].default_value = 150 / ec
            nc_.inputs["Detail"].default_value = 7
            nc_.inputs["Roughness"].default_value = 0.62
            nc_.inputs["Distortion"].default_value = 2.2
            L(mc_.outputs[0], nc_.inputs["Vector"])
            se_ = M(nt, "MULTIPLY_ADD", sp_.outputs[1], 0.10, 0.42)
            cq = nd(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
            L(M(nt, "SUBTRACT", nc_.outputs[0], se_), cq.inputs[0])
            cq.inputs[1].default_value = -0.03
            cq.inputs[2].default_value = 0.09
            va_ = M(nt, "MULTIPLY", M(nt, "MULTIPLY", sp_.outputs[0], reached), M(nt, "MULTIPLY_ADD", cq.outputs[0], 0.94, 0.06))
            rc_ = nd(nt, "ShaderNodeValToRGB")
            Er = rc_.color_ramp.elements
            Er[0].position = 0.0
            Er[0].color = (0.10, 0.004, 0.0, 1)
            Er[1].position = 1.0
            Er[1].color = (1.0, 0.42, 0.06, 1)
            for p_, c_ in ((0.25, (0.55, 0.025, 0.001, 1)), (0.6, (1.0, 0.13, 0.006, 1))):
                e_ = Er.new(p_)
                e_.color = c_
            L(va_, rc_.inputs[0])
            L(rc_.outputs[0], br.inputs["Emission Color"])
            L(M(nt, "MULTIPLY", M(nt, "POWER", va_, 1.4), q_["lava"].get("strength", 2.0)), br.inputs["Emission Strength"])
    orp.data.materials.append(mr_)
    if q_.get("trees", 1.0):
        AR = np.load(DR + "trees.npy")
        rg = np.random.default_rng(8)
        AR = AR[rg.random(len(AR)) < q_.get("trees", 1.0)]
        t_ = AR[:, 3] / 1000 * ec * np.where(AR[:, 4] == 1, 1.0, 1.15)
        P_ = np.stack([xr0 + Wr / 2 + AR[:, 0] / 1000 * ec, yr1 - Hr / 2 + AR[:, 1] / 1000 * ec, zr + AR[:, 2] / 1000 * ec - t_ * 0.02, t_, AR[:, 4]], 1)
        if os.path.exists(DR + "rocks.npy") and q_.get("rocks", 1.0):
            RO = np.load(DR + "rocks.npy")
            t2 = RO[:, 3] / 1000 * ec
            P_ = np.concatenate(
                [
                    P_,
                    np.stack(
                        [xr0 + Wr / 2 + RO[:, 0] / 1000 * ec, yr1 - Hr / 2 + RO[:, 1] / 1000 * ec, zr + RO[:, 2] / 1000 * ec, t2, np.full(len(RO), 2.0)], 1
                    ),
                ]
            )
        plant(P_, rg, q_)
    for vx_, vy_, cap in q_.get("sailboats", []):  # a white sailboat: hull, mast, mainsail and jib
        L_ = 0.016 * q_.get("sailboat_size", 1.0) * ec
        V = [
            (-0.5, 0, 0),
            (-0.35, -0.14, 0),
            (0.25, -0.15, 0),
            (0.5, 0, 0.02),
            (0.25, 0.15, 0),
            (-0.35, 0.14, 0),
            (-0.5, 0, 0.07),
            (-0.35, -0.15, 0.08),
            (0.25, -0.16, 0.08),
            (0.52, 0, 0.1),
            (0.25, 0.16, 0.08),
            (-0.35, 0.15, 0.08),
        ]
        F = [
            (0, 1, 7),
            (0, 7, 6),
            (1, 2, 8),
            (1, 8, 7),
            (2, 3, 9),
            (2, 9, 8),
            (3, 4, 10),
            (3, 10, 9),
            (4, 5, 11),
            (4, 11, 10),
            (5, 0, 6),
            (5, 6, 11),
            (6, 7, 8),
            (6, 8, 11),
            (8, 9, 10),
            (8, 10, 11),
        ]
        b0 = len(V)
        V += [
            (0.05, 0, 0.08),
            (0.05, 0.012, 0.08),
            (0.05, 0, 1.25),
            (-0.42, 0, 0.14),
            (0.07, 0.0, 0.16),
            (0.07, 0, 1.2),
            (0.09, 0.0, 0.14),
            (0.48, 0, 0.12),
            (0.09, 0, 1.05),
        ]
        F += [(b0, b0 + 1, b0 + 2), (b0 + 3, b0 + 4, b0 + 5), (b0 + 6, b0 + 7, b0 + 8)]
        mv_ = bpy.data.meshes.new("sailboat")
        mv_.from_pydata([(a_ * L_, b_ * L_, c_ * L_) for a_, b_, c_ in V], [], F)
        mv_.update()
        ov = bpy.data.objects.new("sailboat", mv_)
        sc.collection.objects.link(ov)
        ov.location = (vx_, vy_, zr + 0.0004)
        ov.rotation_euler = (math.radians(7), 0, math.radians(cap))
        mvm = bpy.data.materials.new("sailboat")
        mvm.use_nodes = True
        mvm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.9, 0.92, 0.95, 1)
        ov.data.materials.append(mvm)
    RP.append((q_, DR, xr0, yr1, Wr, Hr, avr))
    RPH = (hr, xr0, yr1, pr_, ec, zr)
if S.get("town"):  # {"file": npz}: houses and roadways built from OpenStreetMap, one colour per face
    q_ = np.load(D + S["town"]["file"])
    n_ = q_["n"]
    me = bpy.data.meshes.new("town")
    me.vertices.add(len(q_["v"]))
    me.vertices.foreach_set("co", q_["v"].astype(np.float32).ravel())
    me.loops.add(int(n_.sum()))
    me.loops.foreach_set("vertex_index", np.arange(int(n_.sum()), dtype=np.int32))
    me.polygons.add(len(n_))
    me.polygons.foreach_set("loop_start", np.r_[0, np.cumsum(n_)[:-1]].astype(np.int32))
    me.update(calc_edges=True)
    at = me.color_attributes.new("tint", "FLOAT_COLOR", "CORNER")
    c_ = np.repeat(np.c_[q_["c"], np.ones(len(n_))], n_, 0)
    at.data.foreach_set("color", c_.astype(np.float32).ravel())
    ob = bpy.data.objects.new("town", me)
    sc.collection.objects.link(ob)
    uv = me.uv_layers.new(name="roof")
    uv.data.foreach_set("uv", q_["uv"].astype(np.float32).ravel())
    ag = me.attributes.new("kind", "FLOAT", "FACE")
    ag.data.foreach_set("value", q_["g"].astype(np.float32))
    m = bpy.data.materials.new("town")
    m.use_nodes = True
    nt = m.node_tree
    L2 = nt.links.new
    b = nt.nodes["Principled BSDF"]
    b.inputs["Roughness"].default_value = 0.78
    b.inputs["Specular IOR Level"].default_value = 0.2

    def ma(op, a_, b_=None, c_=None):
        q = nd(nt, "ShaderNodeMath")
        q.operation = op
        for i_, v_ in enumerate((a_, b_, c_)):
            if v_ is None:
                continue
            if isinstance(v_, (int, float)):
                q.inputs[i_].default_value = v_
            else:
                L2(v_, q.inputs[i_])
        return q.outputs[0]

    va = nd(nt, "ShaderNodeVertexColor")
    va.layer_name = "tint"
    ge = nd(nt, "ShaderNodeNewGeometry")
    gn = nd(nt, "ShaderNodeAttribute")
    gn.attribute_name = "kind"
    uu = nd(nt, "ShaderNodeUVMap")
    uu.uv_map = "roof"
    se = nd(nt, "ShaderNodeSeparateXYZ")
    L2(uu.outputs[0], se.inputs[0])
    roof = ma("GREATER_THAN", gn.outputs["Fac"], 0.5)
    sheet_metal = ma("GREATER_THAN", gn.outputs["Fac"], 1.5)

    def br(ve, ec, de=6.0, di=0.0):
        q = nd(nt, "ShaderNodeTexNoise")
        q.inputs["Scale"].default_value = ec
        q.inputs["Detail"].default_value = de
        q.inputs["Distortion"].default_value = di
        L2(ve, q.inputs["Vector"])
        return q.outputs[0]

    def stretch(x, y):
        q = nd(nt, "ShaderNodeVectorMath")
        q.operation = "MULTIPLY"
        q.inputs[1].default_value = (x, y, 1.0)
        L2(uu.outputs[0], q.inputs[0])
        return q.outputs[0]

    ta = br(ge.outputs["Position"], 90.0)
    co_ = br(stretch(1.6, 0.12), 1.0, 5.0)
    tu = br(stretch(4.2, 2.8), 1.0, 2.0)  # large stains, streaks down the slope, mismatched tiles
    f = ma(
        "MULTIPLY",
        ma("MULTIPLY", ma("MULTIPLY_ADD", ta, 1.5, 0.28), ma("MULTIPLY_ADD", co_, 1.3, 0.38)),
        ma("MULTIPLY_ADD", ma("MULTIPLY", ma("SUBTRACT", tu, 0.5), ma("SUBTRACT", 1.0, ma("MULTIPLY", sheet_metal, 0.8))), 2.2, 1.0),
    )
    f = ma(
        "MULTIPLY", f, ma("MULTIPLY_ADD", ma("LESS_THAN", ma("FRACT", ma("DIVIDE", se.outputs[1], 2.4)), 0.05), ma("MULTIPLY", sheet_metal, -0.35), 1.0)
    )  # overlap of the metal sheets
    fm = nd(nt, "ShaderNodeMix")
    fm.data_type = "FLOAT"
    L2(roof, fm.inputs[0])
    L2(ma("MULTIPLY_ADD", ta, 1.1, 0.45), fm.inputs[2])
    L2(f, fm.inputs[3])
    mu = nd(nt, "ShaderNodeVectorMath")
    mu.operation = "SCALE"
    L2(va.outputs[0], mu.inputs[0])
    L2(fm.outputs[0], mu.inputs["Scale"])
    L2(mu.outputs[0], b.inputs["Base Color"])
    on = ma("MULTIPLY", ma("ABSOLUTE", ma("SINE", ma("MULTIPLY", se.outputs[0], math.pi / 0.26))), roof)
    bo = nd(nt, "ShaderNodeBump")
    bo.inputs["Strength"].default_value = 0.9
    bo.inputs["Distance"].default_value = 0.00009
    L2(on, bo.inputs["Height"])
    L2(bo.outputs[0], b.inputs["Normal"])
    me.materials.append(m)  # waves of the tiles and of the metal sheets, every 26 cm
if S.get(
    "vegetation"
):  # {"share": 0-1}: the same trees on the real terrain, where the satellite image is green (file trees.npy of the data folder: x, y in km, size in m, kind)
    AV_ = np.load(D + "trees.npy")
    rg = np.random.default_rng(5)
    AV_ = AV_[rg.random(len(AV_)) < S["vegetation"].get("share", 1.0)]
    t_ = AV_[:, 2] / 1000 * S["vegetation"].get("size", 1.0)
    plant(
        np.stack(
            [AV_[:, 0], AV_[:, 1], np.array([alt(float(a_), float(b_)) for a_, b_ in AV_[:, :2]]) - t_ * S["vegetation"].get("sink", 0.03), t_, AV_[:, 3]], 1
        ),
        rg,
        S["vegetation"],
    )
# ---- volcanic bombs: glowing blocks thrown from the crater in bursts, falling back along a bell curve (computed trajectories, nothing random from one frame to the next)
# S["bombs"] = {"centre": [x, y, z] km, "bursts": [frames], "count": per burst, "speed": [min, max] km/s, "size": [min, max] km, "spread": degrees}; they fall back on the first insert when there is one, else on the terrain
BB = None
if S.get("bombs"):
    Bq = S["bombs"]
    rb = np.random.default_rng(Bq.get("seed", 4))
    L_ = []
    for is_, fs_ in enumerate(Bq["bursts"]):
        n_ = int(Bq.get("count", 30) * (Bq.get("first", 1.0) if is_ == 0 else 1.0))
        v_ = rb.uniform(*Bq.get("speed", [0.03, 0.07]), n_) * rb.uniform(0.8, 1.2)
        th = np.radians(rb.uniform(0, Bq.get("spread", 28), n_))
        ph = rb.uniform(0, 6.283, n_)
        L_.append(
            np.stack(
                [
                    np.full(n_, fs_) + rb.uniform(0, 7, n_),
                    v_ * np.sin(th) * np.cos(ph),
                    v_ * np.sin(th) * np.sin(ph),
                    v_ * np.cos(th),
                    rb.uniform(*Bq.get("size", [0.006, 0.014]), n_),
                    rb.uniform(0, 6.28, n_),
                ],
                1,
            )
        )
    BT = np.concatenate(L_)
    nb = len(BT)

    def rock(name, hot):
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.5)
        me = bpy.data.meshes.new(name)
        bm.to_mesh(me)
        bm.free()
        V = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", V)
        V = V.reshape(-1, 3)
        d_ = rb.normal(size=(3, 3))
        V *= (1 + 0.3 * np.tanh(V @ d_[0] * 3) + 0.18 * np.sin(7 * V @ d_[1]) + 0.1 * np.sin(15 * V @ d_[2]))[:, None]
        me.vertices.foreach_set("co", V.ravel())
        me.update()
        o_ = bpy.data.objects.new(name, me)
        sc.collection.objects.link(o_)
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        b = m.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = (0.02, 0.015, 0.012, 1)
        b.inputs["Roughness"].default_value = 0.9
        nt = m.node_tree
        n1 = nd(nt, "ShaderNodeTexNoise")
        n1.inputs["Scale"].default_value = 6.0
        tc = nd(nt, "ShaderNodeTexCoord")
        nt.links.new(tc.outputs["Object"], n1.inputs["Vector"])
        bb = nd(nt, "ShaderNodeBlackbody")
        nt.links.new(M(nt, "MULTIPLY_ADD", n1.outputs[0], 900 if hot else 300, 1050 if hot else 800), bb.inputs[0])
        b.inputs["Emission Color"].default_value = (1.0, 0.16, 0.012, 1) if hot else (0.7, 0.04, 0.002, 1)
        nt.links.new(M(nt, "MULTIPLY", M(nt, "POWER", n1.outputs[0], 2.0), Bq.get("strength", 60.0) if hot else 1.0), b.inputs["Emission Strength"])
        o_.data.materials.append(m)
        return o_

    def bomb_scatter(name, ob_):
        mp_ = bpy.data.meshes.new(name)
        mp_.vertices.add(3 * nb)
        mp_.loops.add(3 * nb)
        mp_.loops.foreach_set("vertex_index", np.arange(3 * nb, dtype=np.int32))
        mp_.polygons.add(nb)
        mp_.polygons.foreach_set("loop_start", np.arange(0, 3 * nb, 3, dtype=np.int32))
        mp_.update()
        op_ = bpy.data.objects.new(name, mp_)
        sc.collection.objects.link(op_)
        ob_.parent = op_
        op_.instance_type = "FACES"
        op_.use_instance_faces_scale = True
        op_.show_instancer_for_render = False
        return mp_

    BB = (BT, bomb_scatter("hot_bombs", rock("hot_bomb", True)), bomb_scatter("warm_bombs", rock("warm_bomb", False)))


def bombs(n_):
    if BB is None:
        return
    BT, mc, mt = BB
    c0 = np.array(S["bombs"]["centre"], float)
    t = (n_ - BT[:, 0]) / 30.0
    p = c0[None] + BT[:, 1:4] * t[:, None]
    p[:, 2] -= 0.5 * 0.0098 * t * t
    ground = (
        np.array([alt(float(a_), float(b_)) for a_, b_ in p[:, :2]])
        if RPH is None
        else (
            lambda hr, xr0, yr1, pr_, ec, zr: (
                zr
                + np.maximum(
                    hr[np.clip(((yr1 - p[:, 1]) / pr_).astype(int), 0, hr.shape[0] - 1), np.clip(((p[:, 0] - xr0) / pr_).astype(int), 0, hr.shape[1] - 1)], 0
                )
                / 1000
                * ec
            )
        )(*RPH)
    )
    flying = (t > 0) & (p[:, 2] > ground - 0.002)
    hot = flying & (t < S["bombs"].get("cools", 3.5))
    for me_, ok in ((mc, hot), (mt, flying & ~hot)):
        R_ = np.where(ok, BT[:, 4] * 0.8774, 1e-6)
        q = np.where(ok[:, None], p, np.float32([0, 0, -5]))
        ro = BT[:, 5] + t * 3.0
        V = (
            np.stack(
                [
                    np.stack([q[:, 0] + R_ * np.cos(ro + k_ * 2.0944), q[:, 1] + R_ * np.sin(ro + k_ * 2.0944), q[:, 2] + R_ * 0.6 * np.sin(ro * 1.7 + k_)], -1)
                    for k_ in range(3)
                ],
                1,
            )
            .reshape(-1, 3)
            .astype(np.float32)
        )
        me_.vertices.foreach_set("co", V.ravel())
        me_.update()


# ---- water (lake, sea): S["water"] = level in km, or {"level": km, "colour": [r, g, b], "shore": [r, g, b], "wind": azimuth in degrees, "chop": strength, "calm": 0-1}
WATER = None
if "water" in S:
    E_ = S["water"] if isinstance(S["water"], dict) else {"level": S["water"]}
    zl = E_["level"] * EX
    bpy.ops.mesh.primitive_plane_add(size=1, location=((X0 + X1) / 2, (Y0 + Y1) / 2, zl))
    e = bpy.context.object
    e.scale = (
        (X1 - X0) * S["water"].get("extent", 8) if isinstance(S["water"], dict) else (X1 - X0) * 8,
        (Y1 - Y0) * (S["water"].get("extent", 8) if isinstance(S["water"], dict) else 8),
        1,
    )
    me_ = bpy.data.materials.new("water")
    me_.use_nodes = True
    nt = me_.node_tree
    L = nt.links.new
    b_ = nt.nodes["Principled BSDF"]
    b_.inputs["IOR"].default_value = 1.333
    g_ = nd(nt, "ShaderNodeNewGeometry")
    # nearness of the shore, taken from the terrain: 0 at the edge, 1 offshore (clearer and greener water near the beaches)
    q = 1024
    hh_ = h[:: max(1, h.shape[0] // q), :: max(1, h.shape[1] // q)]
    mk = (hh_ <= zl + 0.0006).astype(np.float32)

    def blur(a, r):
        for ax in (0, 1):
            c = np.cumsum(np.pad(a, [(r + 1, r) if k == ax else (0, 0) for k in (0, 1)], mode="edge"), axis=ax)
            a = (np.take(c, range(2 * r + 1, c.shape[ax]), axis=ax) - np.take(c, range(0, c.shape[ax] - 2 * r - 1), axis=ax)) / (2 * r + 1)
        return a

    rr_ = max(2, int(E_.get("shore_width", 0.5) / ((X1 - X0) / hh_.shape[1])))
    pr = np.clip((blur(blur(mk, rr_), rr_) - 0.5) * 2, 0, 1)
    img = bpy.data.images.new("shore", pr.shape[1], pr.shape[0], alpha=False, float_buffer=True)
    p4 = np.ones(pr.shape + (4,), np.float32)
    p4[..., 0] = pr[::-1]
    p4[..., 1] = pr[::-1]
    p4[..., 2] = pr[::-1]
    img.pixels.foreach_set(p4.ravel())
    img.filepath_raw = OUT + "/_shore.exr"
    img.file_format = "OPEN_EXR"
    img.save()
    img = bpy.data.images.load(OUT + "/_shore.exr")
    img.colorspace_settings.name = "Non-Color"
    mr = nd(nt, "ShaderNodeMapping")
    mr.inputs["Scale"].default_value = (1 / (X1 - X0), 1 / (Y1 - Y0), 0)
    mr.inputs["Location"].default_value = (-X0 / (X1 - X0), -Y0 / (Y1 - Y0), 0)
    L(g_.outputs["Position"], mr.inputs[0])
    ir = nd(nt, "ShaderNodeTexImage")
    ir.image = img
    ir.extension = "EXTEND"
    ir.interpolation = "Cubic"
    L(mr.outputs[0], ir.inputs[0])
    cl = nd(nt, "ShaderNodeMixRGB")
    cl.inputs[1].default_value = (*E_.get("shore", [0.10, 0.13, 0.085]), 1)
    cl.inputs[2].default_value = (*E_.get("colour", [0.016, 0.034, 0.036]), 1)
    pw = nd(nt, "ShaderNodeMath", operation="POWER")
    L(ir.outputs[0], pw.inputs[0])
    pw.inputs[1].default_value = 0.55
    L(pw.outputs[0], cl.inputs[0])
    ce_ = cl.outputs[0]
    for q_, DR, xr0, yr1, Wr, Hr, avr in RP:  # shallows of the inserted islands: the pale bed shows through shallow water, foam edges the beaten coasts
        mf_ = nd(nt, "ShaderNodeMapping")
        mf_.inputs["Scale"].default_value = (1 / Wr, 1 / Hr, 0)
        mf_.inputs["Location"].default_value = (-xr0 / Wr, -(yr1 - Hr) / Hr, 0)
        L(g_.outputs["Position"], mf_.inputs[0])
        if_ = nd(nt, "ShaderNodeTexImage")
        if_.image = bpy.data.images.load(DR + "bed.png")
        if_.interpolation = "Cubic"
        if_.extension = "CLIP"
        L(mf_.outputs[0], if_.inputs[0])
        mxf = nd(nt, "ShaderNodeMixRGB")
        L(if_.outputs["Alpha"], mxf.inputs[0])
        L(ce_, mxf.inputs[1])
        L(if_.outputs["Color"], mxf.inputs[2])
        ce_ = mxf.outputs[0]
    if E_.get("whitecaps"):  # small scattered white crests, stretched across the wind
        mm_ = nd(nt, "ShaderNodeMapping")
        mm_.inputs["Rotation"].default_value = (0, 0, math.radians(E_.get("wind", 70)))
        mm_.inputs["Scale"].default_value = (1, 0.3, 1)
        L(g_.outputs["Position"], mm_.inputs[0])
        n1_ = nd(nt, "ShaderNodeTexNoise")
        n1_.inputs["Scale"].default_value = E_.get("whitecap_size", 95.0)
        n1_.inputs["Detail"].default_value = 3
        n1_.inputs["Distortion"].default_value = 0.8
        L(mm_.outputs[0], n1_.inputs["Vector"])
        n2_ = nd(nt, "ShaderNodeTexNoise")
        n2_.inputs["Scale"].default_value = 2.2
        n2_.inputs["Detail"].default_value = 3
        L(g_.outputs["Position"], n2_.inputs["Vector"])
        q1 = nd(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        q1.inputs[1].default_value = 0.705
        q1.inputs[2].default_value = 0.74
        L(n1_.outputs[0], q1.inputs[0])
        q2 = nd(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        q2.inputs[1].default_value = 0.45
        q2.inputs[2].default_value = 0.7
        L(n2_.outputs[0], q2.inputs[0])
        qm = M(nt, "MULTIPLY", M(nt, "MULTIPLY", q1.outputs[0], q2.outputs[0]), E_["whitecaps"])
        mxm = nd(nt, "ShaderNodeMixRGB")
        mxm.inputs[2].default_value = (0.85, 0.9, 0.9, 1)
        L(qm, mxm.inputs[0])
        L(ce_, mxm.inputs[1])
        ce_ = mxm.outputs[0]
    L(ce_, b_.inputs["Base Color"])
    # waves: long swell, chop, fine ripples, stretched across the wind; calm patches (less chop, more mirror) drift
    va = math.radians(E_.get("wind", 70))
    mo = nd(nt, "ShaderNodeMapping")
    mo.inputs["Rotation"].default_value = (0, 0, va)
    L(g_.outputs["Position"], mo.inputs[0])
    calm = nd(nt, "ShaderNodeTexNoise")
    calm.inputs["Scale"].default_value = E_.get("plates", 0.55)
    calm.inputs["Detail"].default_value = 4
    calm.inputs["Distortion"].default_value = 1.6
    L(mo.outputs[0], calm.inputs["Vector"])
    cm = nd(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    cm.inputs[1].default_value = 0.38
    cm.inputs[2].default_value = 0.62
    cm.inputs[3].default_value = 1 - E_.get("calm", 0.75)
    cm.inputs[4].default_value = 1.0
    L(calm.outputs[0], cm.inputs[0])
    nrm = None
    WATER = []
    for sc_, st, et, di in (
        (1.6, 0.10, (1, 0.45, 1), 0.004),
        (22.0, 0.30, (1, 0.42, 1), 0.0016),
        (210.0, 0.55, (1, 0.55, 1), 0.0005),
        (1300.0, 0.35, (1, 0.8, 1), 0.00012),
    ):
        mp_ = nd(nt, "ShaderNodeMapping")
        mp_.inputs["Scale"].default_value = et
        L(mo.outputs[0], mp_.inputs[0])
        nw = nd(nt, "ShaderNodeTexNoise")
        nw.noise_dimensions = "4D"
        nw.inputs["Scale"].default_value = sc_
        nw.inputs["Detail"].default_value = 3
        nw.inputs["Roughness"].default_value = 0.55
        L(mp_.outputs[0], nw.inputs["Vector"])
        WATER.append((nw, mp_, sc_))
        fo_ = nd(nt, "ShaderNodeMath", operation="MULTIPLY")
        fo_.inputs[1].default_value = st * E_.get("chop", 1.0)
        L(cm.outputs[0], fo_.inputs[0])
        bw = nd(nt, "ShaderNodeBump")
        bw.inputs["Distance"].default_value = di
        L(fo_.outputs[0], bw.inputs["Strength"])
        L(nw.outputs[0], bw.inputs["Height"])
        if nrm is not None:
            L(nrm, bw.inputs["Normal"])
        nrm = bw.outputs[0]
    L(nrm, b_.inputs["Normal"])
    ro = nd(nt, "ShaderNodeMapRange")
    ro.inputs[1].default_value = 0
    ro.inputs[2].default_value = 1
    ro.inputs[3].default_value = 0.015
    ro.inputs[4].default_value = E_.get("roughness", 0.07)
    L(cm.outputs[0], ro.inputs[0])
    rs_ = ro.outputs[0]
    if E_.get(
        "cox"
    ):  # wind (m/s): seen from afar the surface is not a mirror; the spread of the wave slopes (Cox & Munk 1954: variance = 0.003 + 0.00512 x wind) becomes roughness when the waves are finer than the pixel
        cd_ = nd(nt, "ShaderNodeCameraData")
        dm_ = nd(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        L(cd_.outputs["View Distance"], dm_.inputs[0])
        dm_.inputs[1].default_value = E_.get("cox_near", 0.15)
        dm_.inputs[2].default_value = E_.get("cox_far", 3.0)
        rl_ = math.sqrt(math.sqrt(0.003 + 0.00512 * E_["cox"]))
        nv_ = nd(nt, "ShaderNodeTexNoise")
        nv_.inputs["Scale"].default_value = 0.9
        nv_.inputs["Detail"].default_value = 7
        nv_.inputs["Distortion"].default_value = 0.9
        mv_ = nd(nt, "ShaderNodeMapping")
        mv_.inputs["Rotation"].default_value = (0, 0, math.radians(E_.get("wind", 70)))
        mv_.inputs["Scale"].default_value = (1.0, 0.28, 1.0)
        L(g_.outputs["Position"], mv_.inputs[0])
        L(mv_.outputs[0], nv_.inputs["Vector"])  # gusts: more or less crumpled bands, stretched by the wind
        rv_ = M(nt, "MULTIPLY", M(nt, "MULTIPLY_ADD", nv_.outputs[0], 0.9, 0.55), rl_)
        rs_ = M(nt, "MAXIMUM", rs_, M(nt, "MULTIPLY", rv_, dm_.outputs[0]))
        hc_ = nd(nt, "ShaderNodeHueSaturation")
        lk_ = b_.inputs["Base Color"].links[0].from_socket
        L(lk_, hc_.inputs["Color"])
        gv_ = None  # the grain of the chop: wave trains of 60, 22 and 8 m, across the wind; each fades when it becomes finer than the pixel
        for sc_, am_, vu_ in ((16.0, 0.20, 22.0), (45.0, 0.26, 9.0), (125.0, 0.30, 3.4)):
            mg_ = nd(nt, "ShaderNodeMapping")
            mg_.inputs["Rotation"].default_value = (0, 0, math.radians(E_.get("wind", 70) + sc_ * 0.12))
            mg_.inputs["Scale"].default_value = (1.0, 0.34, 1.0)
            L(g_.outputs["Position"], mg_.inputs[0])
            ng_ = nd(nt, "ShaderNodeTexNoise")
            ng_.noise_dimensions = "4D"
            ng_.inputs["Scale"].default_value = sc_
            ng_.inputs["Detail"].default_value = 2
            ng_.inputs["Roughness"].default_value = 0.6
            L(mg_.outputs[0], ng_.inputs["Vector"])
            WATER.append((ng_, mg_, sc_))
            fd_ = nd(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
            L(cd_.outputs["View Distance"], fd_.inputs[0])
            fd_.inputs[1].default_value = vu_ * 0.45
            fd_.inputs[2].default_value = vu_ * 1.6
            fd_.inputs[3].default_value = am_ * E_.get("grain", 1.0)
            fd_.inputs[4].default_value = 0.0
            t_ = M(nt, "MULTIPLY", M(nt, "SUBTRACT", ng_.outputs[0], 0.5), fd_.outputs[0])
            gv_ = t_ if gv_ is None else M(nt, "ADD", gv_, t_)
        L(M(nt, "ADD", M(nt, "MULTIPLY_ADD", nv_.outputs[0], 0.55, 0.72), M(nt, "MULTIPLY", gv_, 2.2)), hc_.inputs["Value"])
        rs_ = M(nt, "MAXIMUM", 0.02, M(nt, "ADD", rs_, M(nt, "MULTIPLY", gv_, -0.35)))
        L(hc_.outputs[0], b_.inputs["Base Color"])
    L(rs_, b_.inputs["Roughness"])
    e.data.materials.append(me_)
    OC = None
    if E_.get(
        "ocean"
    ):  # Blender's Ocean modifier: a real swell (wave spectrum) where the camera flies low; {"centre": [x, y] km, "repeat": n, "resolution": …, "wave": m, "wind": m/s, "step": time per frame}
        Q = E_["ocean"]
        bpy.ops.mesh.primitive_plane_add()
        oc = bpy.context.object
        oc.name = "ocean"
        mo_ = oc.modifiers.new("ocean", "OCEAN")
        mo_.geometry_mode = "GENERATE"
        mo_.resolution = Q.get("resolution", 40)
        mo_.viewport_resolution = Q.get("resolution", 40)
        mo_.spatial_size = 1000
        mo_.repeat_x = mo_.repeat_y = Q.get("repeat", 5)
        mo_.spectrum = Q.get("spectrum", "JONSWAP")
        mo_.wave_scale = Q.get("wave", 0.55)
        mo_.wind_velocity = Q.get("wind", 7.0)
        mo_.choppiness = Q.get("choppiness", 1.1)
        mo_.wave_alignment = Q.get("alignment", 0.6)
        mo_.wave_direction = math.radians(E_.get("wind", 70))
        mo_.wave_scale_min = Q.get("smallest", 0.5)
        mo_.depth = Q.get("depth", 40)
        mo_.use_normals = True
        n_ = Q.get("repeat", 5)
        oc.scale = (0.001, 0.001, 0.001 * Q.get("height", 1.0))
        cx_, cy_ = Q.get("centre", [0, 0])
        oc.location = (cx_ - n_ * 0.5 + 0.5, cy_ - n_ * 0.5 + 0.5, zl + 0.0012)
        oc.data.materials.append(me_)
        for p_ in oc.data.polygons:
            p_.use_smooth = True
        OC = (mo_, Q.get("step", 0.045))

if (
    S.get("water") is not None and isinstance(S["water"], dict) and S["water"].get("extent", 0) >= 30
):  # the water goes on to the horizon: a huge ring around the sheet, same material (otherwise a dark line under the sky seen from altitude)
    cx_, cy_ = e.location.x, e.location.y
    ax_, ay_ = e.scale.x / 2 * 0.999, e.scale.y / 2 * 0.999
    R_ = 45000.0
    P_ = [(cx_ + u * ax_, cy_ + v * ay_, zl) for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))] + [
        (cx_ + u * R_, cy_ + v * R_, zl) for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))
    ]
    mh_ = bpy.data.meshes.new("offshore")
    mh_.from_pydata(P_, [], [(k, (k + 1) % 4, (k + 1) % 4 + 4, k + 4)[::-1] for k in range(4)])
    mh_.materials.append(e.data.materials[0])
    mh_.update()
    ol_ = bpy.data.objects.new("offshore", mh_)
    sc.collection.objects.link(ol_)
    print("horizon: normal", [round(p.normal.z, 2) for p in mh_.polygons], flush=True)

# ---- sky and sun
w = bpy.data.worlds.new("sky")
sc.world = w
w.use_nodes = True
nt = w.node_tree
bg = nt.nodes["Background"]
az, el, fs = S.get("sun", [250, 8, 3.0])
cp = S.get("sky", {})
if S.get("hdri"):  # {"name": …, "turn": degrees (places the sun of the photographed sky), "strength": …}; the sun lamp stays aligned by "sun"
    Hh = S["hdri"]
    en = nt.nodes.new("ShaderNodeTexEnvironment")
    en.image = bpy.data.images.load(DATA + "skies/" + Hh["name"] + ".hdr")
    tcw = nt.nodes.new("ShaderNodeTexCoord")
    mw = nt.nodes.new("ShaderNodeMapping")
    mw.inputs["Rotation"].default_value = (0, 0, math.radians(Hh.get("turn", 0)))
    nt.links.new(tcw.outputs["Generated"], mw.inputs[0])
    nt.links.new(mw.outputs[0], en.inputs[0])
    hsw = nt.nodes.new("ShaderNodeHueSaturation")
    hsw.inputs["Saturation"].default_value = Hh.get("saturation", 1.0)
    hsw.inputs["Value"].default_value = Hh.get("value", 1.0)
    nt.links.new(en.outputs[0], hsw.inputs["Color"])
    nt.links.new(hsw.outputs[0], bg.inputs[0])
    bg.inputs[1].default_value = Hh.get("strength", 1.0)  # "saturation", "value": a bluer, deeper sky
    if Hh.get("stars"):
        starry_night(w, Hh["stars"], Hh.get("night_tint"))
else:
    sk = nt.nodes.new("ShaderNodeTexSky")
    sk.sky_type = "MULTIPLE_SCATTERING"
    sk.sun_disc = bool(cp.get("disc"))
    sk.sun_size = math.radians(cp.get("size", 0.545))
    sk.sun_intensity = cp.get("sun", 1.0)
    sk.air_density = cp.get("air", 1.0)
    sk.ozone_density = cp.get("ozone", 1.0)
    sk.sun_elevation = math.radians(el)
    sk.sun_rotation = math.radians(az)
    sk.altitude = cp.get("altitude", 300)
    sk.aerosol_density = cp.get("haze", 1.2)
    nt.links.new(sk.outputs[0], bg.inputs[0])
    bg.inputs[1].default_value = cp.get("strength", 0.25)
if el > -4 and fs > 0:
    so = bpy.data.lights.new("sun", "SUN")
    so.energy = fs
    so.angle = math.radians(1.2)
    so.color = S.get("sun_colour", [1, 0.72, 0.48])
    ob = bpy.data.objects.new("sun", so)
    sc.collection.objects.link(ob)
    a_, e_ = math.radians(az), math.radians(max(el, 1.5))
    d = Vector((math.sin(a_) * math.cos(e_), math.cos(a_) * math.cos(e_), math.sin(e_)))
    ob.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
    if S.get("fill_light"):  # [azimuth, elevation, share of the sun]: the light of the opposite sky, wide and soft; it lets the stone read in the shade
        az2, el2, pa_ = S["fill_light"]
        s2 = bpy.data.lights.new("fill_light", "SUN")
        s2.energy = fs * pa_
        s2.angle = math.radians(25)
        s2.color = (0.80, 0.90, 1.0)
        o2_ = bpy.data.objects.new("fill_light", s2)
        sc.collection.objects.link(o2_)
        a2, e2 = math.radians(az2), math.radians(el2)
        o2_.rotation_euler = (-Vector((math.sin(a2) * math.cos(e2), math.cos(a2) * math.cos(e2), math.sin(e2)))).to_track_quat("-Z", "Y").to_euler()
# ---- projectors: {"image": …, "pos": [x, y, z], "towards": [x, y, z], "angle": degrees, "strength": W, "change": [[n, i], …] with "images": […]}
PJ = []
for q_ in S.get("projectors", []):
    lp = bpy.data.lights.new("proj", "SPOT")
    lp.energy = q_.get("strength", 5e6)
    lp.spot_size = math.radians(q_.get("angle", 30) * 1.5)
    lp.spot_blend = 0.0
    lp.shadow_soft_size = q_.get("size", 0.002)
    lp.use_nodes = True
    nt = lp.node_tree
    em = nt.nodes["Emission"]
    ims = [bpy.data.images.load(os.path.abspath(p)) for p in q_.get("images", [q_.get("image")])]
    tcn = nt.nodes.new("ShaderNodeTexCoord")
    sx = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tcn.outputs["Normal"], sx.inputs[0])
    dv = nt.nodes.new("ShaderNodeVectorMath")
    dv.operation = "DIVIDE"
    nt.links.new(tcn.outputs["Normal"], dv.inputs[0])
    cz = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(sx.outputs["Z"], cz.inputs[0])
    nt.links.new(sx.outputs["Z"], cz.inputs[1])
    nt.links.new(sx.outputs["Z"], cz.inputs[2])
    nt.links.new(cz.outputs[0], dv.inputs[1])
    ra = ims[0].size[1] / ims[0].size[0]
    k = 1 / (2 * math.tan(math.radians(q_.get("angle", 30)) / 2))
    mpj = nt.nodes.new("ShaderNodeMapping")
    mpj.inputs["Scale"].default_value = (k, k / ra, 1)
    mpj.inputs["Location"].default_value = (0.5, 0.5, 0)
    nt.links.new(dv.outputs[0], mpj.inputs[0])
    ti = nt.nodes.new("ShaderNodeTexImage")
    ti.image = ims[0]
    ti.extension = "CLIP"
    nt.links.new(mpj.outputs[0], ti.inputs[0])
    nt.links.new(ti.outputs[0], em.inputs["Color"])
    ob = bpy.data.objects.new("proj", lp)
    sc.collection.objects.link(ob)
    p_ = Vector(q_["pos"])
    v_ = Vector(q_["towards"])
    ob.location = p_
    ob.rotation_euler = (v_ - p_).to_track_quat("-Z", "Y").to_euler()
    PJ.append((q_, ti, ims, lp))


def projectors(n):
    for q_, ti, ims, lp in PJ:
        if q_.get("change"):
            k = 0
            for a_, b_ in q_["change"]:
                if n >= a_:
                    k = b_
            ti.image = ims[min(k, len(ims) - 1)]
        if q_.get("lit"):
            lp.energy = q_.get("strength", 5e6) * float(curve(np.array(q_["lit"], float), n)[0])


# ---- volumes: plume above the crater, low haze
PA = S.get("plume")
wind = None
for PA in [
    q_ for q_ in (S.get("plume"), S.get("explosion")) if q_ and q_.get("vdb")
]:  # real simulated plume (simulation/gas_simulation.py, Mantaflow): {"vdb": cache folder (a path, or under data/), "centre": [x, y, z], "scale": km per unit, "turn": degrees (direction of the wind), "start": frame of the simulation, "density": …, "glow": …}
    FD = found(PA["vdb"]) + "/noise/"
    nf = len([x for x in os.listdir(FD) if x.endswith(".vdb")])
    vv = bpy.data.volumes.new("plume")
    vv.filepath = FD + "fluid_noise_0001.vdb"
    vv.is_sequence = True
    vv.frame_duration = nf
    db_ = PA.get("start", 120)
    vv.frame_start = 1 if db_ >= 0 else 1 - db_
    vv.frame_offset = max(0, db_)
    vv.sequence_mode = "EXTEND"  # Blender clamps the frame number BEFORE adding the offset: a later start is set with frame_start
    vo = bpy.data.objects.new("plume", vv)
    sc.collection.objects.link(vo)
    k_ = PA.get("scale", 0.3)
    px_, py_, pz_ = PA["centre"]
    pz_ *= EX
    an_ = math.radians(PA.get("turn", 0))
    so_ = PA.get("source", [1.4, 3.0, 0.1])
    vo.scale = (k_, k_, k_ * PA.get("stretch", 1.0))
    vo.rotation_euler = (0, 0, an_)
    vo.location = (
        px_ - k_ * (so_[0] * math.cos(an_) - so_[1] * math.sin(an_)),
        py_ - k_ * (so_[0] * math.sin(an_) + so_[1] * math.cos(an_)),
        pz_ - k_ * so_[2],
    )
    mm = bpy.data.materials.new("plume")
    mm.use_nodes = True
    nt = mm.node_tree
    nt.nodes.clear()
    L = nt.links.new
    at = nd(nt, "ShaderNodeAttribute")
    at.attribute_name = "density_noise"
    tc_ = nd(nt, "ShaderNodeTexCoord")
    sx_ = nd(nt, "ShaderNodeSeparateXYZ")
    L(tc_.outputs["Object"], sx_.inputs[0])
    bx, by, bz = PA.get("box", [8.4, 6.0, 12.0])
    fa = M(
        nt,
        "MULTIPLY",
        M(
            nt,
            "MULTIPLY",
            M(nt, "MINIMUM", M(nt, "MULTIPLY", M(nt, "SUBTRACT", bx, sx_.outputs["X"]), 1.2), 1.0),
            M(nt, "MINIMUM", M(nt, "MULTIPLY", M(nt, "SUBTRACT", bz, sx_.outputs["Z"]), 0.6), 1.0),
        ),
        M(nt, "MINIMUM", M(nt, "MULTIPLY", M(nt, "SUBTRACT", by, sx_.outputs["Y"]), 2.0), 1.0),
    )  # fades before the edges of the simulation
    den = M(nt, "MULTIPLY", M(nt, "MULTIPLY", at.outputs["Fac"], M(nt, "MAXIMUM", fa, 0.0)), PA.get("density", 6.0) / k_)
    pv = nd(nt, "ShaderNodeVolumePrincipled")
    pv.inputs["Color"].default_value = (*PA.get("colour", [0.74, 0.72, 0.70]), 1)
    pv.inputs["Anisotropy"].default_value = 0.4
    pv.inputs["Density"].default_value = 0
    L(den, pv.inputs["Density"])
    lu = M(nt, "MULTIPLY", M(nt, "MULTIPLY", M(nt, "EXPONENT", M(nt, "MULTIPLY", sx_.outputs["Z"], -1 / PA.get("glow_height", 0.6))), den), PA.get("glow", 0.0))
    pv.inputs["Emission Color"].default_value = (1, 0.24, 0.04, 1)
    L(lu, pv.inputs["Emission Strength"])
    if PA.get("flame"):  # the simulation also holds the fire (gas_simulation.py, kinds "eruption" and "explosion"): it lights and it shows
        af_ = nd(nt, "ShaderNodeAttribute")
        af_.attribute_name = "flame_noise"
        crf = nd(nt, "ShaderNodeValToRGB")
        Ef = crf.color_ramp.elements
        Ef[0].position = 0.02
        Ef[0].color = (0, 0, 0, 1)
        Ef[1].position = 1.0
        Ef[1].color = (1.0, 0.90, 0.62, 1)
        for p_, c_ in ((0.12, (0.75, 0.05, 0.004, 1)), (0.38, (1.0, 0.26, 0.02, 1)), (0.72, (1.0, 0.60, 0.14, 1))):
            e_ = Ef.new(p_)
            e_.color = c_
        L(af_.outputs["Fac"], crf.inputs[0])
        L(crf.outputs[0], pv.inputs["Emission Color"])
        L(M(nt, "ADD", M(nt, "MULTIPLY", af_.outputs["Fac"], PA["flame"]), lu), pv.inputs["Emission Strength"])
    ou = nd(nt, "ShaderNodeOutputMaterial")
    L(pv.outputs[0], ou.inputs["Volume"])
    vv.materials.append(mm)
    if PA.get("lamp"):
        lp = bpy.data.lights.new("ember", "POINT")
        lp.energy = PA["lamp"]
        lp.color = (1, 0.28, 0.05)
        lp.shadow_soft_size = k_ * 0.3
        lo_ = bpy.data.objects.new("ember", lp)
        lo_.location = (px_, py_, pz_ + k_ * 0.25)
        sc.collection.objects.link(lo_)
    PA = None
if PA:
    px_, py_, pz_ = PA["centre"]
    pz_ *= EX
    hp = PA.get("height", 4.0)
    rp = PA.get("radius", 0.35)
    vx, vy = PA.get("wind", [0.25, 0.05])
    la = rp * 5 + abs(vx) * hp
    lb = rp * 5 + abs(vy) * hp
    bpy.ops.mesh.primitive_cube_add(size=1, location=(px_ + vx * hp / 2, py_ + vy * hp / 2, pz_ + hp / 2))
    pb = bpy.context.object
    pb.name = "plume"
    pb.scale = (la * 2, lb * 2, hp)
    mm = bpy.data.materials.new("plume")
    mm.use_nodes = True
    nt = mm.node_tree
    nt.nodes.clear()
    L = nt.links.new
    g = nd(nt, "ShaderNodeNewGeometry").outputs["Position"]
    s = nd(nt, "ShaderNodeSeparateXYZ")
    L(g, s.inputs[0])
    z = M(nt, "DIVIDE", M(nt, "SUBTRACT", s.outputs["Z"], pz_), hp)  # 0 at the crater, 1 at the top
    ax = M(nt, "SUBTRACT", s.outputs["X"], M(nt, "ADD", M(nt, "MULTIPLY", M(nt, "MULTIPLY", z, z), vx * hp), px_))
    ay = M(nt, "SUBTRACT", s.outputs["Y"], M(nt, "ADD", M(nt, "MULTIPLY", M(nt, "MULTIPLY", z, z), vy * hp), py_))  # the axis leans downwind
    mpv = nd(nt, "ShaderNodeMapping")
    L(g, mpv.inputs[0])
    n1 = nd(nt, "ShaderNodeTexNoise")
    n1.inputs["Scale"].default_value = PA.get("grain", 1.4) / rp * 0.35
    n1.inputs["Detail"].default_value = 9
    n1.inputs["Roughness"].default_value = 0.62
    n1.inputs["Distortion"].default_value = 0.9
    L(mpv.outputs[0], n1.inputs["Vector"])
    radius = M(
        nt, "MULTIPLY", M(nt, "ADD", M(nt, "MULTIPLY", M(nt, "POWER", M(nt, "MAXIMUM", z, 0.0), 0.75), PA.get("flare", 3.2)), 1.0), rp
    )  # the plume widens as it rises
    dist = M(nt, "SQRT", M(nt, "ADD", M(nt, "MULTIPLY", ax, ax), M(nt, "MULTIPLY", ay, ay)))
    rim = M(nt, "SUBTRACT", 1.0, M(nt, "DIVIDE", dist, radius))
    eroded = M(nt, "ADD", rim, M(nt, "MULTIPLY", M(nt, "SUBTRACT", n1.outputs[0], 0.5), PA.get("erosion", 1.5)))
    fz = M(
        nt,
        "MULTIPLY",
        M(nt, "SMOOTHSTEP", 0, 0, 0) if False else M(nt, "MINIMUM", M(nt, "MULTIPLY", z, 14.0), 1.0),
        M(nt, "MINIMUM", M(nt, "MULTIPLY", M(nt, "SUBTRACT", 1.0, z), 3.0), 1.0),
    )
    den = M(
        nt,
        "MULTIPLY",
        M(nt, "MULTIPLY", M(nt, "MINIMUM", M(nt, "MAXIMUM", M(nt, "MULTIPLY", eroded, 4.0), 0.0), 1.0), M(nt, "MAXIMUM", fz, 0.0)),
        PA.get("density", 9.0),
    )
    den = M(nt, "MULTIPLY", den, M(nt, "SUBTRACT", 1.0, M(nt, "MULTIPLY", M(nt, "MAXIMUM", z, 0.0), PA.get("thin", 0.6))))
    pv = nd(nt, "ShaderNodeVolumePrincipled")
    pv.inputs["Color"].default_value = (*PA.get("colour", [0.62, 0.58, 0.55]), 1)
    pv.inputs["Anisotropy"].default_value = 0.35
    L(den, pv.inputs["Density"])
    lu = M(
        nt,
        "MULTIPLY",
        M(nt, "MULTIPLY", M(nt, "POWER", M(nt, "MAXIMUM", M(nt, "SUBTRACT", 1.0, M(nt, "MULTIPLY", z, PA.get("glow_height", 5.0))), 0.0), 2.0), den),
        PA.get("glow", 0.0),
    )
    pv.inputs["Emission Color"].default_value = (1, 0.22, 0.03, 1)
    L(lu, pv.inputs["Emission Strength"])
    ou = nd(nt, "ShaderNodeOutputMaterial")
    L(pv.outputs[0], ou.inputs["Volume"])
    pb.data.materials.append(mm)
    wind = mpv
    if PA.get("lamp"):  # the lava lights the underside of the plume
        lp = bpy.data.lights.new("ember", "POINT")
        lp.energy = PA["lamp"]
        lp.color = (1, 0.28, 0.05)
        lp.shadow_soft_size = rp * 0.8
        lo_ = bpy.data.objects.new("ember", lp)
        lo_.location = (px_, py_, pz_ + rp * 0.4)
        sc.collection.objects.link(lo_)
BR = S.get("haze")
if BR:
    bpy.ops.mesh.primitive_cube_add(size=1, location=((X0 + X1) / 2, (Y0 + Y1) / 2, BR.get("height", 0.6) / 2))
    b = bpy.context.object
    b.scale = ((X1 - X0) * 1.6, (Y1 - Y0) * 1.6, BR.get("height", 0.6))
    mm = bpy.data.materials.new("haze")
    mm.use_nodes = True
    nt = mm.node_tree
    nt.nodes.clear()
    g = nd(nt, "ShaderNodeNewGeometry").outputs["Position"]
    s = nd(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(g, s.inputs[0])
    n1 = nd(nt, "ShaderNodeTexNoise")
    n1.inputs["Scale"].default_value = 0.5
    n1.inputs["Detail"].default_value = 5
    nt.links.new(g, n1.inputs["Vector"])
    de = M(
        nt,
        "MULTIPLY",
        M(nt, "MULTIPLY", M(nt, "EXPONENT", M(nt, "MULTIPLY", s.outputs["Z"], -1 / (BR.get("height", 0.6) * 0.3))), M(nt, "ADD", n1.outputs[0], 0.2)),
        BR.get("density", 0.25),
    )
    v = nd(nt, "ShaderNodeVolumeScatter")
    v.inputs["Color"].default_value = (*BR.get("colour", [0.9, 0.93, 1.0]), 1)
    v.inputs["Anisotropy"].default_value = 0.45
    nt.links.new(de, v.inputs["Density"])
    ou = nd(nt, "ShaderNodeOutputMaterial")
    nt.links.new(v.outputs[0], ou.inputs["Volume"])
    b.data.materials.append(mm)
NG = S.get("clouds")
if NG:  # cumulus as a volume: {"base": km, "height": km of thickness, "size": km, "coverage": 0-1, "density": per km, "seed": …, "clear": [x, y, radius km] area kept clear}
    zb, zh = NG.get("base", 1.1), NG.get("height", 1.0)
    bpy.ops.mesh.primitive_cube_add(size=1, location=((X0 + X1) / 2, (Y0 + Y1) / 2, zb + zh / 2))
    b = bpy.context.object
    b.name = "clouds"
    b.scale = ((X1 - X0) * 1.5, (Y1 - Y0) * 1.5, zh)
    mm = bpy.data.materials.new("clouds")
    mm.use_nodes = True
    nt = mm.node_tree
    nt.nodes.clear()
    L = nt.links.new
    g = nd(nt, "ShaderNodeNewGeometry").outputs["Position"]
    mp_ = nd(nt, "ShaderNodeMapping")
    mp_.inputs["Location"].default_value = (NG.get("seed", 3) * 7.3, NG.get("seed", 3) * 3.1, 0)
    mp_.inputs["Scale"].default_value = (1, 1, 1.6)
    L(g, mp_.inputs[0])
    s_ = nd(nt, "ShaderNodeSeparateXYZ")
    L(g, s_.inputs[0])
    n1 = nd(nt, "ShaderNodeTexNoise")
    n1.inputs["Scale"].default_value = 1 / NG.get("size", 1.6)
    n1.inputs["Detail"].default_value = 8
    n1.inputs["Roughness"].default_value = 0.58
    n1.inputs["Distortion"].default_value = 0.35
    L(mp_.outputs[0], n1.inputs["Vector"])
    n2 = nd(nt, "ShaderNodeTexNoise")
    n2.inputs["Scale"].default_value = 0.11
    n2.inputs["Detail"].default_value = 2
    L(mp_.outputs[0], n2.inputs["Vector"])
    u_ = M(nt, "DIVIDE", M(nt, "SUBTRACT", s_.outputs["Z"], zb), zh)
    low = nd(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    low.inputs[1].default_value = 0
    low.inputs[2].default_value = 0.10
    L(u_, low.inputs[0])
    top_range = nd(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    top_range.inputs[1].default_value = 0.30
    top_range.inputs[2].default_value = 1.0
    top_range.inputs[3].default_value = 1
    top_range.inputs[4].default_value = 0
    L(u_, top_range.inputs[0])
    profile = M(nt, "MULTIPLY", low.outputs[0], top_range.outputs[0])
    val = M(
        nt,
        "SUBTRACT",
        M(nt, "ADD", n1.outputs[0], M(nt, "MULTIPLY", M(nt, "SUBTRACT", n2.outputs[0], 0.5), 0.55)),
        M(nt, "MULTIPLY", M(nt, "SUBTRACT", 1.0, profile), 0.30),
    )
    th = 0.74 - 0.34 * NG.get("coverage", 0.3)
    de = nd(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    de.inputs[1].default_value = th
    de.inputs[2].default_value = th + 0.07
    de.inputs[3].default_value = 0
    de.inputs[4].default_value = NG.get("density", 16.0)
    L(val, de.inputs[0])
    density = de.outputs[0]
    if NG.get("clear"):
        cx_, cy_, cr_ = NG["clear"]
        dx_ = M(nt, "SUBTRACT", s_.outputs["X"], cx_)
        dy_ = M(nt, "SUBTRACT", s_.outputs["Y"], cy_)
        dd = M(nt, "SQRT", M(nt, "ADD", M(nt, "MULTIPLY", dx_, dx_), M(nt, "MULTIPLY", dy_, dy_)))
        cl = nd(nt, "ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
        cl.inputs[1].default_value = cr_ * 0.55
        cl.inputs[2].default_value = cr_
        L(dd, cl.inputs[0])
        density = M(nt, "MULTIPLY", density, cl.outputs[0])
    v = nd(nt, "ShaderNodeVolumePrincipled")
    v.inputs["Color"].default_value = (1, 1, 1, 1)
    v.inputs["Anisotropy"].default_value = 0.72
    L(density, v.inputs["Density"])
    ou = nd(nt, "ShaderNodeOutputMaterial")
    L(v.outputs[0], ou.inputs["Volume"])
    b.data.materials.append(mm)
# ---- road, what stands along it, vehicles: S["road"] (roadway.py), S["roadside"] (roadside.py), S["vehicles"] and S["dust"] (vehicles/fleet.py)
if WAY:
    WAY.build(sc, alt, MA)
if S.get("roadside"):
    from roadside import Roadside

    def plant_models(P, rg, q_):  # green trees, palms and rocks are the real models of this script
        plant(P, rg, q_ or S.get("vegetation") or {})

    Roadside(sc, S["roadside"], S["camera"], alt, plant_models, lambda: np.load(D + "trees.npy"), WAY, CHANNEL).build()
FLEET = None
if S.get("vehicles"):
    from fleet import Fleet

    FLEET = Fleet(sc, S["vehicles"], WAY, S.get("dust"))
# ---- aerial perspective: the air between the camera and the subject turns the distance blue and pale (S["air"] = {"range": km, "colour": [r, g, b] radiance of the horizon}); set in the materials, no volume to compute
AIRS = []  # seen from above, the eye only crosses a thin layer of dense air: the distance is reduced by h(1-exp(-z/h))/z, z = altitude of the camera, h = characteristic thickness of the haze (1.6 km)
if S.get("air"):
    qa = S["air"]
    for m_ in bpy.data.materials:
        m_.cycles.emission_sampling = "NONE"  # otherwise every triangle of the set is sorted as a lamp at every frame (the haze is an emission)
        if not m_.use_nodes or m_.node_tree is None:
            continue
        nt = m_.node_tree
        o_ = next((n_ for n_ in nt.nodes if n_.type == "OUTPUT_MATERIAL" and n_.inputs["Surface"].is_linked), None)
        if o_ is None:
            continue
        src = o_.inputs["Surface"].links[0].from_socket
        cd = nd(nt, "ShaderNodeCameraData")
        hv = nd(nt, "ShaderNodeValue")
        hv.outputs[0].default_value = 1.0
        AIRS.append(hv)
        lp = nd(nt, "ShaderNodeLightPath")
        fa = M(
            nt,
            "MULTIPLY",
            M(
                nt,
                "SUBTRACT",
                1.0,
                M(nt, "EXPONENT", M(nt, "MULTIPLY", M(nt, "MULTIPLY", cd.outputs["View Distance"], hv.outputs[0]), -1.0 / qa.get("range", 45.0))),
            ),
            lp.outputs["Is Camera Ray"],
        )
        em = nd(nt, "ShaderNodeEmission")
        em.inputs[0].default_value = (*qa.get("colour", [0.40, 0.50, 0.62]), 1)
        mi = nd(nt, "ShaderNodeMixShader")
        nt.links.new(fa, mi.inputs[0])
        nt.links.new(src, mi.inputs[1])
        nt.links.new(em.outputs[0], mi.inputs[2])
        nt.links.new(mi.outputs[0], o_.inputs["Surface"])
# ---- birds: S["birds"] = [{"image": take-off frame, "from": [x, y] km, "spread": km, "count": n, "heading": azimuth in degrees, "wingspan": m, "colour": […]}]; one mesh per flight, articulated wings, positions computed frame by frame; they take off from the first insert when there is one, else from the terrain; "altitude": km (true speed: 12 to 16 m/s)
OI = []
for k_, q_ in enumerate(S.get("birds", [])):
    rb_ = np.random.default_rng(60 + k_)
    n_ = q_.get("count", 50)
    me_ = bpy.data.meshes.new("birds")
    F_ = np.array([(0, 1, 2), (0, 2, 3), (2, 4, 5), (2, 5, 3), (1, 6, 2), (3, 7, 0)], np.int32)
    FF = (F_[None] + np.arange(n_)[:, None, None] * 8).reshape(-1, 3)
    me_.vertices.add(8 * n_)
    me_.loops.add(FF.size)
    me_.loops.foreach_set("vertex_index", FF.ravel())
    me_.polygons.add(len(FF))
    me_.polygons.foreach_set("loop_start", np.arange(0, FF.size, 3, dtype=np.int32))
    me_.update()
    # vertices: 0 left shoulder rear, 1 left shoulder front … the wing is rebuilt at every frame
    o_ = bpy.data.objects.new("birds", me_)
    sc.collection.objects.link(o_)
    m_ = bpy.data.materials.new("birds")
    m_.use_nodes = True
    b_o = m_.node_tree.nodes["Principled BSDF"]
    b_o.inputs["Base Color"].default_value = (*q_.get("colour", [0.86, 0.86, 0.84]), 1)
    b_o.inputs["Roughness"].default_value = 0.7
    me_.materials.append(m_)
    a0 = rb_.uniform(0, 6.28, n_)
    d0 = q_.get("spread_km", 0.12) * np.sqrt(rb_.random(n_))
    px = q_["from"][0] + d0 * np.cos(a0)
    py = q_["from"][1] + d0 * np.sin(a0)
    pz = np.array([alt(float(u_), float(v_)) for u_, v_ in zip(px, py)])
    pz = (
        pz + 0.012
        if RPH is None
        else (
            lambda hr, xr0, yr1, pr_, ec, zr: (
                zr
                + np.maximum(hr[np.clip(((yr1 - py) / pr_).astype(int), 0, hr.shape[0] - 1), np.clip(((px - xr0) / pr_).astype(int), 0, hr.shape[1] - 1)], 0)
                / 1000
                * ec
                + 0.012
            )
        )(*RPH)
    )
    if "altitude" in q_:
        pz = q_["altitude"] + rb_.normal(0, q_.get("thickness", 0.018), n_)  # flight already in the air, at this altitude (km)
    OI.append(
        (
            q_,
            me_,
            o_,
            np.stack([px, py, pz], 1),
            rb_.uniform(0, 28, n_) + d0 / max(1e-6, q_.get("spread_km", 0.12)) * 6,
            np.radians(q_.get("heading", 200) + rb_.normal(0, 16, n_)),
            rb_.uniform(0.0115, 0.0165, n_),
            rb_.uniform(2.6, 3.8, n_),
            rb_.uniform(0, 6.28, n_),
            rb_.uniform(0.0018, 0.0042, n_),
        )
    )


def birds(n):
    for q_, me_, o_, P0, delay, cap, speed, beat, ph, climb in OI:
        t = (n - q_["image"] - delay) / 30.0
        ok = t > 0
        t = np.maximum(t, 0)
        acc = t - 0.8 * (1 - np.exp(-t / 0.8))
        cp_ = cap + 0.35 * np.sin(t * 0.7 + ph)
        d_ = np.stack([np.sin(cp_), np.cos(cp_)], 1)
        P = P0.copy()
        P[:, :2] += d_ * (speed * acc)[:, None]
        P[:, 2] += climb * t + 0.006 * (1 - np.exp(-t * 1.5))
        w = q_.get("wingspan", 1.1) / 2000.0
        fl = np.sin(2 * math.pi * beat * t + ph) * 0.75 + 0.12
        r = np.stack([d_[:, 1], -d_[:, 0]], 1)
        V = np.zeros((len(P), 8, 3), np.float64)

        def pt(av, la, ha):
            q = P.copy()
            q[:, :2] += d_ * (av * w) + r * (la * w if np.ndim(la) == 0 else (la * w)[:, None])
            q[:, 2] += ha * w if np.ndim(ha) == 0 else ha * w
            return q

        c, s_ = np.cos(fl), np.sin(fl)
        V[:, 0] = pt(0.22, 0.0, 0.0)
        V[:, 1] = pt(0.10, -0.5 * c, 0.5 * s_)
        V[:, 2] = pt(-0.16, 0.0, 0.0)
        V[:, 3] = pt(0.10, 0.5 * c, 0.5 * s_)
        V[:, 4] = pt(-0.62, -0.07, 0.0)
        V[:, 5] = pt(-0.62, 0.07, 0.0)
        V[:, 6] = pt(-0.10, -1.0 * c, 0.72 * s_)
        V[:, 7] = pt(-0.10, 1.0 * c, 0.72 * s_)
        V[~ok] = (0, 0, -5)
        me_.vertices.foreach_set("co", V.astype(np.float32).ravel())
        me_.update()
        o_.hide_render = not ok.any()


# ---- letters standing in the landscape: S["signs"] = [{"text", "centre": [x, y] km, "height": km, "face": azimuth in degrees they look towards, "spacing": …, "colour": […], "ground": height above the terrain (km)}]; painted metal panels on posts, slightly askew, each set on the terrain
for q_ in S.get("signs", []):
    pol_ = bpy.data.fonts.load(
        os.path.abspath(q_["font"]) if q_.get("font") else os.path.dirname(os.path.abspath(__file__)) + "/../../atelier/fonts/Cinzel.ttf"
    )
    hz_ = q_.get("height", 0.11)
    fa_ = math.radians(q_["face"])
    dr_ = Vector((-math.cos(fa_), math.sin(fa_), 0)) * 1.0
    nf_ = Vector((math.sin(fa_), math.cos(fa_), 0))
    re_ = np.random.default_rng(17)
    me_t = bpy.data.materials.new("sign")
    me_t.use_nodes = True
    nt = me_t.node_tree
    be_ = nt.nodes["Principled BSDF"]
    be_.inputs["Roughness"].default_value = 0.62
    te_ = nd(nt, "ShaderNodeNewGeometry")
    nn_ = nd(nt, "ShaderNodeTexNoise")
    nn_.inputs["Scale"].default_value = 60.0
    nn_.inputs["Detail"].default_value = 9
    nn_.inputs["Roughness"].default_value = 0.7
    mz_ = nd(nt, "ShaderNodeMapping")
    mz_.inputs["Scale"].default_value = (1, 1, 0.18)
    nt.links.new(te_.outputs["Position"], mz_.inputs[0])
    nt.links.new(mz_.outputs[0], nn_.inputs["Vector"])
    rp_ = nd(nt, "ShaderNodeValToRGB")
    rp_.color_ramp.elements[0].position = 0.30
    rp_.color_ramp.elements[0].color = (0.30, 0.24, 0.18, 1)
    rp_.color_ramp.elements[1].position = 0.52
    rp_.color_ramp.elements[1].color = (*q_.get("colour", [0.80, 0.79, 0.75]), 1)
    nt.links.new(nn_.outputs[0], rp_.inputs[0])
    nt.links.new(rp_.outputs[0], be_.inputs["Base Color"])  # white paint dirtied by the rain, vertical streaks
    mp_t = bpy.data.materials.new("post")
    mp_t.use_nodes = True
    mp_t.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.10, 0.09, 0.08, 1)
    obs = []
    x_ = 0.0
    for c_ in q_["text"]:
        if c_ == " ":
            x_ += 0.32 * hz_
            continue
        cu_ = bpy.data.curves.new("l", "FONT")
        cu_.body = c_
        cu_.font = pol_
        cu_.extrude = 0.012
        cu_.resolution_u = 8
        ot = bpy.data.objects.new("l", cu_)
        sc.collection.objects.link(ot)
        bpy.context.view_layer.update()
        mt3 = bpy.data.meshes.new_from_object(ot.evaluated_get(bpy.context.evaluated_depsgraph_get()))
        bpy.data.objects.remove(ot)
        V = np.array([v_.co[:] for v_ in mt3.vertices])
        k_ = hz_ / 0.72 * (0.72 / max(0.4, (V[:, 1].max() - V[:, 1].min())))
        lw = (V[:, 0].max() - V[:, 0].min()) * k_
        obs.append((mt3, V, k_, x_, lw))
        x_ += lw + q_.get("spacing", 0.20) * hz_
    total_width = x_ - q_.get("spacing", 0.20) * hz_
    for mt3, V, k_, x0_, lw in obs:
        base_ = Vector((*q_["centre"], 0)) + dr_ * (x0_ - total_width / 2)
        middle = base_ + dr_ * (lw / 2)
        z_ = max(alt(middle.x, middle.y), alt(base_.x, base_.y), alt((base_ + dr_ * lw).x, (base_ + dr_ * lw).y)) + q_.get("ground", 0.016)
        tr_ = math.radians(re_.normal(0, 1.1))
        W3 = np.empty((len(V), 3))
        for d_ in range(3):
            W3[:, d_] = base_[d_] + dr_[d_] * (V[:, 0] - V[:, 0].min()) * k_ + nf_[d_] * (V[:, 2] * k_ + (V[:, 1] - V[:, 1].min()) * k_ * math.tan(tr_))
        W3[:, 2] += z_ + (V[:, 1] - V[:, 1].min()) * k_ + re_.normal(0, 0.02) * hz_
        mt3.vertices.foreach_set("co", W3.astype(np.float32).ravel())
        mt3.materials.clear()
        mt3.materials.append(me_t)
        mt3.update()
        sc.collection.objects.link(bpy.data.objects.new("letter", mt3))
        for u_ in np.linspace(0.12, 0.88, max(2, int(lw / hz_ * 5))):  # posts and struts behind each letter
            p_ = base_ + dr_ * (lw * float(u_)) - nf_ * (hz_ * 0.05)
            zs = alt(p_.x, p_.y) - 0.003
            for q2, dz_ in ((p_, hz_ * 0.9),):
                bpy.ops.mesh.primitive_cylinder_add(vertices=6, radius=hz_ * 0.012, depth=z_ + dz_ - zs, location=(q2.x, q2.y, (z_ + dz_ + zs) / 2))
                bpy.context.object.data.materials.append(mp_t)


# ---- real cloud volumes (clouds/cloud_models.py): S["cumulus"] = {"list": [[model 1-5, x, y, z base, width km, rotation in degrees], …], "density": optical thickness, "diffuse": …}; S["veil"] = {"centre": [x, y, z], "towards": azimuth in degrees, "density": …, "colour": […], "scale": 1}
def cloud_material(name, density, colour, diffuse, aniso=0.35):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    at = nd(nt, "ShaderNodeAttribute")
    at.attribute_name = "density"
    v = nd(nt, "ShaderNodeVolumePrincipled")
    v.inputs["Color"].default_value = (*colour, 1)
    v.inputs["Anisotropy"].default_value = aniso
    v.inputs["Density Attribute"].default_value = ""
    d = M(nt, "MULTIPLY", at.outputs["Fac"], density)
    nt.links.new(d, v.inputs["Density"])
    v.inputs["Emission Color"].default_value = (*S.get("diffuse_colour", [0.62, 0.76, 1.0]), 1)
    nt.links.new(M(nt, "MULTIPLY", d, diffuse), v.inputs["Emission Strength"])
    o = nd(nt, "ShaderNodeOutputMaterial")
    nt.links.new(v.outputs[0], o.inputs["Volume"])
    return m


CU = S.get("cumulus")
cloud_volumes = {}
if CU:  # multiple scattering (what makes a cloud white) is cut after a few bounces: the rest is given by a faint diffuse light proportional to the density
    if CU.get("field"):  # name of the scene: the two merged volumes of clouds/cloud_field.py instead of one object per cloud
        mc_ = cloud_material("cumulus", CU.get("density", 26.0), [1.0, 1.0, 1.0], CU.get("diffuse", 0.02))
        for q_ in ("near", "far"):
            f_ = DATA + S.get("clouds_folder", "clouds") + "/%s_%s.vdb" % (CU["field"], q_)
            if os.path.exists(f_):
                vv = bpy.data.volumes.new("field_" + q_)
                vv.filepath = f_
                vv.materials.append(mc_)
                sc.collection.objects.link(bpy.data.objects.new("field_" + q_, vv))
    for n_, x_, y_, z_, la_, ro_ in [] if CU.get("field") else CU["list"]:
        n_ = int(n_)
        if n_ not in cloud_volumes:
            vv = bpy.data.volumes.new("cumulus%d" % n_)
            vv.filepath = DATA + S.get("clouds_folder", "clouds") + "/cumulus_%d.vdb" % n_
            cloud_volumes[n_] = vv
        vv = cloud_volumes[n_]
        if not vv.materials:
            vv.materials.append(cloud_material("cumulus", CU.get("density", 26.0), [1.0, 1.0, 1.0], CU.get("diffuse", 0.02)))
        o_ = bpy.data.objects.new("cumulus", vv)
        sc.collection.objects.link(o_)
        o_.location = (x_, y_, z_)
        o_.scale = (la_, la_, la_)
        o_.rotation_euler = (0, 0, math.radians(ro_))
VO = S.get("veil")
if VO:
    vv = bpy.data.volumes.new("veil")
    vv.filepath = DATA + S.get("clouds_folder", "clouds") + "/" + VO.get("file", "veil") + ".vdb"
    vv.materials.append(cloud_material("veil", VO.get("density", 6.0), VO.get("colour", [0.80, 0.79, 0.78]), VO.get("diffuse", 0.02), 0.45))
    o_ = bpy.data.objects.new("veil", vv)
    sc.collection.objects.link(o_)
    k_ = VO.get("scale", 1.0)
    o_.location = VO["centre"]
    o_.scale = (k_, k_, k_)
    o_.rotation_euler = (0, 0, math.radians(90 - VO.get("towards", 250)))
# ---- camera and render
cam = bpy.data.cameras.new("cam")
co = bpy.data.objects.new("cam", cam)
sc.collection.objects.link(co)
sc.camera = co
cam.sensor_width = 36
cam.clip_start = S.get("near", 0.005)
cam.clip_end = 70000
K = np.array(S["camera"], float)


def pose(n):
    q = curve(K, n)
    p = Vector(q[:3])
    c = Vector(q[3:6])
    p.z = max(p.z, alt(p.x, p.y) + S.get("clearance", 0.0008 if S.get("transparent_sky") else 0.03))
    co.location = p
    cam.lens = q[6]
    if S.get("north_up"):  # plunging view: north up when looking straight down, then the horizon rights itself little by little (no sudden flip)
        from mathutils import Matrix

        f_ = (c - p).normalized()
        w_ = min(1.0, math.degrees(math.acos(max(-1.0, min(1.0, -f_.z)))) / 55.0)
        w_ = w_ * w_ * (3 - 2 * w_)
        ur = (Vector((0, 1, 0)) * (1 - w_) + Vector((0, 0, 1)) * w_).normalized()
        r_ = f_.cross(ur).normalized()
        co.rotation_euler = Matrix((r_, r_.cross(f_), -f_)).transposed().to_euler()
    else:
        co.rotation_euler = (c - p).to_track_quat("-Z", "Y").to_euler()


r = sc.render
r.engine = "CYCLES"
c = sc.cycles
p = bpy.context.preferences.addons["cycles"].preferences
p.compute_device_type = "METAL"
p.get_devices()
for d in p.devices:
    d.use = d.type == "METAL"
r.use_persistent_data = S.get("persistent", True)  # keeps terrain and models from one frame to the next (turn off if memory runs out: big models)
r.use_simplify = True
c.use_camera_cull = True
c.camera_cull_margin = S.get("cull_margin", 0.25)
c.texture_limit_render = S.get(
    "texture_limit", "2048"
)  # managing complexity: plants out of frame ignored (with a margin, for shadows and reflections), textures capped
c.device = "GPU"
c.samples = N
c.use_denoising = True
c.max_bounces = 6
c.volume_bounces = S.get("volume_bounces", 3)
c.volume_step_rate = S.get("volume_step", 1.5)
c.use_adaptive_sampling = True
c.adaptive_threshold = 0.02
r.use_motion_blur = bool(S.get("shutter"))
r.motion_blur_shutter = S.get("shutter", 0.4) or 0.4
r.resolution_x, r.resolution_y, r.resolution_percentage = W, H, 100
CP = bool(S.get("transparent_sky"))
r.film_transparent = CP
r.image_settings.file_format = "PNG" if CP else "JPEG"
r.image_settings.color_mode = "RGBA" if CP else "RGB"
r.image_settings.quality = 94
r.image_settings.compression = 30
sc.view_settings.view_transform = S.get("view", "AgX")
sc.view_settings.look = S.get("look", "None")
sc.view_settings.exposure = S.get("exposure", 0) if not isinstance(S.get("exposure", 0), list) else 0.0
r.fps = 30
AVK = LV.get("advance") if LV else None
# on a very wide terrain, a material that changes makes Cycles rebuild all of it at every frame: here the material reads the height of the camera itself, and the water does not move
if S.get("still_materials"):
    layer_ = S["air"].get("layer", 1.6) if AIRS else 1.6
    for hv in AIRS:
        nt = hv.id_data
        vt = nd(nt, "ShaderNodeVectorTransform", vector_type="POINT", convert_from="CAMERA", convert_to="WORLD")
        next(s_ for s_ in vt.inputs if s_.type == "VECTOR").default_value = (0, 0, 0)
        sx = nd(nt, "ShaderNodeSeparateXYZ")
        nt.links.new(vt.outputs[0], sx.inputs[0])
        zc_ = M(nt, "MAXIMUM", sx.outputs[2], 0.02)
        thin_ = M(nt, "SUBTRACT", 1.0, M(nt, "EXPONENT", M(nt, "MULTIPLY", zc_, -1.0 / layer_)))
        ka_ = M(nt, "DIVIDE", M(nt, "MULTIPLY", thin_, layer_), zc_)
        for l_ in list(hv.outputs[0].links):
            nt.links.new(ka_, l_.to_socket)
    AIRS = []
    WATER = None
for i in S["images"] if S.get("images") else range(I0, I1, FRAME_STEP):
    f = f"{OUT}/i{i:04d}.{'png' if CP else 'jpg'}"
    if os.path.exists(f) and os.path.getsize(f) > 2000:
        continue
    if S.get("sun_keys") and not S.get("hdri"):  # [[frame, azimuth, elevation], …]: the hour moves on during the shot
        A_ = np.array(S["sun_keys"], float)
        sk.sun_rotation = math.radians(float(np.interp(i, A_[:, 0], A_[:, 1])))
        t_ = np.interp(i, A_[:, 0], np.arange(len(A_)))
        k_ = min(int(t_), len(A_) - 2)
        u_ = t_ - k_
        u_ = u_ * u_ * (3 - 2 * u_)
        sk.sun_elevation = math.radians(float(A_[k_, 2] * (1 - u_) + A_[k_ + 1, 2] * u_))
    if FLEET:
        FLEET.at(i)
    birds(i)
    bombs(i)
    dust(i)
    sc.frame_set(i)
    pose(i)
    if FLEET:
        FLEET.camera(i, co, cam)
    prints(i, co.location)
    projectors(i)
    dust(i)
    bombs(i)
    if wind is not None:
        wind.inputs["Location"].default_value = (i * 0.004, 0, -i * 0.012)  # the plume rises and drifts
    if isinstance(S.get("exposure"), list):
        sc.view_settings.exposure = float(
            curve(np.array(S["exposure"], float), i)[0]
        )  # [[frame, exposure], …]: the aperture closes when the sky enters the frame
    if AIRS:
        zc_ = max(0.02, co.location.z)
        ha_ = S["air"].get("layer", 1.6)
        ka_ = ha_ * (1 - math.exp(-zc_ / ha_)) / zc_
        for hv in AIRS:
            hv.outputs[0].default_value = ka_
    if LV:
        mv.inputs["Location"].default_value = (0, 0, i * 0.0006)
    for q_, DR, xr0, yr1, Wr, Hr, avr in RP:
        if avr is not None and q_["lava"].get("advance"):
            avr.outputs[0].default_value = float(curve(np.array(q_["lava"]["advance"], float), i)[0])
    if "water" in S and OC:  # the simulated ocean is expensive: only from frame "from" (low camera); before, the bumped sheet is enough
        on_ = i >= S["water"]["ocean"].get("from_frame", 0)
        oc.hide_render = not on_
        OC[0].show_render = on_
        OC[0].show_viewport = on_
        if on_:
            OC[0].time = 1.0 + i * OC[1]
            Qo = S["water"]["ocean"]
            ko = 1.0 if not Qo.get("from_frame") else min(1.0, max(0.0, (i - Qo["from_frame"]) / 35.0))
            ko = ko * ko * (3 - 2 * ko)
            oc.scale[2] = 0.001 * Qo.get("height", 1.0) * max(ko, 0.001)
            oc.location[2] = zl + 0.00004 + 0.00116 * ko  # the waves rise little by little from "from": no jump, no visible edge
    if WATER:
        for nw, mp_, sc_ in WATER:
            nw.inputs["W"].default_value = i * 0.012 * min(3.0, sc_**0.25)
            mp_.inputs["Location"].default_value = (i * 0.0006 / max(1.0, sc_**0.5), 0, 0)  # the waves live: small quick ripples, slow swell
    if av is not None and AVK:
        av.outputs[0].default_value = float(curve(np.array(AVK, float), i)[0])
    r.filepath = f
    bpy.ops.render.render(write_still=True)
    print("FRAME", i, flush=True)
