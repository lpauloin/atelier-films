"""toy_island_map.py: a 3D toy map of the Lofoten islands, childlike and very easy to read. A small boat or a small hiker moves
from stage to stage.

Usage:
    blender -b -P toy_island_map.py -- i0 i1 [W H]
Renders frames i0 to i1 (1920x1080 by default) to map/0001.jpg... next to this script. When i0 is 1 it also writes
map/stages.json: the first and last frame of each leg, and the position on screen of each stage and of the traveller
for each frame (for the layer of place names).
There is no scenario file: the places and the legs are written in the script (PLACES, JOURNEYS); coastlines come from
toy_island_map_coasts.json. 1 unit = 10 km.
"""

import bpy, math, sys, os, json, random
from mathutils import Vector

a = sys.argv[sys.argv.index("--") + 1 :]
I0, I1 = int(a[0]), int(a[1])
W, H = (int(a[2]), int(a[3])) if len(a) > 3 else (1920, 1080)
D = os.path.dirname(os.path.abspath(__file__))
random.seed(4)
K = 0.1  # 1 unit = 10 km
P = lambda lat, lon: ((lon - 13.6) * 41.6 * K, (lat - 67.9) * 111 * K)
PLACES = dict(
    bodo=("BODØ", P(67.28, 14.40)),
    stamsund=("STAMSUND", P(68.13, 13.84)),
    nusfjord=("NUSFJORD", P(68.03, 13.35)),
    fredvang=("FREDVANG", P(68.08, 13.17)),
    kvalvika=("KVALVIKA", P(68.07, 13.05)),
    reine=("REINE", P(67.93, 13.09)),
    a=("Å", P(67.88, 12.98)),
)
#        from, to, mode, intermediate points
JOURNEYS = [
    ("bodo", "stamsund", "sea", []),
    ("stamsund", "nusfjord", "foot", [P(68.10, 13.60)]),
    ("nusfjord", "fredvang", "foot", [P(68.06, 13.27)]),
    ("fredvang", "kvalvika", "foot", []),
    ("kvalvika", "reine", "sea", [P(68.02, 13.12), P(67.97, 13.02)]),
    ("reine", "a", "foot", []),
    ("a", "bodo", "sea", [P(67.80, 13.20)]),
]
TRAVEL_FRAMES, PAUSE = 80, 34
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
C = sc.collection


def mat(name, c, roughness=0.85, grain=0.0, scale=40.0, relief=0.0, c2=None, stretch=(1, 1, 1)):
    """hand-painted material: a colour that varies gently (grain) + a slight bump, to avoid a plastic look"""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value = (*c, 1)
    b.inputs["Roughness"].default_value = roughness
    if grain or relief:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = stretch
        nt.links.new(tc.outputs["Object"], mp.inputs[0])
        no = nt.nodes.new("ShaderNodeTexNoise")
        no.inputs["Scale"].default_value = scale
        no.inputs["Detail"].default_value = 8
        no.inputs["Roughness"].default_value = 0.65
        nt.links.new(mp.outputs[0], no.inputs["Vector"])
        n2 = nt.nodes.new("ShaderNodeTexNoise")
        n2.inputs["Scale"].default_value = scale * 0.12
        n2.inputs["Detail"].default_value = 3
        nt.links.new(mp.outputs[0], n2.inputs["Vector"])
        mx = nt.nodes.new("ShaderNodeMath")
        mx.operation = "MULTIPLY"
        nt.links.new(no.outputs[0], mx.inputs[0])
        nt.links.new(n2.outputs[0], mx.inputs[1])
        ra = nt.nodes.new("ShaderNodeValToRGB")
        e = ra.color_ramp.elements
        e[0].position = 0.12
        e[1].position = 0.42
        d = c2 or tuple(v * (1 - grain) for v in c)
        e[0].color = (*d, 1)
        e[1].color = (*tuple(min(1, v * (1 + grain * 0.6)) for v in c), 1)
        nt.links.new(mx.outputs[0], ra.inputs["Fac"])
        nt.links.new(ra.outputs[0], b.inputs["Base Color"])
        if relief:
            bu = nt.nodes.new("ShaderNodeBump")
            bu.inputs["Strength"].default_value = relief
            bu.inputs["Distance"].default_value = 0.02
            nt.links.new(no.outputs[0], bu.inputs["Height"])
            nt.links.new(bu.outputs["Normal"], b.inputs["Normal"])
    return m


SEA = mat("sea", (0.035, 0.23, 0.37), 0.32, 0.45, 5.0, 0.35, (0.02, 0.13, 0.25), (1, 2.6, 1))
GRASS = mat("grass", (0.17, 0.42, 0.12), 0.95, 0.45, 90.0, 0.9, (0.07, 0.24, 0.07))
SAND = mat("sand", (0.80, 0.66, 0.40), 0.95, 0.25, 260.0, 0.6)
ROCK = mat("rock", (0.20, 0.22, 0.25), 0.9, 0.55, 34.0, 0.9, (0.09, 0.10, 0.12), (1, 1, 0.25))
SNOW = mat("snow", (0.88, 0.90, 0.93), 0.7, 0.12, 60.0, 0.4)
RED, YELLOW, WHITE, BLACK, WOOD, ORANGE = (
    mat("red", (0.62, 0.09, 0.07), 0.8, 0.3, 70.0, 0.5, stretch=(1, 12, 1)),
    mat("yellow", (0.86, 0.60, 0.08), 0.8, 0.3, 70.0, 0.5, stretch=(1, 12, 1)),
    mat("white", (0.90, 0.89, 0.85), 0.8, 0.12, 60.0, 0.3),
    mat("black", (0.04, 0.05, 0.07)),
    mat("wood", (0.36, 0.22, 0.11), 0.8, 0.4, 50.0, 0.6, stretch=(1, 1, 8)),
    mat("orange", (0.90, 0.36, 0.06), 0.8, 0.2, 60.0, 0.4),
)


def smooth(o):
    for p in o.data.polygons:
        p.use_smooth = True


def island(cx, cy, rx, ry, rot=0.0, n=40, noise=0.22, h=0.10):
    pts = []
    for i in range(n):
        t = 2 * math.pi * i / n
        r = 1 + noise * (math.sin(3 * t + cx) * 0.5 + math.sin(5 * t + cy * 2) * 0.3 + math.sin(9 * t) * 0.2)
        x, y = rx * r * math.cos(t), ry * r * math.sin(t)
        pts.append((cx + x * math.cos(rot) - y * math.sin(rot), cy + x * math.sin(rot) + y * math.cos(rot)))
    for name, e, z0, z1, m in (("beach", 1.06, -0.02, 0.035, SAND), ("land", 1.0, 0.0, h, GRASS)):
        q = [(cx + (x - cx) * e, cy + (y - cy) * e) for x, y in pts]
        v = [(x, y, z0) for x, y in q] + [(x, y, z1) for x, y in q] + [(cx, cy, z1)]
        f = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)] + [(n + i, n + (i + 1) % n, 2 * n) for i in range(n)]
        me = bpy.data.meshes.new(name)
        me.from_pydata(v, [], f)
        me.materials.append(m)
        o = bpy.data.objects.new(name, me)
        C.objects.link(o)
    return pts


def inside(p, pts):
    x, y = p
    c = False
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            c = not c
    return c


POP = []  # objects that pop out of the ground as the traveller approaches


def cone(x, y, z, r, h, m, seg=7):
    bpy.ops.mesh.primitive_cone_add(vertices=seg, radius1=r, radius2=r * 0.05, depth=h, location=(x, y, z + h / 2), rotation=(0, 0, random.uniform(0, 6)))
    o = bpy.context.active_object
    o.data.materials.append(m)
    POP.append(o)
    return o


def mountains(pts, nb, hmax, avoid=()):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    k = 0
    for _ in range(nb * 30):
        if k >= nb:
            break
        x, y = random.uniform(min(xs), max(xs)), random.uniform(min(ys), max(ys))
        if not inside((x, y), pts) or not all(inside((x + dx, y + dy), pts) for dx, dy in ((0.22, 0), (-0.22, 0), (0, 0.22), (0, -0.22))):
            continue
        if any((x - ex) ** 2 + (y - ey) ** 2 < 0.30**2 for ex, ey in avoid):
            continue
        h = random.uniform(0.35, 1.0) * hmax
        r = h * random.uniform(0.55, 0.75)
        cone(x, y, 0.09, r, h, ROCK)
        cone(x, y, 0.09 + h * 0.62, r * 0.40, h * 0.40, SNOW)
        k += 1


def box(x, y, z, lx, ly, lz, m, rz=0.0):
    bpy.ops.mesh.primitive_cube_add(size=1, location=(x, y, z), rotation=(0, 0, rz))
    o = bpy.context.active_object
    o.scale = (lx, ly, lz)
    o.data.materials.append(m)
    return o


def hut(x, y, m, rz=0.0, s=1.0):
    POP.append(box(x, y, 0.10 + 0.045 * s, 0.11 * s, 0.08 * s, 0.09 * s, m, rz))
    bpy.ops.mesh.primitive_cone_add(
        vertices=4, radius1=0.095 * s, radius2=0.0, depth=0.06 * s, location=(x, y, 0.10 + 0.12 * s), rotation=(0, 0, rz + math.pi / 4)
    )
    o = bpy.context.active_object
    o.scale = (1.15, 0.9, 1)
    o.data.materials.append(BLACK)
    POP.append(o)


# sea
bpy.ops.mesh.primitive_plane_add(size=400, location=(0, 0, 0))
bpy.context.active_object.data.materials.append(SEA)
ET = [l[1] for l in PLACES.values()]
# land: real coastlines (Natural Earth 10m), extruded
from mathutils.geometry import tessellate_polygon

COASTS = [p["exterior"] for p in json.load(open(D + "/toy_island_map_coasts.json"))]


def land(pts, z0, z1, m, name):
    n = len(pts)
    tri = tessellate_polygon([[Vector((x, y, 0)) for x, y in pts]])
    v = [(x, y, z0) for x, y in pts] + [(x, y, z1) for x, y in pts]
    f = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)] + [tuple(n + i for i in t) for t in tri]
    me = bpy.data.meshes.new(name)
    me.from_pydata(v, [], f)
    me.materials.append(m)
    o = bpy.data.objects.new(name, me)
    C.objects.link(o)
    bpy.context.view_layer.objects.active = o
    o.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    o.select_set(False)
    return o


for i, pts in enumerate(COASTS):
    cxm = sum(p[0] for p in pts) / len(pts)
    cym = sum(p[1] for p in pts) / len(pts)
    land(
        [(cxm + (x - cxm) * 1.012 + (0.012 if x > cxm else -0.012), cym + (y - cym) * 1.012 + (0.012 if y > cym else -0.012)) for x, y in pts],
        -0.02,
        0.03,
        SAND,
        f"beach{i}",
    )
    land(pts, 0.0, 0.10, GRASS, f"land{i}")


def on_land(x, y, margin=0.0):
    for pts in COASTS:
        if inside((x, y), pts) and (not margin or all(inside((x + dx, y + dy), pts) for dx, dy in ((margin, 0), (-margin, 0), (0, margin), (0, -margin)))):
            return True
    return False


FIR = mat("fir", (0.05, 0.22, 0.09), 0.95, 0.4, 120.0, 0.8)
k = 0
for _ in range(9000):
    if k >= 520:
        break
    x, y = random.uniform(-5.5, 8.5), random.uniform(-9.5, 6.5)
    if not on_land(x, y, 0.07) or any((x - ex) ** 2 + (y - ey) ** 2 < 0.22**2 for ex, ey in ET):
        continue
    h = random.uniform(0.13, 0.34) * (1.5 if x > 4 else 1.0)
    r = h * random.uniform(0.5, 0.68)
    cone(x, y, 0.09, r, h, ROCK)
    cone(x, y, 0.09 + h * 0.62, r * 0.40, h * 0.40, SNOW)
    k += 1
k = 0
for _ in range(9000):
    if k >= 420:
        break
    x, y = random.uniform(-5.5, 8.5), random.uniform(-9.5, 6.5)
    if on_land(x, y, 0.05) and all((x - ex) ** 2 + (y - ey) ** 2 > 0.16**2 for ex, ey in ET):
        cone(x, y, 0.10, 0.04, 0.14, FIR, 6)
        k += 1
for (x, y), cols in zip(ET, ((WHITE, RED, YELLOW), (YELLOW, RED), (RED, YELLOW, RED), (RED, WHITE), (), (RED, RED, YELLOW), (RED, YELLOW))):
    for i, m in enumerate(cols):
        for trial in range(12):
            cx_, cy_ = x + (0.10 + 0.03 * trial) * math.cos(2.1 * i + 1 + trial), y + (0.10 + 0.03 * trial) * math.sin(2.1 * i + 1 + trial)
            if on_land(cx_, cy_, 0.04):
                hut(cx_, cy_, m, random.uniform(0, 3), 0.8)
                break
PANELS = {}


# tokens: boat and hiker
def group(name):
    e = bpy.data.objects.new(name, None)
    C.objects.link(e)
    return e


boat = group("boat")
for loc, sc_, m in (((0, 0, 0.05), (0.34, 0.14, 0.07), RED), ((-0.02, 0, 0.115), (0.20, 0.10, 0.06), WHITE), ((-0.05, 0, 0.18), (0.05, 0.05, 0.07), BLACK)):
    o = box(0, 0, 0, *sc_, m)
    bpy.ops.object.transform_apply(scale=True)
    bv = o.modifiers.new("b", "BEVEL")
    bv.width = 0.012
    bv.segments = 2
    o.parent = boat
    o.location = loc
boat.scale = (1.25, 1.25, 1.25)
hiker = group("hiker")
hiker.scale = (1.25, 1.25, 1.25)
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.085, segments=24, ring_count=12, location=(0, 0, 0.22))
o = bpy.context.active_object
smooth(o)
o.data.materials.append(YELLOW)
o.parent = hiker
bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.075, depth=0.16, location=(0, 0, 0.10))
o = bpy.context.active_object
smooth(o)
o.data.materials.append(ORANGE)
o.parent = hiker
o = box(0, 0, 0, 0.07, 0.09, 0.11, RED)
o.parent = hiker
o.location = (-0.08, 0, 0.13)


# route, frame by frame
def path(pts, n):
    d = [0.0]
    for p, q in zip(pts[:-1], pts[1:]):
        d.append(d[-1] + math.dist(p, q))
    r = []
    for i in range(n + 1):
        u = i / n
        u = u * u * (3 - 2 * u)
        s = u * d[-1]
        k = max(j for j in range(len(d) - 1) if d[j] <= s + 1e-9)
        t = (s - d[k]) / max(d[k + 1] - d[k], 1e-9)
        r.append((pts[k][0] + (pts[k + 1][0] - pts[k][0]) * t, pts[k][1] + (pts[k + 1][1] - pts[k][1]) * t))
    return r


f = 1
STAGES = []
POS = {}
pins = []
for origin, towards, mode, midpoints in JOURNEYS:
    pts = [PLACES[origin][1]] + midpoints + [PLACES[towards][1]]
    ch = path(pts, TRAVEL_FRAMES)
    f0 = f + PAUSE // 2
    for i, (x, y) in enumerate(ch):
        fr = f0 + i
        POS[fr] = (x, y, mode)
        if i and i % 4 == 0 and i < TRAVEL_FRAMES - 2:
            bpy.ops.mesh.primitive_cylinder_add(vertices=10, radius=0.035, depth=0.012, location=(x, y, 0.112 if on_land(x, y) else 0.008))
            o = bpy.context.active_object
            o.data.materials.append(WHITE if mode == "sea" else ORANGE)
            o.scale = (0, 0, 0)
            o.keyframe_insert("scale", frame=fr)
            o.scale = (1, 1, 1)
            o.keyframe_insert("scale", frame=fr + 4)
    for fr in range(f, f0):
        POS[fr] = (*ch[0], mode)
    f1 = f0 + TRAVEL_FRAMES
    for fr in range(f1, f1 + PAUSE - PAUSE // 2 + 1):
        POS[fr] = (*ch[-1], mode)
    STAGES.append({"from": origin, "towards": towards, "mode": mode, "i0": f, "i1": f1 + PAUSE - PAUSE // 2})
    f = f1 + PAUSE - PAUSE // 2
NB = f
sc.frame_start, sc.frame_end = 1, NB
for o in POP:  # each item pops up when the traveller comes within range
    x, y, z = o.location
    rz = o.rotation_euler.z
    f0 = next((fr for fr in range(1, NB + 1) if (POS[fr][0] - x) ** 2 + (POS[fr][1] - y) ** 2 < 2.3**2), None)
    if f0 is None or f0 <= 2:
        continue
    f0 += int(((x * 7.3 + y * 3.1) % 1) * 14) - 20
    for fr, dz, dr in ((max(1, f0), -1.4, -2.2), (max(2, f0 + 16), 0.035, 0.12), (max(3, f0 + 24), 0.0, 0.0)):
        o.location = (x, y, z + dz)
        o.rotation_euler.z = rz + dr
        o.keyframe_insert("location", frame=fr)
        o.keyframe_insert("rotation_euler", frame=fr)
# shallow depth of field: scale-model look
cd = bpy.data.cameras.new("c")
cd.lens = 42
cd.dof.use_dof = True
cd.dof.aperture_fstop = 0.55
cd.dof.focus_distance = 5.2 + 0.25
cam = bpy.data.objects.new("c", cd)
C.objects.link(cam)
sc.camera = cam
cam.rotation_euler = (math.radians(52), 0, 0)
cx = cy = None
dz = 4.4
for fr in range(1, NB + 1):
    x, y, mode = POS[fr]
    nx, ny, _ = POS[min(NB, fr + 1)]
    ang = math.atan2(ny - y, nx - x) if (nx, ny) != (x, y) else None
    for o, on in ((boat, mode == "sea"), (hiker, mode == "foot")):
        o.location = (
            x,
            y,
            (0.0 if on else -5)
            + ((0.10 if on_land(x, y) else 0.0) + 0.03 * abs(math.sin(fr * 0.5)) if (on and mode == "foot") else 0.012 * math.sin(fr * 0.25) if on else 0),
        )
        o.keyframe_insert("location", frame=fr)
        if ang is not None and on:
            o.rotation_euler = (0, 0, ang)
            o.keyframe_insert("rotation_euler", frame=fr)
    cx, cy = (x, y) if cx is None else (cx + (x - cx) * 0.2, cy + (y - cy) * 0.2)
    v_ = max(math.dist((x, y), POS[min(NB, fr + k_)][:2]) for k_ in (1, 6, 12))
    dz += (4.4 + min(5.5, v_ * 3.2) - dz) * 0.06
    dist = dz
    cd.dof.focus_distance = dist + 0.2
    cd.keyframe_insert("dof.focus_distance", frame=fr)
    cam.location = (cx, cy - dist * math.sin(math.radians(52)) * 0.98 - 0.2, dist * math.cos(math.radians(52)) + 0.55)
    cam.keyframe_insert("location", frame=fr)
s = bpy.data.lights.new("s", "SUN")
s.energy = 2.6
s.angle = 0.25
o = bpy.data.objects.new("s", s)
o.rotation_euler = (math.radians(48), 0, math.radians(35))
C.objects.link(o)
w = bpy.data.worlds.new("w")
sc.world = w
w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.75, 0.86, 1.0, 1)
w.node_tree.nodes["Background"].inputs[1].default_value = 0.55
sc.render.resolution_x, sc.render.resolution_y = W, H
sc.render.engine = "BLENDER_EEVEE"
sc.view_settings.view_transform = "Standard"
sc.render.image_settings.file_format = "JPEG"
sc.render.image_settings.quality = 95
try:
    sc.eevee.taa_render_samples = 32
except Exception:
    pass
if I0 == 1:  # layer of place names: position on screen of each stage and of the traveller, frame by frame
    from bpy_extras.object_utils import world_to_camera_view as w2c

    SCREEN = {k: [] for k in list(PLACES) + ["me"]}
    for i in range(1, NB + 1):
        sc.frame_set(i)
        for k, (_, (x, y)) in PLACES.items():
            c = w2c(sc, cam, Vector((x, y, 0.12)))
            SCREEN[k].append((round(c.x, 4), round(1 - c.y, 4)))
        c = w2c(sc, cam, Vector((POS[i][0], POS[i][1], 0.25)))
        SCREEN["me"].append((round(c.x, 4), round(1 - c.y, 4)))
    json.dump(dict(stages=STAGES, nb=NB, places={k: v[0] for k, v in PLACES.items()}, screen=SCREEN), open(f"{D}/map/stages.json", "w"), ensure_ascii=False)
for i in range(I0, min(I1, NB) + 1):
    sc.frame_set(i)
    sc.render.filepath = f"{D}/map/{i:04d}.jpg"
    bpy.ops.render.render(write_still=True)
