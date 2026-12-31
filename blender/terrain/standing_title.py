"""standing_title.py: the title alone, 3D gold under a real sky, on a transparent background (PNG). Same camera as real_terrain.py.

Usage:
    blender -b -P standing_title.py -- scenario.json out/ start end W H samples frame_step
The eight arguments are all required. Frames are written to out/i0000.png (RGBA) and "FRAME n" is printed after each one.

Scenario keys:
    "camera"    as in real_terrain.py: [[frame, x, y, z, tx, ty, tz, focal], ...]; "monotone" and "images" are read too
    "title"     {"mesh": .npz mesh of the letters, "pos": [x, y, z], "height": height in km, "az": facing azimuth [184],
                "sky": .hdr sky image}
                optional entries of "title": "gold1", "gold2" the two gold tints, "roughness" [min, max], "hammered" hammered
                bump [0.25], "sun" [3] and "reflection" [5] lamp strengths, "strength" strength of the sky [1], "exposure" [0],
                "from", "over": the frame where the sky starts turning and for how many frames [50, 100], "turn": its starting angle
"""

import bpy, sys, json, math, os, numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../lib")
from bl_setup import script_args, metal_devices, only_metal
from bl_camera import new_camera, motion_blur

a = script_args()
S = json.load(open(a[0]))
OUT = a[1]
I0, I1, W, H, N, FRAME_STEP = map(int, a[2:8])
T = S["title"]
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
Z = np.load(T["mesh"])
v, f = Z["v"] * T["height"], Z["f"]
me = bpy.data.meshes.new("title")
me.vertices.add(len(v))
me.vertices.foreach_set("co", v.ravel())
me.loops.add(f.size)
me.loops.foreach_set("vertex_index", f.ravel())
me.polygons.add(len(f))
me.polygons.foreach_set("loop_start", np.arange(0, f.size, 4, dtype=np.int32))
li = np.zeros(len(f), bool)
li[: int(Z["nf"])] = True
me.polygons.foreach_set("use_smooth", li)
me.update()
me.validate()
o = bpy.data.objects.new("title", me)
sc.collection.objects.link(o)
o.location = T["pos"]
o.rotation_euler = (math.pi / 2, 0, math.radians(180 - T.get("az", 184)))
m = bpy.data.materials.new("or")
m.use_nodes = True
nt = m.node_tree
L = nt.links.new
b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
nd = lambda t: nt.nodes.new(t)
b.inputs["Metallic"].default_value = 1
tc = nd("ShaderNodeTexCoord")


def noise(e, d, x0, x1, y0, y1, vec=None):
    q = nd("ShaderNodeTexNoise")
    q.inputs["Scale"].default_value = e
    q.inputs["Detail"].default_value = d
    L(vec or tc.outputs["Object"], q.inputs["Vector"])
    k = nd("ShaderNodeMapRange")
    L(q.outputs[0], k.inputs[0])
    for i, z in enumerate((x0, x1, y0, y1)):
        k.inputs[i + 1].default_value = z
    return k.outputs[0]


# patinated gold: uneven tint and polish
mx = nd("ShaderNodeMix")
mx.data_type = "RGBA"
L(noise(2.6, 8, 0.35, 0.65, 0, 1), mx.inputs[0])
mx.inputs[6].default_value = (*T.get("gold1", [1.0, 0.56, 0.13]), 1)
mx.inputs[7].default_value = (*T.get("gold2", [0.93, 0.43, 0.07]), 1)
L(mx.outputs[2], b.inputs["Base Color"])
L(noise(5, 9, 0.3, 0.7, *T.get("roughness", [0.13, 0.30])), b.inputs["Roughness"])
mp = nd("ShaderNodeMapping")
mp.inputs["Scale"].default_value = (1, 1, 1)
L(tc.outputs["Object"], mp.inputs[0])
bu = nd("ShaderNodeBump")
bu.inputs["Strength"].default_value = T.get("hammered", 0.25)
bu.inputs["Distance"].default_value = 0.012
L(noise(9, 6, 0.3, 0.7, 0, 1, mp.outputs[0]), bu.inputs["Height"])
L(bu.outputs[0], b.inputs["Normal"])
me.materials.append(m)
w = bpy.data.worlds.new("sky")
sc.world = w
w.use_nodes = True
n2 = w.node_tree
bg = next(n for n in n2.nodes if n.type == "BACKGROUND")
en = n2.nodes.new("ShaderNodeTexEnvironment")
en.image = bpy.data.images.load(os.path.abspath(T["sky"]))
t2 = n2.nodes.new("ShaderNodeTexCoord")
m2 = n2.nodes.new("ShaderNodeMapping")
n2.links.new(t2.outputs["Generated"], m2.inputs[0])
n2.links.new(m2.outputs[0], en.inputs[0])
n2.links.new(en.outputs[0], bg.inputs[0])
bg.inputs[1].default_value = T.get("strength", 1.0)


def lamp(n, az, el, f, c, an):
    s = bpy.data.lights.new(n, "SUN")
    s.energy = f
    s.angle = an
    s.color = c
    q = bpy.data.objects.new(n, s)
    sc.collection.objects.link(q)
    return q


def turn(q, az, el):
    A, E = math.radians(az), math.radians(el)
    q.rotation_euler = Vector((math.sin(A) * math.cos(E), math.cos(A) * math.cos(E), math.sin(E))).to_track_quat("Z", "Y").to_euler()


k1 = lamp("sun", 0, 0, T.get("sun", 3.0), (1, 0.82, 0.58), 0.05)
k2 = lamp("reflection", 0, 0, T.get("reflection", 5.0), (1, 0.93, 0.78), 0.10)
turn(k1, 112, 24)
cam, co = new_camera(sc, "cam")
cam.clip_end = 200
cam.clip_start = 0.002
cam.sensor_width = 36


def curve(K, t):
    K = np.array(K, float)
    x, y = K[:, 0], K[:, 1:]
    if len(x) == 1 or t <= x[0]:
        return y[0]
    if t >= x[-1]:
        return y[-1]
    d = np.diff(y, axis=0) / np.diff(x)[:, None]
    m = np.zeros_like(y)
    m[1:-1] = np.where(d[:-1] * d[1:] > 0, 2 * d[:-1] * d[1:] / (d[:-1] + d[1:] + 1e-12), 0) if S.get("monotone") else (d[:-1] + d[1:]) / 2
    i = int(np.searchsorted(x, t)) - 1
    hh = x[i + 1] - x[i]
    u = (t - x[i]) / hh
    return (2 * u**3 - 3 * u * u + 1) * y[i] + (u**3 - 2 * u * u + u) * hh * m[i] + (3 * u * u - 2 * u**3) * y[i + 1] + (u**3 - u * u) * hh * m[i + 1]


def pose(i):
    q = curve(S["camera"], i)
    co.location = q[:3]
    co.rotation_euler = (Vector(q[3:6]) - Vector(q[:3])).to_track_quat("-Z", "Y").to_euler()
    cam.lens = q[6]


r = sc.render
r.engine = "CYCLES"
c = sc.cycles
p = metal_devices(only_metal)
c.device = "GPU"
c.samples = N
c.use_denoising = True
c.max_bounces = 5
r.resolution_x, r.resolution_y, r.resolution_percentage = W, H, 100
r.film_transparent = True
r.image_settings.file_format = "PNG"
r.image_settings.color_mode = "RGBA"
sc.view_settings.view_transform = "Standard"
sc.view_settings.look = "None"
sc.view_settings.exposure = T.get("exposure", 0)
r.use_persistent_data = True
for i in S["images"] if S.get("images") else range(I0, I1, FRAME_STEP):
    # the sky turns slowly: the reflections slide along the edges
    u = min(max((i - T.get("from", 50)) / T.get("over", 100), 0), 1)
    turn(k2, 120 + u * 130, 22)
    m2.inputs["Rotation"].default_value = (0, 0, math.radians(T.get("turn", 0) + u * 40))
    motion_blur(sc, co, cam, pose, i)
    r.filepath = f"{OUT}/i{i:04d}.png"
    bpy.ops.render.render(write_still=True)
    print("FRAME", i, flush=True)
