"""route_overview_map.py: northern Europe seen from above, the route Paris -> Oslo -> Bodø, then a dive towards the Lofoten islands
(it joins up with frame 1 of toy_island_map.py).

Usage:
    blender -b -P route_overview_map.py -- i0 i1
Renders frames i0 to i1 to europe/0001.jpg... next to this script. When i0 is 1 it also writes europe/screen.json: the
position on screen of each landmark for each frame (for the layer of place names).
There is no scenario file: landmasses and points come from route_overview_map.json.
"""

import bpy, math, sys, os, json
from mathutils import Vector
from mathutils.geometry import tessellate_polygon

a = sys.argv[sys.argv.index("--") + 1 :]
I0, I1 = int(a[0]), int(a[1])
D = os.path.dirname(os.path.abspath(__file__))
NB = 210
E = json.load(open(D + "/route_overview_map.json"))
PT = E["pts"]
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
C = sc.collection


def mat(name, c, roughness, grain, scale, relief, c2, stretch=(1, 1, 1)):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Roughness"].default_value = roughness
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
    e[0].color = (*c2, 1)
    e[1].color = (*tuple(min(1, v * (1 + grain * 0.6)) for v in c), 1)
    nt.links.new(mx.outputs[0], ra.inputs["Fac"])
    nt.links.new(ra.outputs[0], b.inputs["Base Color"])
    bu = nt.nodes.new("ShaderNodeBump")
    bu.inputs["Strength"].default_value = relief
    bu.inputs["Distance"].default_value = 0.02
    nt.links.new(no.outputs[0], bu.inputs["Height"])
    nt.links.new(bu.outputs["Normal"], b.inputs["Normal"])
    return m


SEA = mat("sea", (0.035, 0.23, 0.37), 0.32, 0.45, 0.5, 0.35, (0.02, 0.13, 0.25), (1, 2.6, 1))
GRASS = mat("grass", (0.17, 0.42, 0.12), 0.95, 0.45, 3.0, 0.9, (0.07, 0.24, 0.07))
SAND = mat("sand", (0.80, 0.66, 0.40), 0.95, 0.25, 9.0, 0.6, (0.6, 0.5, 0.3))
WHITE = bpy.data.materials.new("white")
WHITE.use_nodes = True
next(n for n in WHITE.node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Base Color"].default_value = (0.92, 0.92, 0.88, 1)
bpy.ops.mesh.primitive_plane_add(size=9000, location=(0, 0, 0))
bpy.context.active_object.data.materials.append(SEA)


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


for i, pts in enumerate(E["lands"]):
    land(pts, 0.0, 0.10, GRASS, f"t{i}")


# route as dots: Paris -> Oslo -> Bodø (they appear one by one)
def seg(p, q, f0, f1, n):
    for i in range(1, n):
        u = i / n
        x, y = p[0] + (q[0] - p[0]) * u, p[1] + (q[1] - p[1]) * u
        bpy.ops.mesh.primitive_cylinder_add(vertices=14, radius=2.0, depth=0.3, location=(x, y, 0.3))
        o = bpy.context.active_object
        o.data.materials.append(WHITE)
        fr = f0 + (f1 - f0) * u
        o.scale = (0, 0, 0)
        o.keyframe_insert("scale", frame=fr)
        o.scale = (1, 1, 1)
        o.keyframe_insert("scale", frame=fr + 5)
        # they shrink during the dive
        for k, r in ((128, 1.0), (160, 0.0)):
            o.scale = (r, r, r)
            o.keyframe_insert("scale", frame=k)


seg(PT["paris"], PT["oslo"], 30, 70, 14)
seg(PT["oslo"], PT["bodo"], 78, 112, 10)
cd = bpy.data.cameras.new("c")
cd.lens = 42
cd.clip_end = 5000
cam = bpy.data.objects.new("c", cd)
C.objects.link(cam)
sc.camera = cam
bx, by = PT["bodo"]
vx, vy = PT["view"]
smooth = lambda u: u * u * (3 - 2 * u)
for fr in range(1, NB + 1):
    u = smooth(min(1.0, max(0.0, (fr - 118) / 86)))
    d = math.exp(math.log(470) * (1 - u) + math.log(4.4) * u)
    ti = math.radians(12 + (52 - 12) * u)
    tx, ty = vx + (bx - vx) * smooth(min(1, u * 1.6)), vy + (by - vy) * smooth(min(1, u * 1.6))
    cam.rotation_euler = (ti, 0, 0)
    cam.location = (tx, ty - d * math.sin(ti) * 0.98 - 0.2 * u, d * math.cos(ti) + 0.55 * u)
    cam.keyframe_insert("location", frame=fr)
    cam.keyframe_insert("rotation_euler", frame=fr)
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
sc.render.resolution_x, sc.render.resolution_y = (int(a[2]), int(a[3])) if len(a) > 3 else (1920, 1080)
sc.render.engine = "BLENDER_EEVEE"
sc.view_settings.view_transform = "Standard"
sc.render.image_settings.file_format = "JPEG"
sc.render.image_settings.quality = 95
sc.frame_start, sc.frame_end = 1, NB
try:
    sc.eevee.taa_render_samples = 32
except Exception:
    pass
if I0 == 1:
    from bpy_extras.object_utils import world_to_camera_view as w2c

    R = {k: [] for k in PT}
    for i in range(1, NB + 1):
        sc.frame_set(i)
        for k, (x, y) in PT.items():
            c = w2c(sc, cam, Vector((x, y, 0.12)))
            R[k].append((round(c.x, 4), round(1 - c.y, 4)))
    json.dump(dict(nb=NB, screen=R), open(f"{D}/europe/screen.json", "w"))
for i in range(I0, min(I1, NB) + 1):
    sc.frame_set(i)
    sc.render.filepath = f"{D}/europe/{i:04d}.jpg"
    bpy.ops.render.render(write_still=True)
