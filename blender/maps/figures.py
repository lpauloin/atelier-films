"""figures.py: vector silhouette -> mesh, skeleton (legs made of two bones), loop of transparent frames.
Usage: blender -b -P blender/maps/figures.py -- work/fig/charrette.json
Keys of the JSON file: w, h (size of the source picture), images (number of frames in the loop), polys (the shapes), os (the bones: n, a, b, parent, sig, amp, per, ph, fold, tx, ty, pt, ik), sol (ground line), coque (hull), roue (wheel), sortie (output path)"""

import bpy, bmesh, json, math, sys
from mathutils import Vector

C = json.load(open(sys.argv[sys.argv.index("--") + 1]))
asp = C["w"] / C["h"]
N = C["images"]
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene


def P(x, y):
    return Vector((x * asp, 1 - y, 0))  # picture (x to the right, y downward) -> XY plane


def ink():
    m = bpy.data.materials.new("ink")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    e = nt.nodes.new("ShaderNodeEmission")
    e.inputs["Color"].default_value = (0.010, 0.007, 0.005, 1)
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(e.outputs[0], o.inputs["Surface"])
    return m


INK = ink()


def form(name, forms, f, cuts=2):
    """shapes [outline, holes…] -> one filled 2D curve per shape (holes stay holes) -> a single mesh dense enough to bend"""
    obs = []
    for k, g in enumerate(forms):
        cu = bpy.data.curves.new(f"{name}{k}", "CURVE")
        cu.dimensions = "2D"
        cu.fill_mode = "BOTH"
        for p in g:
            sp = cu.splines.new("POLY")
            sp.points.add(len(p) - 1)
            sp.use_cyclic_u = True
            for i, q in enumerate(p):
                v = f(*q)
                sp.points[i].co = (v.x, v.y, 0, 1)
        ob = bpy.data.objects.new(f"{name}{k}", cu)
        sc.collection.objects.link(ob)
        obs.append(ob)
    bpy.ops.object.select_all(action="DESELECT")
    for ob in obs:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = obs[0]
    bpy.ops.object.convert(target="MESH")
    bpy.ops.object.join()
    ob = bpy.context.view_layer.objects.active
    ob.name = name
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    for _ in range(cuts):
        bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=1, use_grid_fill=True)
    bm.to_mesh(ob.data)
    bm.free()
    ob.data.materials.clear()
    ob.data.materials.append(INK)
    return ob


body = form("body", C["polys"], P)
V = [v.co.copy() for v in body.data.vertices]
# skeleton
arm = bpy.data.armatures.new("squelette")
ao = bpy.data.objects.new("squelette", arm)
sc.collection.objects.link(ao)
bpy.ops.object.select_all(action="DESELECT")
ao.select_set(True)
bpy.context.view_layer.objects.active = ao
bpy.ops.object.mode_set(mode="EDIT")
root = arm.edit_bones.new("root")
root.head = Vector((asp / 2, 0, 0))
root.tail = Vector((asp / 2, 0.2, 0))
root.align_roll(Vector((0, 0, 1)))
for b in C["bones"]:
    e = arm.edit_bones.new(b["n"])
    e.head = P(*b["a"])
    e.tail = P(*b["b"])
    e.align_roll(Vector((0, 0, 1)))
    e.parent = arm.edit_bones[b["parent"]] if b.get("parent") else root
bpy.ops.object.mode_set(mode="OBJECT")


# weights: each bone holds what is near it; the rest follows the hull (boat) or does not move
def dseg(p, a, b):
    ab = b - a
    t = max(0.0, min(1.0, (p - a).dot(ab) / ab.length_squared))
    return (p - (a + ab * t)).length


G = {b["n"]: body.vertex_groups.new(name=b["n"]) for b in C["bones"]}
G["root"] = body.vertex_groups.new(name="root")
base = "hull" if C.get("hull") else "root"
S = [(b["n"], P(*b["a"]), P(*b["b"]), b["sig"]) for b in C["bones"] if b["n"] != base]
for i, p in enumerate(V):
    w = {}
    for n, a, b, s in S:
        d = dseg(p, a, b)
        if d < 3 * s:
            w[n] = math.exp(-((d / s) ** 2))
    t = sum(w.values())
    if t > 1:
        w = {n: x / t for n, x in w.items()}
        t = 1.0
    for n, x in w.items():
        if x > 0.003:
            G[n].add([i], x, "REPLACE")
    if 1 - t > 0.003:
        G[base].add([i], 1 - t, "REPLACE")
md = body.modifiers.new("squelette", "ARMATURE")
md.object = ao
# animation: a perfect loop of N frames
sc.frame_start, sc.frame_end = 1, N
for b in C["bones"]:
    pb = ao.pose.bones[b["n"]]
    pb.rotation_mode = "XYZ"
    for f in range(1, N + 1):
        q = 2 * math.pi * (f - 1) / b["per"] + b["ph"]
        r = b["amp"] * math.sin(q) + b.get("bend", 0.0) * max(0.0, -math.cos(q)) ** 1.3  # the knee bends while the leg moves forward
        pb.rotation_euler = (0, 0, math.radians(r))
        pb.keyframe_insert("rotation_euler", frame=f)
        if b["tx"] or b["ty"]:
            u = 2 * math.pi * (f - 1) / b["pt"]
            pb.location = (b["tx"] * asp * math.sin(u), b["ty"] * math.sin(u + 1.2), 0)
            pb.keyframe_insert("location", frame=f)
# walking: each foot follows its own path (stance sliding back on the ground, then lift and move forward); the leg follows by inverse kinematics, in the plane
for b in C["bones"]:
    k = b.get("ik")
    if not k:
        continue
    pb = ao.pose.bones[b["n"]]
    top = pb.parent
    for q in (pb, top):
        q.lock_ik_x = True
        q.lock_ik_y = True
    target = bpy.data.objects.new("pied_" + b["n"], None)
    sc.collection.objects.link(target)
    c = pb.constraints.new("IK")
    c.target = target
    c.chain_count = 2
    c.use_stretch = False
    for f in range(1, N + 1):
        p = ((f - 1) / k["per"] - k["phase"]) % 1.0
        ap = k["stance"]
        if p < ap:
            x = k["x0"] - k["step"] / 2 + k["step"] * p / ap
            y = C["ground"]  # foot on the ground: it moves back under the body (the figure faces left)
        else:
            u = (p - ap) / (1 - ap)
            v = u * u * (3 - 2 * u)
            x = k["x0"] + k["step"] / 2 - k["step"] * v
            y = C["ground"] - k["lift"] * math.sin(math.pi * u) ** 1.2  # foot lifted: it comes back to the front
        target.location = P(x, y)
        target.keyframe_insert("location", frame=f)
if C.get("wheel"):
    r = C["wheel"]
    t = r["size"]
    c = P(r["cx"], r["cy"])
    ro = form("wheel", r["polys"], lambda x, y: Vector(((x - 0.5) * t, (0.5 - y) * t, 0)), 0)
    ro.location = (c.x, c.y, 0.01)
    for f in range(1, N + 1):
        ro.rotation_euler = (0, 0, -2 * math.pi * r["turns"] * (f - 1) / N)
        ro.keyframe_insert("rotation_euler", frame=f)
# camera and render
cam = bpy.data.cameras.new("cam")
cam.type = "ORTHO"
margin = 1.22
cam.ortho_scale = asp * margin
co = bpy.data.objects.new("cam", cam)
co.location = (asp / 2, 0.5, 5)
sc.collection.objects.link(co)
sc.camera = co
engines = [i.identifier for i in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
sc.render.engine = next((m for m in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE") if m in engines), engines[0])
sc.render.film_transparent = True
sc.render.resolution_y = int(520 * margin)
sc.render.resolution_x = int(520 * asp * margin)
sc.render.resolution_percentage = 100
sc.view_settings.view_transform = "Standard"
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGBA"
sc.render.filepath = C["output"]
bpy.ops.render.render(animation=True)
print("FINI", C["output"], len(V), "vertices")
