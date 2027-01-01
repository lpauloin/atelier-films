"""lighten_model.py: light versions of glTF models (trees, rocks), to scatter them by the thousand seen from a plane.

Usage:
    blender -b -P lighten_model.py -- FOLDER tree:NAME[:triangles] rock:NAME[:triangles] …

Reads FOLDER/NAME/NAME.gltf and writes FOLDER/NAME/light.blend (one object called NAME, materials included), which
terrain/landscape.py loads instead of the glTF when it exists. 24,000 triangles for a tree and 2,500 for a rock unless
another number is given.
Rocks: plain decimation. Trees: the trunk and the branches are decimated; of the foliage, one leaf out of k is kept,
enlarged by the square root of k, to keep the same mass of green (decimating leaves tears them). A material whose name
contains "leaves" or "leaf" is foliage.
"""

import bpy, sys, os, math, numpy as np

ARGS = sys.argv[sys.argv.index("--") + 1 :]
len(ARGS) > 1 or sys.exit("usage: blender -b -P lighten_model.py -- FOLDER tree:NAME[:triangles] rock:NAME[:triangles] …")
D = os.path.join(os.path.abspath(ARGS[0]), "")


def islands(n, F):
    """island number (leaf) of each vertex, by spreading the smallest index"""
    lab = np.arange(n)
    while True:
        m = lab[F].min(1)
        l2 = lab.copy()
        for k in range(3):
            np.minimum.at(l2, F[:, k], m)
        l2 = l2[l2]
        if (l2 == lab).all():
            return lab
        lab = l2


def decimate(o, target):
    t = sum(len(p.vertices) - 2 for p in o.data.polygons)
    if t <= target:
        return
    bpy.ops.object.select_all(action="DESELECT")
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    m = o.modifiers.new("d", "DECIMATE")
    m.ratio = target / t
    bpy.ops.object.modifier_apply(modifier="d")


def thin_leaves(o, target, r):
    me = o.data
    n = len(me.vertices)
    V = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", V)
    V = V.reshape(-1, 3)
    me.calc_loop_triangles()
    nt = len(me.loop_triangles)
    F = np.empty(nt * 3, np.int32)
    me.loop_triangles.foreach_get("vertices", F)
    F = F.reshape(-1, 3)
    # vertices are doubled at the seams: weld by position to find whole leaves again
    _, inv = np.unique(np.round(V, 5), axis=0, return_inverse=True)
    inv = inv.ravel()
    lab = islands(int(inv.max()) + 1, inv[F])[inv]
    u, li = np.unique(lab, return_inverse=True)
    k = max(1.0, nt / target)
    g = r.random(len(u)) < 1 / k
    c = np.zeros((len(u), 3))
    cn = np.bincount(li, minlength=len(u))[:, None]
    for a in range(3):
        c[:, a] = np.bincount(li, V[:, a], len(u))
    c /= cn
    V = (c[li] + (V - c[li]) * min(2.6, math.sqrt(k))).astype(np.float32)
    me.vertices.foreach_set("co", V.ravel())
    me.update()
    import bmesh

    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    gs = g[li]
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not gs[v.index]], context="VERTS")
    bm.to_mesh(me)
    bm.free()
    me.update()
    print("   leaves", len(u), "->", int(g.sum()), flush=True)


for a in ARGS[1:]:
    q = a.split(":")
    kind, name = q[0], q[1]
    target = int(q[2]) if len(q) > 2 else (24000 if kind == "tree" else 2500)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    r = np.random.default_rng(3)
    bpy.ops.import_scene.gltf(filepath=D + name + "/" + name + ".gltf")
    L = [o for o in bpy.data.objects if o.type == "MESH"]
    for o in L:
        mw = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = mw
    tot = lambda: sum(sum(len(p.vertices) - 2 for p in o.data.polygons) for o in L)
    t0 = tot()
    for o in L:
        names = " ".join(m.name.lower() for m in o.data.materials if m)
        print("  ", o.name, "|", names, "|", len(o.data.polygons), flush=True)
        if kind == "tree" and ("leaves" in names or "leaf" in names):
            thin_leaves(o, target * 0.75, r)
        else:
            decimate(o, target * 0.25 / max(1, len(L) - 1) if kind == "tree" else target / len(L))
    t1 = tot()
    bpy.ops.object.select_all(action="DESELECT")
    for o in L:
        o.select_set(True)
    bpy.context.view_layer.objects.active = L[0]
    if len(L) > 1:
        bpy.ops.object.join()
    o = L[0]
    o.name = name
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    for i in bpy.data.images:
        if i.filepath:
            i.filepath = bpy.path.abspath(i.filepath)
    bpy.data.libraries.write(D + name + "/light.blend", {o}, path_remap="ABSOLUTE")
    print("LIGHT", name, t0, "->", t1, "triangles", flush=True)
