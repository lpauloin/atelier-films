"""lantern_field.py: field of paper lanterns at night: photos with feathered edges float among the lanterns and gently change pose (wedding film C).
Usage: blender -b --factory-startup -P lantern_field.py -- scenario.json out_dir 0,1,2… width height samples   (0,1,2… = the frames to render)
Scenario: photos [{x, y, z, l, h, angle, imgs […], mask, pose [[weight of picture k] per frame], lum […], vis […]}], cam [[x, y, z, target x, y, z, focal length, aperture, focus distance]] per frame, settled (number of lanterns set in the grass)"""

import bpy, sys, os, json, math, time, numpy as np
from mathutils import Vector, Quaternion

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../lib")
from bl_setup import frame_list_args, cycles_scene, not_cpu, linker
from bl_materials import node_of_type as tr, emissive_principled as princ
from bl_world import night_gradient_world

a, S, OUT, IM, W, H, SP = frame_list_args()
sc, pr, cy = cycles_scene(not_cpu)
cy.samples = SP
sc.render.use_persistent_data = True
cy.use_denoising = True
cy.denoising_use_gpu = True
cy.max_bounces = 5
cy.transparent_max_bounces = 16
cy.diffuse_bounces = 2
cy.glossy_bounces = 3
cy.sample_clamp_indirect = 2.5
cy.sample_clamp_direct = 12
sc.render.resolution_x, sc.render.resolution_y = W, H
sc.render.resolution_percentage = 100
sc.view_settings.view_transform = "Standard"
sc.render.image_settings.file_format = "JPEG"
sc.render.image_settings.quality = 96
g = np.random.default_rng(S.get("seed", 3))
night_gradient_world(sc)


link = linker(sc)


def lantern(c, em):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=40, ring_count=44, radius=1.0)
    o = bpy.context.object
    me = o.data
    for v in me.vertices:
        z = v.co.z
        an = abs(math.sin(math.acos(max(-1, min(1, z))) * 11))
        k = 1 - 0.035 * (1 - an) ** 2
        v.co.x *= k
        v.co.y *= k
        v.co.z *= 0.93
        if abs(v.co.z) > 0.885:
            v.co.z = math.copysign(0.885, v.co.z)
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    m = bpy.data.materials.new("p")
    m.use_nodes = True
    nt = m.node_tree
    N = nt.nodes
    N.clear()
    L = nt.links.new
    ou = N.new("ShaderNodeOutputMaterial")
    e = N.new("ShaderNodeEmission")
    lw = N.new("ShaderNodeLayerWeight")
    lw.inputs[0].default_value = 0.42
    ra = N.new("ShaderNodeValToRGB")
    L(lw.outputs[1], ra.inputs[0])
    q = ra.color_ramp.elements
    q[0].color = (*[min(1, 0.42 + 0.75 * v) if em else v for v in c], 1)
    q[1].position = 0.9
    q[1].color = (*[v * 0.42 for v in c], 1)
    u = q.new(0.38)
    u.color = (*c, 1)
    tc = N.new("ShaderNodeTexCoord")
    sx = N.new("ShaderNodeSeparateXYZ")
    L(tc.outputs["Object"], sx.inputs[0])
    ac = N.new("ShaderNodeMath")
    ac.operation = "ARCCOSINE"
    dv = N.new("ShaderNodeMath")
    dv.operation = "DIVIDE"
    dv.inputs[1].default_value = 0.93
    L(sx.outputs[2], dv.inputs[0])
    L(dv.outputs[0], ac.inputs[0])
    mu = N.new("ShaderNodeMath")
    mu.operation = "MULTIPLY"
    mu.inputs[1].default_value = 11.0
    L(ac.outputs[0], mu.inputs[0])
    si = N.new("ShaderNodeMath")
    si.operation = "SINE"
    L(mu.outputs[0], si.inputs[0])
    ab = N.new("ShaderNodeMath")
    ab.operation = "ABSOLUTE"
    L(si.outputs[0], ab.inputs[0])
    mr = N.new("ShaderNodeMapRange")
    mr.inputs[2].default_value = 0.28
    mr.inputs[3].default_value = 0.62
    mr.inputs[4].default_value = 1.0
    L(ab.outputs[0], mr.inputs[0])
    mr.inputs[1].default_value = 0.0
    mm = N.new("ShaderNodeMath")
    mm.operation = "MULTIPLY"
    mm.inputs[1].default_value = em
    L(mr.outputs[0], mm.inputs[0])
    L(ra.outputs[0], e.inputs[0])
    L(mm.outputs[0], e.inputs[1])
    L(e.outputs[0], ou.inputs[0])
    me.materials.append(m)
    bpy.data.objects.remove(o)
    return me


LA = [lantern(c, e) for c, e in (((0.010, 0.085, 0.80), 1.15), ((0.015, 0.42, 0.74), 1.05), ((0.55, 0.74, 1.0), 0.95), ((0.02, 0.20, 0.95), 1.1))]
am = princ("bulb", (1.0, 0.74, 0.42), 0.4, 0, 9.0)
bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=1.0)
AM = bpy.context.object.data
bpy.data.objects.remove(bpy.context.object)
AM.materials.append(am)
thread = princ("thread", (0.004, 0.008, 0.02), 0.6)
bpy.ops.mesh.primitive_plane_add(size=300)
so = bpy.context.object
ms = princ("grass", (0.012, 0.040, 0.085), 0.55)
so.data.materials.append(ms)
N_ = ms.node_tree
no = N_.nodes.new("ShaderNodeTexNoise")
no.inputs["Scale"].default_value = 900.0
no.inputs["Detail"].default_value = 4.0
bu = N_.nodes.new("ShaderNodeBump")
bu.inputs["Strength"].default_value = 0.8
bu.inputs["Distance"].default_value = 0.05
N_.links.new(no.outputs[0], bu.inputs["Height"])
N_.links.new(bu.outputs[0], tr(N_.nodes, "BSDF_PRINCIPLED").inputs["Normal"])
cd_ = N_.nodes.new("ShaderNodeCameraData")
mr_ = N_.nodes.new("ShaderNodeMapRange")
mr_.interpolation_type = "SMOOTHERSTEP"
mr_.inputs[1].default_value = 5.0
mr_.inputs[2].default_value = 48.0
N_.links.new(cd_.outputs["View Distance"], mr_.inputs[0])
eb_ = N_.nodes.new("ShaderNodeEmission")
eb_.inputs[0].default_value = (0.012, 0.075, 0.28, 1)
mb_ = N_.nodes.new("ShaderNodeMixShader")
N_.links.new(mr_.outputs[0], mb_.inputs[0])
N_.links.new(tr(N_.nodes, "BSDF_PRINCIPLED").outputs[0], mb_.inputs[1])
N_.links.new(eb_.outputs[0], mb_.inputs[2])
N_.links.new(mb_.outputs[0], tr(N_.nodes, "OUTPUT_MATERIAL").inputs[0])  # the ground fades into the blue haze
CH = np.array(S["cam"])[::3, :3]
PH = S["photos"]
YM = max(p["y"] for p in PH)


def free(p, r):
    """far from the camera, and never between it and a photo"""
    p = np.array(p)
    if np.min(np.linalg.norm(CH - p, axis=1)) < 1.25 + r:
        return False
    for q in PH:
        for dx in (-0.42, -0.2, 0, 0.2, 0.42):
            for zz in (0.35, 0.75):
                c = np.array([q["x"] + dx * q["l"], q["y"], q["z"] + zz * q["h"]])
                K = CH[(CH[:, 1] < q["y"] - 1.2) & (CH[:, 1] > q["y"] - 8)]
                if not len(K):
                    continue
                d = c - K
                l = np.linalg.norm(d, axis=1)
                d = d / l[:, None]
                e = p - K
                s = np.sum(e * d, 1)
                k = np.linalg.norm(e - s[:, None] * d, axis=1)
                if np.any((s > 0) & (s < l) & (k < r + 0.30 * s / l)):
                    return False
    return True


placed = 0


def garland(A, B, sag, n, lamp):
    global placed
    P = [A + (B - A) * t - np.array([0, 0, sag * 4 * t * (1 - t)]) for t in np.linspace(0, 1, n)]
    cu = bpy.data.curves.new("f", "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = 0.006
    sp = cu.splines.new("POLY")
    sp.points.add(n - 1)
    for i, p in enumerate(P):
        sp.points[i].co = (*p, 1)
        if i % 2:
            o = link(bpy.data.objects.new("a", AM))
            o.location = p - np.array([0, 0, 0.06])
            o.scale = (0.026,) * 3
        elif lamp and 0 < i < n - 1 and g.random() < 0.72:
            r = g.uniform(0.17, 0.30)
            q = p - np.array([0, 0, r + g.uniform(0.03, 0.35)])
            if free(q, r):
                o = link(bpy.data.objects.new("l", LA[g.choice(4, p=[0.32, 0.30, 0.16, 0.22])]))
                o.location = q
                o.scale = (r,) * 3
                o.rotation_euler = (g.normal(0, 0.08), g.normal(0, 0.08), 0)
                placed += 1
    cu.materials.append(thread)
    link(bpy.data.objects.new("f", cu))


TR = S.get("holes", [])
y = S.get("start", -5.0)
while y < YM + 26:  # garlands across the path, higher than the photos
    if any(b < y < c for b, c in TR):
        y += 1.55
        continue
    garland(
        np.array([-7.5, y + g.uniform(-1, 1), g.uniform(4.0, 4.9)]), np.array([7.5, y + g.uniform(-1, 1), g.uniform(4.0, 4.9)]), g.uniform(0.5, 1.0), 25, True
    )
    y += 1.55
for s_ in (-1, 1):  # and along the sides, lower
    for x, z in ((4.2, 3.0), (6.0, 2.6), (8.5, 3.6)):
        y = S.get("start", -5.0)
        while y < YM + 24:
            L_ = g.uniform(4.5, 6.5)
            garland(
                np.array([s_ * x + g.uniform(-0.4, 0.4), y, z + g.uniform(-0.3, 0.5)]),
                np.array([s_ * x + g.uniform(-0.4, 0.4), y + L_, z + g.uniform(-0.3, 0.5)]),
                g.uniform(0.4, 0.9),
                13,
                True,
            )
            y += L_
for i in range(S.get("settled", 60)):  # a few lanterns set in the grass
    r = g.uniform(0.13, 0.24)
    p = (g.uniform(1.2, 9) * g.choice([-1, 1]), g.uniform(-4, YM + 10), r * 0.9)
    if free(p, r):
        o = link(bpy.data.objects.new("l", LA[g.choice(4)]))
        o.location = p
        o.scale = (r,) * 3
        placed += 1
for i in range(500):
    o = link(bpy.data.objects.new("a", AM))
    o.location = (g.uniform(9, 40) * g.choice([-1, 1]), g.uniform(-5, YM + 45), g.uniform(0.2, 7))
    o.scale = (g.uniform(0.012, 0.03),) * 3
print("lanterns", placed)
CA = []
for i, A in enumerate(PH):
    m = bpy.data.materials.new("g%d" % i)
    m.use_nodes = True
    nt = m.node_tree
    N = nt.nodes
    N.clear()
    L = nt.links.new
    o = N.new("ShaderNodeOutputMaterial")
    previous = None
    F = []
    for k, f in enumerate(A["imgs"]):
        t = N.new("ShaderNodeTexImage")
        t.image = bpy.data.images.load(f)
        t.extension = "EXTEND"
        if previous is None:
            previous = t.outputs[0]
        else:
            x = N.new("ShaderNodeMix")
            x.data_type = "RGBA"
            L(previous, x.inputs[6])
            L(t.outputs[0], x.inputs[7])
            previous = x.outputs[2]
            F.append(x.inputs[0])
    q = N.new("ShaderNodeTexImage")
    q.image = bpy.data.images.load(A["mask"])
    q.image.colorspace_settings.name = "Non-Color"
    q.extension = "EXTEND"
    em = N.new("ShaderNodeEmission")
    mu = N.new("ShaderNodeMath")
    mu.operation = "MULTIPLY"
    tp = N.new("ShaderNodeBsdfTransparent")
    mx = N.new("ShaderNodeMixShader")
    L(previous, em.inputs[0])
    L(q.outputs[0], mu.inputs[0])
    L(mu.outputs[0], mx.inputs[0])
    L(tp.outputs[0], mx.inputs[1])
    L(em.outputs[0], mx.inputs[2])
    L(mx.outputs[0], o.inputs[0])
    l, h = A["l"], A["h"]
    me = bpy.data.meshes.new("c")
    me.from_pydata([(-l / 2, 0, 0), (l / 2, 0, 0), (l / 2, 0, h), (-l / 2, 0, h)], [], [(0, 1, 2, 3)])
    uv = me.uv_layers.new()
    [setattr(uv.data[k], "uv", c) for k, c in enumerate([(0, 0), (1, 0), (1, 1), (0, 1)])]
    me.materials.append(m)
    ob = link(bpy.data.objects.new("c", me))
    ob.location = (A["x"], A["y"], A["z"])
    ob.rotation_euler = (0, 0, A["angle"])
    ob.visible_diffuse = False
    ob.visible_glossy = False
    CA.append((ob, em.inputs[1], mu.inputs[1], F, A))
ca = bpy.data.cameras.new("c")
ca.sensor_width = 36.0
ca.dof.use_dof = True
ca.clip_start = 0.02
co = link(bpy.data.objects.new("c", ca))
sc.camera = co
T0 = time.time()
co.rotation_mode = "QUATERNION"
ca.dof.aperture_fstop = S["cam"][0][7]
sc.render.use_motion_blur = True
sc.render.motion_blur_shutter = S.get("shutter", 0.45)
pq = None
for f in (
    range(max(0, IM[0] - 2), min(len(S["cam"]), IM[-1] + 3))
    if IM == list(range(IM[0], IM[-1] + 1))
    else sorted({k for i in IM for k in range(max(0, i - 1), min(len(S["cam"]), i + 2))})
):  # path set as keyframes for the motion blur
    x, y, z, X, Y, Z, fo, aperture, mp, ro = (S["cam"][f] + [0.0])[:10]
    q = (Vector((X, Y, Z)) - Vector((x, y, z))).to_track_quat("-Z", "Y") @ Quaternion((0, 0, 1), ro)
    q = -q if pq is not None and q.dot(pq) < 0 else q
    pq = q.copy()
    co.location = (x, y, z)
    co.rotation_quaternion = q
    ca.lens = fo
    ca.dof.focus_distance = mp
    co.keyframe_insert("location", frame=f + 1)
    co.keyframe_insert("rotation_quaternion", frame=f + 1)
    ca.keyframe_insert("lens", frame=f + 1)
    ca.dof.keyframe_insert("focus_distance", frame=f + 1)
for f in IM:
    sc.frame_set(f + 1)
    for o, e, v, F, A in CA:
        e.default_value = A["lum"][f]
        v.default_value = A["vis"][f]
        o.hide_render = A["vis"][f] < 0.004
        for k, q in enumerate(F):
            q.default_value = A["pose"][f][k]
    sc.render.filepath = f"{OUT}/{f:04d}.jpg"
    bpy.ops.render.render(write_still=True)
print("TIME", round((time.time() - T0) / len(IM), 2), "s per frame")
