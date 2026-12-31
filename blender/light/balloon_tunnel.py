"""balloon_tunnel.py: tunnel of arches of real balloons, a cut-out group under each arch, at night (wedding film C).
Usage: blender -b --factory-startup -P balloon_tunnel.py -- scenario.json out_dir 0,1,2… width height samples   (0,1,2… = the frames to render)
Scenario: arches [{y, img, masque (mask), l, h, x, lum [0..1 per frame], vis [0..1 per frame]}] (meters), cam [[x, y, z, target x, y, z, focal length mm, aperture, focus distance]] per frame, rayon (radius), top (height)"""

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


# a balloon: sphere stretched toward the knot
def balloon(m):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=28, ring_count=18, radius=1.0)
    o = bpy.context.object
    me = o.data
    for v in me.vertices:
        z = v.co.z
        k = 1 - 0.20 * max(0, -z) ** 2.2
        v.co.x *= k
        v.co.y *= k
        v.co.z = z * (1.10 if z < 0 else 1.02)
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.materials.append(m)
    bpy.data.objects.remove(o)
    return me


PAL = [((0.80, 0.88, 0.98), 3), ((0.30, 0.60, 0.95), 3), ((0.05, 0.24, 0.85), 3), ((0.02, 0.55, 0.72), 2), ((0.012, 0.055, 0.42), 2)]
BA = [balloon(princ("b%d" % i, c, 0.24, 0, 0.035, 0.6)) for i, (c, _) in enumerate(PAL)]
PO = np.array([p for _, p in PAL], float)
PO /= PO.sum()
am = princ("bulb", (1.0, 0.72, 0.38), 0.4, 0, 14.0)
bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=1.0)
AM = bpy.context.object.data
bpy.data.objects.remove(bpy.context.object)
AM.materials.append(am)
R, HT = S["radius"], S["height"]


def arch(y):
    L = []
    n = 400
    t = np.linspace(0, 1, n)
    hd = HT - R
    tot = 2 * hd + math.pi * R

    def pt(s):
        s = s * tot
        if s < hd:
            return np.array([-R, 0, s]), np.array([0, 0, 1.0])
        if s > tot - hd:
            return np.array([R, 0, tot - s]), np.array([0, 0, -1.0])
        a_ = math.pi - (s - hd) / R
        return np.array([R * math.cos(a_), 0, hd + R * math.sin(a_)]), np.array([math.sin(a_), 0, -math.cos(a_)])

    N = int(tot / 0.235)
    for i in range(N):
        p, d = pt((i + 0.5) / N)
        u = np.array([0, 1.0, 0])
        v = np.cross(d, u)
        ph = i * 0.785 + g.normal(0, 0.1)
        four = g.choice(len(BA), 2, p=PO)
        for k in range(4):
            q = ph + k * math.pi / 2
            r = g.uniform(0.155, 0.205)
            di = math.cos(q) * u + math.sin(q) * v
            o = link(bpy.data.objects.new("b", BA[four[k % 2] if g.random() < 0.8 else g.choice(len(BA), p=PO)]))
            c = p + di * r * 1.02 + g.normal(0, 0.012, 3)
            o.location = (c[0], y + c[1], max(r, c[2] + 0.05))
            o.scale = (r, r, r)
            o.rotation_euler = Vector(di).to_track_quat("Z", "Y").to_euler()
        if i % 2 == 0:
            q = g.uniform(0, 6.28)
            di = math.cos(q) * u * -abs(1) + math.sin(q) * v
            o = link(bpy.data.objects.new("a", AM))
            c = p + np.array([0, -0.36, 0]) + v * g.uniform(-0.25, 0.25)
            o.location = (c[0], y + c[1], c[2] + 0.05)
            o.scale = (0.013,) * 3
        if g.random() < 0.5:
            r = g.uniform(0.07, 0.11)
            q = g.uniform(0, 6.28)
            di = math.cos(q) * u + math.sin(q) * v
            o = link(bpy.data.objects.new("b", BA[g.choice(len(BA), p=PO)]))
            c = p + di * 0.36
            o.location = (c[0], y + c[1], max(r, c[2]))
            o.scale = (r, r, r)


bpy.ops.mesh.primitive_plane_add(size=400)
so = bpy.context.object
ms = princ("ground", (0.004, 0.012, 0.05), 0.16, 0, 0, 0)
so.data.materials.append(ms)
N_ = ms.node_tree
no = N_.nodes.new("ShaderNodeTexNoise")
no.inputs["Scale"].default_value = 300.0
mr = N_.nodes.new("ShaderNodeMapRange")
mr.inputs["To Min"].default_value = 0.10
mr.inputs["To Max"].default_value = 0.26
N_.links.new(no.outputs[0], mr.inputs[0])
N_.links.new(mr.outputs[0], tr(N_.nodes, "BSDF_PRINCIPLED").inputs["Roughness"])
CA = []
for i, A in enumerate(S["arches"]):
    arch(A["y"])
    y = A["y"]
    if A.get("img"):
        m = bpy.data.materials.new("g%d" % i)
        m.use_nodes = True
        nt = m.node_tree
        N = nt.nodes
        N.clear()
        L = nt.links.new
        o = N.new("ShaderNodeOutputMaterial")
        t = N.new("ShaderNodeTexImage")
        t.image = bpy.data.images.load(A["img"])
        t.extension = "EXTEND"
        q = N.new("ShaderNodeTexImage")
        q.image = bpy.data.images.load(A["mask"])
        q.image.colorspace_settings.name = "Non-Color"
        q.extension = "EXTEND"
        em = N.new("ShaderNodeEmission")
        mu = N.new("ShaderNodeMath")
        mu.operation = "MULTIPLY"
        tp = N.new("ShaderNodeBsdfTransparent")
        mx = N.new("ShaderNodeMixShader")
        L(t.outputs[0], em.inputs[0])
        L(q.outputs[0], mu.inputs[0])
        L(mu.outputs[0], mx.inputs[0])
        L(tp.outputs[0], mx.inputs[1])
        L(em.outputs[0], mx.inputs[2])
        L(mx.outputs[0], o.inputs[0])
        l, h, x = A["l"], A["h"], A.get("x", 0)
        me = bpy.data.meshes.new("c")
        me.from_pydata([(-l / 2, 0, 0), (l / 2, 0, 0), (l / 2, 0, h), (-l / 2, 0, h)], [], [(0, 1, 2, 3)])
        uv = me.uv_layers.new()
        [setattr(uv.data[k], "uv", c) for k, c in enumerate([(0, 0), (1, 0), (1, 1), (0, 1)])]
        me.materials.append(m)
        ob = link(bpy.data.objects.new("c", me))
        ob.location = (x, y + 0.1, 0.004)
        ob.visible_diffuse = False
        CA.append((ob, em.inputs[1], mu.inputs[1], A))
    for x, en, c in ((-1.6, 95, (0.55, 0.75, 1.0)), (1.6, 95, (0.70, 0.85, 1.0))):
        d = bpy.data.lights.new("l", "AREA")
        d.size = 1.6
        d.energy = en
        d.color = c
        o = link(bpy.data.objects.new("l", d))
        o.location = (x, y - 2.6, 4.6)
        o.rotation_euler = (Vector((0, y, 2.2)) - o.location).to_track_quat("-Z", "Y").to_euler()
        o.visible_camera = False
        o.visible_glossy = False
    d = bpy.data.lights.new("d", "POINT")
    d.energy = 55
    d.color = (0.08, 0.30, 1.0)
    d.shadow_soft_size = 0.5
    o = link(bpy.data.objects.new("d", d))
    o.location = (0, y + 1.5, 1.2)
    o.visible_camera = False
    o.visible_glossy = False
Y0, Y1 = S["arches"][0]["y"] - 8, S["arches"][-1]["y"] + 40  # dust of lamps in the distance, balloons set along the path
for i in range(S.get("lamps", 700)):
    x = g.uniform(3.4, 26) * g.choice([-1, 1])
    o = link(bpy.data.objects.new("a", AM))
    o.location = (x, g.uniform(Y0, Y1), g.uniform(0.3, 9))
    o.scale = (g.uniform(0.008, 0.02),) * 3
for i in range(170):
    r = g.uniform(0.14, 0.24)
    o = link(bpy.data.objects.new("b", BA[g.choice(len(BA), p=PO)]))
    o.location = (g.uniform(R + 0.7, R + 6) * g.choice([-1, 1]), g.uniform(Y0, Y1 - 25), r)
    o.scale = (r, r, r)
    o.rotation_euler = (g.uniform(1, 2), 0, g.uniform(0, 6))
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
    for o, e, v, A in CA:
        e.default_value = A["lum"][f]
        v.default_value = A["vis"][f]
        o.hide_render = A["vis"][f] < 0.004
    sc.render.filepath = f"{OUT}/{f:04d}.jpg"
    bpy.ops.render.render(write_still=True)
print("TIME", round((time.time() - T0) / len(IM), 2), "s par image")
