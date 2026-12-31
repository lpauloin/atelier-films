"""glass_bubbles.py: THE TIME BUBBLES: large glass spheres float in a blue night above the water; each one holds a frozen moment in volume (wedding film C).
Usage: blender -b --factory-startup -P glass_bubbles.py -- scenario.json out_dir 0,1,2… width height samples   (0,1,2… = the frames to render)
Scenario: bubbles [{c [x, y, z], lacet (yaw), layers (layers) [{img, masque, z, ap}], f, sol, decor}]: radius 1; the original lens of the photo is at (0, -PULLBACK, 0) inside the bubble and looks toward +y; each layer is projected from it, the background follows the wall
           cam [[x, y, z, target x, y, z, focal length mm, shift x, y, aperture, focus distance, roll]], verre [[presence of the glass 0..1 per frame] per bubble], lum [[brightness per frame] per bubble], tau [inner time per frame]"""

import bpy, sys, os, json, math, time, numpy as np
from mathutils import Vector, Quaternion, Matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../lib")
from bl_setup import frame_list_args, cycles_scene, not_cpu, linker
from bl_materials import node_of_type as tr

a, S, OUT, IM, W, H, SP = frame_list_args()
PULLBACK = S["pullback"]
sc, pr, cy = cycles_scene(not_cpu)
cy.samples = SP
cy.use_denoising = True
cy.denoising_use_gpu = True
cy.max_bounces = 7
cy.transparent_max_bounces = 20
cy.transmission_bounces = 5
cy.glossy_bounces = 3
cy.diffuse_bounces = 1
cy.sample_clamp_indirect = 2.0
cy.sample_clamp_direct = 10
cy.caustics_reflective = False
cy.caustics_refractive = False
sc.render.resolution_x, sc.render.resolution_y = W, H
sc.render.resolution_percentage = 100
sc.view_settings.view_transform = "Standard"
sc.render.image_settings.file_format = "JPEG"
sc.render.image_settings.quality = 96
cy.filter_width = 1.2
sc.render.use_persistent_data = True
g = np.random.default_rng(S.get("seed", 7))
# ---- blue night: glow just above the water, stars
w = bpy.data.worlds.new("w")
sc.world = w
w.use_nodes = True
nt = w.node_tree
L = nt.links.new
bg = tr(nt.nodes, "BACKGROUND")
tc = nt.nodes.new("ShaderNodeTexCoord")
sx = nt.nodes.new("ShaderNodeSeparateXYZ")
ra = nt.nodes.new("ShaderNodeValToRGB")
L(tc.outputs["Generated"], sx.inputs[0])
L(sx.outputs[2], ra.inputs[0])
L(ra.outputs[0], bg.inputs[0])
e = ra.color_ramp.elements
e[0].position = 0.0
e[0].color = (0.020, 0.115, 0.36, 1)
e[1].position = 0.62
e[1].color = (0.0012, 0.005, 0.034, 1)
q = e.new(0.10)
q.color = (0.010, 0.058, 0.235, 1)
q = e.new(0.30)
q.color = (0.003, 0.018, 0.095, 1)


link = linker(sc)


def princ(name, c, ru=0.3, me=0.0, em=0.0, **k):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    q = tr(m.node_tree.nodes, "BSDF_PRINCIPLED")
    q.inputs["Base Color"].default_value = (*c, 1)
    q.inputs["Roughness"].default_value = ru
    q.inputs["Metallic"].default_value = me
    q.inputs["Emission Color"].default_value = (*c, 1)
    q.inputs["Emission Strength"].default_value = em
    for n, v in k.items():
        q.inputs[n].default_value = v
    return m


def relief_mat(m, scale, f, dist):
    N = m.node_tree
    no = N.nodes.new("ShaderNodeTexNoise")
    no.inputs["Scale"].default_value = scale
    no.inputs["Detail"].default_value = 3.0
    b = N.nodes.new("ShaderNodeBump")
    b.inputs["Strength"].default_value = f
    b.inputs["Distance"].default_value = dist
    N.links.new(no.outputs[0], b.inputs["Height"])
    N.links.new(b.outputs[0], tr(N.nodes, "BSDF_PRINCIPLED").inputs["Normal"])
    return m


def mesh(name, v, f, m, smooth=True):
    me = bpy.data.meshes.new(name)
    me.from_pydata(v, [], f)
    me.materials.append(m)
    me.polygons.foreach_set("use_smooth", [smooth] * len(me.polygons))
    return me


def sphere(name, r, m, seg=96, an=48):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=seg, ring_count=an, radius=r)
    o = bpy.context.object
    me = o.data
    me.materials.append(m)
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    bpy.data.objects.remove(o)
    return me


# ---- water
if S.get("water") is not None:
    bpy.ops.mesh.primitive_plane_add(size=500, location=(0, 0, S["water"]))
    m = relief_mat(princ("water", (0.002, 0.010, 0.045), 0.06), 1.6, 0.32, 0.10)
    bpy.context.object.data.materials.append(m)
    N = m.node_tree.nodes
    L = m.node_tree.links.new
    o_ = tr(N, "OUTPUT_MATERIAL")
    cd = N.new("ShaderNodeCameraData")
    mr = N.new("ShaderNodeMapRange")
    mr.interpolation_type = "SMOOTHERSTEP"
    mr.inputs[1].default_value = 6.0
    mr.inputs[2].default_value = 95.0
    L(cd.outputs["View Distance"], mr.inputs[0])
    em = N.new("ShaderNodeEmission")
    em.inputs[0].default_value = (0.020, 0.115, 0.36, 1)
    mx = N.new("ShaderNodeMixShader")
    L(mr.outputs[0], mx.inputs[0])
    L(tr(N, "BSDF_PRINCIPLED").outputs[0], mx.inputs[1])
    L(em.outputs[0], mx.inputs[2])
    L(mx.outputs[0], o_.inputs[0])
am = princ("star", (0.75, 0.87, 1.0), 0.4, 0, 5.0)
ET = sphere("e", 1.0, am, 8, 6)
amc = princ("glow", (1.0, 0.74, 0.42), 0.4, 0, 8.0)
EC = sphere("e", 1.0, amc, 12, 8)
for i in range(S.get("stars", 420)):
    t, u = g.uniform(0, 6.283), g.uniform(0.02, 0.75)
    R = 90.0
    o = link(bpy.data.objects.new("e", ET))
    o.location = (R * math.cos(t) * math.cos(u), 12 + R * math.sin(t) * math.cos(u), R * math.sin(u))
    o.scale = (g.uniform(0.03, 0.07),) * 3


# ---- thin glass: real refraction through the thickness, slight iridescent film, bright rim; `presence` dissolves the glass before the camera passes through it
def glass():
    m = bpy.data.materials.new("glass")
    m.use_nodes = True
    nt = m.node_tree
    N = nt.nodes
    N.clear()
    L = nt.links.new
    nn = lambda t, **k: [N.new(t), 0][0]

    def ma(op, a_, b_):
        q = N.new("ShaderNodeMath")
        q.operation = op
        for k, v in enumerate((a_, b_)):
            if isinstance(v, (int, float)):
                q.inputs[k].default_value = v
            else:
                L(v, q.inputs[k])
        return q.outputs[0]

    lw = N.new("ShaderNodeLayerWeight")
    lw.inputs[0].default_value = 0.5
    fa_ = lw.outputs[1]  # 0 facing the camera, 1 at the rim
    ir = N.new("ShaderNodeValToRGB")
    e = ir.color_ramp.elements
    e[0].position = 0.30
    e[0].color = (0.75, 0.90, 1.0, 1)
    e[1].position = 1.0
    e[1].color = (0.50, 0.80, 1.0, 1)
    for q, c in ((0.50, (0.55, 1.0, 1.0)), (0.64, (0.95, 0.75, 1.0)), (0.76, (1.0, 0.90, 0.62)), (0.87, (0.45, 0.75, 1.0))):
        k = e.new(q)
        k.color = (*c, 1)
    no = N.new("ShaderNodeTexNoise")
    no.inputs["Scale"].default_value = 1.6
    L(ma("ADD", fa_, ma("MULTIPLY", ma("SUBTRACT", no.outputs[0], 0.5), 0.30)), ir.inputs[0])
    gl = N.new("ShaderNodeBsdfGlossy")
    gl.inputs["Roughness"].default_value = 0.0
    L(ir.outputs[0], gl.inputs[0])
    rf = N.new("ShaderNodeBsdfRefraction")
    rf.inputs["Roughness"].default_value = 0.0
    rf.inputs["IOR"].default_value = 1.10
    tp = N.new("ShaderNodeBsdfTransparent")
    pr = N.new("ShaderNodeValue")
    pr.outputs[0].default_value = 1.0
    pv = pr.outputs[0]
    lp = N.new("ShaderNodeLightPath")
    seen = ma("MULTIPLY", pv, ma("SUBTRACT", 1.0, lp.outputs["Is Shadow Ray"]))
    a1 = N.new("ShaderNodeMixShader")
    b1 = N.new("ShaderNodeMapRange")
    b1.interpolation_type = "SMOOTHSTEP"
    b1.inputs[1].default_value = 0.74
    b1.inputs[2].default_value = 0.93
    L(fa_, b1.inputs[0])
    L(ma("MULTIPLY", b1.outputs[0], ma("MULTIPLY", seen, 0.8)), a1.inputs[0])
    L(tp.outputs[0], a1.inputs[1])
    L(rf.outputs[0], a1.inputs[2])
    fr = ma("ADD", 0.035, ma("MULTIPLY", ma("POWER", fa_, 4.0), 0.75))
    a2 = N.new("ShaderNodeMixShader")
    L(ma("MULTIPLY", fr, seen), a2.inputs[0])
    L(a1.outputs[0], a2.inputs[1])
    L(gl.outputs[0], a2.inputs[2])
    em = N.new("ShaderNodeEmission")
    em.inputs[0].default_value = (0.16, 0.48, 1.0, 1)
    L(ma("MULTIPLY", ma("POWER", fa_, 7.0), ma("MULTIPLY", seen, 0.55)), em.inputs[1])
    ad = N.new("ShaderNodeAddShader")
    tc = N.new("ShaderNodeTexCoord")
    ge = N.new("ShaderNodeNewGeometry")
    so_ = None
    for di, a_, b_, f_ in (((-0.62, 0.10, 0.78), 0.900, 0.998, 0.34), ((0.76, 0.12, -0.64), 0.940, 0.999, 0.16)):  # two soft glints slide over the glass
        dp = N.new("ShaderNodeVectorMath")
        dp.operation = "DOT_PRODUCT"
        dp.inputs[1].default_value = Vector(di).normalized()
        L(tc.outputs["Reflection"], dp.inputs[0])
        mr = N.new("ShaderNodeMapRange")
        mr.interpolation_type = "SMOOTHERSTEP"
        mr.inputs[1].default_value = a_
        mr.inputs[2].default_value = b_
        L(dp.outputs["Value"], mr.inputs[0])
        v_ = ma("MULTIPLY", mr.outputs[0], f_)
        so_ = v_ if so_ is None else ma("ADD", so_, v_)
    rim = N.new("ShaderNodeMapRange")
    rim.interpolation_type = "SMOOTHERSTEP"
    rim.inputs[1].default_value = 0.62
    rim.inputs[2].default_value = 0.90
    L(fa_, rim.inputs[0])
    so_ = ma("MULTIPLY", so_, rim.outputs[0])  # at the rim only: nothing passes in front of the picture
    so_ = ma("MULTIPLY", so_, ma("MULTIPLY", seen, ma("SUBTRACT", 1.0, ma("MULTIPLY", ge.outputs["Backfacing"], 0.8))))
    e2 = N.new("ShaderNodeEmission")
    e2.inputs[0].default_value = (0.70, 0.88, 1.0, 1)
    L(so_, e2.inputs[1])
    a3 = N.new("ShaderNodeAddShader")
    L(em.outputs[0], a3.inputs[0])
    L(e2.outputs[0], a3.inputs[1])
    L(a2.outputs[0], ad.inputs[0])
    L(a3.outputs[0], ad.inputs[1])
    L(ad.outputs[0], N.new("ShaderNodeOutputMaterial").inputs[0])
    return m, pv


def shell(m):
    return sphere("shell", 1.0, m, 160, 80)


# ---- projected photo
def layer(c, f, name, par):
    ap = c["ap"]
    de = c.get("bleed", 0.0)
    z = c["z"]
    depth_map = np.load(z) if isinstance(z, str) else None
    h, w_ = depth_map.shape if depth_map is not None else (110, 164)
    u, v = np.meshgrid(np.linspace(-de, 1 + de, w_), np.linspace(-de, 1 + de, h))
    D = np.stack([(u - 0.5) / f, np.ones_like(u), -(v - 0.5) / ap / f], -1)
    n2 = (D**2).sum(-1)
    rr = c.get("shell", 0.955)
    b = -PULLBACK
    shell = (-b + np.sqrt(np.maximum(0, b * b - n2 * (PULLBACK * PULLBACK - rr * rr)))) / n2
    zz = shell if depth_map is None else np.minimum(depth_map, shell - c.get("margin", 0.02))
    co = D * zz[..., None]
    co[..., 1] -= PULLBACK
    n = np.arange(h * w_).reshape(h, w_)
    q = np.stack([n[1:, :-1], n[1:, 1:], n[:-1, 1:], n[:-1, :-1]], -1).reshape(-1, 4)
    if c["mask"] and depth_map is not None:
        im = bpy.data.images.load(c["mask"], check_existing=True)
        iw, ih = im.size
        p = np.empty(iw * ih * im.channels, np.float32)
        im.pixels.foreach_get(p)
        p = p.reshape(ih, iw, im.channels)[::-1, :, 0]
        k = (np.linspace(0, 1, h) * (ih - 1)).astype(int)
        j = (np.linspace(0, 1, w_) * (iw - 1)).astype(int)
        G = p[k][:, j] > 0.01
        for _ in range(3):
            G = G | np.roll(G, 1, 0) | np.roll(G, -1, 0) | np.roll(G, 1, 1) | np.roll(G, -1, 1)
        q = q[G.reshape(-1)[q].any(1)]
    me = bpy.data.meshes.new(name)
    me.vertices.add(h * w_)
    me.vertices.foreach_set("co", co.reshape(-1, 3).astype(np.float32).ravel())
    me.loops.add(q.size)
    me.loops.foreach_set("vertex_index", q.ravel().astype(np.int32))
    me.polygons.add(len(q))
    me.polygons.foreach_set("loop_start", np.arange(0, q.size, 4, dtype=np.int32))
    me.update(calc_edges=True)
    me.polygons.foreach_set("use_smooth", np.ones(len(q), bool))
    pe = c.get("pad", 0.0)
    uv = np.stack([(u + pe) / (1 + 2 * pe), 1 - (v + pe) / (1 + 2 * pe)], -1).reshape(-1, 2)[q.ravel()]
    me.uv_layers.new().data.foreach_set("uv", uv.astype(np.float32).ravel())
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    N = nt.nodes
    N.clear()
    L = nt.links.new
    o = N.new("ShaderNodeOutputMaterial")
    t = N.new("ShaderNodeTexImage")
    t.image = bpy.data.images.load(c["img"], check_existing=True)
    t.extension = "MIRROR" if de else "EXTEND"
    t.interpolation = "Cubic"
    em = N.new("ShaderNodeEmission")
    L(t.outputs[0], em.inputs[0])
    tp = N.new("ShaderNodeBsdfTransparent")
    mx = N.new("ShaderNodeMixShader")
    mx.inputs[0].default_value = 1.0
    L(tp.outputs[0], mx.inputs[1])
    L(em.outputs[0], mx.inputs[2])
    L(mx.outputs[0], o.inputs[0])
    f2 = None
    IMV = None
    if c.get("video"):
        IMV = t
    if c.get("img2"):
        t2 = N.new("ShaderNodeTexImage")
        t2.image = bpy.data.images.load(c["img2"], check_existing=True)
        t2.extension = t.extension
        t2.interpolation = "Cubic"
        mc = N.new("ShaderNodeMixRGB")
        L(t.outputs[0], mc.inputs[1])
        L(t2.outputs[0], mc.inputs[2])
        mc.inputs[0].default_value = 0.0
        L(mc.outputs[0], em.inputs[0])
        f2 = mc.inputs[0]
    if c["mask"]:
        bo = np.minimum(np.minimum(u, 1 - u), np.minimum(v if c.get("top", 1) else 9.0, 1 - v) * 0.7) / c.get("border", 0.07)
        al = np.clip(bo, 0, 1)
        al = al * al * (3 - 2 * al)
        at = me.attributes.new("border", "FLOAT", "POINT")
        at.data.foreach_set("value", al.astype(np.float32).ravel())
        ab = N.new("ShaderNodeAttribute")
        ab.attribute_name = "border"
        mu = N.new("ShaderNodeMath")
        mu.operation = "MULTIPLY"
        L(ab.outputs["Fac"], mu.inputs[1])
    if c["mask"]:
        x = N.new("ShaderNodeTexImage")
        x.image = bpy.data.images.load(c["mask"], check_existing=True)
        x.image.colorspace_settings.name = "Non-Color"
        x.extension = "EXTEND"
        L(x.outputs[0], mu.inputs[0])
        L(mu.outputs[0], mx.inputs[0])
    elif de:  # the set fades into the night beyond the frame
        d = np.maximum(np.maximum(np.abs(u - 0.5), np.abs(v - 0.5)) - 0.51, 0) / (c.get("fade_end", de) - 0.02)
        al = np.clip(1 - d, 0, 1)
        al = al * al * (3 - 2 * al)
        at = me.attributes.new("crossfade", "FLOAT", "POINT")
        at.data.foreach_set("value", al.astype(np.float32).ravel())
        x = N.new("ShaderNodeAttribute")
        x.attribute_name = "crossfade"
        L(x.outputs["Fac"], mx.inputs[0])
    me.materials.append(m)
    ob = link(bpy.data.objects.new(name, me))
    ob.parent = par
    ob.visible_diffuse = False
    return em.inputs[1], f2, IMV


# ---- small shared materials
PAL = [
    princ("c%d" % i, c, r, me, 0.12)
    for i, (c, r, me) in enumerate(
        (
            ((0.02, 0.10, 0.62), 0.4, 0.2),
            ((0.03, 0.42, 0.62), 0.4, 0.2),
            ((0.62, 0.78, 1.0), 0.45, 0),
            ((0.85, 0.90, 0.98), 0.25, 0.9),
            ((0.95, 0.62, 0.18), 0.3, 0.7),
        )
    )
]
leaf = lambda m, la: mesh(
    "f",
    [(x, s * la / 2, 0.22 * (x * x * 4 - 0.3)) for x in (-0.5, -0.25, 0, 0.25, 0.5) for s in (-1, 1)],
    [(2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1) for i in range(4)],
    m,
)
CONF = [leaf(m, 0.45 + 0.3 * (i % 2)) for i, m in enumerate(PAL)]
BAL = [
    sphere("bal", 1.0, princ("b%d" % i, c, 0.22, 0, 0.05, **{"Coat Weight": 0.6}), 28, 16)
    for i, c in enumerate(((0.80, 0.88, 0.98), (0.30, 0.60, 0.95), (0.05, 0.24, 0.85), (0.02, 0.55, 0.72)))
]


def lamp(c):
    me = sphere("la", 1.0, princ("la", c, 0.7, 0, 1.6), 28, 24)
    for v in me.vertices:
        k = 1 - 0.05 * abs(math.cos(math.acos(max(-1, min(1, v.co.z))) * 9)) ** 3
        v.co.x *= k
        v.co.y *= k
        v.co.z *= 0.92
    return me


LAM = [lamp(c) for c in ((0.02, 0.11, 0.85), (0.02, 0.45, 0.75), (0.60, 0.78, 1.0))]
GROUNDS = dict(
    water=relief_mat(princ("eau2", (0.006, 0.035, 0.11), 0.05), 14.0, 0.35, 0.02),
    nacre=relief_mat(princ("nacre", (0.05, 0.16, 0.42), 0.20), 40.0, 0.4, 0.01),
    grass=relief_mat(princ("grass", (0.02, 0.07, 0.10), 0.8), 120.0, 1.0, 0.03),
    paving=relief_mat(princ("pave", (0.03, 0.09, 0.26), 0.22), 60.0, 0.5, 0.008),
)
ZS = -0.665


def dome(mat):
    """bottom of the bubble: a flat surface, set in the glass bowl"""
    n = 72
    r1 = 0.972
    ths = np.linspace(math.acos(ZS / r1), math.pi, 14)
    V = [(0, 0, ZS)]
    F = []
    V += [
        (r1 * math.sin(t) * math.cos(a_), r1 * math.sin(t) * math.sin(a_), r1 * math.cos(t))
        for t in ths
        for a_ in np.linspace(0, 2 * math.pi, n, endpoint=False)
    ]
    for i in range(n):
        F.append((0, 1 + i, 1 + (i + 1) % n))
    for j in range(len(ths) - 1):
        for i in range(n):
            p, q_ = 1 + j * n, 1 + (j + 1) * n
            F.append((p + i, q_ + i, q_ + (i + 1) % n, p + (i + 1) % n))
    return mesh("dome", V, F, mat, False)


def outside(p, f, de=0.05):
    """outside the field of the photo (seen from the original lens)"""
    d = p[1] + PULLBACK
    return d < 0.12 or abs(p[0]) > (0.5 + de) * d / f + 0.03 or abs(p[2]) > (0.5 + de) * d / f * 9 / 16 + 0.03


B = []
MOB = []
for i, b in enumerate(S["bubbles"]):
    par = link(bpy.data.objects.new("bulle%d" % i, None))
    par.location = b["c"]
    par.rotation_euler = (0, 0, b["yaw"])
    mv, pv = glass()
    co = link(bpy.data.objects.new("verre%d" % i, shell(mv)))
    co.parent = par
    f = b["f"]
    ems = [layer(c, f, "p%d_%d" % (i, k), par) for k, c in enumerate(b["layers"])]
    ca_ = link(bpy.data.objects.new("ground", dome(GROUNDS[b["ground"]])))
    ca_.parent = par
    l = bpy.data.lights.new("l", "AREA")
    l.size = 0.7
    l.energy = 9.0
    l.color = (0.72, 0.86, 1.0)
    o = link(bpy.data.objects.new("l", l))
    o.parent = par
    o.location = (-0.25, -0.45, 0.80)
    o.rotation_euler = (Vector((0, 0.05, -0.6)) - Vector(o.location)).to_track_quat("-Z", "Y").to_euler()
    o.visible_camera = False
    o.visible_glossy = False
    o.visible_transmission = False
    de = b["decor"]
    inside = lambda r: next(p for p in (g.uniform(-r, r, 3) for _ in range(9999)) if np.linalg.norm(p) < r)
    if "confetti" in de:  # hanging in the air, and fallen to the bottom
        for k in range(de["confetti"]):
            ground = k % 3 == 0
            p = inside(0.90)
            if ground:
                p[:2] *= 0.8
                p[2] = ZS + g.uniform(0.006, 0.03)
            elif p[2] < ZS + 0.05 or not outside(p, f, -0.02) and p[1] + PULLBACK < 0.62:
                continue
            o = link(bpy.data.objects.new("c", CONF[g.integers(len(CONF))]))
            o.parent = par
            o.scale = (g.uniform(0.022, 0.036),) * 3
            o.location = p
            r = g.uniform(0, 6.28, 3)
            o.rotation_euler = (r[0] * (0.05 if ground else 1), r[1] * (0.05 if ground else 1), r[2])
            if not ground:
                MOB.append((o, i, p.copy(), r, g.normal(0, 3.0, 3), g.uniform(0.25, 0.5), g.uniform(0, 6)))
    if "balloons" in de:  # small balloons on the floor and an arch around the frame
        for k in range(de["balloons"]):
            t = g.uniform(0, 6.28)
            r = g.uniform(0.25, 0.66)
            s = g.uniform(0.035, 0.062)
            o = link(bpy.data.objects.new("b", BAL[g.integers(4)]))
            o.parent = par
            o.location = (r * math.cos(t), r * math.sin(t), ZS + s)
            o.scale = (s, s, s * 1.12)
        R = 0.69
        n = 34
        for k in range(n):
            a_ = -0.72 + (math.pi + 1.44) * k / (n - 1)
            ce = np.array([R * math.cos(a_), 0, 0.02 + R * math.sin(a_)])
            if ce[2] < ZS + 0.03:
                continue
            for j in range(4):
                q = k * 0.8 + j * math.pi / 2
                s = g.uniform(0.042, 0.056)
                di = math.cos(q) * np.array([0, 1.0, 0]) + math.sin(q) * np.array([math.cos(a_), 0, math.sin(a_)])
                o = link(bpy.data.objects.new("b", BAL[(k + 2 * (j % 2)) % 4]))
                o.parent = par
                o.location = ce + di * s + np.array([0, de.get("y", -0.25), 0])
                o.scale = (s, s, s)
    if "lanterns" in de:
        fi = princ("thread", (0.02, 0.05, 0.12), 0.5)
        for y_, zf in ((-0.45, 0.70), (-0.12, 0.80), (0.25, 0.76), (0.55, 0.62)):
            P = []
            X = math.sqrt(max(0.01, 0.9**2 - y_**2 - (zf - 0.08) ** 2))
            for k in range(15):
                u = k / 14
                p = np.array([-X + 2 * X * u, y_, zf - 0.20 * 4 * u * (1 - u)])
                P.append(p)
            cu = bpy.data.curves.new("f", "CURVE")
            cu.dimensions = "3D"
            cu.bevel_depth = 0.0022
            sp = cu.splines.new("POLY")
            sp.points.add(14)
            [setattr(sp.points[k], "co", (*p, 1)) for k, p in enumerate(P)]
            cu.materials.append(fi)
            o = link(bpy.data.objects.new("f", cu))
            o.parent = par
            for k in range(1, 14):
                s = g.uniform(0.045, 0.068) if k % 2 else 0.011
                p = P[k] - np.array([0, 0, s + 0.012])
                if k % 2 and not outside(p, f, 0.02):
                    continue
                o = link(bpy.data.objects.new("l", LAM[g.integers(3)] if k % 2 else EC))
                o.parent = par
                o.location = p
                o.scale = (s,) * 3
        for k in range(9):
            t = g.uniform(0, 6.28)
            r = g.uniform(0.3, 0.6)
            s = g.uniform(0.04, 0.06)
            o = link(bpy.data.objects.new("l", LAM[g.integers(3)]))
            o.parent = par
            o.location = (r * math.cos(t), r * math.sin(t), ZS + s * 0.92)
            o.scale = (s,) * 3
    if "rowboat" in de:  # a Mekong boat and its lantern
        bo = princ("wood", (0.07, 0.045, 0.035), 0.55)
        n = 24
        V = []
        F = []
        for k in range(n + 1):
            u = k / n * 2 - 1
            la = 0.085 * (1 - abs(u) ** 2.6)
            re = 0.075 * abs(u) ** 2.5
            V += [
                (u * 0.42, -la, re + 0.035),
                (u * 0.40, -la * 0.62, re - 0.012),
                (u * 0.40, la * 0.62, re - 0.012),
                (u * 0.42, la, re + 0.035),
                (u * 0.405, la * 0.86, re + 0.03),
                (u * 0.39, la * 0.5, re + 0.002),
                (u * 0.39, -la * 0.5, re + 0.002),
                (u * 0.405, -la * 0.86, re + 0.03),
            ]
        for k in range(n):
            for j in range(8):
                F.append((8 * k + j, 8 * k + (j + 1) % 8, 8 * k + 8 + (j + 1) % 8, 8 * k + 8 + j))
        o = link(bpy.data.objects.new("rowboat", mesh("rowboat", V, F, bo)))
        o.parent = par
        o.location = (0.10, -0.10, ZS + 0.012)
        o.rotation_euler = (0, 0, 0.38)
        roof = princ("toit", (0.10, 0.13, 0.20), 0.8)
        V = [(x, 0.068 * math.cos(t), 0.035 + 0.085 * math.sin(t)) for x in (-0.13, 0.13) for t in np.linspace(0, math.pi, 13)]
        T = link(bpy.data.objects.new("toit", mesh("toit", V, [(k, k + 1, k + 14, k + 13) for k in range(12)], roof)))
        T.parent = o
        l2 = link(bpy.data.objects.new("lan", EC))
        l2.parent = o
        l2.location = (0.24, 0, 0.10)
        l2.scale = (0.016,) * 3
        d = bpy.data.lights.new("lan", "POINT")
        d.energy = 0.35
        d.color = (1.0, 0.66, 0.34)
        d.shadow_soft_size = 0.02
        dl = link(bpy.data.objects.new("lan", d))
        dl.parent = o
        dl.location = (0.24, 0, 0.13)
        dl.visible_camera = False
        MOB.append((o, i, None, None, None, 0.05, 0))
        ne = princ("nenuphar", (0.02, 0.16, 0.20), 0.5)
        for k in range(26):
            t = g.uniform(0, 6.28)
            r = g.uniform(0.35, 0.68)
            s = g.uniform(0.018, 0.045)
            o = link(
                bpy.data.objects.new(
                    "n",
                    mesh("n", [(0, 0, 0)] + [(math.cos(x), math.sin(x), 0) for x in np.linspace(0.25, 6.03, 16)], [(0, 1 + j, 2 + j) for j in range(15)], ne),
                )
            )
            o.parent = par
            o.location = (r * math.cos(t), r * math.sin(t), ZS + 0.004)
            o.scale = (s,) * 3
            o.rotation_euler[2] = t * 3
    for k in range(26):
        p = inside(0.9)
        o = link(bpy.data.objects.new("p", EC if k % 4 == 0 else ET))
        o.parent = par
        o.location = p
        o.scale = (g.uniform(0.0016, 0.0034),) * 3
        o.hide_render = not outside(p, f)
    # very soft halo behind the bubble
    hm = bpy.data.materials.new("halo")
    hm.use_nodes = True
    nt = hm.node_tree
    N = nt.nodes
    N.clear()
    L = nt.links.new
    tc = N.new("ShaderNodeTexCoord")
    ln = N.new("ShaderNodeVectorMath")
    ln.operation = "LENGTH"
    L(tc.outputs["Object"], ln.inputs[0])
    mr = N.new("ShaderNodeMapRange")
    mr.interpolation_type = "SMOOTHERSTEP"
    mr.inputs[1].default_value = 0.75
    mr.inputs[2].default_value = 2.3
    mr.inputs[3].default_value = 1.0
    mr.inputs[4].default_value = 0.0
    L(ln.outputs["Value"], mr.inputs[0])
    mu = N.new("ShaderNodeMath")
    mu.operation = "MULTIPLY"
    mu.inputs[1].default_value = 0.13
    L(mr.outputs[0], mu.inputs[0])
    em = N.new("ShaderNodeEmission")
    em.inputs[0].default_value = (0.07, 0.28, 1.0, 1)
    L(mu.outputs[0], em.inputs[1])
    tp = N.new("ShaderNodeBsdfTransparent")
    ad = N.new("ShaderNodeAddShader")
    L(em.outputs[0], ad.inputs[0])
    L(tp.outputs[0], ad.inputs[1])
    L(ad.outputs[0], N.new("ShaderNodeOutputMaterial").inputs[0])
    hme = mesh("halo", [(-2.4, -2.4, 0), (2.4, -2.4, 0), (2.4, 2.4, 0), (-2.4, 2.4, 0)], [(0, 1, 2, 3)], hm)
    ha = link(bpy.data.objects.new("halo", hme))
    ha.visible_shadow = False
    ha.visible_diffuse = False
    B.append((par, co, pv, ems, b, ha, mu.inputs[1]))
for i in range(S.get("dust", 70)):
    o = link(bpy.data.objects.new("p", EC if i % 7 == 0 else ET))
    o.location = (g.uniform(-14, 14), g.uniform(-16, 34), g.uniform(-2.0, 6))
    o.scale = (g.uniform(0.004, 0.012),) * 3
ORBS = []
if S.get("orbs"):
    ob_ = S["orbs"]
    mo = princ("orbe", (0.35, 0.68, 1.0), 0.4, 0, 4.0)
    mo2 = princ("orbe2", (1.0, 0.78, 0.48), 0.4, 0, 5.0)
    eo = [tr(x.node_tree.nodes, "BSDF_PRINCIPLED").inputs["Emission Strength"] for x in (mo, mo2)]
    me_ = [sphere("or", 1.0, x, 16, 10) for x in (mo, mo2)]
    for i in range(ob_["n"]):
        o = link(bpy.data.objects.new("or", me_[i % 4 == 0]))
        ORBS.append((o, g.uniform(0, 6.28), g.uniform(*ob_.get("radius", (1.15, 1.75))), g.uniform(-1.7, 1.7), g.uniform(0.004, 0.013), g.uniform(0.10, 0.22)))
DUO = S.get("duo")
if DUO:  # two bubbles that answer each other, come together and become one (metaball surface, same glass)
    mv, pvd = glass()
    mb = bpy.data.metaballs.new("duo")
    mb.resolution = 0.06
    mb.render_resolution = 0.035
    mb.threshold = 0.6
    mb.materials.append(mv)
    od = link(bpy.data.objects.new("duo", mb))
    EL = []
    for _ in range(2):
        e = mb.elements.new()
        e.radius = 1.739
        e.stiffness = 2.0
        EL.append(e)
    PA = []
    for k in range(3):  # the picture floats in the center: gentle curve, edges lost in the glass
        la, ha_ = (1.86, 1.36) if k < 2 else (2.0, 1.36)
        nx, ny = 60, 44
        u, v = np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, ny))
        x_ = (u - 0.5) * la
        z_ = (v - 0.5) * ha_
        y_ = 0.16 - 0.26 * (x_**2 + z_**2)
        n = np.arange(nx * ny).reshape(ny, nx)
        fs = np.stack([n[:-1, :-1], n[:-1, 1:], n[1:, 1:], n[1:, :-1]], -1).reshape(-1, 4)
        m = bpy.data.materials.new("pan")
        m.use_nodes = True
        nt = m.node_tree
        N = nt.nodes
        N.clear()
        L = nt.links.new
        me = mesh("pan", np.stack([x_, y_, z_], -1).reshape(-1, 3).tolist(), fs.tolist(), m)
        me.uv_layers.new().data.foreach_set("uv", np.stack([u, v], -1).reshape(-1, 2)[fs.ravel()].astype(np.float32).ravel())
        sd = ((np.abs(u - 0.5) * 2) ** 2.6 + (np.abs(v - 0.5) * 2) ** 2.6) ** (1 / 2.6)
        al = np.clip((1 - sd) / 0.34, 0, 1)
        al = al * al * (3 - 2 * al)
        at = me.attributes.new("border", "FLOAT", "POINT")
        at.data.foreach_set("value", al.astype(np.float32).ravel())
        ab = N.new("ShaderNodeAttribute")
        ab.attribute_name = "border"
        mu = N.new("ShaderNodeMath")
        mu.operation = "MULTIPLY"
        L(ab.outputs["Fac"], mu.inputs[0])
        ti = N.new("ShaderNodeTexImage")
        ti.interpolation = "Cubic"
        ti.extension = "EXTEND"
        em = N.new("ShaderNodeEmission")
        L(ti.outputs[0], em.inputs[0])
        tp = N.new("ShaderNodeBsdfTransparent")
        mx = N.new("ShaderNodeMixShader")
        L(mu.outputs[0], mx.inputs[0])
        L(tp.outputs[0], mx.inputs[1])
        L(em.outputs[0], mx.inputs[2])
        L(mx.outputs[0], N.new("ShaderNodeOutputMaterial").inputs[0])
        o = link(bpy.data.objects.new("pan", me))
        o.visible_diffuse = False
        PA.append((o, ti, mu.inputs[1], em.inputs[1]))
so = bpy.data.lights.new("moon", "SUN")
so.energy = 0.5
so.angle = 0.1
so.color = (0.45, 0.66, 1.0)
o = link(bpy.data.objects.new("moon", so))
o.rotation_euler = (math.radians(50), 0, math.radians(35))
o.visible_glossy = False
o.visible_transmission = False
so.specular_factor = 0.0
ca = bpy.data.cameras.new("c")
ca.sensor_width = 36.0
ca.dof.use_dof = True
ca.clip_start = 0.004
ca.clip_end = 400
cam = link(bpy.data.objects.new("c", ca))
sc.camera = cam
cam.rotation_mode = "QUATERNION"
T0 = time.time()


def lay(f):
    x, y, z, X, Y, Z, fo, dx, dy, aperture, mp, ro = S["cam"][f]
    q = (Vector((X, Y, Z)) - Vector((x, y, z))).to_track_quat("-Z", "Y") @ Quaternion((0, 0, 1), ro)
    cam.location = (x, y, z)
    cam.rotation_quaternion = q
    ca.lens = fo
    ca.shift_x = dx
    ca.shift_y = dy
    ca.dof.aperture_fstop = aperture
    ca.dof.focus_distance = mp
    return q


for f in IM:
    q = lay(f)
    P = Vector(S["cam"][f][:3])
    tau = S["tau"][f]
    for i, (par, co, pv, ems, b, ha, hk) in enumerate(B):
        v = S["glass"][i][f]
        pv.default_value = v
        co.hide_render = v < 0.003
        for e, f2, imv in ems:
            e.default_value = S["lum"][i][f]
            if f2:
                f2.default_value = S["sharp"][i][f]
            if imv:
                q_ = S["video"][f]
                an = imv.image
                imv.image = bpy.data.images.load(q_, check_existing=True)
                if an and an != imv.image and an.users == 0:
                    bpy.data.images.remove(an)
        fl = 0.035 * math.sin(0.9 * f / 30 + 1.7 * i) * S["floating"][i][f]
        par.location = Vector(S["pos"][str(i)][f] if str(i) in S.get("pos", {}) else b["c"]) + Vector((0, 0, fl))
        d = par.location - P
        ha.location = par.location + d.normalized() * 1.15
        ha.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
        hk.default_value = 0.13 * v
        ha.hide_render = v < 0.01
    for o, i, p, r, om, vt, ph in MOB:
        if p is None:
            o.location[2] = ZS + 0.012 + 0.004 * math.sin(f / 22)
            o.rotation_euler[0] = 0.03 * math.sin(f / 27)
            continue
        t = tau if i == S.get("alive", -1) else 0.0
        s = 0.02 * math.sin(f / 40 + ph)
        o.location = (p[0] + 0.03 * math.sin(2.2 * t + ph) - 0.03 * math.sin(ph), p[1], max(ZS + 0.01, p[2] - vt * t + s * 0.3))
        o.rotation_euler = r + om * (t + 0.012 * f / 30)
    if DUO:
        for k in range(2):
            EL[k].co = DUO["pos"][k][f]
            EL[k].radius = 1.739 * DUO["size"][k][f]
        for k, (o, ti, al_, em_) in enumerate(PA):
            q_ = DUO["img"][k][f]
            o.location = DUO["pos"][k][f] if k < 2 else [(x + y) / 2 for x, y in zip(DUO["pos"][0][f], DUO["pos"][1][f])]
            e_ = DUO["size"][k][f] if k < 2 else 1.0
            o.scale = (e_, e_, e_)
            al_.default_value = DUO["alpha"][k][f]
            em_.default_value = DUO["lum"][k][f]
            o.hide_render = DUO["alpha"][k][f] < 0.004
            an = ti.image
            ti.image = bpy.data.images.load(q_, check_existing=True)
            if an and an != ti.image and an.users == 0:
                bpy.data.images.remove(an)
    for k, (o, a_, r_, z_, t_, v_) in enumerate(ORBS):
        c_ = ob_["centre"] if "centre" in ob_ else B[ob_["bubble"]][4]["c"]
        w_ = a_ + 0.16 * f / 30 * (1 + 0.4 * (k % 3))
        zz = (z_ + 1.7 + v_ * f / 30) % 3.4 - 1.7
        o.location = (c_[0] + r_ * math.cos(w_), c_[1] + abs(math.sin(w_)) * r_ + 0.25, c_[2] + zz)
        q_ = min(1, (1.7 - abs(zz)) / 0.4)
        o.scale = (t_ * q_ * (0.75 + 0.5 * ob_["sound"][f]),) * 3
    if ORBS:
        eo[0].default_value = 1.3 + 1.6 * ob_["sound"][f]
        eo[1].default_value = 1.6 + 2 * ob_["sound"][f]
    sc.render.filepath = f"{OUT}/{f:04d}.jpg"
    bpy.ops.render.render(write_still=True)
print("TIME", round((time.time() - T0) / len(IM), 2), "s par image")
