"""photo_relief.py: photo projected onto 3D surfaces, depth seen by a moving camera; optional frozen confetti (wedding film C).
Usage: blender -b --factory-startup -P photo_relief.py -- scenario.json out_dir 0,1,2… width height samples   (0,1,2… = the frames to render)
Scenario: relief {layers (layers) [{img, masque, z, ap}], f}, cam [[x, y, z, yaw, pitch, zoom, dx, dy, aperture, focus distance]] per frame (meters, radians; y = toward the photo),
  ambience [one list [r, g, b] per frame for each layer] (share of the photo already visible), lights [{taille (size), rgb (rgb), path [[x, y, z, watts, target x, y, z]]}], confetti {n, taille, beats [τ per frame], …}"""

import bpy, sys, os, json, math, time, numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../lib")
from bl_setup import frame_list_args, cycles_scene, not_cpu
from bl_materials import node_of_type as tr

a, S, OUT, IM, W, H, SP = frame_list_args()
sc, pr, cy = cycles_scene(not_cpu)
cy.samples = SP
sc.render.use_persistent_data = True
cy.use_denoising = True
cy.denoising_use_gpu = True
cy.max_bounces = 6
cy.transparent_max_bounces = 12
cy.diffuse_bounces = 1
cy.sample_clamp_indirect = 3
sc.render.resolution_x, sc.render.resolution_y = W, H
sc.render.resolution_percentage = 100
sc.view_settings.view_transform = "Standard"
sc.render.image_settings.file_format = "JPEG"
sc.render.image_settings.quality = 96
cy.filter_width = 1.2
w = bpy.data.worlds.new("w")
sc.world = w
w.use_nodes = True
bg = tr(w.node_tree.nodes, "BACKGROUND")
bg.inputs[0].default_value = (*S.get("sky", [0.0, 0.0, 0.0]), 1)
bg.inputs[1].default_value = 1.0
AMB = []
FADES = []
R = S["relief"]
F = R["f"]


def material(c, i):
    m = bpy.data.materials.new("m%d" % i)
    m.use_nodes = True
    nt = m.node_tree
    N = nt.nodes
    N.clear()
    L = nt.links.new
    o = N.new("ShaderNodeOutputMaterial")
    t = N.new("ShaderNodeTexImage")
    t.image = bpy.data.images.load(c["img"])
    t.extension = "MIRROR" if c.get("bleed") else "EXTEND"
    t.interpolation = "Cubic"
    e = N.new("ShaderNodeEmission")
    mu = N.new("ShaderNodeMix")
    mu.data_type = "RGBA"
    mu.blend_type = "MULTIPLY"
    mu.inputs[0].default_value = 1.0
    im = t.outputs[0]
    if c.get("img2"):  # second state of the surface (original setting), mixed in frame by frame by FON
        t2 = N.new("ShaderNodeTexImage")
        t2.image = bpy.data.images.load(c["img2"])
        t2.extension = t.extension
        t2.interpolation = "Cubic"
        fm = N.new("ShaderNodeMix")
        fm.data_type = "RGBA"
        L(im, fm.inputs[6])
        L(t2.outputs[0], fm.inputs[7])
        FADES.append((fm.inputs[0], c["crossfade"]))
        im = fm.outputs[2]
    L(im, mu.inputs[6])
    L(mu.outputs[2], e.inputs[0])
    AMB.append(mu.inputs[7])
    s = e.outputs[0]
    if S.get("lights"):
        d = N.new("ShaderNodeBsdfDiffuse")
        re = N.new("ShaderNodeMix")
        re.data_type = "RGBA"
        re.inputs[0].default_value = 1 - c.get("receives", 1.0)
        re.inputs[7].default_value = (0, 0, 0, 1)
        L(im, re.inputs[6])
        L(re.outputs[2], d.inputs[0])
        ad = N.new("ShaderNodeAddShader")
        L(e.outputs[0], ad.inputs[0])
        L(d.outputs[0], ad.inputs[1])
        s = ad.outputs[0]
    if c["mask"]:
        q = N.new("ShaderNodeTexImage")
        q.image = bpy.data.images.load(c["mask"])
        q.image.colorspace_settings.name = "Non-Color"
        q.extension = "EXTEND"
        tp = N.new("ShaderNodeBsdfTransparent")
        mx = N.new("ShaderNodeMixShader")
        L(q.outputs[0], mx.inputs[0])
        L(tp.outputs[0], mx.inputs[1])
        L(s, mx.inputs[2])
        s = mx.outputs[0]
    L(s, o.inputs[0])
    return m


def surface(c, i):
    z = np.load(c["z"])
    h, w = z.shape
    u, v = np.meshgrid(np.linspace(-c.get("bleed", 0), 1 + c.get("bleed", 0), w), np.linspace(-c.get("bleed", 0), 1 + c.get("bleed", 0), h))
    X = (u - 0.5) / F * z
    Z = -(v - 0.5) / c["ap"] / F * z
    co = np.stack([X, z, Z], -1).reshape(-1, 3).astype(np.float32)
    n = np.arange(h * w).reshape(h, w)
    q = np.stack([n[1:, :-1], n[1:, 1:], n[:-1, 1:], n[:-1, :-1]], -1).reshape(-1, 4)
    if c["mask"]:  # keeps only the useful mesh faces
        im = bpy.data.images.load(c["mask"], check_existing=True)
        iw, ih = im.size
        p = np.empty(iw * ih * im.channels, np.float32)
        im.pixels.foreach_get(p)
        p = p.reshape(ih, iw, im.channels)[::-1, :, 0]
        k = (np.linspace(0, 1, h) * (ih - 1)).astype(int)
        j = (np.linspace(0, 1, w) * (iw - 1)).astype(int)
        g = p[k][:, j] > 0.01
        for _ in range(3):
            g = g | np.roll(g, 1, 0) | np.roll(g, -1, 0) | np.roll(g, 1, 1) | np.roll(g, -1, 1)
        q = q[g.reshape(-1)[q].any(1)]
    me = bpy.data.meshes.new("s%d" % i)
    me.vertices.add(len(co))
    me.vertices.foreach_set("co", co.ravel())
    me.loops.add(q.size)
    me.loops.foreach_set("vertex_index", q.ravel().astype(np.int32))
    me.polygons.add(len(q))
    me.polygons.foreach_set("loop_start", np.arange(0, q.size, 4, dtype=np.int32))
    me.update(calc_edges=True)
    me.polygons.foreach_set("use_smooth", np.ones(len(q), bool))
    uv = np.stack([u, 1 - v], -1).reshape(-1, 2)[q.ravel()]
    me.uv_layers.new().data.foreach_set("uv", uv.astype(np.float32).ravel())
    me.materials.append(material(c, i))
    o = bpy.data.objects.new("s%d" % i, me)
    sc.collection.objects.link(o)
    return o


for i, c in enumerate(R["layers"]):
    surface(c, i)
LU = []
for l in S.get("lights", []):
    d = bpy.data.lights.new("l", "AREA")
    d.color = l["rgb"]
    d.size = l["size"]
    o = bpy.data.objects.new("l", d)
    sc.collection.objects.link(o)
    o.visible_camera = False
    LU.append((o, d, l))
CF = None
if S.get("confetti"):
    C = S["confetti"]
    g = np.random.default_rng(C.get("seed", 5))
    n = C["n"]
    volume = C["volume"]  # volume = [x0, x1, y0, y1, z0, z1] occupied at the frozen moment
    y = volume[2] + (volume[3] - volume[2]) * g.random(n) ** C.get("nearness", 0.8)
    P = np.stack([g.uniform(volume[0], volume[1], n) * (0.45 + 0.55 * y / volume[3]), y, g.uniform(volume[4], volume[5], n) * (0.45 + 0.55 * y / volume[3])], 1)
    ch = np.array(S["cam"])[::5, :3]
    P = P[np.min(np.linalg.norm(P[:, None] - ch[None], axis=2), 1) > C.get("margin", 0.28)]
    for x, y, z, r in C.get("faces", []):  # nor in front of the designated people's faces (x, y, z, radius in meters), seen from every camera position
        V = np.array([x, y, z])
        for q in ch:
            d = V - q
            l = np.linalg.norm(d)
            d = d / l
            e = P - q
            p_ = e @ d
            P = P[~((p_ > 0) & (p_ < l) & (np.linalg.norm(e - p_[:, None] * d, axis=1) < (r + 0.02) * p_ / l + 0.02))]
    n = len(P)  # never a confetti on the lens
    SRC = np.array(C["cannons"])[g.integers(0, len(C["cannons"]), n)] + g.normal(0, 0.06, (n, 3))
    ROT = g.uniform(0, 6.28, (n, 3))
    OM = g.normal(0, 5.0, (n, 3))
    VT = g.uniform(0.55, 1.05, n)
    DV = g.normal(0, 0.16, (n, 2))
    TA = C["size"] * g.uniform(0.7, 1.3, n)
    PH = g.uniform(0, 6.28, n)
    ms = []
    for r, v, b, metallic in C["palette"]:
        m = bpy.data.materials.new("c")
        m.use_nodes = True
        q = tr(m.node_tree.nodes, "BSDF_PRINCIPLED")
        q.inputs["Base Color"].default_value = (r, v, b, 1)
        q.inputs["Metallic"].default_value = metallic
        q.inputs["Roughness"].default_value = 0.32 if metallic else 0.55
        q.inputs["Emission Color"].default_value = (r, v, b, 1)
        q.inputs["Emission Strength"].default_value = C.get("bright", 0.18)
        ms.append(m)
    forms = []
    for j, m in enumerate(ms):  # small, slightly curved sheet
        k = 5
        v = []
        la = 0.42 if j % 3 else 0.8
        for i in range(k):
            u = i / (k - 1) - 0.5
            v += [(u, -la / 2, 0.22 * (u * u * 4 - 0.3)), (u, la / 2, 0.22 * (u * u * 4 - 0.3) + 0.05)]
        me = bpy.data.meshes.new("f")
        me.from_pydata(v, [], [(2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1) for i in range(k - 1)])
        me.materials.append(m)
        me.polygons.foreach_set("use_smooth", [True] * (k - 1))
        forms.append(me)
    CF = [bpy.data.objects.new("c", forms[int(g.integers(0, len(forms)))]) for _ in range(n)]
    for o in CF:
        sc.collection.objects.link(o)
    OB = []
    if C.get("shadows"):  # soft shadow of the confetti on the photo just behind it: a dark double laid on the surface
        im_ = bpy.data.images.load(C["shadows"], check_existing=True)
        iw, ih = im_.size
        px = np.empty(iw * ih * 4, np.float32)
        im_.pixels.foreach_get(px)
        px = px.reshape(ih, iw, 4)[::-1, :, 0]
        ap_ = iw / ih
        mo_ = bpy.data.materials.new("shadow")
        mo_.use_nodes = True
        no_ = mo_.node_tree
        no_.nodes.clear()
        tn = no_.nodes.new("ShaderNodeBsdfTransparent")
        tn.inputs[0].default_value = (0.60, 0.58, 0.66, 1)
        no_.links.new(tn.outputs[0], no_.nodes.new("ShaderNodeOutputMaterial").inputs[0])
        OB = [bpy.data.objects.new("o", f_.copy()) for f_ in forms for _ in range(0)]
        fo_ = [f_.copy() for f_ in forms]
        for f_ in fo_:
            f_.materials.clear()
            f_.materials.append(mo_)
        OB = [bpy.data.objects.new("o", fo_[i_ % len(fo_)]) for i_ in range(n)]
        for o in OB:
            sc.collection.objects.link(o)
    so = bpy.data.lights.new("sun", "SUN")
    so.energy = C.get("sun", 3.4)
    so.angle = 0.05
    so.color = (1, 0.97, 0.92)
    oo = bpy.data.objects.new("sun", so)
    oo.rotation_euler = (math.radians(28), math.radians(-18), 0)
    sc.collection.objects.link(oo)

    def confetti(tau):
        """0 to 1: burst slowed by the air up to the frozen position; beyond: slow spinning fall"""
        t = max(0.0, tau)
        k = (1 - math.exp(-4.2 * min(t, 1.0))) / (1 - math.exp(-4.2))
        s = max(0.0, t - 1.0)
        q = SRC + (P - SRC) * k
        q[:, 2] += 0.35 * math.sin(math.pi * k) * (1 - k)
        q[:, 0] += DV[:, 0] * s + 0.10 * np.sin(2.4 * s + PH) - 0.10 * np.sin(PH)
        q[:, 1] += DV[:, 1] * s
        q[:, 1] -= C.get("towards", 0.0) * s
        q[:, 2] -= VT * s * (1 - 0.5 * math.exp(-1.5 * s))
        r = ROT + OM * (0.55 * t)
        e = TA * min(1.0, t * 9) * min(1.0, max(0.0, C.get("end", 99) - tau) * 1.6)
        for o, x, y, z in zip(CF, q, r, e):
            o.location = x
            o.rotation_euler = y
            o.scale = (z, z, z)
            o.hide_render = bool(z < 1e-4)
        for o, x, y, z in zip(OB, q, r, e):
            u_ = int((0.5 + F * x[0] / x[1]) * iw)
            v_ = int((0.5 - ap_ * F * x[2] / x[1]) * ih)
            su_ = C["surfaces"][1 if 0 <= u_ < iw and 0 <= v_ < ih and px[v_, u_] > 0.5 else 0]
            d_ = su_ - x[1]
            ok_ = z > 1e-4 and 0 < d_ < 0.8
            o.hide_render = not ok_
            if ok_:
                k_ = su_ / x[1]
                o.location = (x[0] * k_ + 0.10 * d_, su_, x[2] * k_ - 0.22 * d_)
                o.rotation_euler = y
                o.scale = (z * 1.1,) * 3


ca = bpy.data.cameras.new("c")
ca.sensor_width = 36.0
ca.dof.use_dof = True
ca.clip_start = 0.02
co = bpy.data.objects.new("c", ca)
sc.collection.objects.link(co)
sc.camera = co
co.rotation_mode = "XYZ"
T0 = time.time()
for f in IM:
    x, y, z, la, ta, zo, dx, dy, aperture, mp = S["cam"][f]
    co.location = (x, y, z)
    co.rotation_euler = (math.pi / 2 + ta, 0, -la)
    ca.lens = 36.0 * F * zo
    ca.shift_x = dx
    ca.shift_y = dy
    ca.dof.aperture_fstop = aperture
    ca.dof.focus_distance = mp
    for i, A in zip(AMB, S["ambience"]):
        i.default_value = (*A[f], 1)
    for i, v in FADES:
        i.default_value = v[f]
    for o, d, l in LU:
        q = l["path"][f]
        o.location = q[:3]
        d.energy = q[3]
        o.rotation_euler = (Vector(q[4:7]) - Vector(q[:3])).to_track_quat("-Z", "Y").to_euler()
    if CF:
        confetti(S["confetti"]["times"][f])
    sc.render.filepath = f"{OUT}/{f:04d}.jpg"
    bpy.ops.render.render(write_still=True)
print("TIME", round((time.time() - T0) / len(IM), 2), "s par image")
