"""brick_toolbox.py: shared brick toolbox, imported by the brick scenes (bricks/, lanterns/, vehicles/) (one brick = one object that shares its mesh: thousands of pieces without weighing on memory).
Units: 1 = one stud; a brick is 1.2 high; a plate 0.4. Object color = color of the plastic; its alpha = 1 plastic, 0 the photo seen exactly at its place on screen (pixel-exact match).
Arguments after "--": scenario.json out_dir i0 i1 W H samples [--redo]   (frames i0 to i1 - 1 go to out_dir/NNNN.jpg; frames already there are kept unless --redo)"""

import bpy, bmesh, sys, json, math, os, random
import numpy as np
from mathutils import Vector, Matrix, Euler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../lib")
from bl_setup import script_args, cycles_scene, only_metal
from bl_materials import material_node as node
from bl_easing import smootherstep as smooth
from bl_render_loop import pending_frames, render_frame

ARG = script_args()
S = json.load(open(ARG[0]))
OUT = ARG[1]
I0, I1, W, H, SPP = map(int, ARG[2:7])
os.makedirs(OUT, exist_ok=True)
FPS = S.get("fps", 25)
sc, pr, cy = cycles_scene(only_metal)
cy.samples = SPP
cy.use_adaptive_sampling = True
cy.adaptive_threshold = 0.03
cy.use_denoising = True
cy.denoiser = "OPENIMAGEDENOISE"
try:
    cy.denoising_use_gpu = os.environ.get("B_DEN", "gpu") == "gpu"
except Exception:
    pass
cy.max_bounces = 5
cy.diffuse_bounces = 2
cy.glossy_bounces = 2
cy.transmission_bounces = 4
cy.transparent_max_bounces = 8
cy.caustics_reflective = cy.caustics_refractive = False
cy.sample_clamp_indirect = 3.0
sc.render.use_persistent_data = os.environ.get("A_FRESH") is None
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = W, H, 100
sc.view_settings.view_transform = "Standard"
sc.render.image_settings.file_format = "JPEG"
sc.render.image_settings.quality = 95
lin = lambda h: tuple(
    (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4) for c in ((int(h[i : i + 2], 16) / 255 for i in (1, 3, 5)) if isinstance(h, str) else h)
)


def settle(x):
    """arrival of a piece: a fall that speeds up, a tiny settling, then still -> remaining height 1..0"""
    if x >= 1:
        return 0.0
    if x <= 0:
        return 1.0
    return 1 - (x / 0.82) ** 2.2 if x < 0.82 else 0.035 * math.sin((x - 0.82) / 0.18 * math.pi)


BLUE, SKY, PALE, WHITE, NIGHT, RED, YELLOW = "#1467D8", "#5DB4F2", "#CFE8FA", "#F5F8FB", "#0B2A6B", "#C8141E", "#F7B80F"


def hide(o, v):
    """show or hide without invalidating the whole scene when nothing changes"""
    if o.hide_render != v:
        o.hide_render = v


# ---------- materials
_M = {}


def plastic(photo=None, roughness=0.24, glow=0.0, clear=0.0):
    """glossy plastic; photo = image seen in screen coordinates; glow = its own emission; clear = share of transparency"""
    k = (photo, roughness, glow, clear)
    if k in _M:
        return _M[k]
    m = bpy.data.materials.new("plastic")
    m.use_nodes = True
    nt = m.node_tree
    N = nt.nodes.new
    li = nt.links.new
    b = node(m, "BSDF_PRINCIPLED")
    o = node(m, "OUTPUT_MATERIAL")
    oi = N("ShaderNodeObjectInfo")
    li(oi.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = roughness
    b.inputs["Specular IOR Level"].default_value = 0.45
    if glow:
        li(oi.outputs["Color"], b.inputs["Emission Color"])
        b.inputs["Emission Strength"].default_value = glow
    s = b.outputs[0]
    if clear:
        t = N("ShaderNodeBsdfTransparent")
        x = N("ShaderNodeMixShader")
        x.inputs[0].default_value = clear
        li(s, x.inputs[1])
        li(t.outputs[0], x.inputs[2])
        s = x.outputs[0]
    if photo:
        tc = N("ShaderNodeTexCoord")
        im = N("ShaderNodeTexImage")
        im.image = bpy.data.images.load(photo, check_existing=True)
        im.extension = "EXTEND"
        im.interpolation = "Linear"
        li(tc.outputs["Window"], im.inputs[0])
        e = N("ShaderNodeEmission")
        li(im.outputs[0], e.inputs[0])
        x = N("ShaderNodeMixShader")
        li(oi.outputs["Alpha"], x.inputs[0])
        li(e.outputs[0], x.inputs[1])
        li(s, x.inputs[2])
        s = x.outputs[0]
    li(s, o.inputs[0])
    _M[k] = m
    return m


def metal():
    m = plastic(roughness=0.13001)
    node(m, "BSDF_PRINCIPLED").inputs["Metallic"].default_value = 1.0
    return m


def printed(f, glow=0.45):
    """photo printed on one face (uv coordinates)"""
    m = bpy.data.materials.new("printed")
    m.use_nodes = True
    nt = m.node_tree
    b = node(m, "BSDF_PRINCIPLED")
    t = nt.nodes.new("ShaderNodeTexImage")
    t.image = bpy.data.images.load(f, check_existing=True)
    t.interpolation = "Cubic"
    nt.links.new(t.outputs[0], b.inputs["Base Color"])
    nt.links.new(t.outputs[0], b.inputs["Emission Color"])
    b.inputs["Emission Strength"].default_value = glow
    b.inputs["Roughness"].default_value = 0.45
    b.inputs["Specular IOR Level"].default_value = 0.2
    return m


# ---------- meshes
def _box(bm, x0, x1, y0, y1, z0, z1, b=0.035):
    g = bmesh.ops.create_cube(bm, size=1.0)
    v = g["verts"]
    for p in v:
        p.co = Vector((x0 + (p.co.x + 0.5) * (x1 - x0), y0 + (p.co.y + 0.5) * (y1 - y0), z0 + (p.co.z + 0.5) * (z1 - z0)))
    if b:
        bmesh.ops.bevel(bm, geom=list({e for p in v for e in p.link_edges}), offset=b, segments=2, affect="EDGES", profile=0.5)


def _stud(bm, x, y, z, seg=14, r=0.3, h=0.2, b=0.03):
    c = [
        [bm.verts.new((x + (r - q) * math.cos(2 * math.pi * i / seg), y + (r - q) * math.sin(2 * math.pi * i / seg), z + e)) for i in range(seg)]
        for q, e in ((0, 0), (0, h - b), (b, h))
    ]
    for a, d in zip(c, c[1:]):
        [bm.faces.new((a[i], a[(i + 1) % seg], d[(i + 1) % seg], d[i])) for i in range(seg)]
    bm.faces.new(c[-1])


_B = {}


def finish(bm, name):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.set_sharp_from_angle(angle=math.radians(38))
    return me


def brick(w, l, h=1.2, studs=True, play=0.02, seg=14):
    """brick w × l, origin at the center of its base"""
    k = (w, l, h, studs, play, seg)
    if k not in _B:
        bm = bmesh.new()
        _box(bm, -w / 2 + play, w / 2 - play, -l / 2 + play, l / 2 - play, 0, h - play * 0.4)
        if studs:
            [_stud(bm, i - (w - 1) / 2, j - (l - 1) / 2, h - 0.02, seg) for i in range(int(w)) for j in range(int(l))]
        _B[k] = finish(bm, "brick")
    return _B[k]


def plate(w, l, h=0.4, seg=10):
    """large base plate (a single piece), origin at the center of its top face, studs on top"""
    bm = bmesh.new()
    _box(bm, -w / 2, w / 2, -l / 2, l / 2, -h, 0, 0.08)
    [_stud(bm, i - (w - 1) / 2, j - (l - 1) / 2, -0.005, seg) for i in range(int(w)) for j in range(int(l))]
    return finish(bm, "plate")


_MM = {}


def make_object(me, mat, colour, p=(0, 0, 0), rot=None, col=None):
    k = (me.name, mat.name)  # material carried by the mesh, never by the object: otherwise Cycles copies the geometry of every brick (20 GB instead of 2)
    if k not in _MM:
        m2 = me.copy() if me.materials else me
        m2.materials.clear()
        m2.materials.append(mat)
        _MM[k] = m2
        _MM[(m2.name, mat.name)] = m2
    o = bpy.data.objects.new(me.name, _MM[k])
    o.color = (*lin(colour), 1.0)
    o.location = p
    if rot:
        o.rotation_euler = rot
    (col or sc.collection).objects.link(o)
    return o


def voxels(C, step=0.4):
    """C = {(x, y, k): color} in studs and plates -> pieces (x, y, k, w, l, color, studs): greedy rectangles per level, invisible interior removed"""
    visible = {
        c for c in C if any((c[0] + a, c[1] + b, c[2] + d) not in C for a, b, d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)))
    }
    P = []
    for k in sorted({c[2] for c in visible}):
        R = {c for c in visible if c[2] == k}
        for c in sorted(R, key=lambda c: ((c[0] + (k % 2) * 2) // 4, c[1], c[0])):
            if c not in R:
                continue
            q = C[c]
            w = l = 1
            ok = lambda x, y: (x, y, k) in R and C[(x, y, k)] == q
            X, Y = c[:2]
            nu = lambda x, y: (x, y, k + 1) not in C
            n0 = nu(X, Y)
            while w < 4 and ok(X + w, Y) and nu(X + w, Y) == n0:
                w += 1
            while l < 2 and all(ok(X + i, Y + l) and nu(X + i, Y + l) == n0 for i in range(w)):
                l += 1
            [R.discard((X + i, Y + j, k)) for i in range(w) for j in range(l)]
            P.append((X + w / 2, Y + l / 2, k, w, l, q, n0))
    return P


def ball(r, step=0.4, seg=8):
    """ball built of plates (a single mesh), radius in studs"""
    k = ("ball", r)
    if k in _B:
        return _B[k]
    n = int(r + 1)
    K = int(r / step + 1)
    C = {(x, y, z): 0 for x in range(-n, n) for y in range(-n, n) for z in range(-K, K) if (x + 0.5) ** 2 + (y + 0.5) ** 2 + ((z + 0.5) * step) ** 2 <= r * r}
    bm = bmesh.new()
    for x, y, z, w, l, _, t in voxels(C):
        _box(bm, x - w / 2 + 0.02, x + w / 2 - 0.02, y - l / 2 + 0.02, y + l / 2 - 0.02, z * step + 0.008, (z + 1) * step - 0.008, 0.03)
        if t:
            [_stud(bm, x - w / 2 + 0.5 + i, y - l / 2 + 0.5 + j, (z + 1) * step - 0.02, seg) for i in range(w) for j in range(l)]
    _B[k] = finish(bm, "ball")
    return _B[k]


# ---------- lighting, camera, render
def world(top="#BFE0FA", bottom="#3E8FE0", background=None, strength=0.75, horizon=None):
    w = bpy.data.worlds.new("world")
    sc.world = w
    w.use_nodes = True
    nt = w.node_tree
    N = nt.nodes.new
    li = nt.links.new
    b = next(n for n in nt.nodes if n.type == "BACKGROUND")
    tc = N("ShaderNodeTexCoord")
    sp = N("ShaderNodeSeparateXYZ")
    r = N("ShaderNodeValToRGB")
    E = r.color_ramp.elements
    E[0].position, E[1].position = 0.42, 0.75
    E[0].color, E[1].color = (*lin(bottom), 1), (*lin(top), 1)
    mp = N("ShaderNodeMapRange")
    mp.inputs[1].default_value = -1
    li(tc.outputs["Generated"], sp.inputs[0])
    li(sp.outputs[2], mp.inputs[0])
    li(mp.outputs[0], r.inputs[0])
    li(r.outputs[0], b.inputs[0])
    b.inputs[1].default_value = strength
    if background:
        c = N("ShaderNodeBackground")
        c.inputs[0].default_value = (*lin(background), 1)
        if horizon:
            sw = N("ShaderNodeSeparateXYZ")
            li(tc.outputs["Window"], sw.inputs[0])
            rw = N("ShaderNodeValToRGB")
            e2 = rw.color_ramp.elements
            e2[0].position, e2[1].position = 0.38, 1.0
            e2[0].color, e2[1].color = (*lin(horizon), 1), (*lin(background), 1)
            li(sw.outputs[1], rw.inputs[0])
            li(rw.outputs[0], c.inputs[0])
        lp = N("ShaderNodeLightPath")
        x = N("ShaderNodeMixShader")
        o = next(n for n in nt.nodes if n.type == "OUTPUT_WORLD")
        li(lp.outputs["Is Camera Ray"], x.inputs[0])
        li(b.outputs[0], x.inputs[1])
        li(c.outputs[0], x.inputs[2])
        li(x.outputs[0], o.inputs[0])
    return b.inputs[1]


def lamp(p, towards, size, power, colour="#FFFFFF", kind="AREA"):
    l = bpy.data.lights.new("l", kind)
    l.energy = power
    l.color = lin(colour)
    if kind == "AREA":
        l.size = size
    elif kind == "SUN":
        l.angle = size
    o = bpy.data.objects.new("l", l)
    o.location = p
    o.rotation_euler = (Vector(towards) - Vector(p)).to_track_quat("-Z", "Y").to_euler()
    sc.collection.objects.link(o)
    return o


cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
sc.collection.objects.link(cam)
sc.camera = cam
cam.data.sensor_width = 36
cam.data.clip_end = 3000


def aim(p, c, f=50.0, up=(0, 0, 1)):
    p, c = Vector(p), Vector(c)
    z = (p - c).normalized()
    x = Vector(up).cross(z).normalized()
    y = z.cross(x)
    cam.matrix_world = Matrix.Translation(p) @ Matrix((x, y, z)).transposed().to_4x4()
    cam.data.lens = f


def path(K, t):
    """keys (t, position, target, focal length) -> smooth interpolation"""
    if t <= K[0][0]:
        return K[0][1:]
    for a, b in zip(K, K[1:]):
        if t <= b[0]:
            e = smooth((t - a[0]) / (b[0] - a[0]))
            return [Vector(a[i]).lerp(Vector(b[i]), e) for i in (1, 2)] + [a[3] + (b[3] - a[3]) * e]
    return K[-1][1:]


def render(update):
    if os.environ.get("A_DRY"):  # dry run: builds and animates without rendering any frame
        import time

        for i in (0, 40, 100, 200):
            h = time.time()
            update(i / FPS)
            print("DRY", i, len(bpy.data.objects), round(time.time() - h, 2))
        return
    for i, f in pending_frames(OUT, I0, I1, ARG):
        update(i / FPS)
        render_frame(sc, f, f"{OUT}/_{i:04d}.jpg")
        print("frame", i, flush=True)
