"""railway_track.py: 3D railway track seen side-on (orthographic camera), scrolling past with motion blur. Transparent background. No scenario file.
Usage: blender -b -P railway_track.py -- i0 i1 [W H]  -> blender/track/0001.png… + meta.json (line of the near rail, pixels per meter)"""

import bpy, math, sys, os, json, random

a = sys.argv[sys.argv.index("--") + 1 :]
I0, I1 = int(a[0]), int(a[1])
W, H = (int(a[2]), int(a[3])) if len(a) > 3 else (3840, 1000)
D = os.path.dirname(os.path.abspath(__file__))
S = 24.0
TH = math.radians(18)
STEP = 0.15
random.seed(3)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
C = sc.collection


def mat(name, f):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    f(nt, b)
    return m


def box(name, x, y, z, lx, ly, lz, m):
    bpy.ops.mesh.primitive_cube_add(size=1, location=(x, y, z))
    o = bpy.context.active_object
    o.name = name
    o.scale = (lx, ly, lz)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    o.data.materials.append(m)
    return o


def gravel(c1, c2, scale):
    def f(nt, b):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        v = nt.nodes.new("ShaderNodeTexVoronoi")
        v.inputs["Scale"].default_value = scale
        nt.links.new(tc.outputs["Object"], v.inputs["Vector"])
        no = nt.nodes.new("ShaderNodeTexNoise")
        no.inputs["Scale"].default_value = scale * 0.12
        no.inputs["Detail"].default_value = 6
        nt.links.new(tc.outputs["Object"], no.inputs["Vector"])
        r = nt.nodes.new("ShaderNodeValToRGB")
        r.color_ramp.elements[0].color = (*c1, 1)
        r.color_ramp.elements[1].color = (*c2, 1)
        mx = nt.nodes.new("ShaderNodeMath")
        mx.operation = "MULTIPLY"
        sp = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(v.outputs["Color"], sp.inputs[0])
        nt.links.new(sp.outputs[0], mx.inputs[0])
        nt.links.new(no.outputs[0], mx.inputs[1])
        mu = nt.nodes.new("ShaderNodeMath")
        mu.operation = "MULTIPLY"
        mu.inputs[1].default_value = 2.2
        nt.links.new(mx.outputs[0], mu.inputs[0])
        nt.links.new(mu.outputs[0], r.inputs["Fac"])
        nt.links.new(r.outputs["Color"], b.inputs["Base Color"])
        bu = nt.nodes.new("ShaderNodeBump")
        bu.inputs["Strength"].default_value = 1.0
        bu.inputs["Distance"].default_value = 0.05
        nt.links.new(v.outputs["Distance"], bu.inputs["Height"])
        nt.links.new(bu.outputs["Normal"], b.inputs["Normal"])
        b.inputs["Roughness"].default_value = 0.95

    return f


def real_texture(name, width, gain=1.0):
    """photographed texture (Poly Haven, CC0) mapped to scale: width meters per repeat, with its bump"""

    def f(nt, b):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (1 / width, 1 / width, 1)
        nt.links.new(tc.outputs["Object"], mp.inputs[0])
        im = nt.nodes.new("ShaderNodeTexImage")
        im.image = bpy.data.images.load(f"{D}/tex/{name}_diff_2k.jpg")
        nt.links.new(mp.outputs[0], im.inputs[0])
        mu = nt.nodes.new("ShaderNodeMix")
        mu.data_type = "RGBA"
        mu.blend_type = "MULTIPLY"
        mu.inputs[0].default_value = 1
        mu.inputs[7].default_value = (gain * 0.93, gain * 0.98, gain * 1.06, 1)  # slight warm tint (rust)
        nt.links.new(im.outputs[0], mu.inputs[6])
        nt.links.new(mu.outputs[2], b.inputs["Base Color"])
        b.inputs["Roughness"].default_value = 0.95
        no = nt.nodes.new("ShaderNodeTexImage")
        no.image = bpy.data.images.load(f"{D}/tex/{name}_nor_gl_2k.jpg")
        no.image.colorspace_settings.name = "Non-Color"
        nt.links.new(mp.outputs[0], no.inputs[0])
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = 1.6
        nt.links.new(no.outputs[0], nm.inputs["Color"])
        nt.links.new(nm.outputs[0], b.inputs["Normal"])

    return f


def wood(nt, b):
    """aged wooden sleeper: washed-out gray-brown, wood grain along the length, dark cracks, rust stains near the rails"""
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (22, 1.6, 22)
    nt.links.new(tc.outputs["Object"], mp.inputs[0])
    no = nt.nodes.new("ShaderNodeTexNoise")
    no.inputs["Scale"].default_value = 3.0
    no.inputs["Detail"].default_value = 9
    no.inputs["Roughness"].default_value = 0.7
    nt.links.new(mp.outputs[0], no.inputs["Vector"])
    r1 = nt.nodes.new("ShaderNodeValToRGB")
    e = r1.color_ramp.elements
    e[0].position = 0.30
    e[0].color = (0.035, 0.026, 0.020, 1)
    e[1].position = 0.72
    e[1].color = (0.30, 0.25, 0.20, 1)
    m = e.new(0.5)
    m.color = (0.14, 0.105, 0.078, 1)
    nt.links.new(no.outputs[0], r1.inputs["Fac"])
    sp = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sp.inputs[0])
    ab = nt.nodes.new("ShaderNodeMath")
    ab.operation = "ABSOLUTE"
    nt.links.new(sp.outputs[1], ab.inputs[0])
    d = nt.nodes.new("ShaderNodeMath")
    d.operation = "SUBTRACT"
    d.inputs[1].default_value = 0.7175
    nt.links.new(ab.outputs[0], d.inputs[0])
    d2 = nt.nodes.new("ShaderNodeMath")
    d2.operation = "ABSOLUTE"
    nt.links.new(d.outputs[0], d2.inputs[0])
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs[1].default_value = 0.04
    mr.inputs[2].default_value = 0.30
    mr.inputs[3].default_value = 0.75
    mr.inputs[4].default_value = 0.0
    nt.links.new(d2.outputs[0], mr.inputs[0])
    mx = nt.nodes.new("ShaderNodeMix")
    mx.data_type = "RGBA"
    mx.inputs[7].default_value = (0.085, 0.038, 0.020, 1)
    nt.links.new(mr.outputs[0], mx.inputs[0])
    nt.links.new(r1.outputs[0], mx.inputs[6])
    nt.links.new(mx.outputs[2], b.inputs["Base Color"])
    bu = nt.nodes.new("ShaderNodeBump")
    bu.inputs["Strength"].default_value = 0.8
    bu.inputs["Distance"].default_value = 0.02
    nt.links.new(no.outputs[0], bu.inputs["Height"])
    nt.links.new(bu.outputs["Normal"], b.inputs["Normal"])
    b.inputs["Roughness"].default_value = 0.9


def plain(c, roughness=0.6, metal=0.0):
    def f(nt, b):
        b.inputs["Base Color"].default_value = (*c, 1)
        b.inputs["Roughness"].default_value = roughness
        b.inputs["Metallic"].default_value = metal

    return f


M_bal = mat("ballast", real_texture("gravel_floor_02", 2.6, 0.78))
M_ground = mat("ground", real_texture("gravel_stones", 5.0, 1.25))
M_tr = mat("sleeper", wood)
M_rail = mat("rail", plain((0.13, 0.055, 0.028), 0.8, 0.2))
M_head = mat("rail_head", plain((0.62, 0.63, 0.66), 0.22, 1.0))
L = 120.0
mob = []


def track(y0):
    b = box("ballast", 0, y0, -0.17, L, 3.3, 0.30, M_bal)
    mob.append(b)
    for sg in (-1, 1):  # embankment
        t = box("embankment", 0, y0 + sg * 2.05, -0.30, L, 1.1, 0.08, M_bal)
        t.rotation_euler = (sg * -math.radians(24), 0, 0)
        mob.append(t)
    n = int(L / 0.6)
    for i in range(n):
        mob.append(box("sleeper", (i - n / 2) * 0.6, y0, -0.005, 0.25, 2.5, 0.13, M_tr))
    for sg in (-1, 1):
        box("rail", 0, y0 + sg * 0.7175, 0.10, L, 0.035, 0.15, M_rail)
        box("rail_head", 0, y0 + sg * 0.7175, 0.155, L, 0.068, 0.035, M_head)
        box("rail_foot", 0, y0 + sg * 0.7175, 0.03, L, 0.14, 0.02, M_rail)


track(0.0)
track(4.6)
g = box("ground", 0, -12.5, -0.34, L, 38.0, 0.05, M_ground)
mob.append(g)
for o in mob:
    for fr in (1, 400):
        o.location.x += 0 if fr == 1 else -STEP * 399
        o.keyframe_insert("location", frame=fr)
    for fc in o.animation_data.action.fcurves if hasattr(o.animation_data.action, "fcurves") else []:
        for k in fc.keyframe_points:
            k.interpolation = "LINEAR"
try:
    for act in bpy.data.actions:
        for layer in getattr(act, "layers", []):
            for strip in layer.strips:
                for bag in strip.channelbags:
                    for fc in bag.fcurves:
                        for k in fc.keyframe_points:
                            k.interpolation = "LINEAR"
except Exception as e:
    print("interp", e)
s = bpy.data.lights.new("s", "SUN")
s.energy = 4.0
s.angle = 0.05
o = bpy.data.objects.new("s", s)
o.rotation_euler = (math.radians(62), 0, math.radians(-50))
C.objects.link(o)
w = bpy.data.worlds.new("w")
sc.world = w
w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.55, 0.62, 0.72, 1)
w.node_tree.nodes["Background"].inputs[1].default_value = 0.9
cd = bpy.data.cameras.new("c")
cd.type = "ORTHO"
cd.ortho_scale = S
cam = bpy.data.objects.new("c", cd)
C.objects.link(cam)
sc.camera = cam
zt = -1.15
d = (0, math.cos(TH), -math.sin(TH))
cam.location = (0, -40 * d[1], zt - 40 * d[2])
cam.rotation_euler = (math.radians(90) - TH, 0, 0)
up = (0, math.sin(TH), math.cos(TH))
v = (-0.7175) * up[1] + (0.172 - zt) * up[2]
r0 = H / 2 - v * W / S
sc.render.resolution_x, sc.render.resolution_y = W, H
sc.render.film_transparent = True
sc.render.engine = "BLENDER_EEVEE"
sc.render.use_motion_blur = True
sc.render.motion_blur_shutter = 1.0
try:
    sc.eevee.taa_render_samples = 24
except Exception:
    pass
sc.view_settings.view_transform = "Standard"
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGBA"
sc.render.image_settings.compression = 30
json.dump(dict(r0=r0, pxm=W / S, W=W, H=H, step=STEP, gauge=1.435 * math.sin(TH) * W / S), open(f"{D}/track/meta.json", "w"))
sc.frame_start, sc.frame_end = 1, 400
for i in range(I0, I1 + 1):
    sc.frame_set(i)
    sc.render.filepath = f"{D}/track/{i:04d}.png"
    bpy.ops.render.render(write_still=True)
