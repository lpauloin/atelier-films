"""coach.py: a small coach at its real size (7.73 m), seen from as close as the next car on the road.

Not a scene on its own: fleet.py places it ("kind": "bus"). Metres, front towards +x with the bumper at x = 0, wheels on
the ground at z = 0.

    coach(scene, colours=None, textures=None) -> (parent object, [wheels])

colours: {"upper", "lower", "skirt", "dust"}, linear r, g, b: the two-tone paint drawn by coach_body.py. textures: a folder
with colour.png and mask.png of the same layout, or the two paths: the paint of a real coach instead of the drawn one.
"""

import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../lib")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import coach_body as body
from bl_materials import new_node, node_of_type
from bl_parts import Parts, new_material

ROOF = 2.60
RACK = (-7.05, -3.55, 0.80)  # the roof rack: x from, x to, half width


def _painted_image(name, pixels):
    """An image from an array of linear values, rows from the top; written to a file: Cycles does not see an image that only exists in memory."""
    h, w, channels = pixels.shape
    rgba = np.ones((h, w, 4), np.float32)
    rgba[..., :channels] = pixels[::-1]
    image = bpy.data.images.new(name, w, h, alpha=True, float_buffer=True)
    image.pixels.foreach_set(rgba.ravel())
    path = f"{bpy.app.tempdir}{name}.exr"
    image.filepath_raw = path
    image.file_format = "OPEN_EXR"
    image.save()
    image = bpy.data.images.load(path)
    image.alpha_mode = "CHANNEL_PACKED"
    return image


def _images(colours, textures):
    """(paint, mask): the pictures given, or those drawn by coach_body.py."""
    if textures:
        paths = [os.path.join(textures, n) for n in ("colour.png", "mask.png")] if isinstance(textures, str) else textures
        colour, mask = (bpy.data.images.load(os.path.abspath(p)) for p in paths)
    else:
        colour, mask = (_painted_image(n, a) for n, a in zip(("coach_colour", "coach_mask"), body.livery(colours=colours)))
    mask.colorspace_settings.name = "Non-Color"
    return colour, mask


def _skin_material(colours, textures):
    """Paint, glass and relief from the two pictures; the openings of the wheels are transparent."""
    m, nt, b = new_material("coach_skin")
    link = nt.links.new
    paint, mask = (new_node(nt, "ShaderNodeTexImage", interpolation="Cubic") for _ in range(2))
    paint.image, mask.image = _images(colours, textures)
    channels = new_node(nt, "ShaderNodeSeparateColor")
    link(mask.outputs[0], channels.inputs[0])
    link(paint.outputs[0], b.inputs["Base Color"])
    link(channels.outputs[1], b.inputs["Roughness"])
    b.inputs["Coat Weight"].default_value = 0.35
    b.inputs["Coat Roughness"].default_value = 0.10
    # metal sheets are never perfectly flat: the reflection wavers
    waves = new_node(nt, "ShaderNodeTexNoise")
    waves.inputs["Scale"].default_value = 1.6
    waves.inputs["Detail"].default_value = 2
    link(new_node(nt, "ShaderNodeTexCoord").outputs["Object"], waves.inputs["Vector"])
    sheet = new_node(nt, "ShaderNodeBump")
    sheet.inputs["Distance"].default_value = 0.012
    sheet.inputs["Strength"].default_value = 0.35
    link(waves.outputs[0], sheet.inputs["Height"])
    relief = new_node(nt, "ShaderNodeBump")
    relief.inputs["Distance"].default_value = 0.02
    relief.inputs["Strength"].default_value = 0.6
    link(channels.outputs[0], relief.inputs["Height"])
    link(sheet.outputs[0], relief.inputs["Normal"])
    link(relief.outputs[0], b.inputs["Normal"])
    shine = new_node(nt, "ShaderNodeMath", operation="MULTIPLY_ADD")
    link(channels.outputs[2], shine.inputs[0])
    shine.inputs[1].default_value = 0.55
    shine.inputs[2].default_value = 0.4
    link(shine.outputs[0], b.inputs["Specular IOR Level"])
    opening = new_node(nt, "ShaderNodeMixShader")
    link(paint.outputs["Alpha"], opening.inputs[0])
    link(new_node(nt, "ShaderNodeBsdfTransparent").outputs[0], opening.inputs[1])
    link(b.outputs[0], opening.inputs[2])
    link(opening.outputs[0], node_of_type(nt.nodes, "OUTPUT_MATERIAL").inputs["Surface"])
    return m


def _skin(parts, parent, material):
    v = body.shell()
    levels, around, _ = v.shape
    index = np.arange(levels * around).reshape(levels, around)
    j = np.arange(around)
    after = (j + 1) % around
    faces = np.stack([index[:-1][:, j], index[:-1][:, after], index[1:][:, after], index[1:][:, j]], -1).reshape(-1, 4)[:, ::-1]
    u, w = np.meshgrid(j / around, np.arange(levels - 1) / (levels - 1))
    du, dw = 1 / around, 1 / (levels - 1)
    uv = np.stack([np.stack([u, w], -1), np.stack([u + du, w], -1), np.stack([u + du, w + dw], -1), np.stack([u, w + dw], -1)], 2)
    parts.mesh("skin", v.reshape(-1, 3), faces, material, parent, True, uv.reshape(-1, 4, 2)[:, ::-1])
    return v


def _wheel(parts, parent, x, side, rubber, under, rim):
    """A tyre with its grooves and a hubcap with eight slots."""
    r = body.WHEEL_RADIUS
    wheel = parts.empty("wheel", parent, (x, side * 0.865, r))
    tread = [(0.235, 0.085), (0.27, 0.098), (0.33, 0.105), (r - 0.03, 0.100), (r - 0.006, 0.080), (r, 0.05), (r, -0.05), (r - 0.006, -0.080)]
    tread += [(r - 0.03, -0.100), (0.25, -0.10)]
    parts.turned([(a, b * side) for a, b in tread], rubber, wheel, 56, "tyre")
    for k in range(3):
        y = -0.045 + 0.045 * k
        parts.turned([(r + 0.001, (y - 0.004) * side), (r - 0.012, y * side), (r + 0.001, (y + 0.004) * side)], under, wheel, 56, "groove")
    cap = [(0.238, 0.07), (0.236, 0.098), (0.205, 0.108), (0.17, 0.100), (0.12, 0.116), (0.07, 0.122), (0.055, 0.130), (0.001, 0.131)]
    parts.turned([(a, b * side) for a, b in cap], rim, wheel, 56, "hubcap")
    for k in range(8):
        spoke = parts.empty("slot", wheel, turn=(0, k / 8 * 2 * math.pi, 0))
        parts.box((0.155, 0.21), (-0.026, 0.026), (0, 0.006), under, spoke, 0.004, "slot", (0, 0.104 * side, 0), (-side * math.pi / 2, 0, 0))
    return wheel


def _wheel_arch(parts, parent, x, side, under):
    parts.tube([(x, side * 0.40, body.WHEEL_RADIUS), (x, side * 0.86, body.WHEEL_RADIUS)], 0.07, under, parent)
    inner = [(x + 0.49 * math.cos(t), side * 0.60, 0.42 + 0.49 * math.sin(t)) for t in np.linspace(0, math.pi, 18)]
    outer = [(a, side * 1.0, z) for a, _, z in inner]
    parts.mesh("wheel_arch", inner + outer, [(k, k + 1, k + 19, k + 18) for k in range(17)], under, parent)
    parts.mesh("arch_back", inner + [(x, side * 0.60, 0.3)], [(k, k + 1, 18) for k in range(17)], under, parent)


def _roof_rack(parts, parent, white):
    """Rack of white tubes at the back of the roof, and the ladder that leads to it."""
    x0, x1, y = RACK
    for z, r in ((ROOF + 0.10, 0.014), (ROOF + 0.22, 0.012), (ROOF + 0.34, 0.016)):
        lean = 0.06 * (z - ROOF)
        ring = [(x0, -y), (x1 + lean, -y), (x1 + 0.1, -y + 0.1), (x1 + 0.1, y - 0.1), (x1, y), (x0, y), (x0 - 0.08, y - 0.1), (x0 - 0.08, -y + 0.1)]
        parts.tube([(a, b, z) for a, b in ring], r, white, parent, True)
    for x in np.linspace(x0, x1, 8):
        for s in (-1, 1):
            parts.tube([(x, s * (y - 0.06), ROOF - 0.12), (x, s * y, ROOF + 0.1), (x, s * y, ROOF + 0.34)], 0.011, white, parent)
        parts.tube([(x, -y, ROOF + 0.10), (x, y, ROOF + 0.10)], 0.013, white, parent)
    for b in np.linspace(-0.6, 0.6, 6):
        parts.tube([(x0 - 0.06, b, ROOF + 0.115), (x1 + 0.08, b, ROOF + 0.115)], 0.010, white, parent)
    for b in (-0.62, -0.28):
        parts.tube([(-7.76, b, 0.75), (-7.74, b, 1.5), (-7.62, b, 2.15), (-7.35, b, 2.66), (-7.08, b, 2.72)], 0.014, white, parent)
    for z, x in ((0.95, -7.76), (1.25, -7.75), (1.55, -7.74), (1.85, -7.69), (2.15, -7.62), (2.42, -7.49)):
        parts.tube([(x, -0.62, z), (x, -0.28, z)], 0.011, white, parent)


def _mirrors(parts, parent, chrome, black):
    for s in (-1, 1):
        parts.tube([(-0.40, s * 0.93, 1.40), (-0.22, s * 1.04, 1.38), (-0.18, s * 1.14, 1.44), (-0.18, s * 1.14, 1.92)], 0.013, black, parent)
        turn = (0, 0, s * 0.14)
        parts.box((-0.035, 0.035), (-0.105, 0.105), (-0.19, 0.19), chrome, parent, 0.05, "mirror", (-0.18, s * 1.15, 1.68), turn)
        parts.box((-0.03, -0.008), (-0.09, 0.09), (-0.17, 0.17), black, parent, 0.006, "mirror_glass", (-0.195, s * 1.15, 1.68), turn)
        small = parts.turned([(0.001, -0.03), (0.07, -0.02), (0.085, 0), (0.07, 0.02), (0.001, 0.03)], black, parent, 20, "near_mirror")
        small.location = (-0.18, s * 1.08, 1.33)


def coach(scene, colours=None, textures=None):
    """Build the coach -> (parent object, [front right, front left, rear right, rear left wheels])."""
    parts = Parts(scene)
    parent = parts.empty("coach")
    v = _skin(parts, parent, _skin_material(colours, textures))
    white = parts.paint("roof", (0.78, 0.78, 0.73), 0.3, 0, 0.3)
    rubber = parts.paint("rubber", (0.014, 0.014, 0.014), 0.75)
    under = parts.paint("underside", (0.02, 0.018, 0.016), 0.9)
    chrome = parts.paint("chrome", (0.72, 0.73, 0.74), 0.07, 1, 0, dirt=0.05)
    rim = parts.paint("hubcap", (0.42, 0.42, 0.41), 0.28, 0.7, 0.3)
    top = v[-1]
    n = len(top)
    parts.mesh("top", np.concatenate([top, [[top[:, 0].mean(), 0, top[0, 2] + 0.002]]]), [(k, (k + 1) % n, n) for k in range(n)], white, parent)
    parts.box((-7.45, -1.86), (-0.93, 0.93), (0.38, 0.62), under, parent)
    parts.box((-0.72, -0.25), (-0.80, 0.80), (0.34, 0.6), under, parent)
    parts.box((-7.5, -0.3), (-0.62, 0.62), (0.62, 1.0), under, parent)
    wheels = []
    for x in body.AXLES:
        for side in (-1, 1):
            wheels.append(_wheel(parts, parent, x, side, rubber, under, rim))
            _wheel_arch(parts, parent, x, side, under)
    _roof_rack(parts, parent, white)
    _mirrors(parts, parent, chrome, rubber)
    for x, half in ((-2.6, 0.30), (-5.2, 0.34)):
        parts.box((x - half, x + half), (-0.30, 0.30), (ROOF - 0.02, ROOF + 0.065), white, parent, 0.03, "roof_hatch")
    return parent, wheels
