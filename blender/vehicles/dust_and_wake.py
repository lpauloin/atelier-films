"""dust_and_wake.py: what a vehicle leaves behind it: the dust of a track, the foam of a boat.

Imported by fleet.py. Both are hung on the vehicle, but their pattern is fixed to the ground or to the water: the envelope
moves, the billows and the foam stay where they were raised.

    dust_plume(parent, q)          "dust": {"colour": [r, g, b], "density": 0.5, "length": 70 m, "setback": 7 m behind the front}
    wake(scene, parent, size)      bow wave, two arms in a V and the churned band behind the propeller
"""

import os
import sys

import bpy
import numpy as np
from mathutils import Matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/../lib")
from bl_materials import new_node
from bl_parts import math_node, new_material, noise_node, smooth_step

# length of the wake, half width of the hull, distance from the middle to the bow (m), height of the sheet, size of the foam
WAKES = {"ferry": (150.0, 3.6, 13.0, 0.55, 1.0), "boat": (55.0, 0.95, 3.6, 0.05, 0.45)}


def dust_plume(parent, q):
    """A narrow volume that widens and thins behind the vehicle (metres, in the frame of the vehicle; the density is per km)."""
    length, setback = q.get("length", 70.0), q.get("setback", 7.0)
    bpy.ops.mesh.primitive_cube_add(size=1)
    o = bpy.context.object
    o.name = "dust_plume"
    o.data.transform(Matrix.Translation((-length / 2 - setback, 0, 3.4)) @ Matrix.Diagonal((length, 15.0, 7.6, 1)))
    o.parent = parent
    m = bpy.data.materials.new("dust_plume")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    link = nt.links.new

    def calc(operation, *operands):
        return math_node(nt, operation, *operands)

    at = new_node(nt, "ShaderNodeSeparateXYZ")
    link(new_node(nt, "ShaderNodeTexCoord").outputs["Object"], at.inputs[0])
    age = calc("MAXIMUM", calc("DIVIDE", calc("SUBTRACT", -setback, at.outputs["X"]), length), 0.0)  # 0 at the wheels, 1 at the end
    billows = noise_node(nt, new_node(nt, "ShaderNodeNewGeometry").outputs["Position"], 520.0, 5, 0.62)
    radius = calc("MULTIPLY_ADD", calc("POWER", age, 0.6), 5.2, 1.1)
    up = calc("DIVIDE", calc("ADD", at.outputs["Z"], 0.2), calc("MULTIPLY", radius, 0.85))
    aside = calc("DIVIDE", at.outputs["Y"], radius)
    off_centre = calc("SQRT", calc("ADD", calc("MULTIPLY", aside, aside), calc("MULTIPLY", up, up)))
    torn = calc("MULTIPLY", calc("SUBTRACT", billows, 0.5), 2.4)
    density = calc("MAXIMUM", calc("SUBTRACT", calc("ADD", calc("SUBTRACT", 1.0, off_centre), torn), 0.05), 0.0)
    fading = calc("POWER", calc("MAXIMUM", calc("SUBTRACT", 1.0, age), 0.0), 1.5)
    rising = calc("MINIMUM", calc("MULTIPLY", age, 14.0), 1.0)
    density = calc("MULTIPLY", calc("MULTIPLY", density, calc("MULTIPLY", rising, fading)), q.get("density", 0.5) * 1000.0)
    v = new_node(nt, "ShaderNodeVolumePrincipled")
    v.inputs["Color"].default_value = (*q.get("colour", [0.80, 0.62, 0.44]), 1)
    v.inputs["Anisotropy"].default_value = 0.3
    link(density, v.inputs["Density"])
    link(v.outputs[0], new_node(nt, "ShaderNodeOutputMaterial").inputs["Volume"])
    o.data.materials.append(m)
    cycles = bpy.context.scene.cycles
    if hasattr(cycles, "volume_biased"):  # regular steps: the unbiased sampling, very long in a dense cloud, brings the graphics card down
        cycles.volume_biased = True
        cycles.volume_max_steps = 160
    return o


def _wake_sheet(scene, parent, length, half, bow, height):
    """A sheet that widens towards the back, 120 x 61 points."""
    x = np.linspace(-length, bow, 120)
    y = np.linspace(-1, 1, 61)
    reach = half + 2.0 + 0.42 * (bow - x)
    v = np.stack([np.repeat(x, 61), (reach[:, None] * y[None]).ravel(), np.full(120 * 61, height)], 1)
    a = np.arange(120 * 61).reshape(120, 61)
    faces = np.stack([a[:-1, :-1], a[1:, :-1], a[1:, 1:], a[:-1, 1:]], -1).reshape(-1, 4)
    me = bpy.data.meshes.new("wake")
    me.from_pydata(v.tolist(), [], faces.tolist())
    o = bpy.data.objects.new("wake", me)
    scene.collection.objects.link(o)
    o.parent = parent
    return o


def wake(scene, parent, kind, height=None):
    """The foam of a "ferry" or of a "boat". height: of the sheet above the water, in m (above the waves of a simulated ocean)."""
    length, half, bow, usual_height, foam_size = WAKES[kind]
    o = _wake_sheet(scene, parent, length, half, bow, usual_height if height is None else height)
    m, nt, b = new_material("wake")
    link = nt.links.new
    b.inputs["Base Color"].default_value = (0.62, 0.68, 0.69, 1)
    b.inputs["Roughness"].default_value = 0.55
    at = new_node(nt, "ShaderNodeSeparateXYZ")
    link(new_node(nt, "ShaderNodeTexCoord").outputs["Object"], at.inputs[0])
    position = new_node(nt, "ShaderNodeNewGeometry").outputs["Position"]

    def calc(operation, *operands):
        return math_node(nt, operation, *operands)

    def step(value, lo, hi, a=0.0, c=1.0):
        return smooth_step(nt, value, lo, hi, a, c)

    def foam(scale, detail, roughness=0.65):
        return noise_node(nt, position, scale * 1000.0 / foam_size, detail, roughness, 0.7)

    # water never draws with a ruler: the arms waver, tear into patches and die out fast; behind the propeller, a lace that widens with age
    behind_bow = calc("SUBTRACT", bow, at.outputs["X"])
    behind_stern = calc("SUBTRACT", -bow * 0.9, at.outputs["X"])
    waver = calc("MULTIPLY", calc("SUBTRACT", foam(0.055, 3, 0.5), 0.5), calc("MULTIPLY_ADD", behind_bow, 0.20, half * 0.10))
    aside = calc("ADD", calc("ABSOLUTE", at.outputs["Y"]), waver)
    patches = step(foam(0.10, 4), 0.40, 0.62, 0.10, 1.0)
    arm_line = calc("ADD", calc("MULTIPLY", behind_bow, 0.30), calc("MINIMUM", calc("MULTIPLY", behind_bow, 0.35), half * 0.8))
    from_arm = calc("ABSOLUTE", calc("SUBTRACT", aside, arm_line))
    arms = calc("SUBTRACT", 1.0, calc("DIVIDE", from_arm, calc("MULTIPLY_ADD", behind_bow, 0.045, half * 0.14)))
    arms = calc("MULTIPLY", arms, step(behind_bow, length * 0.03, length * 0.46, 0.92, 0.0))
    arms = calc("MULTIPLY", arms, calc("MAXIMUM", patches, step(behind_bow, half * 0.8, half * 3.0, 1.0, 0.0)))
    band = calc("SUBTRACT", 1.0, calc("DIVIDE", aside, calc("MULTIPLY_ADD", behind_stern, 0.055, half * 0.55)))
    along_band = calc("MULTIPLY", step(behind_stern, -1.0, half * 0.6), step(behind_stern, length * 0.01, length * 0.62, 0.95, 0.0))
    band = calc("MULTIPLY", band, along_band)
    band = calc("MULTIPLY", band, calc("MAXIMUM", calc("MULTIPLY_ADD", patches, 0.6, 0.4), step(behind_stern, half, half * 4.0, 1.0, 0.0)))
    strength = calc("MAXIMUM", calc("MAXIMUM", arms, band), 0.0)
    lace = calc("ADD", calc("MULTIPLY", foam(0.9, 6), 0.30), calc("MULTIPLY", foam(0.24, 5), 0.44))
    lace = calc("ADD", calc("MULTIPLY", foam(3.2, 9, 0.72), 0.26), lace)
    cover = calc("SUBTRACT", calc("ADD", calc("MULTIPLY", calc("POWER", strength, 0.8), 0.56), lace), 0.76)
    link(step(cover, 0.0, 0.36, 0.0, 0.62), b.inputs["Alpha"])
    bump = new_node(nt, "ShaderNodeBump")
    bump.inputs["Distance"].default_value = 0.0002
    link(foam(1.1, 8), bump.inputs["Height"])
    link(bump.outputs[0], b.inputs["Normal"])
    o.data.materials.append(m)
    return o
