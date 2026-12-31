"""bl_world.py: skies shared by several scenes.

night_gradient_world(scene)   deep blue night, lighter towards the horizon (balloon tunnel, lantern field)
"""

import bpy

from bl_materials import node_of_type as tr


def night_gradient_world(sc):
    w = bpy.data.worlds.new("w")
    sc.world = w
    w.use_nodes = True
    nt = w.node_tree
    bg = tr(nt.nodes, "BACKGROUND")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sx = nt.nodes.new("ShaderNodeSeparateXYZ")
    ra = nt.nodes.new("ShaderNodeValToRGB")
    nt.links.new(tc.outputs["Generated"], sx.inputs[0])
    nt.links.new(sx.outputs[2], ra.inputs[0])
    nt.links.new(ra.outputs[0], bg.inputs[0])
    e = ra.color_ramp.elements
    e[0].position = 0.0
    e[0].color = (0.012, 0.075, 0.28, 1)
    e[1].position = 0.55
    e[1].color = (0.001, 0.004, 0.030, 1)
    m_ = e.new(0.12)
    m_.color = (0.006, 0.035, 0.17, 1)
    bg.inputs[1].default_value = 1.0
    return w
