"""bl_world.py: skies shared by several scenes.

night_gradient_world(scene)   deep blue night, lighter towards the horizon (balloon tunnel, lantern field)
starry_night(world, stars, tint)    over a photographed sky already linked to the world: a night tint and fine stars
"""

import bpy

from bl_materials import new_node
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


def starry_night(w, stars=1.0, tint=None):
    """Tint the sky of the world w (a factor for r, g, b; a clear blue night when it is None) and add fine stars, of strength `stars`."""
    nt = w.node_tree
    link = nt.links.new
    bg = tr(nt.nodes, "BACKGROUND")
    sky = bg.inputs[0].links[0].from_socket
    tinted = new_node(nt, "ShaderNodeMixRGB", blend_type="MULTIPLY")
    tinted.inputs[0].default_value = 1
    tinted.inputs[2].default_value = (*(tint or [0.34, 0.62, 1.25]), 1)
    link(sky, tinted.inputs[1])
    cells = new_node(nt, "ShaderNodeTexVoronoi")  # one star in each cell, most of them too faint to be seen
    cells.inputs["Scale"].default_value = 150
    link(new_node(nt, "ShaderNodeTexCoord").outputs["Generated"], cells.inputs["Vector"])
    disc = new_node(nt, "ShaderNodeMapRange")
    for i, v in zip((1, 2, 3, 4), (0.045, 0.0, 0, 1)):
        disc.inputs[i].default_value = v
    link(cells.outputs["Distance"], disc.inputs[0])
    chance = new_node(nt, "ShaderNodeSeparateColor")
    link(cells.outputs["Color"], chance.inputs[0])
    rare = new_node(nt, "ShaderNodeMath", operation="POWER")
    link(chance.outputs[0], rare.inputs[0])
    rare.inputs[1].default_value = 9
    light = new_node(nt, "ShaderNodeMath", operation="MULTIPLY")
    link(disc.outputs[0], light.inputs[0])
    link(rare.outputs[0], light.inputs[1])
    scaled = new_node(nt, "ShaderNodeMath", operation="MULTIPLY")  # the strength of the background does not dim them
    link(light.outputs[0], scaled.inputs[0])
    scaled.inputs[1].default_value = stars / max(bg.inputs[1].default_value, 1e-4)
    grey = new_node(nt, "ShaderNodeCombineColor")
    for i in range(3):
        link(scaled.outputs[0], grey.inputs[i])
    total = new_node(nt, "ShaderNodeMixRGB", blend_type="ADD")
    total.inputs[0].default_value = 1
    link(tinted.outputs[0], total.inputs[1])
    link(grey.outputs[0], total.inputs[2])
    link(total.outputs[0], bg.inputs[0])
