"""bl_materials.py: small node helpers that were written, identical, in several scene scripts.

node_of_type(nodes, type)      the first node of that type (names are localized, types are not)
material_node(material, type)  the same, from a material
new_node(tree, type, **attrs)  a new node with its attributes set
emissive_principled(...)       a Principled material that also glows in its own colour
"""

import bpy


def node_of_type(ns, t):
    return next(n for n in ns if n.type == t)


def material_node(m, t):
    return next(n for n in m.node_tree.nodes if n.type == t)


def new_node(nt, t, **k):
    n = nt.nodes.new(t)
    for a, b in k.items():
        setattr(n, a, b)
    return n


def emissive_principled(name, c, ru=0.3, me=0.0, em=0.0, coat=0.0):
    """Material `name` of colour c (r, g, b): roughness, metal, emission strength (in the same colour), coat weight."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    q = node_of_type(m.node_tree.nodes, "BSDF_PRINCIPLED")
    q.inputs["Base Color"].default_value = (*c, 1)
    q.inputs["Roughness"].default_value = ru
    q.inputs["Metallic"].default_value = me
    q.inputs["Coat Weight"].default_value = coat
    q.inputs["Coat Roughness"].default_value = 0.08
    q.inputs["Emission Color"].default_value = (*c, 1)
    q.inputs["Emission Strength"].default_value = em
    return m
