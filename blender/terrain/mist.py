"""mist.py: real volumetric mist (units: km), imported by real_terrain.py and scale_model.py.

Not a scene on its own. `brume(S)` reads the "brume_basse" key of the scenario S, builds the mist volume and returns
a function to call with each frame number (it makes the mist drift and fade). Without the key, nothing is built.

The floor of the mist follows the slope of the valley; the mist thins out with height, tears open (noise) and drifts.

Scenario key "brume_basse": a dictionary, every entry optional (default in brackets):
    "boite"    [x0, y0, x1, y1, z_bottom, z_top]: the box that holds the mist  [-22, -34, 20, 24, 0.4, 6.5]
    "fond"     [y0, z0, y1, z1]: the floor of the mist goes from altitude z0 at y0 to z1 at y1  [-11, 2.0, 1.6, 4.0]
    "epais"    thickness: how fast the mist thins out above its floor  [0.32]
    "densite"  density at the floor  [0.35]
    "voile"    thin haze added everywhere: the air between the near and far planes of the landscape  [0.006]
    "trous"    [low, high] noise thresholds: where the mist tears open  [0.42, 0.62]
    "grain"    scale of that noise  [0.85]
    "vent"     drift per frame  [0.0006]
    "couleur"  [r, g, b] of the mist  [0.93, 0.96, 1.0]
    "lueur"    emission strength, absent = none; "c_lueur": its [r, g, b] colour  [0.80, 0.88, 1.0]
    "rebonds"  minimum number of volume bounces  [2]
    "force"    [[frame, factor], ...]: the mist clears (or closes in) smoothly during the flight
"""

import bpy


def brume(S):
    B = S.get("brume_basse")
    if not B:
        return lambda n: None
    x0, y0, x1, y1, zb, zh = B.get("boite", [-22, -34, 20, 24, 0.4, 6.5])
    bpy.ops.mesh.primitive_cube_add(size=1, location=((x0 + x1) / 2, (y0 + y1) / 2, (zb + zh) / 2))
    o = bpy.context.object
    o.name = "brume"
    o.scale = (x1 - x0, y1 - y0, zh - zb)
    m = bpy.data.materials.new("brume")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    L = nt.links.new

    def nd(t, **k):
        q = nt.nodes.new(t)
        for a, b in k.items():
            setattr(q, a, b)
        return q

    def M(op, a, b=0.0, c=None):
        q = nd("ShaderNodeMath", operation=op)
        for i, v in enumerate((a, b) if c is None else (a, b, c)):
            if hasattr(v, "links"):
                L(v, q.inputs[i])
            else:
                q.inputs[i].default_value = v
        return q.outputs[0]

    g = nd("ShaderNodeNewGeometry").outputs["Position"]
    s = nd("ShaderNodeSeparateXYZ")
    L(g, s.inputs[0])
    ya, za, yb, zz = B.get("fond", [-11, 2.0, 1.6, 4.0])
    pente = nd("ShaderNodeMapRange")
    L(s.outputs["Y"], pente.inputs[0])
    for i, v in enumerate((ya, yb, za, zz)):
        pente.inputs[i + 1].default_value = v
    mp = nd("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1, 1, 2.6)
    L(g, mp.inputs[0])
    n1 = nd("ShaderNodeTexNoise")
    n1.inputs["Scale"].default_value = B.get("grain", 0.85)
    n1.inputs["Detail"].default_value = 5
    n1.inputs["Distortion"].default_value = 0.5
    L(mp.outputs[0], n1.inputs["Vector"])
    tr = nd("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP")
    L(n1.outputs[0], tr.inputs[0])
    tr.inputs[1].default_value, tr.inputs[2].default_value = B.get("trous", [0.42, 0.62])
    haut = M("SUBTRACT", s.outputs["Z"], pente.outputs[0])
    dec = M("EXPONENT", M("MULTIPLY", M("MAXIMUM", haut, 0.0), -1 / B.get("epais", 0.32)))
    d = M("ADD", M("MULTIPLY", M("MULTIPLY", dec, tr.outputs[0]), B.get("densite", 0.35)), B.get("voile", 0.006))
    fc = nd("ShaderNodeValue")
    fc.outputs[0].default_value = 1.0
    d = M("MULTIPLY", d, fc.outputs[0])
    v = nd("ShaderNodeVolumeScatter")
    v.inputs["Color"].default_value = (*B.get("couleur", [0.93, 0.96, 1.0]), 1)
    v.inputs["Anisotropy"].default_value = 0.5
    L(d, v.inputs["Density"])
    ou = nd("ShaderNodeOutputMaterial")
    # the sky light that the few counted bounces do not render: a bright mist, not a grey one
    if B.get("lueur"):
        em = nd("ShaderNodeEmission")
        em.inputs[0].default_value = (*B.get("c_lueur", [0.80, 0.88, 1.0]), 1)
        L(M("MULTIPLY", d, B["lueur"]), em.inputs[1])
        ad = nd("ShaderNodeAddShader")
        L(v.outputs[0], ad.inputs[0])
        L(em.outputs[0], ad.inputs[1])
        v = ad
    L(v.outputs[0], ou.inputs["Volume"])
    o.data.materials.append(m)
    c = bpy.context.scene.cycles
    c.volume_bounces = max(c.volume_bounces, B.get("rebonds", 2))
    w = B.get("vent", 0.0006)
    fo = B.get("force")  # [[frame, factor], ...]: the mist clears (or closes in) smoothly during the flight

    def bouge(n):
        mp.inputs["Location"].default_value = (n * w, n * w * 0.4, -n * w * 0.2)
        if fo:
            f = fo[0][1] if n <= fo[0][0] else fo[-1][1]
            for (a, x), (b, y) in zip(fo, fo[1:]):
                if a < n < b:
                    u = (n - a) / (b - a)
                    f = x + (y - x) * u * u * (3 - 2 * u)
            fc.outputs[0].default_value = f

    return bouge
