"""tower_stack.py: a simplified Eiffel tower (four legs, three floors, lattice), 330 m tall, in km.

Not a scene on its own: tower(material, boldness) -> a mesh to stack (boldness = thickness factor of the bars). Used by real_terrain.py.
"""

import bpy, numpy as np
from mathutils import Vector


def tower(ma, boldness=1.0):
    profile = [
        (0, 0.0625),
        (0.03, 0.053),
        (0.0575, 0.0355),
        (0.09, 0.0245),
        (0.1157, 0.0185),
        (0.16, 0.0125),
        (0.22, 0.0075),
        (0.2761, 0.0045),
        (0.30, 0.003),
        (0.33, 0.0008),
    ]
    V = []
    F = []

    def rod(a, b, e):
        e *= boldness
        a, b = Vector(a), Vector(b)
        d = (b - a).normalized()
        u = d.orthogonal().normalized()
        w = d.cross(u)
        n = len(V)
        for c in (a, b):
            for s1, s2 in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
                V.append(c + u * e * s1 + w * e * s2)
        for q in range(4):
            F.append((n + q, n + (q + 1) % 4, n + 4 + (q + 1) % 4, n + 4 + q))
        F.extend([(n, n + 1, n + 2, n + 3), (n + 4, n + 5, n + 6, n + 7)])

    half_width = lambda z: float(np.interp(z, [a for a, _ in profile], [b for _, b in profile]))
    zs = list(np.linspace(0, 0.30, 25))
    for a, b in zip(zs, zs[1:]):
        for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
            da, db = half_width(a), half_width(b)
            rod((sx * da, sy * da, a), (sx * db, sy * db, b), max(0.0011, 0.0034 * (1 - a / 0.3)))
            ia, ib = da * (0.55 if a < 0.115 else 0), db * (0.55 if b < 0.115 else 0)
            for p1, p2 in (
                ((sx * da, sy * ia, a), (sx * ib, sy * db, b)),
                ((sx * ia, sy * da, a), (sx * db, sy * ib, b)),
                ((sx * da, sy * ia, a), (sx * db, sy * db, b)),
                ((sx * ia, sy * da, a), (sx * db, sy * db, b)),
            ):
                rod(p1, p2, 0.0008)
    for z, d in ((0.0575, 0.0385), (0.1157, 0.0205), (0.2761, 0.0062)):
        for a, b in (((1, 1), (-1, 1)), ((-1, 1), (-1, -1)), ((-1, -1), (1, -1)), ((1, -1), (1, 1))):
            rod((a[0] * d, a[1] * d, z), (b[0] * d, b[1] * d, z), 0.0028)
    rod((0, 0, 0.30), (0, 0, 0.33), 0.0009)
    me = bpy.data.meshes.new("tower")
    me.from_pydata([tuple(a) for a in V], [], F)
    me.materials.append(ma)
    return me
