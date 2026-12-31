"""paper_tunnel_box.py: tunnel box of cut paper. Pierced paper layers follow one another in depth, lit between them; the camera passes through them following the red thread and ends exactly full frame on the photo at the back.
Usage: blender -b -P paper_tunnel_box.py -- scenario.json out_dir i0 i1 W H [samples] [--redo]   (arguments read by paper_studio)
Scenario: planes (the paper layers) = [{img, w, h, y, x, z, turn (sway), door}], rings (rings) = [[y, inner radius x, z, w, h, color, scallops]], photo, photo_w, photo_y, cam, dive"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from thread_workshop import *


def cloud(a, b, k, n=260, s=0.10):
    """scalloped opening like the edge of clouds"""
    return [
        ((a * (1 - s * abs(math.sin(k * u / 2)) ** 0.7)) * math.cos(u), (b * (1 - s * abs(math.sin(k * u / 2)) ** 0.7)) * math.sin(u))
        for u in np.linspace(0, 2 * math.pi, n, endpoint=False)
    ]


def ring(y, a, b, w, h, colour, k, gold=True):
    """paper layer pierced with a scalloped opening; thin gold line along the edge"""
    T = cloud(a, b, k)
    E = [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]
    V, F, MI, MA, _ = pieces([dict(g=[[E, T[::-1]]], c=colour, z=0.0, e=0.022)])
    V = np.stack([V[:, 0], -V[:, 2] + y, V[:, 1]], 1)
    mesh("ring", V, F, MI, MA)
    if gold:
        P = np.array(T + T[:2]) * 1.012
        f = Thread(np.c_[P[:, 0], np.full(len(P), y - 0.026), P[:, 1]], 0.010, gilded(0.3), up=(0, 1, 0), sag=0.0, sides=8)


class Scene:
    def __init__(s):
        world("#5F8FD8", S.get("ambience", 0.25))
        s.photo = PhotoPlane(S["photo"], S["photo_w"], S["photo_y"])
        s.B = []
        for a in S["rings"]:
            ring(*a)
        for d in S["planes"]:
            o = paper_cutout(d["img"], d["w"], d["h"], d["y"], d.get("n", 4), 0.006, glow=d.get("glow", 0.05))
            o.location = (d.get("x", 0), d["y"], d.get("z", 0))
            s.B.append((o, d))
        for y, e, c in S["lamps"]:
            for x, z in ((-1.9, 1.05), (1.9, 1.05), (0, -1.25)):
                point((x, y, z), e, 0.25, c)
        area((-2.4, -5.4, 3.2), (0, 0, 0), S.get("key_light", 260), 1.6, (1, 0.95, 0.88))
        area((2.6, -5, -0.4), (0, 0, 0), 60, 2.4, (0.62, 0.78, 1))
        P = np.array(S["thread"], float)
        s.P = soften(resample(P, 1800), 60)
        s.f = Thread(s.P, 0.020, up=(0, 0, 1))

    def pose(s, t):
        for o, d in s.B:
            b = d.get("turn", 0.0)
            if b:
                o.rotation_euler = (0, math.radians(b * math.sin(1.1 * t + d["y"] * 3 + d.get("x", 0))), 0)
        k = 0.16 + 0.84 * smooth((t - 0.1) / (S["dive"][0] + 0.9))
        P = s.P.copy()
        u = np.linspace(0, 1, len(P))
        w = np.sin(np.pi * u)
        P[:, 2] += 0.05 * w * np.sin(7 * u - 1.3 * t)
        P[:, 0] += 0.05 * w * np.sin(9 * u + 1.1 * t)
        s.f.pose(P, 0.0, min(1.0, k))


render_blurred(Scene())
