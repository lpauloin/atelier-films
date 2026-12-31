"""paper_tunnel_box.py: tunnel box of cut paper. Pierced paper layers follow one another in depth, lit between them; the camera passes through them following the red thread and ends exactly full frame on the photo at the back.
Usage: blender -b -P paper_tunnel_box.py -- scenario.json out_dir i0 i1 W H [samples] [--refaire]   (arguments read by paper_studio)
Scenario: plans (the paper layers) = [{img, w, h, y, x, z, tour (sway), porte}], anneaux (rings) = [[y, inner radius x, z, w, h, color, scallops]], photo, photo_w, photo_y, cam, plonge"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from thread_workshop import *


def nuage(a, b, k, n=260, s=0.10):
    """scalloped opening like the edge of clouds"""
    return [
        ((a * (1 - s * abs(math.sin(k * u / 2)) ** 0.7)) * math.cos(u), (b * (1 - s * abs(math.sin(k * u / 2)) ** 0.7)) * math.sin(u))
        for u in np.linspace(0, 2 * math.pi, n, endpoint=False)
    ]


def anneau(y, a, b, w, h, coul, k, or_=True):
    """paper layer pierced with a scalloped opening; thin gold line along the edge"""
    T = nuage(a, b, k)
    E = [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]
    V, F, MI, MA, _ = pieces([dict(g=[[E, T[::-1]]], c=coul, z=0.0, e=0.022)])
    V = np.stack([V[:, 0], -V[:, 2] + y, V[:, 1]], 1)
    maille("anneau", V, F, MI, MA)
    if or_:
        P = np.array(T + T[:2]) * 1.012
        f = Fil(np.c_[P[:, 0], np.full(len(P), y - 0.026), P[:, 1]], 0.010, dore(0.3), haut=(0, 1, 0), creux=0.0, cotes=8)


class Scene:
    def __init__(s):
        monde("#5F8FD8", S.get("ambiance", 0.25))
        s.photo = PlanPhoto(S["photo"], S["photo_w"], S["photo_y"])
        s.B = []
        for a in S["anneaux"]:
            anneau(*a)
        for d in S["plans"]:
            o = decoupe(d["img"], d["w"], d["h"], d["y"], d.get("n", 4), 0.006, lueur=d.get("lueur", 0.05))
            o.location = (d.get("x", 0), d["y"], d.get("z", 0))
            s.B.append((o, d))
        for y, e, c in S["lampes"]:
            for x, z in ((-1.9, 1.05), (1.9, 1.05), (0, -1.25)):
                point((x, y, z), e, 0.25, c)
        aire((-2.4, -5.4, 3.2), (0, 0, 0), S.get("cle", 260), 1.6, (1, 0.95, 0.88))
        aire((2.6, -5, -0.4), (0, 0, 0), 60, 2.4, (0.62, 0.78, 1))
        P = np.array(S["fil"], float)
        s.P = adoucir(reechantillonne(P, 1800), 60)
        s.f = Fil(s.P, 0.020, haut=(0, 0, 1))

    def pose(s, t):
        for o, d in s.B:
            b = d.get("tour", 0.0)
            if b:
                o.rotation_euler = (0, math.radians(b * math.sin(1.1 * t + d["y"] * 3 + d.get("x", 0))), 0)
        k = 0.16 + 0.84 * lisse((t - 0.1) / (S["plonge"][0] + 0.9))
        P = s.P.copy()
        u = np.linspace(0, 1, len(P))
        w = np.sin(np.pi * u)
        P[:, 2] += 0.05 * w * np.sin(7 * u - 1.3 * t)
        P[:, 0] += 0.05 * w * np.sin(9 * u + 1.1 * t)
        s.f.pose(P, 0.0, min(1.0, k))


rendre_flou(Scene())
