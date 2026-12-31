"""thread_writing.py: a silk thread writes a text on a silk cloth (fil_a.traits_texte gives the strokes), or tightens from a loose ball into a single continuous knot (fil_a.boucle_double_bonheur).
Usage: blender -b -P thread_writing.py -- scenario.json out_dir i0 i1 W H [samples] [--refaire]   (arguments read by paper_studio)
"ecrit" scenario: soie, traits = [[[x, y, radius]…]…] in writing order, debut, fin (s); "noeud" scenario: boucle = [[x, y]…], r, debut, fin"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from thread_workshop import *


class Scene:
    def __init__(s):
        monde(S.get("ciel", "#CFE0F4"), S.get("ambiance", 0.32))
        aire((-9, 5.5, 5.2), (0, 0, 0), S.get("cle", 1050), 2.6, (1, 0.95, 0.88))
        aire((5.6, -3.4, 4.2), (0, 0, 0), 90, 3.0, (0.62, 0.78, 1))
        s.soie = Soie(10.5, 7.0, tissu(S.get("soie"), rug=0.44, trame=0.5), n=220, uv=(6.7, 3.77), amp=S.get("amp", 1.35), calme=S.get("calme", [2.6, 1.2]))
        if "traits" in S:
            L = 0
            s.T = []
            for q in S["traits"]:
                P = np.array(q, float)
                l = np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1).sum()
                P = reechantillonne(P, max(12, int(l / 0.009)))
                s.T.append((L, l, P))
                L += l
            s.L = L
            s.F = [Fil(np.c_[P[:, :2], np.zeros(len(P))], P[:, 2]) for _, _, P in s.T]
        else:
            s.n = 7000
            s.P = reechantillonne(S["boucle"], s.n)
            g = np.random.default_rng(4)
            s.b = adoucir(g.normal(0, 1, (s.n, 3)), 215)
            s.b /= np.abs(s.b).max(0)
            s.b *= np.clip(np.minimum(np.arange(s.n), np.arange(s.n)[::-1]) / 900.0, 0.0, 1)[:, None]
            s.f = Fil(np.c_[s.P, np.zeros(s.n)], S.get("r", 0.034))

    def pose(s, t):
        s.soie.pose(t)
        a, b = S["debut"], S["fin"]
        u = min(1.0, max(0.0, (t - a) / (b - a)))
        if "traits" in S:
            l = (0.55 * u + 0.45 * lisse(u)) * s.L * 1.0001
            for f, (l0, lg, P) in zip(s.F, s.T):
                k = min(1.0, max(0.0, (l - l0) / lg))
                f.cache(k <= 0.002)
                if k > 0.002:
                    f.pose(np.c_[P[:, :2], s.soie.z(P[:, 0], P[:, 1], t) + P[:, 2] * 0.72], 0.0, k)
        else:
            e = lisse(u)
            sg = 440 * (1 - e) ** 2.2
            Q = adoucir(s.P, sg)
            amp = (1 - e) ** 1.4
            Q = Q * (1 + 0.9 * amp) + s.b[:, :2] * 1.5 * amp * S.get("bruit", 1.0)
            z = s.soie.z(Q[:, 0], Q[:, 1], t) + S.get("r", 0.034) * 0.8 + np.abs(s.b[:, 2]) * 0.5 * amp
            s.f.pose(np.c_[Q, z])


rendre_flou(Scene())
