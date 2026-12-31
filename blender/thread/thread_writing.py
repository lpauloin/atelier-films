"""thread_writing.py: a silk thread writes a text on a silk cloth (atelier/themes/thread.py: text_strokes gives the strokes), or tightens from a loose ball into a single continuous knot (double_happiness_loop).
Usage: blender -b -P thread_writing.py -- scenario.json out_dir i0 i1 W H [samples] [--redo]   (arguments read by paper_studio)
"written" scenario: silk, strokes = [[[x, y, radius]…]…] in writing order, start, end (s); knot scenario: loop = [[x, y]…], r, start, end"""

import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from thread_workshop import *


class Scene:
    def __init__(s):
        world(S.get("sky", "#CFE0F4"), S.get("ambience", 0.32))
        area((-9, 5.5, 5.2), (0, 0, 0), S.get("key_light", 1050), 2.6, (1, 0.95, 0.88))
        area((5.6, -3.4, 4.2), (0, 0, 0), 90, 3.0, (0.62, 0.78, 1))
        s.silk = Silk(10.5, 7.0, cloth(S.get("silk"), roughness=0.44, weft=0.5), n=220, uv=(6.7, 3.77), amp=S.get("amp", 1.35), calm=S.get("calm", [2.6, 1.2]))
        if "strokes" in S:
            L = 0
            s.T = []
            for q in S["strokes"]:
                P = np.array(q, float)
                l = np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1).sum()
                P = resample(P, max(12, int(l / 0.009)))
                s.T.append((L, l, P))
                L += l
            s.L = L
            s.F = [Thread(np.c_[P[:, :2], np.zeros(len(P))], P[:, 2]) for _, _, P in s.T]
        else:
            s.n = 7000
            s.P = resample(S["loop"], s.n)
            g = np.random.default_rng(4)
            s.b = soften(g.normal(0, 1, (s.n, 3)), 215)
            s.b /= np.abs(s.b).max(0)
            s.b *= np.clip(np.minimum(np.arange(s.n), np.arange(s.n)[::-1]) / 900.0, 0.0, 1)[:, None]
            s.f = Thread(np.c_[s.P, np.zeros(s.n)], S.get("r", 0.034))

    def pose(s, t):
        s.silk.pose(t)
        a, b = S["start"], S["end"]
        u = min(1.0, max(0.0, (t - a) / (b - a)))
        if "strokes" in S:
            l = (0.55 * u + 0.45 * smooth(u)) * s.L * 1.0001
            for f, (l0, lg, P) in zip(s.F, s.T):
                k = min(1.0, max(0.0, (l - l0) / lg))
                f.hide(k <= 0.002)
                if k > 0.002:
                    f.pose(np.c_[P[:, :2], s.silk.z(P[:, 0], P[:, 1], t) + P[:, 2] * 0.72], 0.0, k)
        else:
            e = smooth(u)
            sg = 440 * (1 - e) ** 2.2
            Q = soften(s.P, sg)
            amp = (1 - e) ** 1.4
            Q = Q * (1 + 0.9 * amp) + s.b[:, :2] * 1.5 * amp * S.get("noise", 1.0)
            z = s.silk.z(Q[:, 0], Q[:, 1], t) + S.get("r", 0.034) * 0.8 + np.abs(s.b[:, 2]) * 0.5 * amp
            s.f.pose(np.c_[Q, z])


render_blurred(Scene())
